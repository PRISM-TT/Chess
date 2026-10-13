"""Frozen PEFT-to-GGUF conversion and bounded, content-addressed transfer bundles."""

import hashlib
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

from pydantic import Field

from .config import Strict
from .intake import hash_file, validate_adapter

SHA = r"^[0-9a-f]{64}$"


class AdapterManifest(Strict):
    version: int = 1
    model_id: str
    base_sha256: str = Field(pattern=SHA)
    runtime_version: str
    source_digest: str = Field(pattern=SHA)
    config_digest: str = Field(pattern=SHA)
    base_config_digest: str = Field(pattern=SHA)
    converter_sha256: str = Field(pattern=SHA)
    gguf_sha256: str = Field(pattern=SHA)
    bytes: int = Field(gt=0)
    rank: int = Field(ge=1, le=32)
    dtype: str


def pack_adapter(gguf, manifest, output):
    """Fixed ZIP metadata makes repeated packing of frozen inputs reproducible."""
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_STORED) as archive:
        for name in ("manifest.json", "adapter.gguf"):
            item = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            item.external_attr = (stat.S_IFREG | 0o600) << 16
            if name == "manifest.json":
                archive.writestr(item, manifest.model_dump_json().encode())
            else:
                with Path(gguf).open("rb") as source, archive.open(item, "w") as target:
                    shutil.copyfileobj(source, target, length=1024 * 1024)
    return hash_file(output)


def receive_adapter(bundle, artifact_id, root, models, max_bytes):
    """Never extract arbitrary archive paths or publish a partial cache entry."""
    bundle, root = Path(bundle), Path(root)
    if bundle.stat().st_size > max_bytes + 65536 or hash_file(bundle) != artifact_id:
        raise ValueError("Adapter bundle size or SHA-256 mismatch")
    with zipfile.ZipFile(bundle) as archive:
        items = archive.infolist()
        if len(items) != 2 or {i.filename for i in items} != {"manifest.json", "adapter.gguf"}:
            raise ValueError("Bundle must contain exactly manifest.json and adapter.gguf")
        for item in items:
            kind = stat.S_IFMT(item.external_attr >> 16)
            if kind not in (0, stat.S_IFREG) or item.flag_bits & 1:
                raise ValueError("Adapter bundle contains a link, special file or encrypted member")
        if archive.getinfo("manifest.json").file_size > 16384:
            raise ValueError("Adapter manifest exceeds limit")
        manifest = AdapterManifest.model_validate_json(archive.read("manifest.json"))
        if manifest.version != 1 or manifest.model_id not in models:
            raise ValueError("Unknown adapter bundle version or model")
        model = models[manifest.model_id]
        if manifest.base_sha256 != model.revision or manifest.runtime_version != model.runtime_version:
            raise ValueError("Adapter belongs to a different base or runtime")
        if archive.getinfo("adapter.gguf").file_size != manifest.bytes or manifest.bytes > max_bytes:
            raise ValueError("Adapter exceeds byte cap or manifest size")
        root.mkdir(parents=True, exist_ok=True, mode=0o700)
        destination = root / artifact_id
        with tempfile.TemporaryDirectory(prefix="upload-", dir=root) as temporary:
            staging = Path(temporary) / "artifact"
            staging.mkdir(mode=0o700)
            target = staging / "adapter.gguf"
            with archive.open("adapter.gguf") as source, target.open("wb") as output:
                shutil.copyfileobj(source, output, length=1024 * 1024)
            with target.open("rb") as handle:
                magic = handle.read(4)
            if hash_file(target) != manifest.gguf_sha256 or magic != b"GGUF":
                raise ValueError("Converted GGUF is corrupt")
            (staging / "manifest.json").write_text(manifest.model_dump_json())
            if destination.exists():
                cached = AdapterManifest.model_validate_json((destination / "manifest.json").read_text())
                if cached != manifest or hash_file(destination / "adapter.gguf") != manifest.gguf_sha256:
                    raise ValueError("Existing adapter cache is corrupt")
            else:
                try:
                    staging.rename(destination)
                except FileExistsError:
                    cached = AdapterManifest.model_validate_json((destination / "manifest.json").read_text())
                    if cached != manifest or hash_file(destination / "adapter.gguf") != manifest.gguf_sha256:
                        raise ValueError("Concurrent adapter cache publication differs") from None
    return manifest


def convert_adapter(submission, settings, runtime_source, base_configs):
    """Use only pinned organizer code/configs; participant Python is never imported."""
    model_id = submission["manifest"]["model_id"]
    model = settings.models[model_id]
    source = Path(submission["adapter"]["path"])
    captured = validate_adapter(source / "adapter_model.safetensors", source / "adapter_config.json", model, settings)
    for key in ("digest", "config_digest", "rank", "dtype", "bytes"):
        if captured[key] != submission["adapter"][key]:
            raise ValueError("Captured adapter changed after validation")
    runtime_source = Path(runtime_source).resolve()
    converter = runtime_source / "convert_lora_to_gguf.py"
    revision = subprocess.check_output(["git", "-C", str(runtime_source), "rev-parse", "HEAD"], text=True).strip()
    if revision != (model.runtime_version or "").split("+")[0]:
        raise ValueError("Converter source differs from the serving runtime")
    if subprocess.check_output(["git", "-C", str(runtime_source), "status", "--porcelain"], text=True).strip():
        raise ValueError("Converter checkout must be clean")
    base = Path(base_configs).resolve() / model_id
    identity = json.loads((base / "identity.json").read_text())
    if identity["repository"] != model.adapter_checkpoint or identity["revision"] != model.adapter_revision:
        raise ValueError("Base conversion config differs from approved revision")
    for filename, checksum in identity["files"].items():
        if Path(filename).name != filename or hash_file(base / filename) != checksum:
            raise ValueError("Base conversion configuration changed")
    root = Path(settings.artifact_dir).resolve() / "converted"
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="conversion-", dir=root) as temporary:
        gguf = Path(temporary) / "adapter.gguf"
        environment = os.environ | {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
        subprocess.run([sys.executable, str(converter), "--base", str(base), "--outtype",
                        captured["dtype"].lower(), "--outfile", str(gguf), str(source)],
                       env=environment, check=True, timeout=600, stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL)
        if gguf.stat().st_size > settings.adapter_max_bytes:
            raise ValueError("Converted adapter exceeds byte cap")
        with gguf.open("rb") as handle:
            if handle.read(4) != b"GGUF":
                raise ValueError("Conversion did not produce GGUF")
        manifest = AdapterManifest(
            model_id=model_id, base_sha256=model.revision, runtime_version=model.runtime_version,
            source_digest=captured["digest"], config_digest=captured["config_digest"],
            base_config_digest=hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest(),
            converter_sha256=hash_file(converter), gguf_sha256=hash_file(gguf),
            bytes=gguf.stat().st_size, rank=captured["rank"], dtype=captured["dtype"],
        )
        bundle = Path(temporary) / "bundle.zip"
        artifact_id = pack_adapter(gguf, manifest, bundle)
        target = root / f"{artifact_id}.zip"
        if target.exists() and hash_file(target) != artifact_id:
            raise ValueError("Frozen converted bundle changed")
        bundle.replace(target)
    return {"artifact_id": artifact_id, "bundle": str(target), "manifest": manifest.model_dump()}
