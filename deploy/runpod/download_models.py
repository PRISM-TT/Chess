"""Download the event's four approved GGUFs to persistent RunPod storage.

Run with a Python environment containing huggingface_hub. Repository revisions
and file hashes are recorded; reruns preserve the first selected revisions.
"""

import hashlib
import json
import os
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

MODELS = {
    "horizon": ("NANI-Nithin/K2-Horizon-3.7B-GGUF", "K2-Horizon-3.7B-Q4_K_M.gguf"),
    "qwen": ("empero-ai/Qwen3.8-4B-Distill-GGUF", "Qwen3.8-4B-Q4_K_M.gguf"),
    "nemotron": (
        "lmstudio-community/NVIDIA-Nemotron-3-Nano-4B-GGUF",
        "NVIDIA-Nemotron-3-Nano-4B-Q4_K_M.gguf",
    ),
    "gemma": ("unsloth/gemma-4-E4B-it-GGUF", "gemma-4-E4B-it-Q4_K_M.gguf"),
}


def main():
    root = Path(os.environ.get("CHESS_MODEL_DIR", "/workspace/chess/models"))
    root.mkdir(parents=True, exist_ok=True)
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    api = HfApi()
    for model_id, (repo, filename) in MODELS.items():
        record = manifest.get(model_id, {})
        if record and (record["repository"], record["filename"]) != (repo, filename):
            raise ValueError(f"Existing manifest differs for {model_id}")
        revision = record.get("revision") or api.model_info(repo).sha
        manifest[model_id] = record | {
            "repository": repo,
            "filename": filename,
            "revision": revision,
        }
        # Persist the selected revision even if a download is interrupted.
        save_manifest(manifest_path, manifest)
        path = Path(
            hf_hub_download(
                repo_id=repo,
                filename=filename,
                revision=revision,
                local_dir=root / model_id,
            )
        )
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
                digest.update(chunk)
        checksum = digest.hexdigest()
        if record.get("sha256") and checksum != record["sha256"]:
            raise ValueError(f"Model hash changed for {model_id}")
        manifest[model_id].update(path=str(path), bytes=path.stat().st_size, sha256=checksum)
        save_manifest(manifest_path, manifest)
        print(f"READY {model_id}: {path} ({path.stat().st_size} bytes)", flush=True)


def save_manifest(path, manifest):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(manifest, indent=2) + "\n")
    temporary.replace(path)


if __name__ == "__main__":
    main()
