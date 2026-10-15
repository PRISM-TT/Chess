"""Commit capture, content-addressed artifacts, strict safe LoRA validation and builds."""

import hashlib
import json
import os
import re
import shutil
import struct
import subprocess
import tarfile
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
from safetensors import safe_open

from .store import digest, uid


def hash_file(path):
    hasher = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def validate_adapter(path, config_path, model, settings):
    if not settings.adapter_max_bytes or not settings.adapter_dtype:
        raise ValueError("Adapter byte cap and dtype are pending release parameters")
    path = Path(path)
    if path.stat().st_size > settings.adapter_max_bytes:
        raise ValueError("Adapter exceeds byte cap")
    config = json.loads(Path(config_path).read_text())
    rank = config.get("r")
    if type(rank) is not int or not 1 <= rank <= 32 or config.get("peft_type") != "LORA":
        raise ValueError("Adapter must be a LoRA with rank from 1 to 32")
    if config.get("rank_pattern") or config.get("use_dora") or config.get("modules_to_save"):
        raise ValueError("Unsupported adapter tensor layout")
    if config.get("base_model_name_or_path") != (model.adapter_checkpoint or model.checkpoint):
        raise ValueError("Adapter belongs to a different base checkpoint")
    if not model.adapter_shapes:
        raise ValueError("Approved tensor names/shapes are missing from the registry")
    # safetensors validates offsets and sizes without executing participant code.
    with safe_open(str(path), framework="np") as tensors:
        if set(tensors.keys()) != set(model.adapter_shapes):
            raise ValueError("Adapter tensor names differ from approved schema")
        for name, shape in model.adapter_shapes.items():
            if len(shape) != 2 or 31 not in shape:
                raise ValueError("Registry tensor schema must use rank 31 as its rank-axis marker")
            expected_shape = [rank if dimension == 31 else dimension for dimension in shape]
            view = tensors.get_slice(name)
            if view.get_shape() != expected_shape or view.get_dtype() != settings.adapter_dtype:
                raise ValueError(f"Adapter tensor shape/dtype mismatch: {name}")
    with path.open("rb") as source:
        header_size = struct.unpack("<Q", source.read(8))[0]
        if header_size > 8 * 1024 * 1024:
            raise ValueError("Adapter header exceeds limit")
        header = json.loads(source.read(header_size))
        for name in model.adapter_shapes:
            tensor = header[name]
            start, end = tensor["data_offsets"]
            source.seek(8 + header_size + start)
            data = source.read(end - start)
            dtype = tensor["dtype"]
            if dtype == "BF16":
                finite = not np.any((np.frombuffer(data, dtype="<u2") & 0x7F80) == 0x7F80)
            elif dtype in ("F16", "F32"):
                finite = np.isfinite(
                    np.frombuffer(data, dtype="<f2" if dtype == "F16" else "<f4")
                ).all()
            else:
                raise ValueError("Only prescribed floating-point adapter tensors are supported")
            if not finite:
                raise ValueError(f"Non-finite adapter tensor: {name}")
    return {
        "digest": hash_file(path),
        "config_digest": hash_file(config_path),
        "rank": rank,
        "dtype": settings.adapter_dtype,
        "bytes": path.stat().st_size,
    }


def extract_source(archive, destination, max_bytes=256 * 1024 * 1024):
    destination = Path(destination).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    total, members = 0, 0
    with tarfile.open(archive) as source:
        for member in source:
            members += 1
            if members > 10000:
                raise ValueError("Source archive exceeds the file-count budget")
            path = (destination / member.name).resolve()
            if (
                not path.is_relative_to(destination)
                or member.issym()
                or member.islnk()
                or member.isdev()
            ):
                raise ValueError("Source archive contains unsafe paths, links or devices")
            total += member.size
            if total > max_bytes:
                raise ValueError("Source archive exceeds capture budget")
            if member.isdir():
                path.mkdir(parents=True, exist_ok=True)
            elif member.isfile():
                path.parent.mkdir(parents=True, exist_ok=True)
                with source.extractfile(member) as stream, path.open("wb") as output:
                    shutil.copyfileobj(stream, output)
                path.chmod(0o755 if member.mode & 0o111 else 0o644)
            else:
                raise ValueError("Unsupported source archive member")


class Intake:
    def __init__(self, arena):
        self.arena = arena
        self.root = Path(arena.settings.artifact_dir).resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def cutoff(self):
        cutoff = self.arena.settings.cutoff_utc
        if cutoff and datetime.now(timezone.utc) >= datetime.fromisoformat(
            cutoff.replace("Z", "+00:00")
        ):
            raise ValueError("Submission cutoff has passed")

    def capture(self, team_id, repository, commit, manifest=None):
        self.cutoff()
        if repository.startswith("https://") and urlparse(repository).username:
            raise ValueError(
                "Use the intake host's credential helper; do not embed credentials in URLs"
            )
        if not re.fullmatch(r"[0-9a-f]{40}", commit):
            raise ValueError("Supply an exact 40-character commit SHA")
        supplied_manifest = manifest
        if manifest is None:
            # The authoritative manifest is read from the exact captured commit below.
            manifest = {}
        if supplied_manifest is not None:
            self.validate_manifest(manifest)
        submission = {
            "id": uid("submission"), "team_id": team_id, "repository": repository,
            "source_commit": commit, "manifest": manifest, "state": "capturing",
            "created_at": datetime.now(timezone.utc).isoformat(), "diagnostics": [],
        }
        with self.arena.store.transaction() as tx:
            tx.get("team", team_id)
            tx.put("submission", submission["id"], submission)
        return self._capture_source(submission, supplied_manifest)

    def validate_manifest(self, manifest):
        if not isinstance(manifest, dict):
            raise ValueError("Submission manifest must be an object")
        model_id = manifest.get("model_id")
        if model_id not in self.arena.settings.models:
            raise ValueError("Select an approved model ID")
        if set(manifest) - {
            "model_id", "adapter", "harness_config", "protocol", "teamName", "team_name"
        }:
            raise ValueError("Unsupported manifest fields")
        camel_name = manifest.get("teamName")
        snake_name = manifest.get("team_name")
        if camel_name is not None and snake_name is not None and camel_name != snake_name:
            raise ValueError("teamName and team_name must match when both are provided")
        team_name = camel_name if camel_name is not None else snake_name
        if team_name is not None and (
            not isinstance(team_name, str) or not team_name.strip() or len(team_name.strip()) > 100
        ):
            raise ValueError("Team name must contain 1–100 characters")
        if manifest.get("protocol", "chess.v1") != "chess.v1":
            raise ValueError("Unsupported protocol")
        if not isinstance(manifest.get("harness_config", {}), dict):
            raise ValueError("Harness configuration must be a JSON object")
        if manifest.get("adapter") is not None and (
            not isinstance(manifest["adapter"], str) or not manifest["adapter"].strip()
        ):
            raise ValueError("Adapter must name a captured directory or be explicitly absent")

    def _capture_source(self, submission, manifest):
        repository, commit = submission["repository"], submission["source_commit"]
        try:
            with tempfile.TemporaryDirectory(prefix="arena-capture-") as temp:
                repo_path = Path(repository).expanduser()
                if repo_path.is_dir():
                    repo = str(repo_path.resolve())
                else:
                    if not re.match(r"^(https://|ssh://|git@)[^\s]+$", repository):
                        raise ValueError(
                            "Repository must be a local directory, HTTPS or SSH Git URL"
                        )
                    repo = str(Path(temp) / "repo")
                    subprocess.run(
                        ["git", "init", "--bare", repo], check=True, capture_output=True, timeout=15
                    )
                    subprocess.run(
                        [
                            "git",
                            "-C",
                            repo,
                            "-c",
                            "protocol.file.allow=never",
                            "-c",
                            "protocol.ext.allow=never",
                            "fetch",
                            "--depth",
                            "1",
                            "--",
                            repository,
                            commit,
                        ],
                        check=True,
                        capture_output=True,
                        timeout=120,
                        env=os.environ | {"GIT_TERMINAL_PROMPT": "0"},
                    )
                archive = Path(temp) / "source.tar"
                with archive.open("wb") as output:
                    subprocess.run(
                        ["git", "-C", repo, "archive", "--format=tar", commit],
                        stdout=output,
                        stderr=subprocess.DEVNULL,
                        check=True,
                        timeout=60,
                    )
                source_digest = hash_file(archive)
                folder = self.root / source_digest
                if not folder.exists():
                    with tempfile.TemporaryDirectory(prefix="capture-", dir=self.root) as staged:
                        staging = Path(staged) / "artifact"
                        extract_source(
                            archive,
                            staging / "source",
                            max_bytes=self.arena.settings.source_max_bytes,
                        )
                        shutil.copyfile(archive, staging / "source.tar")
                        try:
                            staging.rename(folder)
                        except FileExistsError:
                            pass  # An identical concurrent capture won; incomplete captures never publish.
                source = folder / "source"
                if manifest is None:
                    manifest_path = source / "submission.json"
                    if manifest_path.stat().st_size > 65536:
                        raise ValueError("Submission manifest exceeds size limit")
                    manifest = json.loads(manifest_path.read_text())
                self.validate_manifest(manifest)
                submission["manifest"] = manifest
                model_id = manifest["model_id"]
                if not (source / "Dockerfile").is_file():
                    raise ValueError("Captured source needs a Dockerfile")
                adapter = None
                if manifest.get("adapter"):
                    relative = manifest["adapter"]
                    if not isinstance(relative, str):
                        raise ValueError("Adapter must name a captured directory")
                    adapter_dir = (source / relative).resolve()
                    if not adapter_dir.is_relative_to(source):
                        raise ValueError("Adapter must be within captured source")
                    model = self.arena.settings.models[model_id]
                    adapter = validate_adapter(
                        adapter_dir / "adapter_model.safetensors",
                        adapter_dir / "adapter_config.json",
                        model,
                        self.arena.settings,
                    )
                    adapter["path"] = str(adapter_dir)
                submission.update(
                    state="captured",
                    source_digest=source_digest,
                    source_dir=str(source),
                    adapter=adapter,
                )
        except Exception as exc:
            submission.update(
                state="capture_failed",
                diagnostics=[type(exc).__name__ + ": capture/manifest validation failed"],
            )
            with self.arena.store.transaction() as tx:
                tx.put("submission", submission["id"], submission)
            raise
        with self.arena.store.transaction() as tx:
            tx.put("submission", submission["id"], submission)
            tx.append("source_captured", submission["id"], {"digest": source_digest}, "intake")
        return submission

    def build(self, submission_id, builder_url=None):
        if self.arena.settings.mode == "official" and not builder_url:
            raise ValueError("Official builds require a separate isolated Docker builder")
        with self.arena.store.transaction() as tx:
            submission = tx.get("submission", submission_id)
            if submission["state"] != "captured":
                raise ValueError("Only captured submissions can be built")
            submission["state"] = "building"
            tx.put("submission", submission_id, submission)
        env = os.environ.copy()
        if builder_url:
            env["DOCKER_HOST"] = builder_url
            env.pop("DOCKER_CONTEXT", None)
        tag = "arena-candidate:" + submission_id
        try:
            with tempfile.TemporaryFile() as log:
                subprocess.run(
                    [
                        "docker",
                        "build",
                        "--network=none",
                        "--pull=false",
                        "-t",
                        tag,
                        submission["source_dir"],
                    ],
                    env=env,
                    stdout=log,
                    stderr=log,
                    check=True,
                    timeout=600,
                )
            inspected = subprocess.run(
                ["docker", "image", "inspect", tag, "--format", "{{.Id}}"],
                env=env,
                capture_output=True,
                check=True,
                timeout=15,
            )
            image = inspected.stdout.decode().strip()
            if not re.fullmatch(r"sha256:[0-9a-f]{64}", image):
                raise ValueError("Builder did not return an immutable image digest")
            # Capture the image from the separate builder; the evaluator never rebuilds source.
            archive = self.root / submission["source_digest"] / (submission_id + ".image.tar")
            staged = archive.with_suffix(".partial")
            try:
                subprocess.run(
                    ["docker", "image", "save", "--output", str(staged), image],
                    env=env,
                    check=True,
                    capture_output=True,
                    timeout=120,
                )
                if staged.stat().st_size > 2 * 1024**3:
                    raise ValueError("Built image exceeds the development capture budget of 2 GiB")
                image_archive_digest = hash_file(staged)
                staged.replace(archive)
            finally:
                staged.unlink(missing_ok=True)
            submission.update(
                state="built",
                image_digest=image,
                builder=builder_url or "local-development",
                image_archive=str(archive),
                image_archive_digest=image_archive_digest,
            )
        except Exception as exc:
            submission.update(
                state="build_failed", diagnostics=[type(exc).__name__ + ": isolated build failed"]
            )
            with self.arena.store.transaction() as tx:
                tx.put("submission", submission_id, submission)
            raise
        with self.arena.store.transaction() as tx:
            tx.put("submission", submission_id, submission)
        return submission

    def load_image(self, submission_id):
        with self.arena.store.transaction() as tx:
            submission = tx.get("submission", submission_id)
        archive = Path(submission["image_archive"]).resolve()
        if (
            not archive.is_relative_to(self.root)
            or hash_file(archive) != submission["image_archive_digest"]
        ):
            raise ValueError("Captured image archive identity mismatch")
        subprocess.run(
            ["docker", "image", "load", "--input", str(archive)],
            check=True,
            capture_output=True,
            timeout=120,
        )
        inspected = subprocess.run(
            ["docker", "image", "inspect", submission["image_digest"], "--format", "{{.Id}}"],
            check=True,
            capture_output=True,
            timeout=15,
        )
        if inspected.stdout.decode().strip() != submission["image_digest"]:
            raise ValueError("Loaded evaluation image identity mismatch")
        return {
            "submission": submission_id,
            "image_digest": submission["image_digest"],
            "loaded": True,
        }

    def freeze_validated(self, submission_id, report, adapter_served_name=None):
        """Trusted validation-worker result. CLI operator supplies the reviewed report.

        No participant-facing route can mark a submission valid or choose a serving alias.
        """
        with self.arena.store.transaction() as tx:
            submission = tx.get("submission", submission_id)
            if submission["state"] != "built":
                raise ValueError("Submission must be built before validation")
            from .validation import candidate_identity

            if report.get("identity") != candidate_identity(submission, self.arena.settings):
                raise ValueError("Validation report belongs to another artifact or configuration")
            required = (
                "handshake",
                "inference",
                "legal_move",
                "correction",
                "pondering",
                "cancellation",
                "suspension_resume",
                "shutdown",
                "provenance",
            )
            if (
                report.get("execution") != "docker"
                or any(report.get(stage) is not True for stage in required)
                or not report.get("provenance_reviewer")
            ):
                submission.update(
                    state="validation_failed", diagnostics=["Validation report is incomplete"]
                )
                tx.put("submission", submission_id, submission)
                return submission
            model_id = submission["manifest"]["model_id"]
            declared_team_name = (
                submission["manifest"].get("teamName")
                or submission["manifest"].get("team_name")
            )
            adapter = submission["adapter"]
            if adapter:
                if self.arena.settings.remote_inference:
                    if not adapter.get("remote_artifact"):
                        raise ValueError("Adapted entry requires a frozen uploaded GGUF artifact")
                elif (
                    not adapter_served_name
                    or adapter_served_name == self.arena.settings.models[model_id].served_name
                ):
                    raise ValueError(
                        "Adapted entry requires a distinct organizer-registered serving alias"
                    )
                else:
                    adapter = adapter | {"served_name": adapter_served_name}
            entry = {
                "id": uid("entry"),
                "team_id": submission["team_id"],
                "submission_id": submission_id,
                "source_commit": submission["source_commit"],
                "source_digest": submission["source_digest"],
                "image_digest": submission["image_digest"],
                "model_id": model_id,
                "team_name": declared_team_name.strip() if declared_team_name else None,
                "model": self.arena.settings.models[model_id].model_dump(),
                "adapter": adapter,
                "harness_config": submission["manifest"].get("harness_config", {}),
                "harness_config_digest": digest(submission["manifest"].get("harness_config", {})),
                "config_digest": self.arena.settings.digest,
                "protocol": "chess.v1",
                "ruleset": self.arena.settings.ruleset,
                "status": "valid",
                "development": False,
                "validation_report": report,
                "harness": "docker",
            }
            submission.update(state="valid", entry_id=entry["id"])
            tx.put("submission", submission_id, submission)
            tx.put("entry", entry["id"], entry)
            tx.append(
                "entry_validated",
                entry["id"],
                {"submission": submission_id, "report": report},
                "validation-worker",
            )
        return entry
