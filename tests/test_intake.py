import io
import json
import subprocess
import tarfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from safetensors.numpy import save_file

from chess_arena.config import Model
from chess_arena.intake import Intake, extract_source, validate_adapter
from chess_arena.validation import candidate_identity, rehearse
from chess_arena.workers import worker_command


def candidate():
    return {
        "id": "candidate",
        "team_id": "team",
        "state": "built",
        "source_digest": "source",
        "source_commit": "a" * 40,
        "image_digest": "sha256:" + "b" * 64,
        "manifest": {"model_id": "dev-mock"},
        "adapter": None,
    }


def test_safe_archive_rejects_links_and_escape(tmp_path):
    for name, link in [("../Dockerfile", False), ("link", True)]:
        archive = tmp_path / "source.tar"
        with tarfile.open(archive, "w") as tar:
            member = tarfile.TarInfo(name)
            if link:
                member.type = tarfile.SYMTYPE
                member.linkname = "/etc/passwd"
                tar.addfile(member)
            else:
                member.size = 1
                tar.addfile(member, io.BytesIO(b"x"))
        with pytest.raises(ValueError, match="unsafe"):
            extract_source(archive, tmp_path / "captured")


def test_adapter_rank_shape_precision_and_finite_values(arena, tmp_path):
    arena.settings.adapter_max_bytes = 100_000
    arena.settings.adapter_dtype = "F16"
    model = Model(
        checkpoint="approved",
        revision="a" * 40,
        tokenizer_revision="a" * 40,
        served_name="base",
        adapter_shapes={"lora_A.weight": [31, 4], "lora_B.weight": [4, 31]},
    )
    config = tmp_path / "adapter_config.json"
    config.write_text(
        json.dumps({"r": 31, "peft_type": "LORA", "base_model_name_or_path": "approved"})
    )
    path = tmp_path / "adapter_model.safetensors"
    tensors = {
        "lora_A.weight": np.zeros((31, 4), np.float16),
        "lora_B.weight": np.zeros((4, 31), np.float16),
    }
    save_file(tensors, str(path))
    assert validate_adapter(path, config, model, arena.settings)["rank"] == 31
    # GGUF serving paths differ from the checkpoint against which a team trained.
    model.checkpoint = "/organizer/models/base.gguf"
    model.adapter_checkpoint = "approved"
    assert validate_adapter(path, config, model, arena.settings)["rank"] == 31
    model.adapter_checkpoint = "other-base"
    with pytest.raises(ValueError, match="different base"):
        validate_adapter(path, config, model, arena.settings)
    model.adapter_checkpoint = "approved"
    tensors["lora_A.weight"][0, 0] = np.nan
    save_file(tensors, str(path))
    with pytest.raises(ValueError, match="Non-finite"):
        validate_adapter(path, config, model, arena.settings)
    arena.settings.adapter_max_bytes = None
    with pytest.raises(ValueError, match="pending"):
        validate_adapter(path, config, model, arena.settings)


def test_report_cannot_validate_a_different_artifact_or_mock_execution(arena):
    submission = candidate()
    with arena.store.transaction() as tx:
        tx.put("submission", submission["id"], submission)
    intake = Intake(arena)
    with pytest.raises(ValueError, match="another artifact"):
        intake.freeze_validated(submission["id"], {"identity": {}})
    report = {
        "identity": candidate_identity(submission, arena.settings),
        "execution": "mock",
        "provenance_reviewer": "human",
    }
    report.update(
        {
            stage: True
            for stage in [
                "handshake",
                "inference",
                "legal_move",
                "correction",
                "pondering",
                "cancellation",
                "suspension_resume",
                "shutdown",
                "provenance",
            ]
        }
    )
    assert intake.freeze_validated(submission["id"], report)["state"] == "validation_failed"


async def test_internal_rehearsal_checks_process_lifecycle_without_granting_provenance(arena):
    report = await rehearse(candidate(), arena.settings, process_harness="mock")
    assert "error" not in report
    for stage in [
        "handshake",
        "inference",
        "legal_move",
        "correction",
        "pondering",
        "cancellation",
        "suspension_resume",
        "shutdown",
    ]:
        assert report[stage] is True
    assert report["provenance"] is False
    assert report["checks"]["accepted_moves"] >= 4
    with arena.store.transaction() as tx:
        assert tx.all("entry") == [] and tx.all("tournament") == []


def test_remote_build_captures_image_and_evaluator_loads_exact_identity(
    arena, tmp_path, monkeypatch
):
    submission = candidate() | {"state": "captured", "source_dir": str(tmp_path / "source")}
    intake = Intake(arena)
    (intake.root / "source").mkdir()
    with arena.store.transaction() as tx:
        tx.put("submission", submission["id"], submission)
    calls = []

    def run(command, **kwargs):
        calls.append((command, kwargs))
        if command[1:3] == ["image", "save"]:
            Path(command[command.index("--output") + 1]).write_bytes(b"captured image")
        return SimpleNamespace(stdout=(submission["image_digest"] + "\n").encode())

    monkeypatch.setattr(subprocess, "run", run)
    built = intake.build(submission["id"], "ssh://isolated-builder")
    assert built["state"] == "built"
    assert all(kwargs["env"]["DOCKER_HOST"] == "ssh://isolated-builder" for _, kwargs in calls)
    assert "--network=none" in calls[0][0]
    calls.clear()
    assert intake.load_image(submission["id"])["loaded"] is True
    assert calls[0][0][1:3] == ["image", "load"] and "env" not in calls[0][1]
    Path(built["image_archive"]).write_bytes(b"tampered")
    with pytest.raises(ValueError, match="identity"):
        intake.load_image(submission["id"])


def test_worker_groups_adapters_by_exact_model_and_disables_prefix_cache(arena, tmp_path):
    arena.settings.adapter_dtype = "F16"
    models = {
        key: Model(
            checkpoint=key,
            revision="a" * 40,
            tokenizer_revision="a" * 40,
            served_name=key,
            backend="vllm",
            quantization="awq",
            compute_dtype="float16",
            cache_dtype="auto",
            runtime_version="pinned",
            gpu_memory_utilization=0.4,
        )
        for key in ("base-a", "base-b")
    }
    arena.settings.models = models
    entries = [
        {
            "model_id": key,
            "model": model.model_dump(),
            "status": "valid",
            "adapter": {
                "served_name": key + "-adapter",
                "path": str(Path(arena.settings.artifact_dir) / key),
            },
        }
        for key, model in models.items()
    ]
    command = worker_command(arena.settings, "base-a", entries)
    assert (
        "--no-enable-prefix-caching" in command
        and command[command.index("--max-lora-rank") + 1] == "32"
    )
    assert any(arg.startswith("base-a-adapter=") for arg in command)
    assert not any(arg.startswith("base-b-adapter=") for arg in command)


def test_policy_snapshot_does_not_export_database_credentials(arena):
    before = arena.settings.digest
    arena.settings.database_url = "postgresql+psycopg://operator:private@localhost/chess"
    assert arena.settings.digest == before
    assert "private" not in json.dumps(arena.settings.snapshot())
