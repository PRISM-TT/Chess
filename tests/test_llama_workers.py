import hashlib
from pathlib import Path

import pytest

from chess_arena.config import LlamaAdapter, Model, Settings
from chess_arena.workers import llama_worker_command


def fixture(tmp_path):
    base = tmp_path / "base.gguf"
    base.write_bytes(b"GGUFbase-fixture")
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    adapter = artifacts / "adapter.gguf"
    adapter.write_bytes(b"GGUFadapter-fixture")
    model = Model(
        checkpoint=str(base),
        revision=hashlib.sha256(base.read_bytes()).hexdigest(),
        tokenizer_revision="f" * 64,
        served_name="horizon",
        backend="llamacpp",
        quantization="Q4_K_M",
        context_tokens=4096,
        max_sequences=4,
        url="http://127.0.0.1:8081",
        llama_adapters={
            "team-a": LlamaAdapter(
                slot=0,
                source_digest="b" * 64,
                path=str(adapter),
                sha256=hashlib.sha256(adapter.read_bytes()).hexdigest(),
            )
        },
    )
    return (
        Settings(
            models={"horizon": model},
            artifact_dir=str(artifacts),
            adapter_max_bytes=512 * 1024 * 1024,
        ),
        base,
        adapter,
    )


def test_llama_worker_verifies_artifacts_and_initializes_adapters_disabled(tmp_path):
    settings, _, adapter = fixture(tmp_path)
    command = llama_worker_command(settings, "horizon", "/runtime/llama-server")
    assert command[command.index("-c") + 1] == "16384"
    assert command[command.index("-np") + 1] == "4"
    assert "--lora-init-without-apply" in command
    assert command[command.index("--cache-ram") + 1] == "0"
    assert "--no-cache-idle-slots" in command
    assert command[-2:] == ["--lora", str(adapter)]
    adapter.write_bytes(b"GGUFchanged")
    with pytest.raises(ValueError, match="differs from frozen"):
        llama_worker_command(settings, "horizon", "/runtime/llama-server")


def test_llama_worker_rejects_changed_base_outside_paths_and_oversize(tmp_path):
    settings, base, adapter = fixture(tmp_path)
    settings.adapter_max_bytes = 1
    with pytest.raises(ValueError, match="byte cap"):
        llama_worker_command(settings, "horizon", "/runtime/llama-server")
    settings.adapter_max_bytes = 512 * 1024 * 1024
    registered = settings.models["horizon"].llama_adapters["team-a"]
    registered.path = str(Path(settings.artifact_dir).parent / "outside.gguf")
    with pytest.raises(ValueError, match="organizer-captured"):
        llama_worker_command(settings, "horizon", "/runtime/llama-server")
    registered.path = str(adapter)
    base.write_bytes(b"GGUFchanged")
    with pytest.raises(ValueError, match="Base GGUF differs"):
        llama_worker_command(settings, "horizon", "/runtime/llama-server")


def test_unquantized_development_worker_retains_registered_lora(tmp_path):
    settings, _, adapter = fixture(tmp_path)
    model = settings.models["horizon"]
    model.quantization = "BF16"
    model.weight_bits = 16
    command = llama_worker_command(settings, "horizon", "/runtime/llama-server")
    assert command[-2:] == ["--lora", str(adapter)]
    model.weight_bits = 4
    with pytest.raises(ValueError, match="matching weight bits"):
        llama_worker_command(settings, "horizon", "/runtime/llama-server")
    model.weight_bits = 16
    settings.mode = "official"
    with pytest.raises(ValueError, match="development-only"):
        llama_worker_command(settings, "horizon", "/runtime/llama-server")
