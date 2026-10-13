import importlib.util
import json
from pathlib import Path

import pytest
from conftest import competition

spec = importlib.util.spec_from_file_location("runpod_serve", Path(__file__).resolve().parents[1] / "deploy/runpod/serve.py")
serve = importlib.util.module_from_spec(spec)
spec.loader.exec_module(serve)


def deployment(tmp_path, profile=None):
    manifest = {name: {"path": str(tmp_path / f"{name}.gguf"), "sha256": "a" * 64} for name in serve.MODELS}
    binary = tmp_path / "runtime/upstream/build/bin/llama-server"
    binary.parent.mkdir(parents=True)
    binary.write_bytes(b"runtime-fixture")
    example = Path(__file__).resolve().parents[1] / "deploy/runpod/gpu-profile.example.json"
    return serve.config(tmp_path, manifest, profile or json.loads(example.read_text()))


def test_default_dedicated_profile_has_two_matches_and_one_slot_per_worker(tmp_path):
    manager = deployment(tmp_path)
    settings = serve.local_config(manager)
    assert settings.active_matches == 2 and settings.active_sequences == 4
    assert set(settings.models) == set(serve.MODELS)
    assert all(m.max_sequences == 1 and not m.llama_adapters for m in settings.models.values())
    assert settings.remote_inference.profile_digest == manager.profile_digest
    assert not manager.rehearsed and not settings.release_parameters_approved


def test_more_gpus_do_not_automatically_increase_concurrency(tmp_path):
    manager = deployment(tmp_path)
    profile = manager.model_dump()
    profile["gpus"] = [{"device": str(i), "usable_mib": 40000} for i in range(4)]
    expanded = type(manager).model_validate(profile)
    assert expanded.max_concurrent_matches == 2
    profile["max_concurrent_matches"] = 8
    expanded = type(manager).model_validate(profile)
    assert serve.local_config(expanded).active_sequences == 16


def test_third_ready_match_cannot_start_when_two_are_running_or_preparing(arena):
    arena.settings.active_matches = 2
    _, _, tree, first = competition(arena, count=8)
    ready = [m for m in tree["matches"] if m["id"] != first["game"]["match_id"] and m["status"] == "ready"]
    second = arena.claim(tree["id"], ready[0]["id"], "second-worker")
    assert second["game"]["status"] == "preparing"
    with pytest.raises(ValueError, match="capacity exhausted"):
        arena.claim(tree["id"], ready[1]["id"], "third-worker")
