import importlib.util
from pathlib import Path

import pytest
from conftest import competition

spec = importlib.util.spec_from_file_location("runpod_serve", Path(__file__).resolve().parents[1] / "deploy/runpod/serve.py")
serve = importlib.util.module_from_spec(spec)
spec.loader.exec_module(serve)


def test_single_gpu_has_two_matches_four_generations_and_all_four_bases(tmp_path):
    manifest = {name: {"path": str(tmp_path / f"{name}.gguf"), "sha256": "a" * 64} for name in serve.MODELS}
    config = serve.config(tmp_path, manifest, 1)
    assert config["active_matches"] == 2 and config["active_sequences"] == 4
    assert set(config["models"]) == set(serve.MODELS)
    assert all(m["max_sequences"] == 4 for m in config["models"].values())
    assert config["release_parameters_approved"] is False


def test_four_gpu_event_layout_retains_its_separate_capacity(tmp_path):
    manifest = {name: {"path": str(tmp_path / f"{name}.gguf"), "sha256": "a" * 64} for name in serve.MODELS}
    config = serve.config(tmp_path, manifest, 4)
    assert config["active_matches"] == 8 and config["active_sequences"] == 16


def test_third_ready_match_cannot_start_when_two_are_running_or_preparing(arena):
    arena.settings.active_matches = 2
    _, _, tree, first = competition(arena, count=8)
    ready = [m for m in tree["matches"] if m["id"] != first["game"]["match_id"] and m["status"] == "ready"]
    second = arena.claim(tree["id"], ready[0]["id"], "second-worker")
    assert second["game"]["status"] == "preparing"
    with pytest.raises(ValueError, match="capacity exhausted"):
        arena.claim(tree["id"], ready[1]["id"], "third-worker")
