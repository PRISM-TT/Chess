import pytest
from pydantic import ValidationError

from chess_arena.config import Clock, Model, Settings
from chess_arena.inference import Request


@pytest.mark.parametrize("value", [float("inf"), float("nan"), float("-inf")])
def test_clocks_reject_nonfinite_values(value):
    with pytest.raises(ValidationError):
        Clock(white=value, black=60)
    with pytest.raises(ValidationError):
        Clock(white=60, black=60, increment=value)


def test_inference_rejects_nonfinite_generation_controls():
    with pytest.raises(ValidationError):
        Request(
            game_id="g",
            attempt_id="a",
            position_version=0,
            messages=[{"role": "user", "content": "move"}],
            temperature=float("nan"),
        )


def test_release_revision_pins_are_hex_commits():
    settings = Settings()
    model = settings.models["dev-mock"]
    model.revision = "z" * 40
    model.tokenizer_revision = "0" * 40
    assert any("commit revisions" in error for error in settings.release_errors())
    model.revision = "a" * 40
    assert not any("commit revisions" in error for error in settings.release_errors())


@pytest.mark.parametrize("values", [{"adapter_max_bytes": -1}, {"adapter_dtype": "unverified"}])
def test_adapter_release_parameters_reject_invalid_values(values):
    with pytest.raises(ValidationError):
        Settings(**values)


def test_llama_adapter_registry_rejects_duplicate_or_missing_slots():
    adapter = {
        "slot": 0,
        "source_digest": "a" * 64,
        "path": "/artifact/adapter.gguf",
        "sha256": "b" * 64,
    }
    for registry in ({"a": adapter, "b": adapter}, {"a": adapter | {"slot": 2}}):
        with pytest.raises(ValidationError, match="contiguous"):
            Model(checkpoint="base", revision="r", tokenizer_revision="r", llama_adapters=registry)


@pytest.mark.parametrize("platform", ["darwin", "linux"])
def test_mac_gateway_environment_does_not_change_linux_deployment(monkeypatch, platform):
    monkeypatch.setattr("chess_arena.config.sys.platform", platform)
    image = "sha256:" + "a" * 64
    monkeypatch.setenv("CHESS_DOCKER_GATEWAY_BRIDGE_IMAGE", image)
    settings = Settings.load()
    assert settings.docker_gateway_bridge_image == (image if platform == "darwin" else None)


def test_official_database_requires_persistence_but_accepts_sqlite(tmp_path):
    settings = Settings(mode="official", database_url=f"sqlite:///{tmp_path}/event.db")
    assert not any("database" in error.lower() for error in settings.release_errors())
    settings.database_url = "sqlite:///:memory:"
    assert any("persistent SQLite" in error for error in settings.release_errors())


def test_database_rejects_server_backends():
    with pytest.raises(ValidationError, match="local SQLite"):
        Settings(database_url="mysql://localhost/chess")
