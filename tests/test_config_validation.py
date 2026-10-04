import pytest
from pydantic import ValidationError

from chess_arena.config import Clock, Settings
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
