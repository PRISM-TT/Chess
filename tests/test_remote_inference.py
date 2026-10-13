import asyncio

import httpx
import pytest
from test_dedicated_manager import TOKEN, fixture

from chess_arena.config import RemoteInference, Settings
from chess_arena.inference import Gateway, Request
from chess_arena.runpod_manager import create_manager_app


async def test_gateway_routes_tokenization_and_generation_to_attempt_owner(arena, tmp_path, monkeypatch):
    config, driver, _ = fixture(tmp_path)
    app = create_manager_app(config, TOKEN, driver)
    arena.settings.models = config.models
    arena.settings.remote_inference = RemoteInference(profile_digest=config.profile_digest)
    monkeypatch.setenv("CHESS_RUNPOD_TOKEN", TOKEN)
    entries = [arena.demo_entry(arena.create_team(f"Player {i}")["id"], model="gemma") for i in range(2)]
    tree = arena.create_tournament([e["id"] for e in entries], 2026)
    claim = arena.claim(tree["id"], tree["matches"][0]["id"], "test-worker")
    arena.start(claim["game"]["id"], "test-worker")
    gateway = Gateway(arena)
    await gateway.remote.client.aclose()
    gateway.remote.client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
        base_url="http://manager", headers={"Authorization": f"Bearer {TOKEN}"})
    await gateway.start()
    record = claim["game"]
    await gateway.prepare_game(record, entries)
    entry = record["white"]
    request_id = gateway.submit(claim["credentials"][entry], Request(
        game_id=record["id"], attempt_id=record["attempt_id"], position_version=0,
        messages=[{"role": "user", "content": "Choose e2e4"}], decoding="uci", max_tokens=16,
        reasoning_effort="medium", reasoning_budget_tokens=4,
        response_format={"type": "json_schema", "json_schema": {"name": "move",
            "schema": {"type": "string", "enum": ["e2e4"]}}}))
    for _ in range(100):
        trace = gateway.read(claim["credentials"][entry], request_id)
        if trace["status"] in ("completed", "failed"):
            break
        await asyncio.sleep(0.01)
    assert trace["status"] == "completed" and trace["selected_move"] == "e2e4"
    assert trace["usage"]["prompt_tokens"] == 3
    assert all(worker.player.entry_id == entry for worker, _, _ in driver.calls)
    assert [path for _, path, _ in driver.calls] == ["/apply-template", "/tokenize", "/v1/chat/completions"]
    generation = driver.calls[-1][2]
    assert "lora" not in generation and generation["reasoning_effort"] == "medium"
    assert generation["reasoning_budget_tokens"] == 4
    await gateway.remote.suspend(record["id"])
    assert len(driver.paused) == 2
    await gateway.remote.resume(record["id"])
    await gateway.warm_for_game(entries[0], record["id"])
    await gateway.release_game(record["id"])
    assert not driver.live
    await gateway.close()
    await app.state.manager.close()


def test_remote_config_requires_ssh_loopback_and_tokens_are_not_snapshotted(monkeypatch):
    for value in ("https://pod.proxy.runpod.net", "http://evil.example", "http://user:pass@127.0.0.1:18080"):
        with pytest.raises(ValueError, match="loopback"):
            RemoteInference(manager_url=value)
    monkeypatch.setenv("CHESS_RUNPOD_TOKEN", "secret-value")
    settings = Settings(remote_inference=RemoteInference())
    assert "secret-value" not in str(settings.snapshot())
    errors = settings.release_errors()
    assert not any("shared-LoRA" in e or "A40" in e or "a40_capacity" in e for e in errors)
    assert any("four_largest_workers" in e for e in errors)
    assert any("GPU profile digest" in e for e in errors)
