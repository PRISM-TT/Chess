import json

import httpx
import pytest
from conftest import competition
from test_inference import request, terminal

from chess_arena.config import Model
from chess_arena.inference import Gateway


@pytest.mark.parametrize("backend", ["vllm", "llamacpp"])
async def test_exact_prompt_limits_and_registered_adapter_routing(arena, backend):
    model = Model(
        checkpoint="base",
        revision="a" * 40,
        tokenizer_revision="a" * 40,
        served_name="base",
        backend=backend,
        url="http://model-worker",
        context_tokens=4096,
    )
    arena.settings.models["dev-mock"] = model
    _, entries, _, claim = competition(arena)
    record = claim["game"]
    owner = record["white"]
    with arena.store.transaction() as tx:
        entry = tx.get("entry", owner)
        entry["adapter"] = {"served_name": "registered-rank31", "digest": "adapter"}
        tx.put("entry", owner, entry)
    calls = []
    prompt_count = [12]

    def respond(incoming):
        body = json.loads(incoming.content)
        calls.append((incoming.url.path, body))
        if incoming.url.path == "/apply-template":
            return httpx.Response(200, json={"prompt": "formatted prompt"})
        if incoming.url.path == "/tokenize":
            return httpx.Response(
                200, json={"count": prompt_count[0], "tokens": [1] * prompt_count[0]}
            )
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "e2e4"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 12, "completion_tokens": 6},
            },
        )

    gateway = Gateway(arena)
    await gateway.client.aclose()
    gateway.client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    await gateway.start()
    try:
        token = claim["credentials"][owner]
        rid = gateway.submit(
            token, request(record, max_tokens=16, temperature=0.2, top_p=0.9, seed=42, stop=["\n"])
        )
        trace = await terminal(gateway, token, rid)
        assert trace["status"] == "completed" and trace["selected_move"] == "e2e4"
        completion = next(body for path, body in calls if path == "/v1/chat/completions")
        assert completion["model"] == "registered-rank31"
        assert (
            completion["seed"] == 42
            and completion["temperature"] == 0.2
            and completion["stop"] == ["\n"]
        )
        assert trace["usage"]["prompt_tokens"] == 12
        calls.clear()
        prompt_count[0] = arena.settings.prompt_tokens + 1
        rid = gateway.submit(token, request(record))
        trace = await terminal(gateway, token, rid)
        assert trace["status"] == "failed" and trace["failure_kind"] == "invalid_input"
        assert not any(path == "/v1/chat/completions" for path, _ in calls)
        assert arena.get_game(record["id"])["status"] == "running"
    finally:
        await gateway.close()


def test_malformed_evidence_uses_correction_limit_instead_of_infrastructure_hold(arena):
    _, _, _, claim = competition(arena)
    record = claim["game"]
    for number in range(arena.settings.invalid_limit):
        response = arena.action(
            record["id"],
            record["white"],
            {
                "game_id": record["id"],
                "attempt_id": record["attempt_id"],
                "position_version": 0,
                "action_id": f"malformed-{number}",
                "action": "move",
                "uci": "e2e4",
                "evidence": "wrong type",
            },
        )
        assert response["reason"] == "malformed_inference_evidence"
    ended = arena.get_game(record["id"])
    assert ended["status"] == "ended" and ended["reason"] == "invalid_attempt_limit"
    assert ended["moves"] == []
