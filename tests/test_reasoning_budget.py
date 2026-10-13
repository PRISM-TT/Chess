import json

import httpx
import pytest
from conftest import competition
from test_inference import request, terminal

from chess_arena.config import Model
from chess_arena.inference import Gateway, inference_capabilities


@pytest.mark.parametrize("controls,expected", [
    ({"reasoning_effort": "low", "reasoning_budget_tokens": 40}, 40),
    ({"reasoning_effort": "high", "reasoning_budget_tokens": 0}, 0),
    ({"reasoning_effort": "medium"}, -1),
    ({"reasoning_budget_tokens": 40}, 40),
    ({"reasoning_budget_tokens": None}, -1),
    ({"reasoning_effort": "high", "reasoning_budget_tokens": 10000}, 10000),
    ({}, 0),
])
async def test_bounded_thinking_is_forwarded_and_recorded(arena, controls, expected):
    arena.settings.models["dev-mock"] = Model(
        checkpoint="base", revision="a" * 40, tokenizer_revision="a" * 40,
        served_name="base", backend="llamacpp", url="http://worker",
    )
    _, _, _, claim = competition(arena)
    record = claim["game"]
    calls = []

    def respond(incoming):
        body = json.loads(incoming.content)
        calls.append((incoming.url.path, body))
        if incoming.url.path == "/apply-template":
            return httpx.Response(200, json={"prompt": "rendered"})
        if incoming.url.path == "/tokenize":
            return httpx.Response(200, json={"tokens": [1]})
        return httpx.Response(200, json={
            "choices": [{"message": {"content": '"d2d4"', "reasoning_content": "Compare e2e4 and d2d4"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 10},
        })

    gateway = Gateway(arena)
    await gateway.client.aclose()
    gateway.client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    await gateway.start()
    try:
        token = claim["credentials"][record["white"]]
        rid = gateway.submit(token, request(record, max_tokens=128, **controls))
        trace = await terminal(gateway, token, rid)
        assert trace["status"] == "completed" and trace["selected_move"] == "d2d4"
        assert trace["effective_reasoning_budget_tokens"] == expected
        if "reasoning_budget_tokens" in controls and "reasoning_effort" not in controls:
            assert trace["effective_reasoning_effort"] == "high"
        if expected == 0:
            assert trace["effective_reasoning_effort"] == "none"
        completion = next(body for path, body in calls if path == "/v1/chat/completions")
        assert completion["reasoning_budget_tokens"] == (expected if expected != 0 else -1)
    finally:
        await gateway.close()


@pytest.mark.parametrize("controls,match", [
    ({"reasoning_effort": "none", "reasoning_budget_tokens": 1}, "requires thinking"),
])
async def test_invalid_budget_is_rejected_before_queue_admission(arena, controls, match):
    arena.settings.models["dev-mock"] = Model(
        checkpoint="base", revision="a" * 40, tokenizer_revision="a" * 40,
        served_name="base", backend="llamacpp", url="http://worker",
    )
    _, _, _, claim = competition(arena)
    record = claim["game"]
    gateway = Gateway(arena)
    try:
        with pytest.raises(ValueError, match=match):
            gateway.submit(claim["credentials"][record["white"]], request(record, max_tokens=128, **controls))
        assert not gateway.outstanding and not gateway.queues
    finally:
        await gateway.close()


def test_only_llama_entries_advertise_reasoning_controls():
    assert inference_capabilities({"backend": "llamacpp"})["reasoning_efforts"] == ["none", "low", "medium", "high"]
    for backend in ("mock", "vllm", "ollama"):
        assert inference_capabilities({"backend": backend})["reasoning_efforts"] == []


async def test_no_organizer_token_ceilings_and_nullable_participant_cap(arena):
    # Legacy settings cannot silently impose the previous event token ceilings.
    arena.settings.output_tokens = 1
    arena.settings.prompt_tokens = 1
    _, _, _, claim = competition(arena)
    record = claim["game"]
    gateway = Gateway(arena)
    await gateway.start()
    try:
        token = claim["credentials"][record["white"]]
        rid = gateway.submit(token, request(record, max_tokens=1024))
        assert (await terminal(gateway, token, rid))["status"] == "completed"
        rid = gateway.submit(token, request(record, max_tokens=None))
        assert (await terminal(gateway, token, rid))["status"] == "completed"
    finally:
        await gateway.close()


async def test_single_candidate_can_still_reason_when_participant_requests_it(arena):
    arena.settings.models["dev-mock"] = Model(
        checkpoint="base", revision="a" * 40, tokenizer_revision="a" * 40,
        served_name="base", backend="llamacpp", url="http://worker",
    )
    _, _, _, claim = competition(arena)
    record = claim["game"]
    gateway = Gateway(arena)
    try:
        rid = gateway.submit(claim["credentials"][record["white"]], request(
            record, candidates=["e2e4"], reasoning_effort="high", max_tokens=None,
        ))
        with arena.store.transaction() as tx:
            trace = tx.get("inference", rid)
        assert trace["effective_reasoning_effort"] == "high"
        assert trace["effective_reasoning_budget_tokens"] == -1
        assert "response_format" in trace["generation_constraints"]
        assert gateway.client.timeout.read is None
    finally:
        await gateway.close()
