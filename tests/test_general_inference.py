import json

import httpx
import pytest
from conftest import competition
from test_inference import terminal

from chess_arena.config import Model
from chess_arena.diagnostics import rehearsal_diagnostics
from chess_arena.inference import Gateway, Request


def general_request(record, **controls):
    return Request(
        game_id=record["id"], attempt_id=record["attempt_id"],
        position_version=record["version"],
        messages=controls.pop("messages", [{"role": "user", "content": "Plan my next step"}]),
        max_tokens=64, **controls,
    )


@pytest.mark.parametrize("backend", ["llamacpp", "vllm", "ollama"])
@pytest.mark.parametrize("response_format", [None, {
    "type": "json_schema", "json_schema": {
        "name": "plan", "strict": True,
        "schema": {"type": "object", "properties": {"plan": {"type": "string"}},
                   "required": ["plan"], "additionalProperties": False},
    },
}])
async def test_general_calls_are_unconstrained_or_use_participant_schema(arena, backend, response_format):
    arena.settings.models["dev-mock"] = Model(
        checkpoint="base", revision="a" * 40, tokenizer_revision="a" * 40,
        served_name="base", backend=backend, url="http://worker",
    )
    _, _, _, claim = competition(arena)
    record = claim["game"]
    calls = []

    def respond(incoming):
        body = json.loads(incoming.content)
        calls.append((incoming.url.path, body))
        if incoming.url.path == "/apply-template":
            return httpx.Response(200, json={"prompt": "formatted"})
        if incoming.url.path == "/tokenize":
            return httpx.Response(200, json={"tokens": [1], "count": 1})
        return httpx.Response(200, json={
            "choices": [{"message": {"content": '{"plan":"Compare e2e4"}'}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 10},
        })

    gateway = Gateway(arena)
    await gateway.client.aclose()
    gateway.client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    await gateway.start()
    try:
        token = claim["credentials"][record["white"]]
        rid = gateway.submit(token, general_request(record, response_format=response_format))
        trace = await terminal(gateway, token, rid)
        assert trace["status"] == "completed"
        assert trace["message"] == {"role": "assistant", "content": trace["output"]}
        assert trace["selected_move"] is None
        assert trace["selection_status"] == "not_applicable"
        assert rehearsal_diagnostics({"games": [], "inference": [trace]})["invalid_outputs"] == {}
        with arena.store.transaction() as tx:
            assert arena.evidence_error(tx, record, record["white"], {
                "action": "move", "uci": "e2e4", "evidence": {"request_id": rid},
            }) == "llm_selection_mismatch"
        for path, body in calls:
            if path in ("/apply-template", "/v1/chat/completions"):
                assert "grammar" not in body
                assert body.get("response_format") == response_format
                assert ("response_format" in body) is (response_format is not None)
    finally:
        await gateway.close()


@pytest.mark.parametrize("backend", ["llamacpp", "vllm", "ollama"])
async def test_recursive_tool_rounds_then_explicit_move_selection(arena, backend):
    arena.settings.models["dev-mock"] = Model(
        checkpoint="base", revision="a" * 40, tokenizer_revision="a" * 40,
        served_name="base", backend=backend, url="http://worker",
    )
    _, _, _, claim = competition(arena)
    record = claim["game"]
    tools = [{"type": "function", "function": {
        "name": "inspect_position", "parameters": {"type": "object", "properties": {}},
    }}]
    messages = [{"role": "user", "content": "Inspect the position, then decide"}]
    calls = []
    rounds = 0

    def respond(incoming):
        nonlocal rounds
        body = json.loads(incoming.content)
        calls.append((incoming.url.path, body))
        if incoming.url.path == "/apply-template":
            return httpx.Response(200, json={"prompt": "formatted"})
        if incoming.url.path == "/tokenize":
            return httpx.Response(200, json={"tokens": [1], "count": 1})
        if body.get("tools"):
            rounds += 1
            assert "grammar" not in body and "response_format" not in body
            assert body["tools"] == tools
            assert body["tool_choice"] == "auto" and body["parallel_tool_calls"] is False
            message = {"content": None, "tool_calls": [{
                "id": f"call-{rounds}", "type": "function",
                "function": {"name": "inspect_position", "arguments": "{}"},
            }]}
            finish = "tool_calls"
        else:
            assert len([m for m in body["messages"] if m["role"] == "tool"]) == 2
            message, finish = {"content": '"e2e4"'}, "stop"
        return httpx.Response(200, json={
            "choices": [{"message": message, "finish_reason": finish}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 10},
        })

    gateway = Gateway(arena)
    await gateway.client.aclose()
    gateway.client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    await gateway.start()
    try:
        token = claim["credentials"][record["white"]]
        for _ in range(2):
            rid = gateway.submit(token, general_request(
                record, messages=messages, tools=tools, tool_choice="auto", parallel_tool_calls=False,
            ))
            trace = await terminal(gateway, token, rid)
            assert trace["status"] == "completed" and trace["finish_reason"] == "tool_calls"
            assert trace["selected_move"] is None
            messages.append(trace["message"])
            messages.append({"role": "tool", "tool_call_id": trace["message"]["tool_calls"][0]["id"],
                             "content": "Position inspected"})
        schema = {"type": "string", "enum": ["e2e4", "d2d4"]}
        rid = gateway.submit(token, general_request(
            record, messages=messages, decoding="uci", candidates=schema["enum"],
            response_format={"type": "json_schema", "json_schema": {
                "name": "final_move", "strict": True, "schema": schema,
            }},
        ))
        trace = await terminal(gateway, token, rid)
        assert trace["status"] == "completed" and trace["selected_move"] == "e2e4"
        assert trace["output_schema"] == schema
        assert arena.action(record["id"], record["white"], {
            "game_id": record["id"], "attempt_id": record["attempt_id"],
            "position_version": record["version"], "action_id": "tools-then-move", "action": "move",
            "uci": "e2e4", "evidence": {"request_id": rid},
        })["accepted"]
        template_path = "/apply-template" if backend == "llamacpp" else "/tokenize"
        for path, body in calls:
            if path == template_path and body.get("tools"):
                assert body["tools"] == tools
    finally:
        await gateway.close()


async def test_move_decoding_does_not_automatically_constrain_the_model(arena):
    _, _, _, claim = competition(arena)
    record = claim["game"]
    gateway = Gateway(arena)
    await gateway.start()
    try:
        token = claim["credentials"][record["white"]]
        rid = gateway.submit(token, general_request(record, decoding="uci"))
        trace = await terminal(gateway, token, rid)
        assert trace["generation_constraints"] == {}
        assert trace["output_schema"] is None
        assert trace["selection_status"] == "valid"
    finally:
        await gateway.close()
