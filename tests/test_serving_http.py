import json

import chess
import httpx
import pytest
from conftest import competition
from test_inference import request, terminal

from chess_arena.config import LlamaAdapter, Model
from chess_arena.inference import Gateway, Request


@pytest.mark.parametrize("fault", ["unregistered", "source_changed", "slot_missing", "wrong_path"])
async def test_llama_adapter_mismatch_fails_before_generation(arena, fault):
    registered = LlamaAdapter(
        slot=0, source_digest="b" * 64, path="/artifacts/team/adapter.gguf", sha256="c" * 64
    )
    model = Model(
        checkpoint="base",
        revision="a" * 64,
        tokenizer_revision="a" * 64,
        served_name="base",
        backend="llamacpp",
        url="http://model-worker",
        llama_adapters={"team": registered} if fault != "unregistered" else {},
    )
    adapter = {"served_name": "team", "digest": "d" * 64 if fault == "source_changed" else "b" * 64}
    calls = []

    def respond(incoming):
        calls.append(incoming.url.path)
        return httpx.Response(
            200,
            json=[]
            if fault == "slot_missing"
            else [
                {
                    "id": 0,
                    "path": "/artifacts/other/adapter.gguf"
                    if fault == "wrong_path"
                    else registered.path,
                    "scale": 0,
                }
            ],
        )

    gateway = Gateway(arena)
    await gateway.client.aclose()
    gateway.client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    try:
        with pytest.raises(ValueError, match="adapter"):
            await gateway.routing(model, adapter)
        assert "/v1/chat/completions" not in calls
        assert await gateway.routing(model, None) == {"model": "base", "lora": []}
    finally:
        await gateway.close()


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
        llama_adapters={
            "registered-rank31": {
                "slot": 0,
                "source_digest": "b" * 64,
                "path": "/artifacts/team/adapter.gguf",
                "sha256": "c" * 64,
            }
        }
        if backend == "llamacpp"
        else {},
    )
    arena.settings.models["dev-mock"] = model
    _, entries, _, claim = competition(arena)
    record = claim["game"]
    owner = record["white"]
    with arena.store.transaction() as tx:
        entry = tx.get("entry", owner)
        entry["adapter"] = {"served_name": "registered-rank31", "digest": "b" * 64}
        tx.put("entry", owner, entry)
    calls = []
    prompt_count = [12]

    def respond(incoming):
        if incoming.url.path == "/lora-adapters":
            return httpx.Response(
                200,
                json=[
                    {
                        "id": 0,
                        "path": "/artifacts/team/adapter.gguf",
                        "scale": 0,
                    }
                ],
            )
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
        if backend == "llamacpp":
            assert '"\\\"e2e4\\\""' in completion["grammar"]
            assert "response_format" not in completion
        else:
            schema = completion["response_format"]["json_schema"]
            assert schema["strict"] is True
            assert schema["schema"] == trace["output_schema"]
        assert trace["output_schema"]["type"] == "string"
        assert set(trace["output_schema"]["enum"]) == {
            move.uci() for move in chess.Board(trace["target_fen"]).legal_moves
        }
        assert completion["model"] == ("base" if backend == "llamacpp" else "registered-rank31")
        if backend == "llamacpp":
            assert completion["lora"] == [{"id": 0, "scale": 1.0}]
        assert (
            completion["seed"] == 42
            and completion["temperature"] == 0.2
            and completion["stop"] == ["\n"]
        )
        assert trace["usage"]["prompt_tokens"] == 12
        calls.clear()
        prompt_count[0] = arena.settings.models["dev-mock"].context_tokens
        rid = gateway.submit(token, request(record))
        trace = await terminal(gateway, token, rid)
        assert trace["status"] == "failed" and trace["failure_kind"] == "invalid_input"
        assert not any(path == "/v1/chat/completions" for path, _ in calls)
        assert arena.get_game(record["id"])["status"] == "running"
    finally:
        await gateway.close()


@pytest.mark.parametrize(
    "effort,output,finish_reason,selected_move",
    [
        (None, "0", "stop", "e2e4"),
        ("none", "0", "stop", "e2e4"),
        ("low", "</ifm|think_faster>0", "stop", "e2e4"),
        ("medium", "Consider index 1.</ifm|think>0", "stop", "e2e4"),
        ("high", "0", "stop", "e2e4"),
        ("high", "", "length", None),
        ("low", "<ifm|think_faster>0", "length", None),
    ],
)
async def test_horizon_reasoning_controls_tokenization_and_move_evidence(
    arena, effort, output, finish_reason, selected_move
):
    arena.settings.models["dev-mock"] = Model(
        checkpoint="K2-Horizon-4B-Q4_K_M.gguf",
        revision="a" * 40,
        tokenizer_revision="a" * 40,
        served_name="horizon-dev",
        backend="llamacpp",
        url="http://model-worker",
    )
    _, entries, _, claim = competition(arena)
    record = claim["game"]
    owner = record["white"]
    calls = []

    def respond(incoming):
        body = json.loads(incoming.content)
        calls.append((incoming.url.path, body))
        if incoming.url.path == "/apply-template":
            return httpx.Response(200, json={"prompt": "formatted prompt"})
        if incoming.url.path == "/tokenize":
            return httpx.Response(200, json={"tokens": [1] * 12})
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": output, "reasoning_content": "Private model reasoning"}, "finish_reason": finish_reason}],
                "usage": {"prompt_tokens": 12, "completion_tokens": 4},
            },
        )

    gateway = Gateway(arena)
    await gateway.client.aclose()
    gateway.client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    await gateway.start()
    try:
        entry = next(e for e in entries if e["id"] == owner)
        await gateway.warm(entry)
        warm_body = calls[-1][1]
        assert warm_body["lora"] == []
        assert warm_body["cache_prompt"] is False
        assert warm_body["reasoning_effort"] == "none"
        assert warm_body["chat_template_kwargs"] == {"enable_thinking": False}
        calls.clear()
        token = claim["credentials"][owner]
        rid = gateway.submit(
            token,
            Request(
                game_id=record["id"],
                attempt_id=record["attempt_id"],
                position_version=record["version"],
                messages=[{"role": "user", "content": "0=e2e4. Output 0."}],
                max_tokens=128,
                decoding="candidate_index",
                response_format={"type": "json_schema", "json_schema": {
                    "name": "move", "strict": True, "schema": {"type": "integer", "enum": [0, 1]},
                }},
                candidates=["e2e4", "d2d4"],
                reasoning_effort=effort,
            ),
        )
        trace = await terminal(gateway, token, rid)
        assert trace["status"] == "completed" and trace["selected_move"] == selected_move
        assert trace["output"] == output
        assert trace["reasoning_content"] == "Private model reasoning"
        assert trace["selection_status"] == ("valid" if selected_move else "invalid")
        assert trace["finish_reason"] == finish_reason
        assert trace["usage"] == {"prompt_tokens": 12, "completion_tokens": 4}
        template = next(body for path, body in calls if path == "/apply-template")
        completion = next(body for path, body in calls if path == "/v1/chat/completions")
        assert completion["lora"] == []
        assert completion["cache_prompt"] is False
        expected_effort = effort or "none"
        if expected_effort == "none":
            assert completion["grammar"] == 'root ::= "0" | "1"'
            assert template["grammar"] == completion["grammar"]
        else:
            assert completion["response_format"]["json_schema"]["schema"] == {
                "type": "integer", "enum": [0, 1]
            }
            assert template["response_format"] == completion["response_format"]
        for body in (template, completion):
            assert body["reasoning_effort"] == expected_effort
            assert body["chat_template_kwargs"] == {"enable_thinking": expected_effort != "none"}
            assert body["reasoning_format"] == "auto"
            assert body["reasoning_budget_tokens"] == -1
        assert trace["effective_reasoning_budget_tokens"] == (-1 if expected_effort != "none" else 0)
        if selected_move is None:
            assert not arena.get_game(record["id"])["moves"]
            return
        assert arena.action(
            record["id"],
            owner,
            {
                "game_id": record["id"],
                "attempt_id": record["attempt_id"],
                "position_version": record["version"],
                "action_id": "horizon-reasoning",
                "action": "move",
                "uci": trace["selected_move"],
                "evidence": {"request_id": rid},
            },
        )["accepted"]
    finally:
        await gateway.close()


@pytest.mark.parametrize("backend", ["llamacpp", "vllm", "ollama"])
@pytest.mark.parametrize("mode", ["uci", "candidate_index"])
async def test_candidate_constraints_reach_backend_for_pondered_position(arena, backend, mode):
    arena.settings.models["dev-mock"] = Model(
        checkpoint="base", revision="a" * 40, tokenizer_revision="a" * 40,
        served_name="base", backend=backend, url="http://model-worker",
    )
    _, _, _, claim = competition(arena)
    record = claim["game"]
    owner = record["black"]
    board = chess.Board()
    board.push_uci("e2e4")
    completion_bodies = []

    def respond(incoming):
        body = json.loads(incoming.content)
        if incoming.url.path == "/apply-template":
            return httpx.Response(200, json={"prompt": "prompt"})
        if incoming.url.path == "/tokenize":
            return httpx.Response(200, json={"tokens": [1] * 12, "count": 12})
        completion_bodies.append(body)
        return httpx.Response(200, json={
            "choices": [{"message": {"content": '"e7e5"' if mode == "uci" else "0"},
                         "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 12, "completion_tokens": 6},
        })

    gateway = Gateway(arena)
    await gateway.client.aclose()
    gateway.client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    await gateway.start()
    try:
        token = claim["credentials"][owner]
        rid = gateway.submit(token, request(
            record, target_fen=board.fen(), decoding=mode, candidates=["e7e5"],
            **({"reasoning_effort": "none"} if backend == "llamacpp" else {}),
        ))
        trace = await terminal(gateway, token, rid)
        expected = {"type": "string", "enum": ["e7e5"]} if mode == "uci" else {
            "type": "integer", "enum": [0]
        }
        assert trace["output_schema"] == expected
        body = completion_bodies[0]
        if backend == "llamacpp":
            expected_grammar = 'root ::= "\\\"e7e5\\\""' if mode == "uci" else 'root ::= "0"'
            assert body["grammar"] == expected_grammar
            assert "response_format" not in body
            assert body["reasoning_effort"] == "none"
            assert body["chat_template_kwargs"] == {"enable_thinking": False}
        else:
            assert body["response_format"]["json_schema"]["schema"] == expected
        assert trace["selected_move"] == "e7e5"
        assert trace["selection_status"] == "valid"
        assert not arena.get_game(record["id"])["moves"]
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
