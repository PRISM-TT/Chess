import asyncio

import chess
import httpx
import pytest
from conftest import competition
from pydantic import ValidationError

from chess_arena import game
from chess_arena.config import Model
from chess_arena.inference import Gateway, Request, decode_move, selection_diagnostics
from chess_arena.store import Transaction


def request(record, **overrides):
    controls = {"decoding": "uci", **overrides}
    if "response_format" not in controls:
        candidates = controls.get("candidates", [])
        moves = candidates or sorted(m.uci() for m in chess.Board(
            controls.get("target_fen") or game.board_of(record).fen()
        ).legal_moves)
        schema = {"type": "integer", "enum": list(range(len(candidates)))} if controls["decoding"] == "candidate_index" else {"type": "string", "enum": moves}
        controls["response_format"] = {"type": "json_schema", "json_schema": {
            "name": "chess_move_selection", "strict": True, "schema": schema,
        }}
    return Request(
        game_id=record["id"], attempt_id=record["attempt_id"], position_version=record["version"],
        messages=[{"role": "user", "content": "Select one UCI move"}], **controls,
    )


async def terminal(gateway, token, request_id):
    for _ in range(200):
        trace = gateway.read(token, request_id)
        if trace["status"] in ("completed", "failed", "cancelled"):
            return trace
        await asyncio.sleep(0.005)
    raise AssertionError("Inference failed to finish")


async def test_identity_private_output_and_model_selected_move(arena):
    _, _, _, claim = competition(arena)
    record = arena.get_game(claim["game"]["id"])
    token = claim["credentials"][record["white"]]
    other = claim["credentials"][record["black"]]
    gateway = Gateway(arena)
    await gateway.start()
    try:
        request_id = gateway.submit(token, request(record))
        with pytest.raises(PermissionError, match="private"):
            gateway.read(other, request_id)
        trace = await terminal(gateway, token, request_id)
        assert trace["status"] == "completed" and trace["to_move"]
        action = {
            "type": "action",
            "game_id": record["id"],
            "attempt_id": record["attempt_id"],
            "position_version": 0,
            "action_id": "move",
            "action": "move",
            "uci": trace["selected_move"],
            "evidence": {"request_id": request_id},
        }
        assert arena.action(record["id"], record["white"], action)["accepted"]
        assert arena.get_game(record["id"])["moves"] == [trace["selected_move"]]
    finally:
        await gateway.close()


async def test_pondering_admission_but_out_of_turn_commit_rejected(arena):
    _, _, _, claim = competition(arena)
    record = arena.get_game(claim["game"]["id"])
    token = claim["credentials"][record["black"]]
    gateway = Gateway(arena)
    await gateway.start()
    try:
        rid = gateway.submit(token, request(record))
        trace = await terminal(gateway, token, rid)
        assert trace["to_move"] is False
        result = arena.action(
            record["id"],
            record["black"],
            {
                "game_id": record["id"],
                "attempt_id": record["attempt_id"],
                "position_version": 0,
                "action_id": "wrongturn",
                "action": "move",
                "uci": trace["selected_move"],
                "evidence": {"request_id": rid},
            },
        )
        assert result["reason"] == "not_your_turn"
    finally:
        await gateway.close()


async def test_outstanding_limit_cancellation_and_suspension_barrier(arena):
    _, _, _, claim = competition(arena)
    record = arena.get_game(claim["game"]["id"])
    token = claim["credentials"][record["white"]]
    gateway = Gateway(arena)
    await gateway.start()
    started = asyncio.Event()

    async def delayed(_):
        started.set()
        await asyncio.sleep(60)
        return "e2e4", {}, "stop"

    gateway.generate = delayed
    try:
        rid = gateway.submit(token, request(record))
        with pytest.raises(ValueError, match="One outstanding"):
            gateway.submit(token, request(record))
        await asyncio.wait_for(started.wait(), 1)
        with arena.store.transaction() as tx:
            record = tx.get("game", record["id"])
            game.suspend(record, arena.now(), "test")
            tx.put("game", record["id"], record)
        await gateway.cancel_game(record["id"], "organizer_suspension")
        assert gateway.read(token, rid)["status"] == "cancelled"
        assert not gateway.outstanding
        with pytest.raises(ValueError, match="admission closed"):
            gateway.submit(token, request(record))
    finally:
        await gateway.close()


async def test_backend_failure_never_falls_back_or_commits_a_move(arena):
    _, _, _, claim = competition(arena)
    record = arena.get_game(claim["game"]["id"])
    token = claim["credentials"][record["white"]]
    gateway = Gateway(arena)
    await gateway.start()

    async def failed(_):
        raise RuntimeError("adapter load failed")

    gateway.generate = failed
    try:
        rid = gateway.submit(token, request(record))
        trace = await terminal(gateway, token, rid)
        assert trace["status"] == "failed" and "selected_move" not in trace
        assert not arena.get_game(record["id"])["moves"]
    finally:
        await gateway.close()


async def test_evidence_cannot_select_another_move(arena):
    _, _, _, claim = competition(arena)
    record = arena.get_game(claim["game"]["id"])
    token = claim["credentials"][record["white"]]
    gateway = Gateway(arena)
    await gateway.start()
    try:
        rid = gateway.submit(token, request(record))
        await terminal(gateway, token, rid)
        result = arena.action(
            record["id"],
            record["white"],
            {
                "game_id": record["id"],
                "attempt_id": record["attempt_id"],
                "position_version": 0,
                "action_id": "substitute",
                "action": "move",
                "uci": "e2e4",
                "evidence": {"request_id": rid},
            },
        )
        assert result["reason"] == "llm_selection_mismatch" and not result["accepted"]
    finally:
        await gateway.close()


def test_decoders_and_unknown_controls():
    assert decode_move("e2e4") == "e2e4"
    assert decode_move('{"uci":"a7a8q"}') == "a7a8q"
    start = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
    assert decode_move("e4", target_fen=start) == "e2e4"
    assert decode_move("Nf3", target_fen=start) == "g1f3"
    assert decode_move("e2e4 or d2d4") is None
    assert decode_move("1", "candidate_index", ["e2e4", "d2d4"]) == "d2d4"
    assert decode_move("-1", "candidate_index", ["e2e4"]) is None
    with pytest.raises(ValidationError):
        Request(
            game_id="g",
            attempt_id="a",
            position_version=0,
            messages=[{"role": "user", "content": "x"}],
            model="other",
        )


@pytest.mark.parametrize("tag", ["ifm|think", "ifm|think_fast", "ifm|think_faster", "think"])
def test_reasoning_markup_decodes_only_the_final_selection(tag):
    candidates = ["e2e4", "d2d4"]
    assert decode_move(f"</{tag}>0", "candidate_index", candidates) == "e2e4"
    assert decode_move(f"<{tag}>1</{tag}>0", "candidate_index", candidates) == "e2e4"
    assert decode_move(f"Consider index 1.</{tag}>0", "candidate_index", candidates) == "e2e4"
    assert decode_move(f"<{tag}>e2e4</{tag}>d2d4") == "d2d4"
    assert decode_move(f"Considering e2e4.</{tag}>d2d4") == "d2d4"
    assert decode_move(f'<{tag}>e2e4</{tag}>{{"uci":"a7a8q"}}') == "a7a8q"
    assert decode_move(f"<{tag}>0", "candidate_index", candidates) is None
    assert decode_move(f"<{tag}>e2e4") is None
    assert decode_move(f"<{tag}>0</{tag}>", "candidate_index", candidates) is None


@pytest.mark.parametrize(
    "output",
    [
        "</ifm|think_faster>0 or 1",
        "</ifm|think_faster>-1",
        "</ifm|think_faster>2",
        "</ifm|think_faster>0.0",
        "<ifm|think>1</ifm|think_fast>0",
        "0<ifm|think>reasoning</ifm|think>1",
        "<unknown>0</unknown>",
    ],
)
def test_reasoning_cleanup_does_not_invent_a_candidate(output):
    assert decode_move(output, "candidate_index", ["e2e4", "d2d4"]) is None


def test_reasoning_cleanup_preserves_uci_ambiguity():
    assert decode_move("</ifm|think_faster>e2e4 or d2d4") is None
    assert decode_move("e2<ifm|think>reasoning</ifm|think>e4") is None


async def test_reasoning_controls_rejected_before_admission_on_other_backends(arena):
    _, _, _, claim = competition(arena)
    record = claim["game"]
    gateway = Gateway(arena)
    try:
        with pytest.raises(ValueError, match="llama.cpp backend"):
            gateway.submit(
                claim["credentials"][record["white"]], request(record, reasoning_effort="low")
            )
        assert not gateway.outstanding and not gateway.queues
        with arena.store.transaction() as tx:
            assert not tx.all("inference")
    finally:
        await gateway.close()


@pytest.mark.parametrize("effort", ["minimal", "max", "off", 1, True])
def test_unknown_reasoning_efforts_rejected(effort):
    with pytest.raises(ValidationError):
        Request(
            game_id="g",
            attempt_id="a",
            position_version=0,
            messages=[{"role": "user", "content": "move"}],
            reasoning_effort=effort,
        )


async def test_cancelled_queue_node_cannot_release_replacement_request(arena):
    _, _, _, claim = competition(arena)
    record = claim["game"]
    token = claim["credentials"][record["white"]]
    gateway = Gateway(arena)
    started = asyncio.Event()

    async def delayed(_):
        started.set()
        await asyncio.sleep(60)
        return "e2e4", {}, "stop"

    gateway.generate = delayed
    try:
        old = gateway.submit(token, request(record))
        await gateway.cancel(old)
        replacement = gateway.submit(token, request(record))
        await gateway.start()
        await asyncio.wait_for(started.wait(), 1)
        assert gateway.outstanding[(record["id"], record["white"])] == replacement
        with pytest.raises(ValueError, match="One outstanding"):
            gateway.submit(token, request(record))
    finally:
        await gateway.close()


@pytest.mark.parametrize("operation", ["cancel", "close"])
async def test_cancel_before_execution_starts_releases_all_capacity(arena, operation):
    _, _, _, claim = competition(arena)
    record = claim["game"]
    token = claim["credentials"][record["white"]]
    arena.settings.active_sequences = 1
    gateway = Gateway(arena)
    rid = gateway.submit(token, request(record))
    gateway.active_models[rid] = "dev-mock"
    gateway.active[rid] = asyncio.create_task(gateway.execute(rid))
    # No yield: cancellation lands before execute's try/finally can run.
    try:
        if operation == "close":
            await gateway.close()
        else:
            await gateway.cancel(rid)
        assert gateway.read(token, rid)["status"] == "cancelled"
        assert not gateway.active and not gateway.active_models and not gateway.outstanding
        if operation == "cancel":
            replacement = gateway.submit(token, request(record))
            await gateway.start()
            assert (await terminal(gateway, token, replacement))["status"] == "completed"
        else:
            with pytest.raises(ValueError, match="closed"):
                gateway.submit(token, request(record))
    finally:
        await gateway.close()


@pytest.mark.parametrize(
    "output,mode,candidates,finish,reason",
    [
        ("", "uci", [], "stop", "empty_output"),
        ("", "uci", [], "length", "token_limit_without_selection"),
        ("<think>unfinished", "uci", [], "stop", "missing_final_answer"),
        ("1", "candidate_index", ["e2e4"], "stop", "candidate_index_out_of_range"),
        ("0 or 1", "candidate_index", ["e2e4"], "stop", "malformed_candidate_index"),
        ("d4", "uci", [], "stop", "valid_san_selection"),
        ("not a move", "uci", [], "stop", "malformed_uci"),
        ("e2e4 d2d4", "uci", [], "stop", "ambiguous_uci"),
        ("e2e5", "uci", [], "stop", "illegal_selection"),
        ("0", "candidate_index", ["e2e4"], "length", "valid_selection"),
    ],
)
def test_selection_diagnostics_do_not_change_or_invent_moves(output, mode, candidates, finish, reason):
    diagnostic = selection_diagnostics(output, {"decoding": mode, "candidates": candidates}, finish, "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")
    assert diagnostic["selection_reason"] == reason
    assert diagnostic["selected_move"] == decode_move(output, mode, candidates, "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")
    assert diagnostic["selection_status"] == ("valid" if reason in ("valid_selection", "valid_san_selection") else "invalid")
    assert diagnostic["output_truncated"] == (finish == "length")


@pytest.mark.parametrize("mode", ["uci", "candidate_index"])
async def test_illegal_candidate_rejected_before_inference_admission(arena, mode):
    _, _, _, claim = competition(arena)
    record = claim["game"]
    gateway = Gateway(arena)
    try:
        with pytest.raises(ValueError, match="Candidate moves must be legal"):
            gateway.submit(claim["credentials"][record["white"]], request(
                record, decoding=mode, candidates=["e2e4", "g8f6"],
            ))
        assert not gateway.outstanding and not gateway.queues
        assert not arena.get_game(record["id"])["moves"]
    finally:
        await gateway.close()


def test_legal_move_outside_recorded_candidates_is_not_accepted_as_selection():
    diagnostic = selection_diagnostics(
        '"g1f3"', {"decoding": "uci", "candidates": ["e2e4"]}, "stop",
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    )
    assert diagnostic["selected_move"] is None
    assert diagnostic["selection_status"] == "invalid"
    assert diagnostic["selection_reason"] == "selection_outside_candidates"


@pytest.mark.parametrize("output,expected", [
    ('<|channel>thought\nCompare e2e4 and d2d4.<channel|>"g1f3"', "g1f3"),
    ('<|channel>thought\nConsider e2e4, still thinking', None),
    ('<|channel>thought\nCompare e2e4.<channel|>"g1f3"<channel|>', "g1f3"),
])
def test_gemma_thought_channel_cannot_be_selected_as_final_move(output, expected):
    assert decode_move(output) == expected


@pytest.mark.parametrize("budget", [-1, True, 1.5, "8"])
def test_reasoning_budget_requires_nonnegative_integer(budget):
    with pytest.raises(ValidationError):
        Request(game_id="g", attempt_id="a", position_version=0,
                messages=[{"role": "user", "content": "Choose"}], reasoning_budget_tokens=budget)


async def test_repeated_cancel_waits_for_cleanup_before_replacement(arena):
    _, _, _, claim = competition(arena)
    record = claim["game"]
    token = claim["credentials"][record["white"]]
    started, cleaning, release = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def delayed(_):
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            cleaning.set()
            await release.wait()

    gateway = Gateway(arena)
    gateway.generate = delayed
    await gateway.start()
    try:
        rid = gateway.submit(token, request(record))
        await started.wait()
        first = asyncio.create_task(gateway.cancel(rid))
        await cleaning.wait()
        second = asyncio.create_task(gateway.cancel(rid))
        await asyncio.sleep(0)
        assert not second.done()
        release.set()
        await asyncio.gather(first, second)
        assert not gateway.outstanding
        replacement = gateway.submit(token, request(record))
        await gateway.cancel(replacement)
    finally:
        release.set()
        await gateway.close()


async def test_closed_game_cleanup_cancels_live_requests_without_reading_history(arena, monkeypatch):
    _, _, tree, first = competition(arena, 4)
    match = next(
        m for m in tree["matches"]
        if m["status"] == "ready" and m["id"] != first["game"]["match_id"]
    )
    second = arena.claim(tree["id"], match["id"], "second-worker")
    arena.start(second["game"]["id"], "second-worker")
    gateway = Gateway(arena)
    started = asyncio.Event()

    async def delayed(_):
        started.set()
        await asyncio.Event().wait()

    gateway.generate = delayed
    await gateway.start()
    try:
        moving = first["game"]["white"]
        running = gateway.submit(first["credentials"][moving], request(first["game"]))
        await asyncio.wait_for(started.wait(), 1)
        # Keep the second owner's request queued while the first is running.
        arena.settings.active_sequences = 1
        pondering = first["game"]["black"]
        queued = gateway.submit(first["credentials"][pondering], request(first["game"]))
        other = second["game"]["white"]
        unaffected = gateway.submit(second["credentials"][other], request(second["game"]))
        with arena.store.transaction() as tx:
            record = tx.get("game", first["game"]["id"])
            game.suspend(record, arena.now(), "test")
            tx.put("game", record["id"], record)
            for i in range(100):
                tx.put("inference", f"historical-{i}", {"status": "completed", "game": "past"})

        def no_history_scan(self, kind):
            raise AssertionError(f"Cancellation scanned historical {kind} records")

        monkeypatch.setattr(Transaction, "all", no_history_scan)
        await gateway.cancel_closed_games("admission_closed")
        assert gateway.read(first["credentials"][moving], running)["status"] == "cancelled"
        assert gateway.read(first["credentials"][pondering], queued)["status"] == "cancelled"
        assert gateway.read(second["credentials"][other], unaffected)["status"] != "cancelled"
        await gateway.cancel_game("past", "already_closed")
        await gateway.cancel_closed_games("admission_closed")
    finally:
        await gateway.close()


@pytest.mark.parametrize("stalled_path", ["/v1/chat/completions", "/lora-adapters"])
async def test_warm_up_deadline_covers_generation_and_adapter_routing(arena, stalled_path):
    arena.settings.startup_seconds = 0.03
    model = Model(
        checkpoint="test", revision="test", tokenizer_revision="test", served_name="test",
        backend="llamacpp", url="http://worker", llama_adapters={"team": {
            "slot": 0, "source_digest": "b" * 64, "path": "/artifacts/team.gguf",
            "sha256": "c" * 64,
        }},
    )
    arena.settings.models["test"] = model
    adapter = {"served_name": "team", "digest": "b" * 64} if stalled_path == "/lora-adapters" else None
    cancelled = asyncio.Event()

    async def stalled(incoming):
        assert incoming.url.path == stalled_path
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    gateway = Gateway(arena)
    await gateway.client.aclose()
    gateway.client = httpx.AsyncClient(transport=httpx.MockTransport(stalled))
    try:
        task = asyncio.create_task(gateway.warm({
            "model_id": "test", "model": model.model_dump(), "adapter": adapter,
        }))
        try:
            done, _ = await asyncio.wait({task}, timeout=0.5)
            assert task in done, "Warm-up ignored the configured startup deadline"
            with pytest.raises(TimeoutError):
                await task
            assert cancelled.is_set()
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
    finally:
        await gateway.close()
