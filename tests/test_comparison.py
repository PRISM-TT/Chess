import asyncio
import secrets
import time

import pytest

from chess_arena import game
from chess_arena.comparison import mirror
from chess_arena.config import Clock
from chess_arena.evaluation import estimate_elo
from chess_arena.inference import Gateway, Request
from chess_arena.store import token_hash


async def test_comparison_inference_requires_scoped_identity_and_model_evidence(arena):
    entry = arena.demo_entry(arena.create_team("Local harness")["id"])
    record = game.new_game(entry["id"], "stockfish", Clock(white=600, black=600), arena.now())
    record.update(source="personal", require_evidence=True)
    token = secrets.token_urlsafe(32)
    with arena.store.transaction() as tx:
        tx.put("game", record["id"], record)
        tx.put("credential", token_hash(token), {
            "entry": entry["id"], "game": record["id"],
            "attempt": record["attempt_id"], "expires": time.time() + 600,
        })
    gateway = Gateway(arena)
    await gateway.start()
    try:
        request = Request(game_id=record["id"], attempt_id=record["attempt_id"],
                          position_version=0, decoding="uci", messages=[{"role": "user", "content": "Move"}])
        with pytest.raises(PermissionError):
            gateway.submit("different-token", request)
        rid = gateway.submit(token, request)
        for _ in range(200):
            trace = gateway.read(token, rid)
            if trace["status"] == "completed":
                break
            await asyncio.sleep(0.005)
        assert trace["status"] == "completed"
        action = {"action": "move", "uci": trace["selected_move"], "evidence": {"request_id": rid}}
        with arena.store.transaction() as tx:
            assert arena.evidence_error(tx, record, entry["id"], action) is None
            assert arena.evidence_error(tx, record, entry["id"], {**action, "uci": "a1a8"}) == "llm_selection_mismatch"
        arena.settings.mode = "official"
        with pytest.raises(PermissionError, match="development"):
            gateway.submit(token, request)
    finally:
        await gateway.close()


def test_practice_clock_is_authoritative_and_history_is_verified(arena):
    record = game.new_game("harness", "stockfish", Clock(white=600, black=600), arena.now())
    record["source"] = "personal"
    snapshot = {
        "id": "practice-session", "moves": ["e2e4", "e7e5"], "position_version": 2,
        "initial_fen": record["initial_fen"], "clock": {"white": 598, "black": 599},
        "status": "running", "result": None, "reason": None,
        "fen": "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2",
    }
    mirror(record, snapshot, arena.now())
    with arena.store.transaction() as tx:
        tx.put("game", record["id"], record)
    arena.test_clock[0] += 1000
    assert arena.tick() == []
    assert arena.get_game(record["id"])["status"] == "running"
    with pytest.raises(ValueError, match="disagree"):
        mirror(record, {**snapshot, "fen": snapshot["initial_fen"]}, arena.now())


def test_elo_fit_balanced_scores_and_one_sided_extreme_results():
    balanced = estimate_elo([{"anchor": 1600, "score": s} for s in [1, 0, 0.5, 0.5]])
    assert balanced["estimate"] == 1600
    low, high = balanced["approximate_95_interval"]
    assert low < 1600 < high and low + high == 3200
    losses = estimate_elo([{"anchor": 1600, "score": 0}] * 6)
    assert losses["estimate"] is None and losses["upper_95"] < 1600
    wins = estimate_elo([{"anchor": 1600, "score": 1}] * 6)
    assert wins["estimate"] is None and wins["lower_95"] > 1600
    assert estimate_elo([{"anchor": 1600, "score": None}])["estimate"] is None
