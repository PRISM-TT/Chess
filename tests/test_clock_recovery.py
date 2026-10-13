import pytest
from conftest import competition

from chess_arena.runner import ActiveGame
from chess_arena.store import Store


def test_future_position_guess_cannot_commit_before_turn_boundary(arena):
    _, _, _, claim = competition(arena)
    gid = claim["game"]["id"]
    record = arena.get_game(gid)
    # An action read while Black was off-clock must not become valid merely
    # because White's action was processed first.
    with arena.store.transaction() as tx:
        record = tx.get("game", gid)
        record["require_evidence"] = False
        tx.put("game", gid, record)
    arena.test_clock[0] = 101
    white = {
        "game_id": gid,
        "attempt_id": record["attempt_id"],
        "position_version": 0,
        "action_id": "white",
        "action": "move",
        "uci": "e2e4",
    }
    assert arena.action(gid, record["white"], white)["accepted"]
    black = white | {"position_version": 1, "action_id": "guessed", "uci": "e7e5"}
    response = arena.action(
        gid, record["black"], black, received_at=100.5, received_version=0, received_side="white"
    )
    assert response["reason"] == "stale_at_receipt"
    assert arena.get_game(gid)["moves"] == ["e2e4"]


def test_timely_complete_action_is_not_lost_to_a_delayed_validation(arena):
    _, _, _, claim = competition(arena)
    gid = claim["game"]["id"]
    record = arena.get_game(gid)
    action = {
        "type": "action",
        "game_id": gid,
        "attempt_id": record["attempt_id"],
        "position_version": 0,
        "action_id": "timely",
        "action": "move",
        "uci": "e2e4",
    }
    active = ActiveGame(arena, None, claim, {})
    active.pending_receipts["receipt"] = (record["white"], action, 279.9, 0, "white")
    arena.test_clock[0] = 281
    assert active.has_timely_action()
    assert arena.tick(skip={gid}) == []
    with arena.store.transaction() as tx:
        record = tx.get("game", gid)
        record["require_evidence"] = False
        tx.put("game", gid, record)
    assert arena.action(
        gid, record["white"], action, received_at=279.9, received_version=0, received_side="white"
    )["accepted"]
    assert arena.get_game(gid)["version"] == 1


def test_controller_singleton_prevents_second_server_invalidating_live_games(tmp_path):
    url = f"sqlite:///{tmp_path}/singleton.db"
    first, second = Store(url), Store(url)
    first.acquire_controller()
    with pytest.raises(RuntimeError, match="Another controller"):
        second.acquire_controller()
    first.release_controller()
    second.acquire_controller()
    second.close()
    first.close()


def test_capacity_reduction_stops_admissions_without_changing_frozen_policy(arena):
    _, _, tree, claim = competition(arena, 4)
    arena.set_capacity(1)
    with arena.store.transaction() as tx:
        tree = tx.get("tournament", tree["id"])
    other = next(m for m in tree["matches"] if m["status"] == "ready")
    with pytest.raises(ValueError, match="capacity exhausted"):
        arena.claim(tree["id"], other["id"], "another-worker")
    assert arena.get_game(claim["game"]["id"])["status"] == "running"
    assert tree["policy"] == arena.settings.digest


@pytest.mark.parametrize("action_id", [None, "", [], "x" * 129])
def test_malformed_off_turn_receipts_cannot_forfeit_a_later_turn(arena, action_id):
    _, _, _, claim = competition(arena)
    gid = claim["game"]["id"]
    with arena.store.transaction() as tx:
        record = tx.get("game", gid)
        record["require_evidence"] = False
        tx.put("game", gid, record)
    arena.test_clock[0] = 101
    white = {
        "game_id": gid, "attempt_id": record["attempt_id"], "position_version": 0,
        "action_id": "white", "action": "move", "uci": "e2e4",
    }
    assert arena.action(gid, record["white"], white)["accepted"]
    black = white | {"position_version": 1, "action_id": action_id, "uci": "e7e5"}
    for _ in range(arena.settings.invalid_limit):
        response = arena.action(
            gid, record["black"], black, received_at=100.5,
            received_version=1, received_side="white",
        )
        assert response["reason"] == "not_your_turn_at_receipt"
    current = arena.get_game(gid)
    assert current["invalid"]["black"] == 0
    assert current["status"] == "running" and current["moves"] == ["e2e4"]
    # Malformed IDs on a valid, timely turn still count toward correction limits.
    assert arena.action(gid, record["black"], black)["reason"] == "invalid_action_id"
    assert arena.get_game(gid)["invalid"]["black"] == 1


@pytest.mark.parametrize("boundary", ["wrong_attempt", "stale_at_receipt", "stale_position", "before_turn_boundary"])
def test_invalid_action_ids_respect_identity_position_and_time(arena, boundary):
    _, _, _, claim = competition(arena)
    gid = claim["game"]["id"]
    with arena.store.transaction() as tx:
        record = tx.get("game", gid)
        record["require_evidence"] = False
        tx.put("game", gid, record)
    arena.test_clock[0] = 101
    white = {
        "game_id": gid, "attempt_id": record["attempt_id"], "position_version": 0,
        "action_id": "white", "action": "move", "uci": "e2e4",
    }
    assert arena.action(gid, record["white"], white)["accepted"]
    black = white | {"position_version": 1, "uci": "e7e5"}
    del black["action_id"]
    received = {}
    if boundary == "wrong_attempt":
        black["attempt_id"] = "old"
    elif boundary == "stale_at_receipt":
        received["received_version"] = 0
    elif boundary == "stale_position":
        black["position_version"] = 0
    else:
        received["received_at"] = 100.5
    assert arena.action(gid, record["black"], black, **received)["reason"] == boundary
    assert arena.get_game(gid)["invalid"]["black"] == 0
