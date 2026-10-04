from concurrent.futures import ThreadPoolExecutor

import pytest
from conftest import competition

from chess_arena import game
from chess_arena.service import Arena


def terminate(arena, gid, result):
    with arena.store.transaction() as tx:
        record = tx.get("game", gid)
        game.finish(record, result, "fixture")
        tx.put("game", gid, record)


def test_draw_armageddon_swap_and_black_advancement(arena):
    _, _, tree, claim = competition(arena)
    initial = arena.get_game(claim["game"]["id"])
    terminate(arena, initial["id"], "1/2-1/2")
    tree = arena.complete(initial["id"], "test-worker")
    match = arena.match(tree, initial["match_id"])
    assert match["phase"] == "armageddon" and not any(tree["losses"].values())
    next_claim = arena.claim(tree["id"], match["id"], "second-worker")
    armageddon = next_claim["game"]
    assert armageddon["white"] == initial["black"] and armageddon["black"] == initial["white"]
    arena.start(armageddon["id"], "second-worker")
    terminate(arena, armageddon["id"], "1/2-1/2")
    tree = arena.complete(armageddon["id"], "second-worker")
    assert arena.match(tree, match["id"])["winner"] == armageddon["black"]
    assert sum(tree["losses"].values()) == 1
    assert tree["colour_balance"][initial["white"]] == 1


def test_duplicate_worker_completions_apply_loss_once(arena):
    _, _, tree, claim = competition(arena)
    gid = claim["game"]["id"]
    terminate(arena, gid, "1-0")
    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(executor.map(lambda _: arena.complete(gid, "test-worker"), range(2)))
    assert all(sum(t["losses"].values()) == 1 for t in results)
    with arena.store.transaction() as tx:
        assert len([e for e in tx.audit(gid) if e["kind"] == "game_result_accepted"]) == 1


def test_recovery_holds_attempt_and_never_advances_or_resets_harness(arena):
    _, _, tree, claim = competition(arena)
    gid = claim["game"]["id"]
    replacement = Arena(arena.settings, arena.store, arena.now)
    replacement.recover()
    assert replacement.get_game(gid)["status"] == "invalid"
    with arena.store.transaction() as tx:
        tree = tx.get("tournament", tree["id"])
    match = arena.match(tree, claim["game"]["match_id"])
    assert match["status"] == "held" and not any(tree["losses"].values())
    replacement.release_hold(tree["id"], match["id"], "operator authorizes replay")
    retry = replacement.claim(tree["id"], match["id"], "new-worker")
    assert retry["game"]["generation"] == 2
    assert retry["game"]["white"] == claim["game"]["white"]
    with pytest.raises(ValueError, match="lease is stale"):
        arena.complete(gid, "test-worker")


def test_snapshot_immutable_and_one_entry_per_team(arena):
    teams, entries, tree, _ = competition(arena)
    later = arena.demo_entry(teams[0]["id"])
    assert later["id"] not in tree["entries"]
    with pytest.raises(ValueError, match="one entry per team"):
        arena.create_tournament([later["id"], entries[0]["id"]], 2)


def test_late_invalidation_cannot_hold_new_attempt(arena):
    _, _, tree, claim = competition(arena)
    old = claim["game"]
    arena.invalidate(old["id"], "worker lost")
    arena.release_hold(tree["id"], old["match_id"], "approved retry")
    new = arena.claim(tree["id"], old["match_id"], "replacement")
    with pytest.raises(ValueError, match="superseded"):
        arena.invalidate(old["id"], "late old worker cleanup")
    with arena.store.transaction() as tx:
        updated = tx.get("tournament", tree["id"])
    assert arena.match(updated, old["match_id"])["game_id"] == new["game"]["id"]
    assert arena.match(updated, old["match_id"])["status"] == "active"


def test_official_release_is_blocked_by_development_config(arena):
    teams = [arena.create_team(name) for name in ("a", "b")]
    entries = [arena.demo_entry(t["id"])["id"] for t in teams]
    with pytest.raises(ValueError, match="Official release blocked"):
        arena.create_tournament(entries, 1, official=True)


def test_only_one_hosted_practice_tournament(arena):
    teams = [arena.create_team(name) for name in ("a", "b")]
    entries = [arena.demo_entry(t["id"])["id"] for t in teams]
    arena.create_tournament(entries, 1, kind="practice")
    with pytest.raises(ValueError, match="Exactly one"):
        arena.create_tournament(entries, 2, kind="practice")
