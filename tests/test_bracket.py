import random

import pytest

from chess_arena import bracket


@pytest.mark.parametrize("count", [2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 60, 64, 65])
@pytest.mark.parametrize("seed", [1, 2026, 99881])
def test_non_power_of_two_bracket_invariants(count, seed):
    entries = [f"e{i}" for i in range(count)]
    t = bracket.create(entries, seed, "final", "test")
    assert t == bracket.create(entries, seed, "final", "test")
    completed = 0
    while t["status"] != "completed":
        ready = [m for m in t["matches"] if m["status"] == "ready"]
        assert ready
        involved = [e for m in ready for e in m["entrants"]]
        assert len(involved) == len(set(involved))
        for m in ready:
            assert all(t["losses"][e] < 2 for e in m["entrants"])
            m.update(status="active", generation=m["generation"] + 1)
            winner = random.Random(f"{seed}:{m['id']}").choice(m["entrants"])
            bracket.accept(t, m["id"], winner, m["generation"], m["id"])
            completed += 1
            assert not bracket.accept(t, m["id"], winner, m["generation"], m["id"])
    assert completed in (2 * count - 2, 2 * count - 1)
    assert all(
        losses == 2 for e, losses in t["losses"].items() if e not in (t["champion"], t["runner_up"])
    )
    assert t["losses"][t["runner_up"]] == 2
    assert len([m for m in t["matches"] if m["stage"] == "F"]) in (1, 2)
    assert set(t["placements"]) == set(entries)
    assert t["placements"][t["champion"]] == 1
    assert t["placements"][t["runner_up"]] == 2


@pytest.mark.parametrize("reset_winner", ["a", "b"])
def test_undefeated_finalist_requires_second_loss_to_be_eliminated(reset_winner):
    t = bracket.create(["a", "b"], 2026, "final", "test")
    first = next(m for m in t["matches"] if m["status"] == "ready")
    first.update(status="active", generation=1)
    bracket.accept(t, first["id"], "a", 1, "g1")
    final = next(m for m in t["matches"] if m["status"] == "ready")
    final.update(status="active", generation=1)
    bracket.accept(t, final["id"], "b", 1, "g2")
    assert t["status"] == "running" and t["champion"] is None
    assert t["losses"] == {"a": 1, "b": 1}
    reset = next(m for m in t["matches"] if m["status"] == "ready")
    assert reset["stage"] == "F" and reset["round"] == 2
    reset.update(status="active", generation=1)
    bracket.accept(t, reset["id"], reset_winner, 1, "g3")
    assert t["champion"] == reset_winner
    assert t["losses"][t["runner_up"]] == 2
    assert len(t["matches"]) == 3


def test_joint_placements_do_not_depend_on_completion_order():
    def finish(reverse):
        t = bracket.create([f"e{i}" for i in range(8)], 2026, "final", "test")
        while t["status"] != "completed":
            ready = [m for m in t["matches"] if m["status"] == "ready"]
            for m in reversed(ready) if reverse else ready:
                m.update(status="active", generation=1)
                bracket.accept(t, m["id"], m["entrants"][0], 1, m["id"])
        return t
    forward, backward = finish(False), finish(True)
    assert forward["placements"] == backward["placements"]
    assert sorted(forward["placements"].values()) == [1, 2, 3, 4, 5, 5, 7, 7]


def test_existing_snapshot_keeps_its_original_no_reset_policy():
    t = bracket.create(["a", "b"], 1, "final", "test")
    t.pop("grand_final_reset")
    t["algorithm"] = "python-mt19937-shuffle/seeded-dag-v1"
    for winner in ("a", "b"):
        m = next(m for m in t["matches"] if m["status"] == "ready")
        m.update(status="active", generation=1)
        bracket.accept(t, m["id"], winner, 1, m["id"])
    assert t["status"] == "completed" and len(t["matches"]) == 2


def test_stale_and_conflicting_results_rejected():
    t = bracket.create(["a", "b"], 1, "final", "test")
    m = t["matches"][0]
    m.update(status="active", generation=2)
    with pytest.raises(ValueError, match="Superseded"):
        bracket.accept(t, m["id"], "a", 1, "old")
    bracket.accept(t, m["id"], "a", 2, "new")
    with pytest.raises(ValueError, match="different result"):
        bracket.accept(t, m["id"], "b", 2, "conflict")


def test_colour_balance_minimizes_imbalance_and_is_reproducible():
    t = bracket.create(["a", "b"], 2026, "final", "test")
    t["colour_balance"] = {"a": 3, "b": -2}
    colours = bracket.assign_colours(t, t["matches"][0])
    assert colours == {"white": "b", "black": "a"}
    assert bracket.assign_colours(t, t["matches"][0]) == colours
