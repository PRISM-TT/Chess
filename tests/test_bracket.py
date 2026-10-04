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
    assert completed == 2 * count - 2
    assert all(
        losses == 2 for e, losses in t["losses"].items() if e not in (t["champion"], t["runner_up"])
    )
    assert t["losses"][t["runner_up"]] in (1, 2)
    assert len([m for m in t["matches"] if m["stage"] == "F"]) == 1


def test_undefeated_finalist_can_be_runner_up_with_one_loss():
    t = bracket.create(["a", "b"], 2026, "final", "test")
    first = next(m for m in t["matches"] if m["status"] == "ready")
    first.update(status="active", generation=1)
    bracket.accept(t, first["id"], "a", 1, "g1")
    final = next(m for m in t["matches"] if m["status"] == "ready")
    final.update(status="active", generation=1)
    bracket.accept(t, final["id"], "b", 1, "g2")
    assert t["champion"] == "b" and t["runner_up"] == "a"
    assert t["losses"]["a"] == 1 and len(t["matches"]) == 2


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
