"""Reproducible static double elimination, structural byes, one grand final.

Slots reference seeds, winners or losers. A bye is resolved absence, never a
synthetic loss. All downstream results derive only from accepted predecessor
matches; the caller saves the entire transition in one transaction.
"""

import random


def seed_order(size):
    order = [1, 2]
    while len(order) < size:
        limit = len(order) * 2 + 1
        order = [value for item in order for value in (item, limit - item)]
    return [i - 1 for i in order]


def create(entries, seed, kind, policy):
    if len(entries) < 2 or len(set(entries)) != len(entries):
        raise ValueError("A tournament needs at least two distinct entries")
    shuffled = list(entries)
    random.Random(seed).shuffle(shuffled)
    size = 1 << (len(entries) - 1).bit_length()
    tree = {
        "seed": seed,
        "algorithm": "python-mt19937-shuffle/seeded-dag-v1",
        "input_order": list(entries),
        "entries": shuffled,
        "kind": kind,
        "policy": policy,
        "status": "running",
        "matches": [],
        "losses": dict.fromkeys(entries, 0),
        "colour_balance": dict.fromkeys(entries, 0),
        "champion": None,
        "runner_up": None,
    }

    def node(stage, round_no, slots):
        mid = f"{stage}{round_no}-{len(tree['matches']) + 1}"
        tree["matches"].append(
            {
                "id": mid,
                "stage": stage,
                "round": round_no,
                "slots": slots,
                "status": "waiting",
                "entrants": [],
                "winner": None,
                "loser": None,
                "generation": 0,
                "attempts": [],
                "game_id": None,
                "phase": "main",
                "colours": None,
                "lease": None,
                "accepted_result": None,
            }
        )
        return mid

    def ref(mid, result="winner"):
        return {"match": mid, "result": result}

    seeded = [{"entry": shuffled[i] if i < len(shuffled) else None} for i in seed_order(size)]
    winners = [node("W", 1, seeded[i : i + 2]) for i in range(0, size, 2)]
    if size == 2:
        node("F", 1, [ref(winners[0]), ref(winners[0], "loser")])
    else:
        lower = [
            node("L", 1, [ref(winners[i], "loser"), ref(winners[i + 1], "loser")])
            for i in range(0, len(winners), 2)
        ]
        wr, lr = 2, 2
        while len(winners) > 1:
            winners = [
                node("W", wr, [ref(winners[i]), ref(winners[i + 1])])
                for i in range(0, len(winners), 2)
            ]
            drops = list(reversed(winners)) if wr % 2 == 0 else winners
            lower = [
                node("L", lr, [ref(lower_id), ref(winner_id, "loser")])
                for lower_id, winner_id in zip(lower, drops, strict=True)
            ]
            if len(winners) > 1:
                lr += 1
                lower = [
                    node("L", lr, [ref(lower[i]), ref(lower[i + 1])])
                    for i in range(0, len(lower), 2)
                ]
            wr += 1
            lr += 1
        node("F", 1, [ref(winners[0]), ref(lower[0])])
    release(tree)
    return tree


def release(tree):
    changed = True
    while changed:
        changed = False
        indexed = {m["id"]: m for m in tree["matches"]}
        for match in tree["matches"]:
            if match["status"] != "waiting":
                continue
            entrants = []
            for slot in match["slots"]:
                if "entry" in slot:
                    entrants.append(slot["entry"])
                else:
                    source = indexed[slot["match"]]
                    if source["status"] not in ("completed", "bye"):
                        break
                    entrants.append(source[slot["result"]])
            else:
                match["entrants"] = [e for e in entrants if e]
                if len(match["entrants"]) < 2:
                    match.update(status="bye", winner=next(iter(match["entrants"]), None))
                    changed = True
                else:
                    match["status"] = "ready"


def assign_colours(tree, match):
    if match["colours"]:
        return match["colours"]
    a, b = match["entrants"]
    da, db = tree["colour_balance"][a], tree["colour_balance"][b]
    ab, ba = abs(da + 1) + abs(db - 1), abs(da - 1) + abs(db + 1)
    choose_ab = (
        ab < ba if ab != ba else bool(random.Random(f"{tree['seed']}:{match['id']}").getrandbits(1))
    )
    match["colours"] = {"white": a if choose_ab else b, "black": b if choose_ab else a}
    return match["colours"]


def accept(tree, match_id, winner, generation, result_id):
    match = next(m for m in tree["matches"] if m["id"] == match_id)
    if match["status"] == "completed":
        if match["accepted_result"] == result_id and match["winner"] == winner:
            return False
        raise ValueError("A different result has already been accepted")
    if match["generation"] != generation or match["status"] != "active":
        raise ValueError("Superseded worker completion")
    if winner not in match["entrants"]:
        raise ValueError("Winner must belong to match")
    loser = next(e for e in match["entrants"] if e != winner)
    match.update(
        status="completed", winner=winner, loser=loser, accepted_result=result_id, lease=None
    )
    tree["losses"][loser] += 1
    if match["stage"] == "F":
        tree.update(status="completed", champion=winner, runner_up=loser)
    release(tree)
    return True
