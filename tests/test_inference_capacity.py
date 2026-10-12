import asyncio

from conftest import competition
from test_inference import request

from chess_arena.inference import Gateway


async def test_full_model_does_not_block_other_model_and_cancel_releases_slot(arena):
    arena.settings.models["dev-mock"].max_sequences = 1
    arena.settings.models["other"] = arena.settings.models["dev-mock"].model_copy(deep=True)
    arena.settings.active_sequences = 2
    _, _, tree, first = competition(arena, count=4)
    second_match = next(
        m
        for m in tree["matches"]
        if m["status"] == "ready" and m["id"] != first["game"]["match_id"]
    )
    second = arena.claim(tree["id"], second_match["id"], "second-worker")
    arena.start(second["game"]["id"], "second-worker")
    with arena.store.transaction() as tx:
        entry = tx.get("entry", second["game"]["black"])
        entry.update(model_id="other", model=arena.settings.models["other"].model_dump())
        tx.put("entry", entry["id"], entry)
    gate = asyncio.Event()
    started = []

    async def generate(trace):
        started.append((trace["id"], trace["model_id"]))
        await gate.wait()
        return "e2e4", {"prompt_tokens": 1, "completion_tokens": 1}, "stop"

    gateway = Gateway(arena)
    gateway.generate = generate
    ids = []
    # Queue two requests for a saturated model before a request for another GPU.
    for claim in (first, second):
        for colour in ("white", "black"):
            entry = claim["game"][colour]
            ids.append(gateway.submit(claim["credentials"][entry], request(claim["game"])))
    await gateway.start()
    try:
        for _ in range(200):
            if len(started) == 2:
                break
            await asyncio.sleep(0.005)
        assert sorted(model for _, model in started) == ["dev-mock", "other"]
        assert len(gateway.active) == 2
        await gateway.cancel(ids[0])
        for _ in range(200):
            if len(started) == 3:
                break
            await asyncio.sleep(0.005)
        assert len(started) == 3 and started[-1][1] == "dev-mock"
        assert len(gateway.active) == 2
    finally:
        await gateway.close()
    assert not gateway.active_models
