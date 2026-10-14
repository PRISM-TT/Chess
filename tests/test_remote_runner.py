import asyncio

import httpx
import pytest
from test_dedicated_manager import TOKEN, fixture

from chess_arena.config import Clock, RemoteInference, Settings
from chess_arena.inference import Gateway
from chess_arena.runner import Runner, Session
from chess_arena.runpod_manager import create_manager_app
from chess_arena.service import Arena
from chess_arena.store import Store


async def test_actual_harnesses_play_two_matches_and_remote_pairs_pause_and_reset(tmp_path, monkeypatch):
    config, driver, _ = fixture(tmp_path)
    driver.delay = 0.02
    app = create_manager_app(config, TOKEN, driver)
    monkeypatch.setenv("CHESS_RUNPOD_TOKEN", TOKEN)
    settings = Settings(models=config.models, database_url=f"sqlite:///{tmp_path}/arena.db",
                        main_clock=Clock(white=30, black=30), max_plies=6,
                        remote_inference=RemoteInference(profile_digest=config.profile_digest))
    arena = Arena(settings, Store(settings.database_url))
    gateway = Gateway(arena)
    await gateway.remote.client.aclose()
    gateway.remote.client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
        base_url="http://manager", headers={"Authorization": f"Bearer {TOKEN}"})
    runner = Runner(arena, gateway)
    entries = [arena.demo_entry(arena.create_team(f"Fixture {i}")["id"], model="gemma") for i in range(4)]
    tree = arena.create_tournament([e["id"] for e in entries], 2026)
    paused = False
    peak_workers = 0
    try:
        await gateway.start()
        await runner.start()
        runner.run_tournament(tree["id"])
        async with asyncio.timeout(15):
            while True:
                peak_workers = max(peak_workers, len(app.state.manager.workers))
                arena.tick(skip={gid for gid, active in runner.running.items() if active.has_timely_action()})
                if not paused:
                    active = next((a for gid, a in runner.running.items()
                        if arena.get_game(gid)["status"] == "running" and arena.get_game(gid)["version"] >= 1), None)
                    if active:
                        pair = gateway.remote.games[active.game_id]
                        await active.pause("test-remote-barrier")
                        assert set(pair["workers"].values()).issubset(driver.paused)
                        before = arena.get_game(active.game_id)
                        await asyncio.sleep(0.05)
                        assert before["remaining"] == arena.get_game(active.game_id)["remaining"]
                        await active.resume()
                        assert not set(pair["workers"].values()) & driver.paused
                        paused = True
                with arena.store.transaction() as tx:
                    current = tx.get("tournament", tree["id"])
                if current["status"] == "completed":
                    break
                if any(m["status"] == "held" for m in current["matches"]):
                    pytest.fail("Remote runner held a game unexpectedly")
                await asyncio.sleep(0.01)
        assert peak_workers == 4 and paused
        with arena.store.transaction() as tx:
            games = tx.all("game")
            assert all(g["status"] == "ended" for g in games)
            assert all(not any(g["invalid"].values()) for g in games)
            assert all(t["status"] != "failed" for t in tx.all("inference"))
        handles = [w.handle for w in driver.started]
        assert len(handles) == 2 * len(games) and len(set(handles)) == len(handles)
    finally:
        await runner.close()
        await gateway.close()
        await app.state.manager.close()
        arena.store.close()
    assert not driver.live


async def test_shutdown_during_result_cleanup_still_releases_both_workers(tmp_path, monkeypatch):
    config, driver, _ = fixture(tmp_path)
    app = create_manager_app(config, TOKEN, driver)
    monkeypatch.setenv("CHESS_RUNPOD_TOKEN", TOKEN)
    settings = Settings(models=config.models, database_url=f"sqlite:///{tmp_path}/arena.db",
                        main_clock=Clock(white=30, black=30), max_plies=2,
                        remote_inference=RemoteInference(profile_digest=config.profile_digest))
    arena = Arena(settings, Store(settings.database_url))
    gateway = Gateway(arena)
    await gateway.remote.client.aclose()
    gateway.remote.client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
        base_url="http://manager", headers={"Authorization": f"Bearer {TOKEN}"})
    runner = Runner(arena, gateway)
    entered, release = asyncio.Event(), asyncio.Event()
    original_close = Session.close

    async def delayed_close(session):
        entered.set()
        await release.wait()
        await original_close(session)

    monkeypatch.setattr(Session, "close", delayed_close)
    entries = [arena.demo_entry(arena.create_team(f"Player {i}")["id"], model="gemma") for i in range(2)]
    tree = arena.create_tournament([e["id"] for e in entries], 2026)
    try:
        await gateway.start()
        await runner.start()
        runner.run_tournament(tree["id"])
        await asyncio.wait_for(entered.wait(), 10)
        closing = asyncio.create_task(runner.close())
        await asyncio.sleep(0.05)
        release.set()
        await asyncio.wait_for(closing, 10)
        assert not driver.live and not app.state.manager.workers
        with arena.store.transaction() as tx:
            assert all(g.get("harness_diagnostics") for g in tx.all("game"))
    finally:
        release.set()
        await runner.close()
        await gateway.close()
        await app.state.manager.close()
        arena.store.close()
