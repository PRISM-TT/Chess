import asyncio
import subprocess
import time

from fastapi.testclient import TestClient

from chess_arena.api import create_app
from chess_arena.config import Clock, Settings

AUTH = {"Authorization": "Bearer operator-test"}


def start_match(client):
    entries = []
    for name in ("Barrier A", "Barrier B"):
        team = client.post("/v1/operator/teams", headers=AUTH, json={"name": name}).json()
        entries.append(
            client.post(
                "/v1/operator/demo-entries", headers=AUTH, json={"team_id": team["id"]}
            ).json()["id"]
        )
    tree = client.post(
        "/v1/operator/tournaments", headers=AUTH, json={"entries": entries, "seed": 2026}
    ).json()
    client.post(f"/v1/operator/tournaments/{tree['id']}/run", headers=AUTH)
    return tree["id"]


def wait_game(client, predicate, timeout=5):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        state = client.get("/v1/operator/state", headers=AUTH).json()
        for record in state["games"]:
            if predicate(record):
                return record, state
        time.sleep(0.02)
    raise AssertionError(state)


def test_suspension_stops_actual_processes_and_both_clocks_then_resumes(tmp_path):
    settings = Settings(
        database_url=f"sqlite:///{tmp_path}/barrier.db", main_clock=Clock(white=20, black=20)
    )
    app = create_app(settings, "operator-test")
    original = app.state.gateway.generate

    async def slow(trace):
        await asyncio.sleep(0.15)
        return await original(trace)

    app.state.gateway.generate = slow
    with TestClient(app) as client:
        start_match(client)
        record, _ = wait_game(client, lambda g: g["status"] == "running" and len(g["moves"]) >= 1)
        gid = record["id"]
        response = client.post(
            f"/v1/operator/games/{gid}/suspend", headers=AUTH, json={"reason": "Rehearsal pause"}
        )
        assert response.json()["status"] == "suspended"
        active = app.state.runner.running[gid]
        for session in active.sessions.values():
            status = subprocess.check_output(
                ["ps", "-o", "state=", "-p", str(session.process.pid)], text=True
            )
            assert "T" in status
        first, _ = wait_game(client, lambda g: g["id"] == gid)
        duplicate = client.post(
            f"/v1/operator/games/{gid}/suspend", headers=AUTH, json={"reason": "Duplicate pause"}
        )
        assert duplicate.status_code == 200 and duplicate.json()["status"] == "suspended"
        unchanged = app.state.arena.get_game(gid)
        assert unchanged["barrier"] == 1 and len(unchanged["suspensions"]) == 1
        assert all(session.process.returncode is None for session in active.sessions.values())
        time.sleep(0.2)
        second, state = wait_game(client, lambda g: g["id"] == gid)
        assert first["clock"] == second["clock"] and first["moves"] == second["moves"]
        assert state["inference"]["running"] == 0
        assert client.post(f"/v1/operator/games/{gid}/resume", headers=AUTH).status_code == 200
        resumed, _ = wait_game(
            client, lambda g: g["id"] == gid and len(g["moves"]) > len(first["moves"])
        )
        assert resumed["barrier"] == 1


def test_organizer_inference_failure_suspends_instead_of_forfeiting(tmp_path):
    app = create_app(Settings(database_url=f"sqlite:///{tmp_path}/outage.db"), "operator-test")

    async def unavailable(_):
        await asyncio.sleep(0.02)
        raise RuntimeError("Serving worker unavailable")

    app.state.gateway.generate = unavailable
    with TestClient(app) as client:
        start_match(client)
        record, state = wait_game(client, lambda g: g["status"] == "suspended")
        assert record["result"] is None
        assert not any(state["tournaments"][0]["losses"].values())
        assert (
            app.state.arena.get_game(record["id"])["suspensions"][-1]["reason"]
            == "organizer_inference_failure"
        )


def test_stalled_warm_up_holds_match_and_releases_worker(tmp_path):
    settings = Settings(database_url=f"sqlite:///{tmp_path}/warm.db", startup_seconds=0.05)
    app = create_app(settings, "operator-test")

    async def stalled(_):
        await asyncio.Event().wait()

    app.state.gateway._warm = stalled
    with TestClient(app) as client:
        start_match(client)
        record, state = wait_game(client, lambda g: g["status"] == "invalid")
        assert record["reason"] == "runner_infrastructure:TimeoutError"
        tree = state["tournaments"][0]
        match = next(m for m in tree["matches"] if m["game_id"] == record["id"])
        assert match["status"] == "held" and match["lease"] is None
        assert not any(tree["losses"].values())
