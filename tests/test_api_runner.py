import time

from fastapi.testclient import TestClient

from chess_arena.api import create_app
from chess_arena.config import Clock, Settings
from chess_arena.runner import docker_command

AUTH = {"Authorization": "Bearer operator-test"}


def test_auth_private_reports_body_limits_and_official_gate(tmp_path):
    settings = Settings(database_url=f"sqlite:///{tmp_path}/api.db")
    app = create_app(settings, "operator-test", start_workers=False)
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/v1/operator/state").status_code == 403
        assert (
            client.post("/v1/operator/teams", headers=AUTH, content=b"x" * 70000).status_code == 413
        )
        team = client.post("/v1/operator/teams", headers=AUTH, json={"name": "a"}).json()
        other = client.post("/v1/operator/teams", headers=AUTH, json={"name": "b"}).json()
        private = {"Authorization": f"Bearer {team['token']}"}
        assert client.get("/v1/operator/state", headers=private).status_code == 403
        assert client.get("/v1/teams/me/report", headers=private).json()["team_id"] == team["id"]
        entries = [
            client.post(
                "/v1/operator/demo-entries", headers=AUTH, json={"team_id": t["id"]}
            ).json()["id"]
            for t in (team, other)
        ]
        assert (
            client.post(
                "/v1/operator/tournaments",
                headers=AUTH,
                json={"entries": entries, "seed": 1, "official": True},
            ).status_code
            == 409
        )
        assert client.get("/v1/practice/profiles", headers=private).status_code == 404
        rotated = client.post(f"/v1/operator/teams/{team['id']}/rotate", headers=AUTH).json()
        assert client.get("/v1/teams/me/report", headers=private).status_code == 403
        assert (
            client.get(
                "/v1/teams/me/report", headers={"Authorization": f"Bearer {rotated['token']}"}
            ).status_code
            == 200
        )


def test_complete_evaluator_with_three_entries_and_armageddon(tmp_path):
    settings = Settings(
        database_url=f"sqlite:///{tmp_path}/run.db",
        max_plies=6,
        main_clock=Clock(white=20, black=20),
        armageddon_clock=Clock(white=15, black=10),
    )
    app = create_app(settings, "operator-test")
    with TestClient(app) as client:
        entries = []
        for i in range(3):
            team = client.post(
                "/v1/operator/teams", headers=AUTH, json={"name": f"Rehearsal {i}"}
            ).json()
            entries.append(
                client.post(
                    "/v1/operator/demo-entries", headers=AUTH, json={"team_id": team["id"]}
                ).json()["id"]
            )
        tree = client.post(
            "/v1/operator/tournaments", headers=AUTH, json={"entries": entries, "seed": 2026}
        ).json()
        assert (
            client.post(f"/v1/operator/tournaments/{tree['id']}/run", headers=AUTH).status_code
            == 200
        )
        deadline = time.monotonic() + 120
        while time.monotonic() < deadline:
            state = client.get("/v1/operator/state", headers=AUTH).json()
            tree = state["tournaments"][0]
            if tree["status"] == "completed":
                break
            if any(m["status"] == "held" for m in tree["matches"]):
                raise AssertionError(state)
            time.sleep(0.05)
        assert tree["status"] == "completed", state
        matches = len([m for m in tree["matches"] if m["status"] == "completed"])
        assert matches in (4, 5)
        reset = next((m for m in tree["matches"] if m["stage"] == "F" and m["round"] == 2), None)
        assert len(state["games"]) == 2 * matches - int(
            bool(reset and reset.get("replay_phase") == "armageddon")
        )
        assert all(g["status"] == "ended" and g["result"] == "1/2-1/2" for g in state["games"])
        assert state["inference"]["completed"] >= 6 * len(state["games"])
        assert sum(tree["losses"].values()) == matches
        assert tree["losses"][tree["runner_up"]] == 2
        assert sorted(tree["placements"].values()) == [1, 2, 3]
        if reset:
            final = next(m for m in tree["matches"] if m["stage"] == "F" and m["round"] == 1)
            deciding_game = next(g for g in state["games"] if g["id"] == final["accepted_result"])
            assert reset["colours"] == {
                "white": deciding_game["black"],
                "black": deciding_game["white"],
            }
        gid = state["games"][0]["id"]
        assert "[Event " in client.get(f"/v1/operator/games/{gid}/pgn", headers=AUTH).text


def test_docker_boundary_blocks_network_and_host_privileges():
    command = docker_command(
        "sha256:" + "a" * 64, "harness-test", "/tmp/socket-only", "scoped-test", Settings()
    )
    assert "--network=none" in command and "--read-only" in command
    assert "--cap-drop=ALL" in command and "--security-opt=no-new-privileges:true" in command
    assert "--user=65532:65532" in command and "--ipc=none" in command
    assert not any(
        "docker.sock" in x or "--gpus" in x or "--privileged" in x or "--network=host" in x
        for x in command
    )
    assert command[-1] == "sha256:" + "a" * 64


def test_gateway_socket_exposes_only_inference(arena):
    from chess_arena.api import gateway_app
    from chess_arena.inference import Gateway

    app = gateway_app(arena, Gateway(arena))
    paths = {route.path for route in app.routes}
    assert paths == {"/v1/inference", "/v1/inference/{request_id}"}


def test_mac_socket_volume_keeps_harness_network_isolation():
    command = docker_command(
        "sha256:" + "a" * 64, "harness-test", "volume:chess-socket-test", "scoped-test", Settings()
    )
    assert "type=volume,src=chess-socket-test,dst=/run/inference,readonly" in command
    assert "--network=none" in command
    assert not any("docker.sock" in arg or "host.docker.internal" in arg for arg in command)
