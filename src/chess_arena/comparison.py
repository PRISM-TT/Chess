"""Trusted local harness comparison; Stockfish API owns the game and rating."""

import asyncio
import contextlib
import json
import secrets
import time
from pathlib import Path

import httpx

from . import game
from .config import Clock
from .inference import inference_capabilities
from .runner import Session
from .store import token_hash, uid


def mirror(record, snapshot, now):
    """Publish only the practice service's accepted position and clock."""
    record.update(
        moves=snapshot["moves"], version=snapshot["position_version"],
        initial_fen=snapshot["initial_fen"], remaining=snapshot["clock"], anchor=now,
        status=snapshot["status"], result=snapshot["result"], reason=snapshot["reason"],
        practice={k: snapshot.get(k) for k in (
            "id", "colour", "opponent", "rating_update", "engine_pending"
        )},
    )
    if game.board_of(record).fen() != snapshot["fen"]:
        raise ValueError("Stockfish history and position disagree")
    return record


async def run_comparison(app, *, harness_path, stockfish_url, stockfish_token,
                         model_id, colour="white", level=10, seconds=600):
    arena, gateway, runner = app.state.arena, app.state.gateway, app.state.runner
    if arena.settings.mode != "development":
        raise ValueError("Local comparisons require development mode")
    team = arena.create_team(f"K2-Horizon · {Path(harness_path).name}")
    entry = arena.demo_entry(team["id"], model=model_id, harness="local")
    entry.update(local_path=str(Path(harness_path).resolve()), harness_config=json.loads(
        (Path(harness_path) / "submission.json").read_text()
    ).get("harness_config", {}))
    opponent = arena.demo_entry(arena.create_team(f"Stockfish · level {level}")["id"], model=model_id)
    record = game.new_game(
        entry["id"] if colour == "white" else opponent["id"],
        opponent["id"] if colour == "white" else entry["id"],
        Clock(white=seconds, black=seconds, increment=0), arena.now(), boot_id=arena.boot_id,
    )
    record.update(source="personal", phase="comparison", status="preparing", require_evidence=True)
    token = secrets.token_urlsafe(32)
    with arena.store.transaction() as tx:
        tx.put("entry", entry["id"], entry)
        tx.put("game", record["id"], record)
        tx.put("credential", token_hash(token), {
            "entry": entry["id"], "game": record["id"],
            "attempt": record["attempt_id"], "expires": time.time() + 86400,
        })
    harness = Session(arena, entry, token, runner.socket_dir)
    session_id = None
    read_task = None
    accepted = []
    report_dir = Path("reports")
    report_dir.mkdir(exist_ok=True)
    async with httpx.AsyncClient(base_url=stockfish_url, trust_env=False, timeout=10) as client:
        async def request(method, path, body=None, operator=False):
            response = await client.request(method, path, json=body, headers={
                "Authorization": f"Bearer {stockfish_token if operator else practice_token}"
            })
            response.raise_for_status()
            return response.json()

        practice_token = ""
        try:
            registration = await request("POST", "/v1/operator/teams", {
                "name": team["name"], "team_id": team["id"]
            }, operator=True)
            practice_token = registration["token"]
            await gateway.warm(entry)
            await harness.start()
            await harness.send({
                "type": "initialize", "protocol": "chess.v1", "game_id": record["id"],
                "attempt_id": record["attempt_id"], "entry_id": entry["id"], "colour": colour,
                "harness_config": entry["harness_config"], "limits": {
                    "message_bytes": arena.settings.message_bytes,
                    "output_tokens": None,
                    "context_tokens": entry["model"]["context_tokens"],
                    "invalid_limit": arena.settings.invalid_limit,
                }, "inference": inference_capabilities(entry["model"]),
            })
            ready, _ = await asyncio.wait_for(harness.read(), arena.settings.startup_seconds)
            if ready != {"type": "ready", "protocol": "chess.v1"}:
                raise ValueError("Harness handshake failed")
            snapshot = await request("POST", "/v1/sessions", {
                "request_id": uid("comparison"), "colour": colour, "level": level,
                "time_control": {"white": seconds, "black": seconds, "increment": 0},
                "agent": {"model": model_id, "harness": str(Path(harness_path).resolve())},
            })
            session_id = snapshot["id"]
            previous_version = None
            while True:
                with arena.store.transaction() as tx:
                    record = mirror(tx.get("game", record["id"]), snapshot, arena.now())
                    tx.put("game", record["id"], record)
                if snapshot["status"] != "running":
                    break
                if previous_version != record["version"]:
                    await harness.send(game.observe(record, arena.now()))
                    previous_version = record["version"]
                if read_task is None:
                    read_task = asyncio.create_task(harness.read())
                if read_task.done():
                    action, _ = read_task.result()
                    read_task = None
                    if (action.get("type") != "action"
                            or action.get("game_id") != record["id"]
                            or action.get("attempt_id") != record["attempt_id"]):
                        raise ValueError("Invalid harness action identity")
                    if action.get("position_version") != record["version"]:
                        await harness.send({"type": "action_response", "accepted": False,
                                            "reason": "stale_position", "action_id": action.get("action_id")})
                        await harness.send(game.observe(record, arena.now()))
                    else:
                        with arena.store.transaction() as tx:
                            evidence_error = arena.evidence_error(tx, record, entry["id"], action)
                        if evidence_error:
                            raise ValueError(evidence_error)
                        response = await request("POST", f"/v1/sessions/{session_id}/actions", {
                            "action_id": action["action_id"], "position_version": record["version"],
                            "action": action["action"],
                            **({"uci": action["uci"]} if action["action"] == "move" else {}),
                        })
                        if response["accepted"]:
                            accepted.append(action)
                            with arena.store.transaction() as tx:
                                tx.append("comparison_action_accepted", record["id"], action, entry["id"])
                        await harness.send({"type": "action_response", **{
                            k: v for k, v in response.items() if k != "session"
                        }})
                        snapshot = response["session"]
                        if not response["accepted"]:
                            await harness.send(game.observe(record, arena.now()))
                        continue
                await asyncio.sleep(0.1)
                snapshot = await request("GET", f"/v1/sessions/{session_id}")
            await harness.send({**game.observe(record, arena.now()), "type": "game_ended"})
            response = await client.get(f"/v1/sessions/{session_id}/pgn", headers={
                "Authorization": f"Bearer {practice_token}"
            })
            response.raise_for_status()
            (report_dir / f"{record['id']}.pgn").write_text(response.text)
            (report_dir / f"{record['id']}.json").write_text(json.dumps({
                "game_id": record["id"], "harness": str(harness_path), "model": model_id,
                "session": snapshot, "accepted_harness_actions": accepted,
            }, indent=2) + "\n")
            print(f"Comparison completed: {record['id']} {snapshot['result']} ({snapshot['reason']})", flush=True)
            return {"game_id": record["id"], "session": snapshot, "accepted_harness_actions": accepted}
        except BaseException as exc:
            if session_id:
                with contextlib.suppress(Exception):
                    await request("POST", f"/v1/operator/sessions/{session_id}/invalidate", operator=True)
            with arena.store.transaction() as tx:
                record = tx.get("game", record["id"])
                record.update(status="invalid", result=None, reason=f"comparison_failure:{type(exc).__name__}")
                tx.put("game", record["id"], record)
                tx.append("comparison_failed", record["id"], {"error": str(exc)})
            raise
        finally:
            if read_task:
                read_task.cancel()
                await asyncio.gather(read_task, return_exceptions=True)
            await gateway.cancel_game(record["id"], "comparison_closed")
            await harness.close()
            (report_dir / f"{record['id']}-harness.log").write_bytes(harness.logs)
