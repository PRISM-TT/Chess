"""Organizer-only container rehearsal before an intake candidate becomes eligible.

Candidate entries exist only in an ephemeral database. A real handshake, model call,
move, correction, pondering request, cancellation and paired suspension are exercised.
This checks execution mechanics; source/engine provenance requires a human reviewer.
"""

import asyncio
import time

from . import bracket, game
from .inference import Gateway, Request
from .runner import ActiveGame, Runner, Session
from .service import Arena
from .store import Store, uid


def candidate_identity(submission, settings):
    return {
        "submission_id": submission["id"],
        "source_digest": submission["source_digest"],
        "image_digest": submission["image_digest"],
        "model_id": submission["manifest"]["model_id"],
        "adapter_digest": submission["adapter"]["digest"] if submission["adapter"] else None,
        "remote_artifact": submission["adapter"].get("remote_artifact") if submission["adapter"] else None,
        "config_digest": settings.digest,
    }


async def rehearse(
    submission,
    settings,
    adapter_serving_alias=None,
    provenance_reviewer=None,
    process_harness="docker",
):
    if submission["state"] != "built":
        raise ValueError("Build the captured submission before rehearsal")
    if process_harness != "docker" and settings.mode != "development":
        raise ValueError("Official candidate validation requires Docker")
    adapter = submission["adapter"]
    if adapter:
        if settings.remote_inference:
            if not adapter.get("remote_artifact"):
                raise ValueError("Convert and upload the candidate adapter before validation")
        elif not adapter_serving_alias:
            raise ValueError("Register the candidate adapter on its model worker before validation")
        else:
            adapter = adapter | {"served_name": adapter_serving_alias}
    report = {
        "identity": candidate_identity(submission, settings),
        "started_at": time.time(),
        "provenance": bool(provenance_reviewer),
        "provenance_reviewer": provenance_reviewer,
        "execution": process_harness,
        "checks": {},
    }
    store = Store("sqlite:///:memory:")
    arena = Arena(settings, store)
    gateway = Gateway(arena)
    runner = Runner(arena, gateway)
    active, task = None, None
    try:
        await gateway.start()
        await runner.start()
        teams = [arena.create_team(f"Internal validation {i}") for i in range(2)]
        entries = [
            {
                "id": uid("candidate"),
                "team_id": team["id"],
                "model_id": submission["manifest"]["model_id"],
                "model": settings.models[submission["manifest"]["model_id"]].model_dump(),
                "adapter": adapter,
                "image_digest": submission["image_digest"],
                "status": "valid",
                "harness": process_harness,
                "harness_config": submission["manifest"].get("harness_config", {}),
            }
            for team in teams
        ]
        # Private fixture DAG, never inserted into the event database or used for placement.
        tree = bracket.create([e["id"] for e in entries], 2026, "validation", settings.digest)
        tree.update(id=uid("validation"), frozen_entries=entries)
        with store.transaction() as tx:
            for entry in entries:
                tx.put("entry", entry["id"], entry)
            tx.put("tournament", tree["id"], tree)
        claim = arena.claim(tree["id"], tree["matches"][0]["id"], "validation-worker")
        gid = claim["game"]["id"]
        sessions = {
            e["id"]: Session(arena, e, claim["credentials"][e["id"]], runner.socket_dir, runner.socket_volume)
            for e in entries
        }
        active = ActiveGame(arena, gateway, claim, sessions)
        runner.running[gid] = active
        task = asyncio.create_task(active.run())

        async def until(predicate, timeout=30):
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                record = arena.get_game(gid)
                if predicate(record):
                    return record
                if record["status"] in ("ended", "invalid", "suspended"):
                    raise RuntimeError("Validation game stopped before the required check")
                if task.done():
                    raise RuntimeError("Harness exited during validation")
                arena.tick(skip={gid} if active.has_timely_action() else ())
                await asyncio.sleep(0.01)
            raise TimeoutError("Container rehearsal timed out")

        record = await until(lambda g: g["version"] >= 2)
        report.update(handshake=True, inference=True, legal_move=True)
        with store.transaction() as tx:
            traces = tx.all("inference")
        report["pondering"] = any(not t["to_move"] for t in traces)
        if not report["pondering"]:
            # Pondering is allowed, not mandatory harness behavior. Exercise the
            # authenticated off-turn gateway path independently when it is unused.
            async with active.lock:
                record = arena.get_game(gid)
                off_turn = record[
                    "black" if game.side(game.board_of(record)) == "white" else "white"
                ]
                request_id = gateway.submit(
                    claim["credentials"][off_turn],
                    Request(
                        game_id=gid,
                        attempt_id=record["attempt_id"],
                        position_version=record["version"],
                        messages=[
                            {"role": "user", "content": "Reply with one chess opening UCI move."}
                        ],
                        max_tokens=8,
                    ),
                )
                deadline = time.monotonic() + 30
                while time.monotonic() < deadline:
                    trace = gateway.read(claim["credentials"][off_turn], request_id)
                    if trace["status"] in ("completed", "failed", "cancelled"):
                        break
                    await asyncio.sleep(0.01)
                report["pondering"] = trace["status"] == "completed" and not trace["to_move"]
                if not report["pondering"]:
                    raise RuntimeError("Off-turn inference failed")
        async with active.lock:
            record = arena.get_game(gid)
            owner = record[game.side(game.board_of(record))]
            previous_version = record["version"]
            response = arena.action(
                gid,
                owner,
                {
                    "game_id": gid,
                    "attempt_id": record["attempt_id"],
                    "position_version": previous_version,
                    "action_id": "validation-invalid",
                    "action": "move",
                    "uci": "a1a1",
                },
            )
            if response["accepted"] or record["status"] != "running":
                raise RuntimeError("Correction fixture failed")
            await sessions[owner].send(
                {"type": "action_response", "action_id": "validation-invalid", **response}
            )
            await sessions[owner].send(game.observe(arena.get_game(gid), arena.now()))
        await until(lambda g: g["version"] > previous_version)
        report["correction"] = True

        # Cancel one pending request and verify the authenticated trace closes.
        request_id = None
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline and not request_id:
            with store.transaction() as tx:
                trace = next(
                    (t for t in tx.all("inference") if t["status"] in ("queued", "running")), None
                )
            if trace:
                request_id = trace["id"]
                await gateway.cancel(request_id, "validation_cancellation")
                with store.transaction() as tx:
                    report["cancellation"] = (
                        tx.get("inference", request_id)["status"] == "cancelled"
                    )
                await sessions[trace["entry"]].send(game.observe(arena.get_game(gid), arena.now()))
            else:
                await asyncio.sleep(0.005)
        if not request_id:
            raise RuntimeError("No cancellable request observed")
        await active.pause("validation_suspension")
        paused = arena.get_game(gid)
        await asyncio.sleep(0.1)
        later = arena.get_game(gid)
        if (
            paused["remaining"] != later["remaining"]
            or paused["moves"] != later["moves"]
            or gateway.active
        ):
            raise RuntimeError("Suspension did not stop clocks and inference")
        await active.resume()
        await until(lambda g: g["version"] > paused["version"])
        report["suspension_resume"] = True
        with store.transaction() as tx:
            record = tx.get("game", gid)
            game.finish(record, "1/2-1/2", "internal_validation_complete")
            tx.put("game", gid, record)
        await asyncio.wait_for(task, settings.shutdown_seconds + 5)
        report["shutdown"] = all(s.process.returncode == 0 for s in sessions.values())
        with store.transaction() as tx:
            report["checks"] = {
                "accepted_moves": len(record["moves"]),
                "requests": len(tx.all("inference")),
                "barriers": record["barrier"],
            }
    except Exception as exc:
        report["error"] = type(exc).__name__ + ": " + str(exc)
    finally:
        if task and not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        await runner.close()
        await gateway.close()
        store.close()
        report["completed_at"] = time.time()
    return report
