"""Run an isolated development bracket with copies of a trusted local harness.

The source is trusted organizer code, not arbitrary participant submissions.
This exercises the actual harness/inference protocol but does not prove Docker
isolation or adapter serving. A six-ply fixture is a smoke check, not full play.
"""

import argparse
import json
import os
import secrets
import time
from pathlib import Path

from fastapi.testclient import TestClient
from serve import config, gpu_devices

from chess_arena.api import create_app
from chess_arena.config import Clock, Settings


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--harness", required=True, type=Path)
    parser.add_argument("--teams", type=int, default=8)
    parser.add_argument("--seconds", type=float, default=180)
    parser.add_argument("--timeout", type=float, default=3600)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument(
        "--max-plies", type=int, default=6, help="6 for smoke; 0 for full-length games"
    )
    parser.add_argument(
        "--config", type=Path, help="Optional development config for local verification"
    )
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    if args.teams < 2:
        parser.error("At least two teams are required")
    harness = args.harness.resolve()
    harness_config = json.loads((harness / "submission.json").read_text()).get("harness_config", {})
    root = Path(os.environ.get("CHESS_ROOT", "/workspace/chess")).resolve()
    report = args.report or root / "reports" / f"harness-rehearsal-{time.time_ns()}.json"
    report = report.resolve()
    report.parent.mkdir(parents=True, exist_ok=True)
    if report.exists():
        raise ValueError("Choose a new report path; existing rehearsal evidence is retained")
    if args.config:
        settings = Settings.load(str(args.config))
    else:
        manifest = json.loads((root / "models/manifest.json").read_text())
        settings = Settings.model_validate(config(root, manifest, len(gpu_devices())))
    if settings.mode != "development":
        raise ValueError("Trusted local harnesses are restricted to development mode")
    database = report.with_suffix(".db")
    if database.exists():
        raise ValueError("Choose a fresh report/database path")
    settings.database_url = f"sqlite:///{database}"
    settings.max_plies = args.max_plies or None
    settings.main_clock = Clock(white=args.seconds, black=args.seconds)
    settings.armageddon_clock = Clock(white=args.seconds, black=args.seconds)
    token = secrets.token_urlsafe(32)
    app = create_app(settings, token)
    arena = app.state.arena
    models = list(settings.models)
    entries = []
    for index in range(args.teams):
        model_id = models[index % len(models)]
        team = arena.create_team(f"Trusted fixture {index + 1} / {model_id}")
        entry = arena.demo_entry(team["id"], model=model_id, harness="local")
        entry.update(
            local_path=str(harness),
            harness_config=harness_config
            | {
                "reasoning_controls": settings.models[model_id].backend == "llamacpp",
            },
        )
        with arena.store.transaction() as tx:
            tx.put("entry", entry["id"], entry)
        entries.append(entry["id"])
    tree = arena.create_tournament(entries, args.seed)
    headers = {"Authorization": "Bearer " + token}
    with TestClient(app) as client:
        response = client.post(f"/v1/operator/tournaments/{tree['id']}/run", headers=headers)
        response.raise_for_status()
        deadline = time.monotonic() + args.timeout
        while time.monotonic() < deadline:
            response = client.get("/v1/operator/state", headers=headers)
            response.raise_for_status()
            state = response.json()
            tournament = next(t for t in state["tournaments"] if t["id"] == tree["id"])
            if tournament["status"] == "completed":
                break
            if any(m["status"] == "held" for m in tournament["matches"]):
                raise RuntimeError("Rehearsal held: inspect its database before retrying")
            time.sleep(0.2)
        else:
            raise TimeoutError("Rehearsal exceeded its timeout; evidence remains in its database")
        response = client.get(f"/v1/operator/tournaments/{tree['id']}/export", headers=headers)
        response.raise_for_status()
        evidence = response.json()
        evidence["rehearsal"] = {
            "trusted_local_harness": str(harness),
            "container_isolation_tested": False,
            "adapters_tested": False,
            "max_plies": settings.max_plies,
            "full_length_games": settings.max_plies is None,
        }
        report.write_text(json.dumps(evidence, indent=2) + "\n")
        if any(
            losses != 2
            for entry, losses in tournament["losses"].items()
            if entry != tournament["champion"]
        ):
            raise AssertionError("Strict double-elimination invariant failed")
        if set(tournament["placements"]) != set(entries):
            raise AssertionError("Missing placements")
        print(
            json.dumps(
                {
                    "report": str(report),
                    "placements": tournament["placements"],
                    "games": len(evidence["games"]),
                    "inference_requests": len(evidence["inference"]),
                },
                indent=2,
            )
        )
        # A completed bracket can contain forfeits; do not count that as a clean model rehearsal.
        failures = [
            g
            for g in evidence["games"]
            if g["reason"] in ("invalid_attempt_limit", "timeout", "timeout_insufficient_material")
            or any(g["invalid"].values())
        ]
        failed_requests = [
            request for request in evidence["inference"] if request["status"] == "failed"
        ]
        if failures or failed_requests:
            raise RuntimeError(
                f"Rehearsal completed with {len(failures)} failed games and "
                f"{len(failed_requests)} failed inference requests; inspect {report}"
            )


if __name__ == "__main__":
    main()
