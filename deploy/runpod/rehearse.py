"""Run an isolated development bracket with copies of a trusted local harness.

The source is trusted organizer code, not arbitrary participant submissions.
This exercises the actual harness/inference protocol but does not prove Docker
isolation or adapter serving. A six-ply fixture is a smoke check, not full play.
"""

import argparse
import json
import logging
import os
import secrets
import time
from pathlib import Path

from fastapi.testclient import TestClient
from serve import config, gpu_devices

from chess_arena.api import create_app
from chess_arena.config import Clock, Settings
from chess_arena.diagnostics import rehearsal_diagnostics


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
    parser.add_argument("--candidate-index-only", action="store_true", help="Request ordered candidate indices even for singleton choices")
    parser.add_argument("--require-concurrent-matches", type=int, default=0, help="Fail if this many running games are never observed")
    parser.add_argument("--strict-participant-errors", action="store_true", help="Also fail on invalid outputs/actions and harness diagnostics; normal chess time losses are allowed")
    args = parser.parse_args()
    if args.require_concurrent_matches < 0:
        parser.error("Concurrent match requirement must be nonnegative")
    if args.teams < 2:
        parser.error("At least two teams are required")
    harness = args.harness.resolve()
    harness_config = json.loads((harness / "submission.json").read_text()).get("harness_config", {})
    root = Path(os.environ.get("CHESS_ROOT", "/workspace/chess")).resolve()
    report = args.report or root / "reports" / f"harness-rehearsal-{time.time_ns()}.json"
    report = report.resolve()
    report.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(filename=report.with_suffix(".errors.log"), level=logging.ERROR, format="%(asctime)s %(levelname)s %(name)s %(message)s")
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
                "candidate_index_only": args.candidate_index_only,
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
        failure = None
        peak_running_matches = 0
        deadline = time.monotonic() + args.timeout
        while time.monotonic() < deadline:
            response = client.get("/v1/operator/state", headers=headers)
            response.raise_for_status()
            state = response.json()
            tournament = next(t for t in state["tournaments"] if t["id"] == tree["id"])
            peak_running_matches = max(peak_running_matches, sum(g["status"] == "running" and g.get("tournament_id") == tree["id"] for g in state["games"]))
            if tournament["status"] == "completed":
                break
            if any(m["status"] == "held" for m in tournament["matches"]):
                failure = "Rehearsal held; inspect retained evidence"
                break
            if any(g["status"] == "suspended" for g in state["games"]):
                failure = "Rehearsal suspended after infrastructure failure; inspect retained evidence"
                break
            time.sleep(0.2)
        else:
            failure = "Rehearsal exceeded its timeout"
        if tournament["status"] == "completed":
            cleanup_deadline = time.monotonic() + 30
            while app.state.runner.running and time.monotonic() < cleanup_deadline:
                time.sleep(0.05)
            if app.state.runner.running:
                failure = "Harness cleanup exceeded its deadline"
        response = client.get(f"/v1/operator/tournaments/{tree['id']}/export", headers=headers)
        response.raise_for_status()
        evidence = response.json()
        evidence["rehearsal"] = {
            "trusted_local_harness": str(harness),
            "container_isolation_tested": False,
            "adapters_tested": False,
            "max_plies": settings.max_plies,
            "full_length_games": settings.max_plies is None,
            "peak_running_matches": peak_running_matches,
            "required_concurrent_matches": args.require_concurrent_matches,
            "diagnostics": rehearsal_diagnostics(evidence),
        }
        report.write_text(json.dumps(evidence, indent=2) + "\n")
        if failure:
            raise RuntimeError(f"{failure}: {report}")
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
                    "peak_running_matches": peak_running_matches,
                    "diagnostics": evidence["rehearsal"]["diagnostics"],
                },
                indent=2,
            )
        )
        diagnostics = evidence["rehearsal"]["diagnostics"]
        if peak_running_matches < args.require_concurrent_matches:
            raise RuntimeError(f"Required concurrency {args.require_concurrent_matches} was not exercised: {report}")
        if diagnostics["organizer_failures"] or diagnostics["invalid_games"] or diagnostics["harness_forfeits"]:
            raise RuntimeError(
                f"Rehearsal has organizer failures, invalid attempts or harness forfeits; inspect {report}"
            )
        if args.strict_participant_errors and any(diagnostics[key] for key in ("harness_diagnostics", "invalid_actions", "input_failures", "invalid_outputs")):
            raise RuntimeError(f"Strict participant-error check failed; inspect {report}")


if __name__ == "__main__":
    main()
