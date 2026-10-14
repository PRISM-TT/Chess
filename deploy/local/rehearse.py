"""Four frozen Docker entries in a fresh private bracket, with RunPod telemetry."""

import argparse
import copy
import json
import os
import secrets
import time
from pathlib import Path

import httpx
from fastapi.testclient import TestClient

from chess_arena.api import create_app
from chess_arena.config import Clock, Settings
from chess_arena.diagnostics import rehearsal_diagnostics
from chess_arena.preparation import write_report
from chess_arena.store import Store


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--entries", required=True, type=Path, help="JSON list of four validated Docker entry IDs")
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--seconds", type=float, default=180)
    parser.add_argument("--max-plies", type=int, default=6, help="0 for full-length capacity rehearsal")
    parser.add_argument("--timeout", type=float, default=14400)
    parser.add_argument("--require-largest-model", help="Require four copies of this approved model")
    args = parser.parse_args()
    settings = Settings.load(args.config)
    if settings.mode != "development" or not settings.remote_inference:
        parser.error("Use a development config with dedicated remote inference")
    ids = json.loads(args.entries.read_text())
    if len(ids) != 4 or len(set(ids)) != 4:
        parser.error("Supply exactly four distinct validated Docker entries")
    source = Store(settings.database_url)
    try:
        with source.transaction() as tx:
            entries = [copy.deepcopy(tx.get("entry", entry_id)) for entry_id in ids]
    finally:
        source.close()
    if any(e["harness"] != "docker" or e["status"] != "valid" for e in entries):
        parser.error("Every entry must have passed Docker validation")
    if args.require_largest_model and any(e["model_id"] != args.require_largest_model for e in entries):
        parser.error("Largest-model rehearsal needs four entries using the specified model")
    report_path = args.report.resolve()
    database = report_path.with_suffix(".db")
    if report_path.exists() or database.exists():
        parser.error("Choose a fresh report/database path")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    settings.database_url = f"sqlite:///{database}"
    settings.max_plies = args.max_plies or None
    settings.main_clock = settings.armageddon_clock = Clock(white=args.seconds, black=args.seconds)
    token = secrets.token_urlsafe(32)
    app = create_app(settings, token)
    arena = app.state.arena
    for index, entry in enumerate(entries):
        team = arena.create_team(entry.get("harness_config", {}).get("team_name") or f"Private capacity fixture {index + 1}")
        entry.update(team_id=team["id"], config_digest=settings.digest, development=True)
        with arena.store.transaction() as tx:
            tx.put("entry", entry["id"], entry)
    tree = arena.create_tournament(ids, 2026)
    headers = {"Authorization": f"Bearer {token}"}
    remote_config = settings.remote_inference
    remote_token = os.environ[remote_config.token_env]
    telemetry = []
    peak_matches = peak_workers = 0
    failure = None
    evidence = {}
    with httpx.Client(base_url=remote_config.manager_url, headers={"Authorization": f"Bearer {remote_token}"},
                      timeout=10, trust_env=False) as manager, TestClient(app) as client:
        client.post(f"/v1/operator/tournaments/{tree['id']}/run", headers=headers).raise_for_status()
        deadline = time.monotonic() + args.timeout
        next_sample = 0
        while time.monotonic() < deadline:
            state = client.get("/v1/operator/state", headers=headers).json()
            tournament = next(t for t in state["tournaments"] if t["id"] == tree["id"])
            peak_matches = max(peak_matches, sum(g["status"] == "running" for g in state["games"]))
            try:
                status = manager.get("/v1/status")
                status.raise_for_status()
                peak_workers = max(peak_workers, status.json()["active_workers"])
                if time.monotonic() >= next_sample:
                    response = manager.get("/v1/telemetry")
                    response.raise_for_status()
                    telemetry.append(response.json())
                    next_sample = time.monotonic() + 1
            except httpx.HTTPError as exc:
                failure = "RunPod monitoring unavailable: " + type(exc).__name__
                break
            if any(m["status"] == "held" for m in tournament["matches"]):
                failure = "Infrastructure attempt held"
                break
            if any(g["status"] == "suspended" for g in state["games"]):
                failure = "Unexpected game suspension; operator recovery required"
                break
            if tournament["status"] == "completed":
                break
            time.sleep(0.1)
        else:
            failure = "Rehearsal timeout"
        response = client.get(f"/v1/operator/tournaments/{tree['id']}/export", headers=headers)
        response.raise_for_status()
        evidence = response.json()
    diagnostics = rehearsal_diagnostics(evidence)
    passed = (failure is None and peak_matches >= 2 and peak_workers >= 4
              and not diagnostics["invalid_games"] and not diagnostics["organizer_failures"]
              and not diagnostics["invalid_actions"] and not diagnostics["harness_diagnostics"])
    report = {"passed": passed, "error": failure, "peak_running_matches": peak_matches,
              "peak_resident_workers": peak_workers, "largest_model": args.require_largest_model,
              "full_length": args.max_plies == 0, "profile_digest": remote_config.profile_digest,
              "telemetry": telemetry, "diagnostics": diagnostics, "evidence": evidence}
    write_report(report_path, report)
    print(json.dumps({k: report[k] for k in ("passed", "error", "peak_running_matches", "peak_resident_workers")}))
    raise SystemExit(0 if passed else 1)


if __name__ == "__main__":
    main()
