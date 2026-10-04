"""Organizer development check against a running arena; creates a private fixture event."""

import argparse
import json
import time
from pathlib import Path

import httpx

parser = argparse.ArgumentParser()
parser.add_argument("--url", default="http://127.0.0.1:8000")
parser.add_argument("--model", default="dev-mock")
parser.add_argument("--teams", type=int, default=2)
parser.add_argument("--timeout", type=float, default=120)
parser.add_argument("--report", default="reports/tournament-rehearsal.json")
args = parser.parse_args()
with httpx.Client(
    base_url=args.url,
    headers={"Authorization": "Bearer " + Path("data/operator-token").read_text().strip()},
    timeout=20,
    trust_env=False,
) as client:
    state = client.get("/v1/operator/state").json()
    if state["release"]["mode"] != "development":
        raise SystemExit("Rehearsal only runs against a development arena")
    entries = []
    for number in range(args.teams):
        response = client.post(
            "/v1/operator/teams", json={"name": f"Engine rehearsal {number + 1}"}
        )
        response.raise_for_status()
        response = client.post(
            "/v1/operator/demo-entries",
            json={"team_id": response.json()["id"], "model_id": args.model},
        )
        response.raise_for_status()
        entries.append(response.json()["id"])
    response = client.post("/v1/operator/tournaments", json={"entries": entries, "seed": 2026})
    response.raise_for_status()
    tournament_id = response.json()["id"]
    response = client.post(f"/v1/operator/tournaments/{tournament_id}/run")
    response.raise_for_status()
    deadline = time.monotonic() + args.timeout
    while time.monotonic() < deadline:
        state = client.get("/v1/operator/state").json()
        tournament = next(t for t in state["tournaments"] if t["id"] == tournament_id)
        if tournament["status"] == "completed":
            break
        if any(m["status"] == "held" for m in tournament["matches"]):
            raise RuntimeError("Rehearsal attempt held; inspect the operator console")
        time.sleep(0.2)
    else:
        raise TimeoutError("Tournament did not complete before the rehearsal timeout")
    response = client.get(f"/v1/operator/tournaments/{tournament_id}/export")
    response.raise_for_status()
    report = response.json()
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {
                "tournament": tournament_id,
                "champion": tournament["champion"],
                "report": str(Path(args.report).resolve()),
            },
            indent=2,
        )
    )
