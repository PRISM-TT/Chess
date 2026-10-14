"""Create development-only Docker fixtures from passed intake execution reports."""

import argparse
import json
from pathlib import Path

from chess_arena.config import Settings
from chess_arena.service import Arena
from chess_arena.store import Store
from chess_arena.validation import candidate_identity


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--intake-report", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    settings = Settings.load(args.config)
    if settings.mode != "development":
        parser.error("Internal fixtures cannot be created in official mode")
    report = json.loads(args.intake_report.read_text())
    if report["failed"] or len(report["results"]) != 4:
        parser.error("Four successful intake execution reports are required")
    arena = Arena(settings, Store(settings.database_url))
    entries = []
    try:
        for row in report["results"]:
            with arena.store.transaction() as tx:
                submission = tx.get("submission", row["submission_id"])
            checks = ("handshake", "inference", "legal_move", "correction", "pondering",
                      "cancellation", "suspension_resume", "shutdown")
            validation = submission["validation_report"]
            if (validation["identity"] != candidate_identity(submission, settings)
                    or validation["execution"] != "docker" or not all(validation.get(k) for k in checks)):
                raise ValueError("Fixture report differs from the current frozen artifacts/configuration")
            entry = arena.demo_entry(submission["team_id"], model=submission["manifest"]["model_id"], harness="docker")
            entry.update(image_digest=submission["image_digest"], source_commit=submission["source_commit"],
                         source_digest=submission["source_digest"], submission_id=submission["id"],
                         adapter=submission.get("adapter"),
                         harness_config=submission["manifest"].get("harness_config", {}),
                         validation_report=validation)
            with arena.store.transaction() as tx:
                tx.put("entry", entry["id"], entry)
                tx.append("development_fixture_created", entry["id"], {"submission_id": submission["id"]}, "rehearsal")
            entries.append(entry["id"])
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(entries, indent=2) + "\n")
        print(f"Four development-only fixture entries written to {args.output}")
    finally:
        arena.store.close()


if __name__ == "__main__":
    main()
