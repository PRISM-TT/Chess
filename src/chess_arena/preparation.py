"""Resumable organizer CSV intake; never starts an event tournament."""

import copy
import csv
import json
from datetime import datetime, timezone
from pathlib import Path

from .adapters import convert_adapter
from .intake import Intake, hash_file
from .remote import RemoteClient
from .store import uid
from .validation import candidate_identity, rehearse


async def prepare_submissions(arena, csv_path, builder_url, runtime_source=None, base_configs=None,
                              provenance_reviewer=None):
    if not builder_url:
        raise ValueError("Batch preparation requires the isolated builder VM Docker endpoint")
    intake = Intake(arena)
    remote = RemoteClient(arena.settings) if arena.settings.remote_inference else None
    results = []
    try:
        with Path(csv_path).open(newline="") as source:
            reader = csv.DictReader(source)
            if reader.fieldnames != ["team_id", "repository_url", "commit_sha"]:
                raise ValueError("CSV header must be team_id,repository_url,commit_sha")
            rows = list(reader)
        seen = set()
        for number, row in enumerate(rows, start=2):
            result = {"row": number, "team_id": row.get("team_id"), "status": "failed"}
            results.append(result)
            submission = None
            try:
                if None in row or any(not row.get(k) for k in reader.fieldnames):
                    raise ValueError("Incomplete CSV row")
                key = tuple(row[k] for k in reader.fieldnames)
                if key in seen:
                    raise ValueError("Duplicate CSV submission row")
                seen.add(key)
                with arena.store.transaction() as tx:
                    tx.get("team", row["team_id"])
                    matches = [s for s in tx.all("submission") if (
                        s["team_id"], s["repository"], s["source_commit"]) == key]
                submission = max(matches, key=lambda s: s["created_at"]) if matches else intake.capture(*key)
                if submission["state"] in ("capture_failed", "capturing"):
                    intake.cutoff()
                    submission = intake._capture_source(submission, None)
                result["submission_id"] = submission["id"]
                if submission["state"] == "valid":
                    with arena.store.transaction() as tx:
                        entry = tx.get("entry", submission["entry_id"])
                    if entry["config_digest"] != arena.settings.digest:
                        # Revalidate frozen artifacts under a new policy without changing any old entry.
                        previous_id = submission["id"]
                        submission = copy.deepcopy(submission)
                        submission.update(id=uid("submission"), state="built", previous_submission=previous_id,
                                          created_at=datetime.now(timezone.utc).isoformat())
                        submission.pop("entry_id", None)
                        submission.pop("validation_report", None)
                        result["submission_id"] = submission["id"]
                        with arena.store.transaction() as tx:
                            tx.put("submission", submission["id"], submission)
                    else:
                        intake.load_image(submission["id"])
                        if remote and submission.get("adapter"):
                            converted = submission["adapter"]["converted"]
                            if hash_file(converted["bundle"]) != converted["artifact_id"]:
                                raise ValueError("Frozen converted adapter changed")
                            await remote.upload(converted["artifact_id"], converted["bundle"])
                        result.update(status="valid", entry_id=entry["id"], reused=True)
                        continue
                if submission["state"] in ("build_failed", "building"):
                    submission["state"] = "captured"
                    with arena.store.transaction() as tx:
                        tx.put("submission", submission["id"], submission)
                if submission["state"] == "captured":
                    submission = intake.build(submission["id"], builder_url)
                if submission["state"] in ("validating", "validation_failed"):
                    submission["state"] = "built"
                if submission["state"] != "built":
                    raise ValueError("Submission is not ready for validation")
                intake.load_image(submission["id"])
                adapter = submission.get("adapter")
                if adapter and remote:
                    converted = adapter.get("converted")
                    model = arena.settings.models[submission["manifest"]["model_id"]]
                    if converted and (converted["manifest"]["runtime_version"] != model.runtime_version
                                      or converted["manifest"]["base_sha256"] != model.revision):
                        converted = None
                    if converted:
                        if hash_file(converted["bundle"]) != converted["artifact_id"]:
                            raise ValueError("Frozen converted adapter changed")
                    else:
                        if not runtime_source or not base_configs:
                            raise ValueError("Adapter conversion requires --runtime-source and --base-configs")
                        converted = convert_adapter(submission, arena.settings, runtime_source, base_configs)
                        adapter["converted"] = converted
                    await remote.upload(converted["artifact_id"], converted["bundle"])
                    adapter["remote_artifact"] = converted["artifact_id"]
                with arena.store.transaction() as tx:
                    tx.put("submission", submission["id"], submission)
                previous = submission.get("validation_report")
                checks = ("handshake", "inference", "legal_move", "correction", "pondering",
                          "cancellation", "suspension_resume", "shutdown")
                if (previous and previous.get("identity") == candidate_identity(submission, arena.settings)
                        and all(previous.get(k) is True for k in checks)):
                    report = previous
                    if provenance_reviewer:
                        report = report | {"provenance": True, "provenance_reviewer": provenance_reviewer}
                else:
                    report = await rehearse(submission, arena.settings, provenance_reviewer=provenance_reviewer)
                submission["validation_report"] = report
                with arena.store.transaction() as tx:
                    tx.put("submission", submission["id"], submission)
                result["validation"] = report
                if not all(report.get(k) is True for k in checks):
                    raise ValueError("Container validation failed; see the per-submission report")
                if not report.get("provenance"):
                    result.update(status="awaiting_provenance", reused=bool(previous))
                    continue
                entry = intake.freeze_validated(submission["id"], report)
                result.update(status="valid", entry_id=entry["id"])
            except Exception as exc:
                # Do not echo repository credentials or private backend responses.
                result["error"] = str(exc) if isinstance(exc, ValueError) else type(exc).__name__
                if submission:
                    result["submission_id"] = submission["id"]
        return {"results": results, "failed": sum(r["status"] == "failed" for r in results),
                "ready": sum(r["status"] == "valid" for r in results)}
    finally:
        if remote:
            await remote.close()


def write_report(path, report):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".partial")
    temporary.write_text(json.dumps(report, indent=2) + "\n")
    temporary.chmod(0o600)
    temporary.replace(path)
