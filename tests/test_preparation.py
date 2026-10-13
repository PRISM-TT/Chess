import json
import subprocess

import pytest

from chess_arena.intake import Intake
from chess_arena.preparation import prepare_submissions


def repository(tmp_path, manifest):
    path = tmp_path / "repo"
    path.mkdir()
    (path / "Dockerfile").write_text("FROM approved-offline-base\n")
    (path / "submission.json").write_text(json.dumps(manifest))
    subprocess.run(["git", "init", str(path)], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(path), "add", "."], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(path), "-c", "user.name=Test", "-c", "user.email=test@example.test",
                    "commit", "-m", "fixture"], check=True, capture_output=True)
    commit = subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
    return path, commit


def test_intake_reads_manifest_from_exact_commit_not_working_tree(arena, tmp_path):
    team = arena.create_team("Captured team")
    path, commit = repository(tmp_path, {"model_id": "dev-mock", "adapter": None,
                                       "harness_config": {"marker": "committed"}})
    (path / "submission.json").write_text('{"model_id":"different"}')
    submission = Intake(arena).capture(team["id"], str(path), commit)
    assert submission["manifest"]["harness_config"] == {"marker": "committed"}
    assert submission["state"] == "captured"


async def test_batch_resumes_build_and_validation_without_starting_tournament(arena, tmp_path, monkeypatch):
    team = arena.create_team("Batch team")
    path, commit = repository(tmp_path, {"model_id": "dev-mock", "adapter": None})
    csv = tmp_path / "entries.csv"
    csv.write_text(f"team_id,repository_url,commit_sha\n{team['id']},{path},{commit}\nmissing,{path},{commit}\n")
    builds = []
    validations = []

    def build(self, sid, url):
        builds.append((sid, url))
        with self.arena.store.transaction() as tx:
            submission = tx.get("submission", sid)
            submission.update(state="built", image_digest="sha256:" + "1" * 64)
            tx.put("submission", sid, submission)
        return submission

    async def rehearse(submission, settings, **kwargs):
        from chess_arena.validation import candidate_identity

        validations.append(submission["id"])
        checks = ("handshake", "inference", "legal_move", "correction", "pondering",
                  "cancellation", "suspension_resume", "shutdown")
        return {"identity": candidate_identity(submission, settings), "execution": "docker",
                **dict.fromkeys(checks, True), "provenance": bool(kwargs.get("provenance_reviewer")),
                "provenance_reviewer": kwargs.get("provenance_reviewer")}

    monkeypatch.setattr(Intake, "build", build)
    monkeypatch.setattr(Intake, "load_image", lambda *args: {})
    monkeypatch.setattr("chess_arena.preparation.rehearse", rehearse)
    first = await prepare_submissions(arena, csv, "ssh://builder@isolated-vm")
    assert first["failed"] == 1 and first["results"][0]["status"] == "awaiting_provenance"
    second = await prepare_submissions(arena, csv, "ssh://builder@isolated-vm", provenance_reviewer="Organizer")
    assert second["ready"] == 1 and len(builds) == len(validations) == 1
    third = await prepare_submissions(arena, csv, "ssh://builder@isolated-vm")
    assert third["results"][0]["reused"] and len(builds) == len(validations) == 1
    old_entry = second["results"][0]["entry_id"]
    old_digest = arena.settings.digest
    arena.settings.message_bytes += 1
    changed = await prepare_submissions(arena, csv, "ssh://builder@isolated-vm", provenance_reviewer="Organizer")
    assert changed["ready"] == 1 and changed["results"][0]["entry_id"] != old_entry
    assert len(builds) == 1 and len(validations) == 2
    with arena.store.transaction() as tx:
        assert not tx.all("tournament")
        assert tx.get("entry", old_entry)["config_digest"] == old_digest


async def test_batch_requires_isolated_builder_and_exact_csv_header(arena, tmp_path):
    with pytest.raises(ValueError, match="isolated builder"):
        await prepare_submissions(arena, "missing.csv", None)
    csv = tmp_path / "invalid.csv"
    csv.write_text("repository_url\nhttps://example.test/repo\n")
    with pytest.raises(ValueError, match="CSV header"):
        await prepare_submissions(arena, csv, "ssh://builder@vm")
