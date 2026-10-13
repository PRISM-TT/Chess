"""Organizer commands: serve, capture/build/validate entries, rehearsal and release audit."""

import argparse
import asyncio
import json
import os
import secrets
import shlex
import subprocess
import sys
from pathlib import Path

import httpx
import uvicorn

from .config import Settings
from .intake import Intake
from .service import Arena
from .store import Store


def operator_secret():
    if os.environ.get("CHESS_OPERATOR_TOKEN"):
        return os.environ["CHESS_OPERATOR_TOKEN"]
    path = Path("data/operator-token")
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w") as output:
            output.write(secrets.token_urlsafe(32))
    path.chmod(0o600)
    return path.read_text().strip()


def main():
    parser = argparse.ArgumentParser(prog="chess-arena")
    parser.add_argument("--config", default=os.environ.get("CHESS_CONFIG"))
    commands = parser.add_subparsers(dest="command", required=True)
    serve = commands.add_parser("serve")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    compare = commands.add_parser("compare", help="Show a local harness vs Stockfish API game")
    compare.add_argument("--harness", required=True)
    compare.add_argument("--stockfish-url", default="http://127.0.0.1:8003")
    compare.add_argument("--stockfish-token-file", required=True)
    compare.add_argument("--model", default="horizon-dev")
    compare.add_argument("--colour", choices=["white", "black"], default="white")
    compare.add_argument("--level", type=int, choices=range(1, 11), default=10)
    compare.add_argument("--seconds", type=float, default=600)
    compare.add_argument("--host", default="127.0.0.1")
    compare.add_argument("--port", type=int, default=8000)
    compare.add_argument("--batch", action="store_true", help="Self-play followed by paired Stockfish levels 3, 5, 7")
    commands.add_parser("token", help="Print this local deployment's operator credential")
    commands.add_parser("check-release")
    commands.add_parser("write-dev-config")
    demo = commands.add_parser("demo", help="Create organizer rehearsal entries and a tournament")
    demo.add_argument("--url", default="http://127.0.0.1:8000")
    demo.add_argument("--teams", type=int, default=4)
    demo.add_argument("--seed", type=int, default=2026)
    demo.add_argument("--model", default="dev-mock")
    demo.add_argument("--run", action="store_true")
    capture = commands.add_parser("capture")
    capture.add_argument("--team", required=True)
    capture.add_argument("--repository", required=True)
    capture.add_argument("--commit", required=True)
    capture.add_argument("--manifest", required=True)
    build = commands.add_parser("build")
    build.add_argument("submission")
    build.add_argument("--builder-url")
    load = commands.add_parser(
        "load-image", help="Load the captured builder image onto this evaluation host"
    )
    load.add_argument("submission")
    prepare = commands.add_parser("prepare", help="Capture, build and validate CSV entries without starting a tournament")
    prepare.add_argument("--csv", required=True)
    prepare.add_argument("--builder-url", required=True)
    prepare.add_argument("--runtime-source")
    prepare.add_argument("--base-configs")
    prepare.add_argument("--provenance-reviewed-by")
    prepare.add_argument("--report", required=True)
    validate = commands.add_parser(
        "record-validation", help="Record a trusted organizer validation report"
    )
    validate.add_argument("submission")
    validate.add_argument("--report", required=True)
    validate.add_argument("--adapter-serving-alias")
    rehearsal = commands.add_parser(
        "validate", help="Run a captured Docker candidate through organizer protocol checks"
    )
    rehearsal.add_argument("submission")
    rehearsal.add_argument("--output", required=True)
    rehearsal.add_argument("--adapter-serving-alias")
    rehearsal.add_argument("--provenance-reviewed-by")
    worker = commands.add_parser(
        "model-worker", help="Launch one pinned INT4 model/adapter serving group"
    )
    worker.add_argument("model_id")
    worker.add_argument("--print-command", action="store_true")
    worker.add_argument(
        "--candidate-adapter", action="append", default=[], metavar="SUBMISSION=ALIAS"
    )
    gguf_worker = commands.add_parser("gguf-worker", help="Launch a verified GGUF development worker")
    gguf_worker.add_argument("model_id")
    gguf_worker.add_argument("--runtime-bin", required=True)
    gguf_worker.add_argument("--print-command", action="store_true")
    args = parser.parse_args()
    settings = Settings.load(args.config)
    if args.command == "token":
        print(operator_secret())
    elif args.command == "write-dev-config":
        print(settings.model_dump_json(indent=2))
    elif args.command == "check-release":
        errors = settings.release_errors()
        print(
            json.dumps({"ready": not errors, "errors": errors, "digest": settings.digest}, indent=2)
        )
        sys.exit(1 if errors else 0)
    elif args.command in ("serve", "compare"):
        from .api import create_app

        print(f"Arena console: http://{args.host}:{args.port}")
        print(
            "Operator credential: data/operator-token (or CHESS_OPERATOR_TOKEN). Use chess-arena token to view."
        )
        print(
            f"Mode: {settings.mode}. Official release gates: {len(settings.release_errors())} unresolved."
        )
        comparison = None
        if args.command == "compare":
            if args.model not in settings.models:
                parser.error("Unknown comparison model")
            if not 10 <= args.seconds <= 3600:
                parser.error("--seconds must be between 10 and 3600")
            comparison = {
                "harness_path": str(Path(args.harness).expanduser().resolve()),
                "stockfish_url": args.stockfish_url,
                "stockfish_token": Path(args.stockfish_token_file).expanduser().read_text().strip(),
                "model_id": args.model, "colour": args.colour, "level": args.level,
                "seconds": args.seconds,
                "batch": args.batch,
            }
        uvicorn.run(
            create_app(settings, operator_secret(), comparison=comparison),
            host=args.host,
            port=args.port,
            access_log=False,
            log_level="warning",
        )
    elif args.command == "demo":
        if not 2 <= args.teams <= 256:
            parser.error("--teams must be between 2 and 256")
        with httpx.Client(
            base_url=args.url,
            headers={"Authorization": f"Bearer {operator_secret()}"},
            trust_env=False,
        ) as client:
            entries = []
            for i in range(args.teams):
                response = client.post("/v1/operator/teams", json={"name": f"Rehearsal {i + 1}"})
                response.raise_for_status()
                team_id = response.json()["id"]
                response = client.post(
                    "/v1/operator/demo-entries", json={"team_id": team_id, "model_id": args.model}
                )
                response.raise_for_status()
                entries.append(response.json()["id"])
            response = client.post(
                "/v1/operator/tournaments", json={"entries": entries, "seed": args.seed}
            )
            response.raise_for_status()
            tournament_id = response.json()["id"]
            if args.run:
                response = client.post(f"/v1/operator/tournaments/{tournament_id}/run")
                response.raise_for_status()
            print(tournament_id)
    elif args.command == "gguf-worker":
        from .workers import llama_worker_command

        command = llama_worker_command(settings, args.model_id, args.runtime_bin)
        if args.print_command:
            print(shlex.join(command))
        else:
            subprocess.run(command, check=True)
    elif args.command == "model-worker":
        from .workers import verify_runtime, worker_command

        store = Store(settings.database_url)
        with store.transaction() as tx:
            entries = tx.all("entry")
            for candidate in args.candidate_adapter:
                submission_id, separator, alias = candidate.partition("=")
                if not separator or not alias:
                    parser.error("--candidate-adapter requires SUBMISSION=ALIAS")
                submission = tx.get("submission", submission_id)
                if submission["state"] != "built" or not submission.get("adapter"):
                    raise ValueError("Candidate must be built with a validated captured adapter")
                model_id = submission["manifest"]["model_id"]
                entries.append(
                    {
                        "model_id": model_id,
                        "model": settings.models[model_id].model_dump(),
                        "status": "valid",
                        "adapter": submission["adapter"] | {"served_name": alias},
                    }
                )
        command = worker_command(settings, args.model_id, entries)
        if args.print_command:
            print(shlex.join(command))
        else:
            verify_runtime(settings.models[args.model_id])
            subprocess.run(command, check=True)
    else:
        arena = Arena(settings, Store(settings.database_url))
        intake = Intake(arena)
        if args.command == "prepare":
            from .preparation import prepare_submissions, write_report

            try:
                result = asyncio.run(prepare_submissions(arena, args.csv, args.builder_url,
                                    args.runtime_source, args.base_configs, args.provenance_reviewed_by))
                write_report(args.report, result)
            finally:
                arena.store.close()
            print(json.dumps({"ready": result["ready"], "failed": result["failed"], "report": args.report}))
            sys.exit(bool(result["failed"]))
        elif args.command == "capture":
            result = intake.capture(
                args.team, args.repository, args.commit, json.loads(Path(args.manifest).read_text())
            )
        elif args.command == "build":
            result = intake.build(args.submission, args.builder_url)
        elif args.command == "load-image":
            result = intake.load_image(args.submission)
        elif args.command == "validate":
            from .validation import rehearse

            with arena.store.transaction() as tx:
                submission = tx.get("submission", args.submission)
                if submission["state"] != "built":
                    raise ValueError("Candidate must be built before validation")
                tx.put("submission", args.submission, submission | {"state": "validating"})
            try:
                result = asyncio.run(
                    rehearse(
                        submission,
                        settings,
                        args.adapter_serving_alias,
                        args.provenance_reviewed_by,
                    )
                )
            except Exception:
                with arena.store.transaction() as tx:
                    tx.put("submission", args.submission, submission)
                raise
            output = Path(args.output)
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(json.dumps(result, indent=2) + "\n")
            with arena.store.transaction() as tx:
                tx.put(
                    "submission",
                    args.submission,
                    submission | {"state": "built", "validation_report": result},
                )
                tx.append(
                    "candidate_rehearsed",
                    args.submission,
                    {"report": str(output.resolve()), "error": result.get("error")},
                    "validation-worker",
                )
        else:
            result = intake.freeze_validated(
                args.submission,
                json.loads(Path(args.report).read_text()),
                args.adapter_serving_alias,
            )
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
