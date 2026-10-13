"""Run the dedicated worker manager; tournament execution belongs on the local host."""

import argparse
import json
import os
from pathlib import Path

import uvicorn

from chess_arena.config import Model, RemoteInference, Settings
from chess_arena.intake import hash_file
from chess_arena.runpod_manager import ManagerConfig, create_manager_app

MODELS = ("horizon", "qwen", "nemotron", "gemma")
RUNTIME_VERSION = "097cf33d9499b1eade67d51e16d7c75427e7b267+k2-end-tags-v1"


def model_registry(manifest):
    if set(manifest) != set(MODELS):
        raise ValueError("Manifest must contain all four approved bases")
    return {name: Model(
        checkpoint=manifest[name]["path"], revision=manifest[name]["sha256"],
        tokenizer_revision=manifest[name]["sha256"], served_name=name, backend="llamacpp",
        quantization="Q4_K_M", weight_bits=4, context_tokens=4096,
        runtime_version=RUNTIME_VERSION, max_sequences=1,
    ) for name in MODELS}


def config(root, manifest, profile):
    """No automatic increase in concurrency based on GPU count."""
    binary = root / "runtime/upstream/build/bin/llama-server"
    return ManagerConfig(models=model_registry(manifest), runtime_binary=str(binary),
                         runtime_sha256=hash_file(binary), state_dir=str(root / "manager"),
                         adapter_dir=str(root / "adapters"), **profile)


def local_config(manager):
    return Settings(
        models=manager.models, active_matches=manager.max_concurrent_matches,
        active_sequences=2 * manager.max_concurrent_matches,
        adapter_max_bytes=manager.adapter_max_bytes, source_max_bytes=768 * 1024 * 1024,
        remote_inference=RemoteInference(profile_digest=manager.profile_digest,
            startup_seconds=manager.startup_seconds + 30, lease_seconds=manager.lease_seconds),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--write-config", action="store_true")
    parser.add_argument("--profile", type=Path, help="GPU budgets and per-model memory reservations")
    parser.add_argument("--config", type=Path, help="Frozen manager configuration")
    parser.add_argument("--port", type=int, default=18080)
    args = parser.parse_args()
    root = Path(os.environ.get("CHESS_ROOT", "/workspace/chess")).resolve()
    if args.config:
        manager = ManagerConfig.model_validate_json(args.config.read_text())
    else:
        if not args.profile:
            parser.error("Supply --profile when generating a new configuration")
        manifest = json.loads((root / "models/manifest.json").read_text())
        manager = config(root, manifest, json.loads(args.profile.read_text()))
    if args.write_config:
        root.mkdir(parents=True, exist_ok=True)
        (root / "manager-config.json").write_text(manager.model_dump_json(indent=2) + "\n")
        (root / "local-config.json").write_text(local_config(manager).model_dump_json(indent=2) + "\n")
        print(f"Manager config: {root / 'manager-config.json'}")
        print(f"Copy to Linux organizer host: {root / 'local-config.json'}")
        print(f"GPU profile: {manager.profile_digest}; rehearsed={manager.rehearsed}")
        return
    token = os.environ.get("CHESS_RUNPOD_TOKEN", "")
    uvicorn.run(create_manager_app(manager, token), host="127.0.0.1", port=args.port,
                access_log=False, log_level="warning", timeout_graceful_shutdown=15)


if __name__ == "__main__":
    main()
