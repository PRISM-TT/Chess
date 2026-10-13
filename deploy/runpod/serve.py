"""Supervise four base-model workers and a development arena on one GPU Pod.

One GPU: all workers use GPU 0. Four or more: one GPU per base. This launcher
does not grant official eligibility or claim participant adapter compatibility.
"""

import argparse
import json
import os
import signal
import subprocess
import time
import urllib.request
from pathlib import Path

from chess_arena.config import Settings
from chess_arena.workers import llama_worker_command

MODELS = ("horizon", "qwen", "nemotron", "gemma")
SOURCE = Path(__file__).resolve().parents[2]


def health(url):
    try:
        with urllib.request.urlopen(url, timeout=2) as response:
            return response.status == 200
    except (OSError, ValueError):
        return False


def config(root, manifest, gpu_count=1):
    if gpu_count not in (1, 4):
        raise ValueError("Supported layouts are one GPU for rehearsal or four for the event")
    value = json.loads((SOURCE / "config/development.json").read_text())
    value.update(
        mode="development",
        database_url=f"sqlite:///{root / 'data/arena.db'}",
        artifact_dir=str(root / "data/artifacts"),
        max_plies=None,
        active_matches=2 if gpu_count == 1 else 8,
        active_sequences=4 if gpu_count == 1 else 16,
        prompt_tokens=None,
        output_tokens=None,
        adapter_max_bytes=512 * 1024 * 1024,
        source_max_bytes=768 * 1024 * 1024,
        adapter_dtype=None,
        release_parameters_approved=False,
        rehearsal={},
    )
    value["models"] = {}
    for index, name in enumerate(MODELS):
        record = manifest[name]
        if not record.get("sha256"):
            raise ValueError(f"Model download incomplete: {name}")
        value["models"][name] = {
            "checkpoint": record["path"],
            "revision": record["sha256"],
            "tokenizer_revision": record["sha256"],
            "served_name": name,
            "backend": "llamacpp",
            "url": f"http://127.0.0.1:{18081 + index}",
            "quantization": "Q4_K_M",
            "weight_bits": 4,
            "context_tokens": 4096,
            "runtime_version": "097cf33d9499b1eade67d51e16d7c75427e7b267+k2-end-tags-v1",
            "max_sequences": 4,
        }
    return value


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--write-config", action="store_true")
    parser.add_argument("--config", type=Path, help="Reviewed registry containing converted participant adapters")
    parser.add_argument(
        "--workers-only",
        action="store_true",
        help="Run model workers for the standalone trusted-harness rehearsal",
    )
    parser.add_argument(
        "--rehearsal",
        action="store_true",
        help="Use a fresh fixture database and six-ply draw limit",
    )
    args = parser.parse_args()
    root = Path(os.environ.get("CHESS_ROOT", "/workspace/chess")).resolve()
    manifest = json.loads((root / "models/manifest.json").read_text())
    devices = gpu_devices()
    value = Settings.load(str(args.config)).model_dump() if args.config else config(root, manifest, len(devices))
    if set(value["models"]) != set(MODELS):
        raise ValueError("The worker registry must contain exactly the four approved model IDs")
    if len(devices) == 1:
        value["active_matches"] = min(value["active_matches"], 2)
        value["active_sequences"] = min(value["active_sequences"], 4)
    session = f"rehearsal-{time.time_ns()}" if args.rehearsal else "arena"
    data = root / "data" / session
    data.mkdir(parents=True, exist_ok=True)
    value["database_url"] = f"sqlite:///{data / 'arena.db'}"
    if args.rehearsal:
        value["max_plies"] = 6
    settings_path = data / "config.json"
    settings_path.write_text(json.dumps(value, indent=2) + "\n")
    if args.write_config:
        print(settings_path)
        return
    settings = Settings.model_validate(value)
    workers, log_files = [], []
    report_dir = root / "reports" / session
    report_dir.mkdir(parents=True, exist_ok=True)

    def stop(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    try:
        for index, name in enumerate(MODELS):
            url = settings.models[name].url.rstrip("/")
            if health(url + "/health"):
                raise RuntimeError(f"Worker endpoint {url} is already occupied; stop the existing deployment")
            binary = root / "runtime/upstream/build/bin/llama-server"
            command = llama_worker_command(settings, name, binary)
            log = (report_dir / f"{name}.log").open("w")
            log_files.append(log)
            env = os.environ | {
                "CUDA_VISIBLE_DEVICES": devices[index] if len(devices) == 4 else devices[0]
            }
            workers.append(subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT))
        deadline = time.monotonic() + 600
        while not all(health(settings.models[name].url.rstrip("/") + "/health") for name in MODELS):
            if any(worker.poll() is not None for worker in workers):
                raise RuntimeError(f"A model worker exited; inspect {report_dir}")
            if time.monotonic() > deadline:
                raise TimeoutError("Model loading exceeded ten minutes")
            time.sleep(1)
        if not args.workers_only:
            if health("http://127.0.0.1:8000/health"):
                raise RuntimeError("Arena port 8000 is already occupied")
            command = [
                str(root / "venv/bin/chess-arena"),
                "--config",
                str(settings_path),
                "serve",
                "--host",
                "127.0.0.1",
                "--port",
                "8000",
            ]
            workers.append(subprocess.Popen(command, cwd=data))
        print(f"Four model workers ready; arena config: {settings_path}", flush=True)
        print(f"Working directory: {data}; logs: {report_dir}", flush=True)
        while True:
            if any(worker.poll() is not None for worker in workers):
                raise RuntimeError("A service exited; the deployment is stopping")
            time.sleep(1)
    except KeyboardInterrupt:
        pass
    finally:
        for worker in reversed(workers):
            if worker.poll() is None:
                worker.terminate()
        for worker in workers:
            try:
                worker.wait(timeout=15)
            except subprocess.TimeoutExpired:
                worker.kill()
                worker.wait()
        for log in log_files:
            log.close()


def gpu_devices():
    return (
        subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
            text=True,
        )
        .strip()
        .splitlines()
    )


if __name__ == "__main__":
    main()
