# Dedicated chess inference on RunPod

The Linux organizer host runs Docker harnesses, tournament state, clocks and the
participant inference gateway. RunPod runs only the native GPU inference manager.
Each game attempt receives two new llama.cpp processes, even when both players
select the same model. Main games, Armageddon games and replays all get fresh pairs.

## Prepare the Pod

Use a persistent `/workspace` volume and an Ubuntu CUDA development template with
`nvcc`, full SSH and a public IP. No participant Docker daemon is needed in the Pod.
The existing four approved Q4_K_M GGUFs remain unchanged. The downloader records
Hugging Face revisions and file SHA-256 hashes and preserves pins across reruns.

```sh
cd /workspace/Chess
CUDA_ARCHITECTURES=80 bash deploy/runpod/setup.sh
```

Set `CUDA_ARCHITECTURES` to the rented GPU architecture; 80 is the existing A100
default. The runtime retains the pinned upstream commit and Horizon closing-tag
patch. Setup does not rent hardware, create volumes or grant official eligibility.

`gpu-profile.example.json` is an **unmeasured example**, with two concurrent
matches and illustrative memory reservations. Copy it, set the actual GPU indices,
reserve at least 10% physical VRAM headroom, and measure each model with its full
context and largest permitted adapter. `adapted_mib` includes base weights, KV
cache, adapter and workspace. The profile must fit four copies of its largest
adapted reservation. More GPUs do not automatically raise concurrency.

```sh
bash deploy/runpod/run.sh python deploy/runpod/serve.py --write-config \
  --profile /workspace/chess/reviewed-gpu-profile.json
```

This writes `manager-config.json` and `local-config.json`. Review the model
registry before intake; adapter checkpoint revisions, tensor shapes and dtypes
still need published values. Base-only development can proceed without them.
Editing context, capacity, runtime identity or rehearsal status changes the profile
digest. Regenerate the local configuration and revalidate frozen entries when
changing the release configuration.

## Run the manager

Provision the same private, random token (at least 32 characters) on the Pod and
organizer host as `CHESS_RUNPOD_TOKEN`; keep it out of Git and shell command lines.
Run one supervisor-managed process:

```sh
bash deploy/runpod/run.sh python deploy/runpod/serve.py \
  --config /workspace/chess/manager-config.json
```

Only the manager binds to loopback port 18080. Worker ports are dynamically chosen
from 19000–19999, remain loopback-only and require per-worker authentication.
Workers use one generation slot and one startup-bound adapter or none. GPU
reservations and both workers are allocated atomically; startup failure tears down
the pair. Logs stay in the private manager state directory.

The Linux-only manager verifies the runtime executable hash, GGUF hashes, physical
GPU budgets, live worker identity and loaded adapter. It holds an exclusive state
lock. Restart kills only orphan process groups bearing that manager's persistent
private owner marker and exact executable path. Lease expiry, a dead worker or a
failed paired barrier releases both processes.

Copy `local-config.json` to the organizer host, then follow
[local deployment](../local/README.md). The manager API provides authenticated
status/telemetry, content-addressed adapter upload/cache lookup, paired allocation,
lease renewal, backend forwarding, explicit cancellation, suspend/resume and
release. It is organizer infrastructure, not a participant API.

## Rehearsal and release

Run games and Docker validation on Linux, through the SSH tunnel. Use
`deploy/local/rehearse.py` for four validated Docker entries, both a representative
mixed-model fixture and four copies of the largest model. Run full-length games
and exercise full contexts, permitted pondering, reasoning, schemas, tools,
adapters, cancellation and connection/worker loss. Record loading times, inference
latency and GPU samples. Candidate validation independently checks the protocol,
correction, cancellation and paired barriers.

Mark a profile `rehearsed` only after reviewing real hardware evidence. The local
release gate requires a frozen profile digest, dedicated capacity, four largest
workers, adapter conversion, remote lifecycle/cancellation/recovery, and the
existing event-policy, SQLite backup/recovery, isolation, provenance and privacy checks.
Unsupported adapter conversions fail closed, with no base-model fallback.

Earlier A40 structured-output and reasoning probes tested the four exact GGUFs
and the Horizon patch. They did not establish capacity for four independent weight
allocations or participant LoRA conversion. The old `preflight.py` and
`probe_structured_reasoning.py` target static development workers; they do not
certify this manager deployment. `rehearse.py` remains a trusted local-harness
fixture requiring an explicit configuration and does not certify Docker isolation.

Python environments are managed by pinned uv 0.11.28 and the committed `uv.lock`.
Setup syncs only the RunPod extra, excluding the local PyTorch converter.
`run.sh` uses `--no-sync --offline` to preserve the prepared runtime environment.
Set `CHESS_ROOT` consistently when using a storage root other than `/workspace/chess`.
