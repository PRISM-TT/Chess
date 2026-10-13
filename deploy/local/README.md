# Linux organizer host

This host runs the arena and participant Docker containers. RunPod stores base
GGUFs and executes dedicated inference processes. Keep the same organizer repo
revision on both hosts; no participant SDK API changes are needed.

## Setup

Use x86_64 Linux with Python 3.11+, Docker Engine, full SSH and hardware
virtualization. On Ubuntu, install `git python3-venv docker.io openssh-client curl
ripgrep qemu-kvm libvirt-daemon-system virtinst cloud-image-utils`. The organizer
user needs access to the local Docker daemon and `qemu:///system`; start libvirt's
default NAT network if it is inactive.

Copy the Pod's generated `local-config.json` to `config/local.json`. Review it,
including container limits, context, database, adapter schemas and original model
checkpoint revisions. Set `CHESS_CONFIG` to its absolute path. Production uses
PostgreSQL; credentials can be supplied through `CHESS_DATABASE_URL`.

Before builder provisioning, prepare a base-image file whose lines contain the
Dockerfile tag and its reviewed immutable reference, for example
`python:3.11-slim python@sha256:REPLACE_WITH_VERIFIED_DIGEST`. Set
`CHESS_BUILDER_BASE_IMAGES` to this file and run:

```sh
bash deploy/local/setup.sh
```

Setup creates a local Python environment and clean pinned CPU converter checkout,
and provisions/reuses an Ubuntu 24.04 libvirt VM called `chess-builder`. Its cloud
image checksum is recorded and verified. VM defaults are 2 CPUs, 4 GiB RAM and a
40 GiB disk, configurable with `CHESS_BUILDER_CPUS`, `CHESS_BUILDER_MEMORY_MB` and
`CHESS_BUILDER_DISK_GB`. It receives only its builder SSH public key; no host
directories, arena database, RunPod token or organizer credentials are mounted.

Setup preloads the supplied immutable bases, then blocks new guest network egress
and persists the firewall. Captured Docker builds use `--network=none` and
`--pull=false`; absent bases fail instead of being fetched. Vendored dependencies
must exist in the captured commit. For a later new parent image, an organizer must
temporarily enable builder egress for preloading and restore the offline firewall
before builds. Do not run provisioning/preloading during measured evaluation.

Setup adds a builder-only SSH Include to the organizer's configuration and retains
its previous contents. Set `CHESS_BUILDER_URL=ssh://builder@chess-builder`. The
runtime uses the local daemon: leave `DOCKER_HOST` unset.

## Connect RunPod

Configure a host alias with the Pod's **full SSH via public IP** connection, key
and mapped SSH TCP port. The basic `ssh.runpod.io` terminal proxy is not the full
SSH transport required here. Set `CHESS_RUNPOD_SSH_HOST` to that alias and set
`CHESS_RUNPOD_TOKEN` to the private token also provisioned on the Pod.

```sh
bash deploy/local/tunnel.sh
```

The tunnel forwards only local loopback 18080 to RunPod loopback 18080. Keep it
supervised. Normal transport latency counts against chess clocks. Connection loss
stops local clocks and harnesses; resume must verify the remote paired barrier.
Lease expiry or worker loss holds the attempt for replay.

## Prepare submissions

Register teams with the arena and create a CSV with exactly:

```csv
team_id,repository_url,commit_sha
```

Each commit supplies `submission.json` with `model_id`, `adapter`,
`harness_config` and `protocol: chess.v1`. An adapter folder must contain committed
`adapter_model.safetensors` and `adapter_config.json`; Git LFS pointers are not
resolved automatically. Adapter admission requires the existing published tensor
schema, rank 1–32, dtype and byte cap.

After publishing `adapter_checkpoint` and its exact `adapter_revision` for each
approved model, download **configuration only** for offline conversion:

```sh
data/local/venv/bin/python deploy/local/download_configs.py \
  --config "$CHESS_CONFIG" --output data/local/base-configs
```

Full base weights are downloaded only on RunPod. The converter is pinned to the
same source as its serving runtime, operates offline, and never trusts remote or
participant Python code. Unsupported base/adapter combinations fail closed.

```sh
bash deploy/local/prepare.sh --csv submissions.csv --report reports/intake.json
```

This captures exact commits, builds and loads immutable images, converts/uploads
adapters once, and runs Docker validation. Failures are per row. Repeat the command
to resume completed stages. A passed report without human provenance review stays
`awaiting_provenance`; after completing that review, repeat with
`--provenance-reviewed-by REVIEWER_ID`. Preparation never starts a tournament.

Start the arena separately:

```sh
data/local/venv/bin/chess-arena --config "$CHESS_CONFIG" serve
```

Use the existing operator console to create and run tournaments. Review capacity
and policy with `check-release`; shipped configurations remain development-only.

## Real capacity rehearsal

Write four validated Docker entry IDs as a JSON list. The rehearsal reads those
frozen entries and creates a fresh private development database; it does not
modify the source tournament. Images must already be loaded locally.

```sh
data/local/venv/bin/python deploy/local/rehearse.py --config "$CHESS_CONFIG" \
  --entries fixture-entries.json --report reports/dedicated-capacity.json \
  --require-largest-model gemma --max-plies 0
```

Select the actual largest measured model rather than assuming Gemma is largest.
Run representative mixed-model/adapted fixtures too. Reports require two running
matches and four resident workers, retain private game/inference evidence and GPU
samples, and include worker loading and inference timings. Six-ply runs are smoke
checks only. Use candidate validation for cancellation and pause/resume; exercise
connection/worker loss and full contexts before approving the profile. Nothing
automatically marks a profile rehearsed or grants official eligibility.
