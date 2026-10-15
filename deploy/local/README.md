# Local organizer host (Linux or Mac testing)

This host runs the arena and participant Docker containers. RunPod stores base
GGUFs and executes dedicated inference processes. Keep the same organizer repo
revision on both hosts; no participant SDK API changes are needed.

## Setup

Final evaluation uses x86_64 Linux with Python 3.12, Docker Engine, full SSH and hardware
virtualization. On Ubuntu, install `git docker.io openssh-client curl
ripgrep qemu-kvm libvirt-daemon-system virtinst cloud-image-utils`. The organizer
user needs access to the local Docker daemon and `qemu:///system`; start libvirt's
default NAT network if it is inactive.

Copy the Pod's generated `local-config.json` to `config/local.json`. Review it,
including container limits, context, database, adapter schemas and original model
checkpoint revisions. Set `CHESS_CONFIG` to its absolute path. Development and production use SQLite/WAL on persistent local disk. Set
`CHESS_DATABASE_URL=sqlite:////srv/chess/data/arena.db` for an absolute Linux
location. Keep one controller per database and back it up using SQLite's backup
API; do not place it on a network filesystem or mount it into build or participant
containers.

Before builder provisioning, prepare a base-image file whose lines contain the
Dockerfile tag and its reviewed immutable reference, for example
`python:3.11-slim python@sha256:REPLACE_WITH_VERIFIED_DIGEST`. Set
`CHESS_BUILDER_BASE_IMAGES` to this file and run:

```sh
bash deploy/local/setup.sh
```

Setup bootstraps pinned uv 0.11.28, syncs the committed `uv.lock` (including the
local CPU converter dependencies), creates a local Python environment and clean pinned CPU converter checkout,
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

## Mac rehearsal

The same setup script supports macOS for testing. Keep Docker Desktop running;
setup provisions a separate Colima builder VM (`chess-builder`) with host mounts
and SSH-agent forwarding disabled. Its preloaded parent images are pinned by
`CHESS_BUILDER_BASE_IMAGES`, and new guest egress is blocked before builds.
Docker Desktop remains the runtime daemon and its active context is preserved.

Docker Desktop cannot use a bind-mounted Mac-native Unix socket. Setup builds a
trusted gateway relay image. The arena creates a private Linux volume containing
a Unix socket; network-isolated harnesses mount it read-only. The trusted relay
forwards only authenticated `/v1/inference` operations to a loopback-only Mac
listener. It receives neither RunPod credentials nor a Docker socket. Native
local development harnesses retain their direct Mac Unix socket.

After setup, source `data/local/builder.env`. It selects the isolated builder
endpoint and the immutable relay image. `Settings.load` applies that relay image
only on macOS. Linux setup uses the direct Unix socket and libvirt builder; the
Mac environment file is not the Linux deployment configuration.

Use `CHESS_PYTHON` to override the default Python 3.12 interpreter. uv can download
it during setup. Runtime commands use `run.sh` with `--no-sync --offline`, so
match execution never resolves or installs packages.
`CHESS_RUNPOD_SSH_PORT` and `CHESS_RUNPOD_SSH_KEY` allow `tunnel.sh` to use a full-SSH
`user@host` directly without editing global SSH configuration.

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
`harness_config` and `protocol: chess.v1`. It may also declare its display name as
`teamName` or `team_name`; the arena uses that name to label its validated entry
while retaining the organizer-registered team for ownership and credentials. An adapter folder must contain committed
`adapter_model.safetensors` and `adapter_config.json`; Git LFS pointers are not
resolved automatically. Adapter admission requires the existing published tensor
schema, rank 1–32, dtype and byte cap.

After publishing `adapter_checkpoint` and its exact `adapter_revision` for each
approved model, download **configuration only** for offline conversion:

```sh
bash deploy/local/run.sh python deploy/local/download_configs.py \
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
bash deploy/local/run.sh chess-arena --config "$CHESS_CONFIG" serve
```

Use the existing operator console to create and run tournaments. Review capacity
and policy with `check-release`; shipped configurations remain development-only.

## Real capacity rehearsal

Write four validated Docker entry IDs as a JSON list. The rehearsal reads those
frozen entries and creates a fresh private development database; it does not
modify the source tournament. Images must already be loaded locally.

For internal testing, a development configuration can create fixtures from four
passed intake execution reports without granting human provenance approval:

```sh
bash deploy/local/run.sh python deploy/local/create_fixture_entries.py \
  --config "$CHESS_CONFIG" --intake-report reports/intake.json \
  --output fixture-entries.json
```

These entries retain the captured images, adapters and harness configuration and
are marked development-only. Official tournaments cannot admit them.

```sh
bash deploy/local/run.sh python deploy/local/rehearse.py --config "$CHESS_CONFIG" \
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
An unexpected suspension ends the rehearsal with a failed report so an operator
can inspect transport and barrier evidence before retrying.
