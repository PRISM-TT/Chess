# A100 inference preparation

The agreed layout is one A100 SXM for rehearsal, followed by **one Pod with four
A100 SXMs** for the event. Nothing in these scripts rents a GPU or purchases
storage. Keep this directory and the organizer source with the persistent model
manifest so a new Pod can reproduce the same model and runtime identities.

`setup.sh` installs compiler/Python dependencies, downloads the four approved
Q4_K_M files, records immutable Hugging Face revisions and SHA-256 hashes, and
builds one CUDA-enabled upstream llama.cpp runtime for all four bases. K2 Horizon
support merged upstream on October 6, 2026. The runtime is pinned to a source commit; CUDA compilation targets A100
(compute capability 8.0). Run on an Ubuntu 24.04 CUDA development template with
`nvcc` available. Build success and model support still need GPU rehearsal.

```sh
cd /workspace/Chess
bash deploy/runpod/setup.sh
/workspace/chess/venv/bin/python deploy/runpod/serve.py --workers-only
```

The supervisor verifies base hashes before launch, starts four loopback-only
workers on ports 8081–8084 and stops all of its services if one exits. With one
GPU they share GPU 0; with four GPUs each base has its own GPU. Each worker has
four generation slots and a 4,096-token per-slot context. Development admission
is four total sequences on one GPU or sixteen on four GPUs; these are rehearsal
settings, not measured event capacity guarantees. `serve.py` without
`--workers-only` also runs the development operator service on loopback port
8000. Access it through an SSH tunnel; do not expose model worker ports.

In another shell, exercise the actual **trusted organizer example harness**:

```sh
/workspace/chess/venv/bin/python deploy/runpod/rehearse.py \
  --harness /workspace/ChessEngine --teams 8 --seconds 180
```

Each fixture entry uses a base in round-robin order. This is a six-ply smoke
fixture that checks the process/inference protocol and the complete bracket.
Add `--max-plies 0 --timeout 14400` for full-length games. Each run creates a new
database and private report containing games, prompts, inference usage, PGNs and
placements. Never interpret a shortened fixture or repeated example harnesses
as participant rankings. Local verification can supply `--config
config/development.json`; that uses the mock model rather than a GPU.

## Bracket rule

New brackets eliminate an entry only after its second match loss. If the
undefeated finalist loses the first grand final, the final is replayed with
colors swapped from the deciding game, including when that game was Armageddon.
The replay uses the deciding game's type and time control. A normal-game replay
that draws proceeds to Armageddon; an Armageddon replay retains Black's draw odds.
Eight-entry placements are 1, 2, 3, 4, **5, 5, 7, 7**: equal losers-round exits
share a competition rank. Historical v1 tournament snapshots retain their
original no-reset rule.

## Participant adapters

The GGUF gateway selects adapters through llama.cpp's per-request `lora` list;
an adapter alias alone is not a model selector. Organizer `Model.llama_adapters`
registrations bind a served alias to a validated source SHA-256, the converted
GGUF path/hash, and its worker slot. Slots must be contiguous from zero.
The launcher verifies the GGUF files under the captured artifact directory,
loads them in slot order, and disables all adapters by default. Base-only
requests explicitly send `lora: []`. Adapted requests check the loaded slot/path
and select exactly that adapter at scale 1; missing or mismatched registrations
fail without falling back to base weights. Neither model nor adapter selection
is accepted from participant request bodies.

Launch a worker from a reviewed configuration containing those registrations:

```sh
/workspace/chess/venv/bin/chess-arena --config /workspace/chess/registered.json \
  gguf-worker horizon --runtime-bin /workspace/chess/runtime/upstream/build/bin/llama-server \
  --print-command
```

Omit `--print-command` to launch. Set `CUDA_VISIBLE_DEVICES` to the chosen GPU.
Run the arena using the same registry; entries retain frozen model snapshots.
Adding/changing registrations requires revalidation and refreezing entries,
before tournament play or during the prescribed suspension procedure.

The generated setup configuration caps adapter weights at **512 MiB** and total
captured source at 768 MiB so a 512 MiB adapter can coexist with harness assets.
`adapter_checkpoint` identifies the original training base independently from
the organizer's local GGUF path. The existing intake still requires prescribed
rank-31 tensors and approved dtypes/shapes; those parameters remain unpublished.
QLoRA training does not by itself make a PEFT safetensors adapter loadable by
llama.cpp. Conversion, original-base revision matching, tensor support and
real adapted inference must be verified for **each of the four architectures**.
This code does not perform or claim that verification.

## Event release still needs rehearsal

Official mode intentionally remains gated. Existing release checks require
PostgreSQL, a rehearsed INT4/shared-LoRA backend and participant Docker
isolation. An A100 changes GPU capacity, not RunPod's container privileges.
The trusted-local fixture does not isolate arbitrary participant repositories.
Resolve the runtime isolation path before accepting event submissions; do not
disable the official checks to make an unverified setup appear production-ready.

After GPU rehearsal, preserve the model manifest, reviewed configuration,
source/runtime revisions, adapter artifacts and reports before stopping compute.
Persistent storage keeps billing while compute is stopped. A fresh setup can
redownload pinned revisions if model storage is not retained. Four-GPU capacity
and datacenter availability must be checked again near the event.
