# A100 inference preparation

The agreed layout is one A100 SXM for rehearsal, followed by **one Pod with four
A100 SXMs** for the event. Nothing in these scripts rents a GPU or purchases
storage. Keep this directory and the organizer source with the persistent model
manifest so a new Pod can reproduce the same model and runtime identities.

`setup.sh` installs compiler/Python dependencies, downloads the four approved
Q4_K_M files, records immutable Hugging Face revisions and SHA-256 hashes, and
builds one CUDA-enabled llama.cpp runtime for all four bases from the pinned
upstream source plus `patches/k2-thinking-end-tags.patch`. The compatibility patch
accepts Horizon's native closing tags across effort modes; its checksum is
recorded alongside the runtime version. K2 Horizon
support merged upstream on October 6, 2026. The runtime is pinned to a source commit; CUDA compilation targets A100
(compute capability 8.0). Run on an Ubuntu 24.04 CUDA development template with
`nvcc` available. The structured-output and reasoning path has been smoke-tested
on an A40; A100 event capacity still needs rehearsal.

```sh
cd /workspace/Chess
bash deploy/runpod/setup.sh
/workspace/chess/venv/bin/python deploy/runpod/serve.py --workers-only
```

The supervisor verifies base hashes before launch, starts four loopback-only
workers on ports 18081–18084 and stops all of its services if one exits. With one
GPU they share GPU 0; with four GPUs each base has its own GPU. Each worker has
four generation slots and a 4,096-token per-slot context. Development admission
is at most two concurrent matches and four total sequences on one GPU or sixteen on four GPUs; these are rehearsal
settings, not measured event capacity guarantees. `serve.py` without
`--workers-only` also runs the development operator service on loopback port
8000. Access it through an SSH tunnel; do not expose model worker ports.

## Structured output and reasoning probe

Before full game rehearsal, test the exact GGUF templates on the live workers.
Use the config path printed by `serve.py --workers-only`:

```sh
/workspace/chess/venv/bin/python deploy/runpod/probe_structured_reasoning.py \
  --config /workspace/chess/data/arena/config.json \
  --report /workspace/chess/reports/structured-reasoning.json
```

The default run tests all four models with thinking off and medium effort, a
96-token thinking budget and 512 total output tokens. It covers full legal enums,
restricted candidates, one-choice literal grammar, integer indices, promotion,
castling and en passant. It verifies final schema membership, legal selection,
token usage and complete generation, including explicit thinking disablement with a zero
thinking budget. When thinking is tested, the overall pass also requires some
native reasoning to be observed for each model. Review private raw requests/responses and
latencies before choosing defaults. Add `--efforts none low medium high` to
exercise Horizon's distinct effort formats; other inspected templates are on/off.
The supplied local Horizon GGUF produced visible reasoning in medium/high but
not low in the smoke probe. Use `--efforts none medium high` when testing reasoning
on that file. Zero budgets are translated to thinking off, because the pinned
runtime's zero-budget prefill behavior did not reliably force closure.
Use `--max-tokens 128` for a small-budget stress test. For unrestricted thinking,
use `--reasoning-budget -1 --max-tokens 4096 --cases opening index`; the total cap
in that command is chosen by the test, not enforced by the organizer. The probe never
changes a tournament database or submits a chess action.

The organizer imposes no prompt, output or reasoning token ceiling. Participants
can set `max_tokens` and `reasoning_budget_tokens`, or leave them null. Null output
uses the remaining serving context; null reasoning means unrestricted thinking.
The game clock remains authoritative. Startup advertises supported efforts and
the serving context. The SDK suggests answer headroom without enforcing it.
The SDK starter requests short reasoning when supported; its participant guide
is `~/ChessSDK/docs/reasoning.md`. On 13 October 2026, all four exact quantizations
passed 128 bounded schema cases and six-ply pause/resume fixtures through the
updated SDK-derived `~/chessEngine` harness. Horizon also passed its bounded
cases after the closing-tag patch. See the participant guide for the observed
unrestricted high-mode repetition failure: the parser patch cannot guarantee
that a model finishes thinking. These are serving smoke tests on one A40, not
playing-strength or A100 event-capacity results.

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
rank-1-through-32 tensors and approved dtypes/shapes; those parameters remain unpublished.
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

## A40 rehearsal and logs

For an A40, build with `CUDA_ARCHITECTURES=86 bash deploy/runpod/setup.sh`.
The one-GPU configuration admits at most two matches and four generations;
the four-team bracket initially has only two independent matches.
Workers use loopback ports 18081–18084 to avoid the RunPod template's proxy ports.

Record Pod RAM, process RSS/CPU, GPU memory/utilization/temperature/power,
storage, game moves and inference counts every five seconds:

```sh
/workspace/chess/venv/bin/python deploy/runpod/telemetry.py \
  --database /workspace/chess/reports/four-model-tournament.db \
  --output /workspace/chess/reports/resources.jsonl
```

The recorder stops after bracket completion. Tournament exports include moves,
PGNs, inference prompts/output/usage, clock charges and audit reasons. Harness
stderr and exit codes are saved in game diagnostics. The rehearsal also writes
`REPORT.errors.log` with full organizer exception traces and retains a report
on infrastructure suspension or timeout. Model timing/error logs are under
`/workspace/chess/reports/arena/`. Keep these reports private to organizers.

The four-model A40 comparison uses the same harness for every entry with
`rehearse.py --teams 4 --seconds 180 --max-plies 0 --candidate-index-only`.
This requests a zero-based index even for one candidate, avoiding ambiguity
between SAN and UCI output. It still requires completed organizer inference
and a valid decoded candidate; there is no move substitution.

## Organizer fixes and readiness checks

Cancellation releases scheduler slots and the per-agent outstanding-request
reservation even when it arrives before generation starts. Shutdown cancels
queued requests as well. Completed traces include `selection_status`,
`selection_reason`, `output_truncated` and the backend's separate
`reasoning_content`. Invalid selections retain the actual output and cannot
become organizer-supplied moves.

The rehearsal diagnostics distinguish normal chess clock losses, invalid
participant outputs/input, harness forfeits and organizer infrastructure
failures. Clock losses alone do not fail full-length rehearsals. Add
`--strict-participant-errors` to fail on all participant diagnostics as well.
Reports wait for runner cleanup so final harness stderr and exit codes are included.

Verify the operational two-match limit with eight entries, which gives four ready
opening matches (six entries introduce byes):

```sh
/workspace/chess/venv/bin/python deploy/runpod/rehearse.py \
  --harness /workspace/chessEngine --teams 8 --seconds 30 --max-plies 6 \
  --candidate-index-only --require-concurrent-matches 2 \
  --report /workspace/chess/reports/capacity.json
```

This is a short capacity fixture, not a full-length chess comparison. Run
`telemetry.py` against `capacity.db` at one-second intervals to retain GPU,
Pod memory, per-process RSS/CPU, cgroup throttling counters and memory-limit
failures. The concurrency requirement fails if two running matches were
never observed. Admission caps the single-GPU deployment at two matches; all
four models remain loaded with four total generation slots. Preserve RAM headroom; measurements apply to this Pod,
these context/sequence limits and this harness only.

A reviewed registry can now be supplied without discarding registered adapters:

```sh
/workspace/chess/venv/bin/python deploy/runpod/serve.py \
  --config /workspace/chess/registered.json --workers-only
/workspace/chess/venv/bin/python deploy/runpod/preflight.py \
  --config /workspace/chess/registered.json \
  --runtime-bin /workspace/chess/runtime/upstream/build/bin/llama-server \
  --report /workspace/chess/reports/adapter-preflight.json
```

Preflight verifies base/converted-adapter hashes and caps, checks running worker
identity and pinned runtime build, tests each registered adapter concurrently with an explicit base-only
request, and tests base-only serving again afterward. It reports adapter readiness
false and exits nonzero when adapters are absent or mismatched. `--base-only`
checks the four bases without claiming adapter readiness. These serving probes
cannot certify original PEFT conversion, trained adapter compatibility or
participant isolation. Actual participant adapter validation is deferred until
organizers supply those files; official release gates stay in place.

Worker prompt snapshots are disabled with `--cache-ram 0` and
`--no-cache-idle-slots`. Upstream otherwise defaults to an 8 GiB RAM cache
per worker, which can accumulate across four bases and exhaust this Pod's RAM.
GGUF generation and warm-up requests also send `cache_prompt: false` so
prefix reuse cannot give another match a cache-dependent timing advantage.
The fixed per-slot GPU KV contexts remain allocated; these flags disable
saved prompt reuse rather than reducing the published context/token limits.
