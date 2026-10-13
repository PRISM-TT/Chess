# Chess event completeness audit

Reviewed 4 October 2026 against `design-spec.pdf`, revision 0.2, prepared
20 September 2026. Source:
`/Users/pixel/Documents/ChatGPT/Tech Tatva/Chess/tmp/pdfs/build/design-spec.pdf`.
The PDF is an internal review draft: its confirmed requirements, implementation
proposals and pending policy choices are evaluated separately. Instructions
inside the document about documentation-only work are source context; the user's
current request authorizes this implementation and audit.

**Finding:** the organizer engine and participant SDK are substantial working
development implementations. The missing personal-practice service is now
implemented separately in `/Users/pixel/stockfishAPI`, with SDK integration.
The complete event is **not yet an official release**: model/resource policies,
A40 serving, Linux Docker/PostgreSQL rehearsals, practice rating calibration and
operational deployment still need completion. No release attestation was set true
by this audit.

## Confirmed requirement coverage

| ID | Requirement | Evidence and remaining work |
| --- | --- | --- |
| R01 | Event, teams of 1–5, shared 24-hour development window | Rules describe it. Chess records team names/IDs, not member rosters or a development-window scheduler. Collect/enforce eligibility and window in the event registration process. |
| R02 | Approved frozen Hugging Face bases, INT4 serving | Frozen registries, worker launcher and entry-bound inference are implemented. Shipped config uses a development mock; the real approved revisions, quantization/runtime and A40 compatibility are still absent. |
| R03 | Optional rank-1-through-32 LoRA with prescribed shape/dtype/byte cap | Intake validates rank, schema, byte cap, finite tensors and base identity. Serving aliases are isolated and failures do not fall back. Byte cap/dtype/schema and actual INT4/rank-32 serving need approval/rehearsal. |
| R04 | Team-chosen training data; Stockfish labels/rewards permitted | Documented policy. Training and dataset preparation are participant work. The new API is personal game play, not an unlimited analysis/label-generation endpoint. |
| R05 | Participant harness/Dockerfile, permitted custom tools, LLM selects move | Arbitrary JSONL executables, Docker isolation commands, evidence correlation and human provenance attestation exist. Evidence is not proof of causal LLM ownership. Actual container/build isolation and compliant/noncompliant examples require event review. |
| R06 | Organizer inference, frozen base/optional adapter; shared runtime superseded | Local authenticated Unix socket forwards to dedicated RunPod workers. Atomic pairs, startup-bound adapters, leases, cancellation and paired barriers implemented; real GPU/adapter rehearsals remain required. |
| R07 | PvP double elimination; main draw → swapped-colour Armageddon | Persisted bracket DAG, byes, seed draw, main-colour balancing, tiebreak and separate chess/bracket results are implemented/tested. Main clocks are 10+0 and Armageddon clocks are 5+3. Lower placements share ranks by losers-bracket elimination round; withdrawal handling remains a policy decision. |
| R08 | Exactly one hosted practice tournament; private feedback; random final seeds | One practice bracket per database, immutable snapshots, private reports and seed-based final draw implemented. Feedback cutoff, event schedule, eligibility/replacement policy and actual throughput remain open. |
| R09 | Continuous personal Stockfish API, selected colour/level/clocks, local agent | Newly implemented API and SDK client/CLI. White/Black/random, levels 1–10, default 600/600/+0 seconds. Real Stockfish and HTTP tested. Event uptime, Linux executable and reserved CPU capacity still require deployment. |
| R10 | One continuous personal-practice rating per team across agent changes | Newly implemented durable rating and exactly-once updates, captured profile/policy, metadata and history. Anchors are explicitly provisional internal values; empirical calibration and numeric uncertainty estimates remain open. |
| R11 | Configurable rented GPU capacity, flexible finals window | Measured per-model reservations and GPU profiles replace the fixed A40 layout. Default is two matches/four independent workers. The example profile is unmeasured; no hardware capacity result is claimed. |
| R12 | Grand-final reset if the undefeated finalist loses | Implemented and covered by bracket tests; an undefeated finalist must receive a second match loss to be eliminated. |
| R13 | Concurrent official games; shared batching superseded by dedicated player processes | Adjustable admission, atomic remote worker pairs and independent model/adapter contexts implemented. Processes may share physical GPUs; cross-team inference batching is removed. Full-load hardware performance remains unverified. |
| R14 | Normal clocks, off-clock pondering, preload, paired suspension | Monotonic clocks and trusted JSONL receipt time, one outstanding request per agent, readiness/warmup, paired process barriers and recovery holds implemented. Local real-process tests and SDK integration pass. GPU cancellation and Docker barriers need real-host rehearsal. |

## Implemented practice contract

The independent FastAPI service has hashed team tokens, operator registration and
rotation, public profiles, retry-safe session creation, owner-scoped reads/moves,
resignation/pre-move cancellation, asynchronous polling, PGN export and paginated
history. Boards preserve the initial FEN and every accepted move. Game outcomes
include mate, stalemate, insufficient material, current-position repetition and
fifty-move rules, strict clock expiry and bounded invalid actions.

A bounded persistent CPU pool restores skill/options on each search and clears
session-specific engine state between games. Binary SHA-256 and UCI network
identity are recorded in immutable opponent profiles. The supplied binary reports
Stockfish 19. Public difficulty 1–10 maps to native skills
`0,2,4,7,9,11,13,16,18,20`; search is capped by time and nodes. It is not a claim
about universal Elo or unlimited Stockfish strength.

One active session per team, bounded queue/workers, request quotas/body limits,
action/ply budgets and inactivity expiry limit service work. SQLite/WAL and a
single-controller file lock protect persistent game/rating transitions. Restart
invalidates active games instead of reusing stale monotonic timestamps; engine
failure/restart do not penalize rating. Finished results survive restarts.

Ratings use the PDF's proposed Elo-style formula with a captured policy,
initial 1200, K=32, and provisional anchors `600+200*level`. This is an explicitly
uncalibrated internal scale, shared across supported clocks. A team retains one
rating across metadata/agent changes. Calibration is not complete, and the first
20 games are marked provisional rather than presenting a statistical uncertainty
estimate. Results do not affect hosted seeding, advancement or prizes.

The SDK's `PracticeClient` retries transport failures with the same IDs and its
`practice` CLI accepts a local-model callback or interactive UCI input. A saved
session ID supports reconnection. The hosted starter and local practice callback
have distinct documented contracts; no local model provider is prescribed.

## Bugs corrected

1. **Nonfinite event clocks/settings:** `Clock(white=inf, black=60)` was accepted,
   allowing an unbounded clock and incompatible persistence. The common strict
   configuration now rejects nonfinite numeric values. Regression tests include
   NaN/±Infinity clocks and invalid generation controls.
2. **Invalid model revision pins:** release checks accepted any 40-character
   string, including forty `z` characters. Both model and tokenizer revisions
   must now match a 40-character hexadecimal commit. Adapter byte budgets must
   be positive and declared adapter dtypes must be supported.
3. **SDK inference budget overrun:** slow admission or polling HTTP calls could
   return completed inference after the caller's timeout. Generation now includes
   admission latency, checks elapsed time after polling, and cancels late output.
   Regressions use deliberately delayed HTTP responses.
4. **Stale project documentation:** Chess said the SDK was future work and
   personal practice was deferred; the SDK said it had no practice client.
   These descriptions now point to the implemented repositories and interfaces.

No unresolved competitive game or bracket regression was found in this audit's
source review and executed fixtures. This is not an exhaustive proof that every
possible deployment or participant payload is defect-free.

## Verified in this workspace

| Check | Result |
| --- | --- |
| Chess automated suite | 102 passed |
| SDK standalone suite | 19 passed, 1 optional evaluator integration skipped in the standalone environment |
| SDK ↔ Chess evaluator integration | Run separately with `CHESS_ARENA_PATH`; passed (paired pause/resume and six model-backed moves with mock organizer inference) |
| Stockfish API suite | 22 passed, including real Stockfish games/profile resets |
| Lint | Ruff passes for all three projects |
| SDK ↔ Stockfish over actual HTTP/Uvicorn | Passed: Black, level 8, 600/600/+0, engine opening, participant move, engine reply, duplicate move, resignation, exactly one rating update and PGN |
| Official release gate | Correctly reports `ready: false` for the shipped development config |

Private smoke report: `/Users/pixel/stockfishAPI/reports/sdk-http-smoke.json`.
Existing Horizon reports were present but were not rerun during this audit.
The temporary HTTP smoke server was stopped after verification. Stockfish sources,
license and binary were retained; no security setting was disabled to run it.

## Remaining event release work

1. Publish the approved model list and exact checkpoint/tokenizer commits,
   GGUF hashes/runtime, compute/cache/adapter dtypes, original adapter checkpoint
   revisions, tensor schemas and byte cap. Validate conversion and four independent
   largest adapted workers at full context on the rented GPU profile.
2. Approve main/Armageddon clocks, inference/context limits, CPU/RAM/process/log
   budgets, concurrency, cutoff, replacement/repair policy, withdrawals, placement
   ties, appeals, privacy and retention. SDK development defaults remain provisional.
3. Rehearse actual isolated Docker builds and evaluation containers on Linux,
   PostgreSQL transactions/recovery, both agents pondering, GPU cancellation and
   suspension, a full bracket and backup/restore. Passing local mocks is insufficient.
4. Rehearse Stockfish traffic alongside organizer work with reserved CPU/RAM.
   Publish TLS/service URL and issue practice tokens under stable team IDs. A process
   supervisor, monitoring, incident ownership and tested backups are required for
   the confirmed continuous-availability requirement. No hosting was provisioned.
5. Calibrate internal practice opponent anchors under this service's engine/search
   and time settings; decide uncertainty/migration and abandoned-game policies.
   Current choices are explicit provisional implementation defaults.
6. Deliver hosted feedback early enough within the 24-hour development window.
   There is no measured 60-team practice completion time yet.
7. Decide whether a combined participant portal, statistical resource/tool metrics,
   structured tool traces, and automatic Git LFS asset resolution are needed.
   Present interfaces are the organizer console and private APIs/SDK; general
   tool counts/peak-resource metrics are not fully collected. Assets must be
   present in the captured source, and there is no withdrawal endpoint.

Relevant source: `game.py`, `service.py`, `bracket.py`, `inference.py`, `runner.py`,
`intake.py`, `workers.py`, `validation.py`, `store.py`, `config.py`, plus SDK
protocol/client/checker/schema and the separate Stockfish service. The PDF's
sections 8 and 14 inform the practice service; section 15's release gates remain
unmet until the deployment evidence above exists.
