# Architecture and development policy

The organizer owns the board, accepted history, clocks, outcomes, bracket and model selection. Harnesses own their prompts, tools and private process memory. The event uses one control plane per database, with a PostgreSQL advisory lock or a local SQLite file lock preventing simultaneous controllers.

| Component | Implementation |
| --- | --- |
| Rules and clocks | `game.py`: pinned python-chess, complete accepted history, monotonic receipt times |
| Bracket | `bracket.py`: persisted DAG, seeded entrant order and main-game colour balancing |
| State and audit | `store.py`, `service.py`: atomic transitions, worker leases and attempt generations |
| Shared inference | `inference.py`: entry-bound models/adapters, equal-weight team round robin |
| Harness execution | `runner.py`: JSONL processes, Docker isolation, paired pause/resume |
| Intake | `intake.py`: exact commit archive, safe adapter validation, immutable image capture |
| Validation | `validation.py`: private candidate rehearsal, report bound to artifact/configuration |
| Model workers | `workers.py`: pinned INT4 vLLM group and registered adapters |
| Console/API | `api.py`, `static/`: operator management, scoped team reports and replays |

No implementation code was copied from `llm_chess` or UNO. The spec's old documentation-only instructions were treated as source context; the user's request authorizes this implementation and supersedes its participant/practice scope.

## Participant inference and final answers

The gateway defaults to general inference (`decoding="text"`). Participants own
response formats, tool definitions, tool execution, and recursive agent loops.
Assistant responses retain native tool calls, and subsequent tool messages use
matching call IDs. The SDK starter shows a strict enum of legal UCI moves for the
final answer and offers an optional `generate_move()` helper. The organizer never
synthesizes that schema. Backend adaptation may compile a participant-supplied
scalar enum into an equivalent grammar; it does not bind general calls to chess.

Final requests may set `decoding="uci"` or `"candidate_index"` with or without
structured output. The existing move-evidence rule correlates the submitted move
with that recorded model selection for the same position, entry and execution
barrier. General planning/tool responses are recorded without chess-selection
errors. Queueing, clock charging, cancellation, frozen model routing, and context
accounting apply to every call, including tool rounds.

## Development defaults

| Setting | Default |
| --- | --- |
| Main clocks | 600 seconds each, no increment (10+0) |
| Armageddon | White 300 seconds, Black 180 seconds, no increment (5+3) |
| Invalid attempts | 3 cumulative faults per player per game |
| Match admission / model sequences | 2 concurrent matches / 4 active requests |
| Per-agent inference | One outstanding request, moving or pondering |
| Prompt / output / reasoning | No organizer token ceiling; participant controls, serving context and game clock apply |
| Protocol line / request | 65,536 bytes |
| Startup / shutdown / lease | 15 / 3 / 30 seconds |
| Container CPU / RAM / process cap | 1 CPU / 512 MiB / 64 processes |
| Writable workspace / stderr | 64 MiB tmpfs / 65,536 bytes total per harness |
| Captured source / image budget | 256 MiB expanded source, 10,000 members / 2 GiB saved image |
| Adapter | Optional; rank 1–32 when present; byte cap, dtype and shapes pending approval |
| Recovery | Hold an invalid attempt; operator authorizes a complete game replay |

These are configurable development choices. Official release requires explicit parameter approval and completed rehearsals. Source/image budgets are intake limits; event-specific changes require a reviewed code/configuration release. Private Git repositories use organizer-host credential helpers, never embedded HTTPS passwords. Builds have no network and need preloaded parent images and dependencies. Assets must be in the captured commit; Git LFS pointers are not automatically resolved.

## Competitive transitions

Only the side to move loses time. Tools, admission queueing, prompt processing, generation and action construction all count. The receipt time of a complete JSON line is authoritative and must be strictly before the deadline. Illegal moves leave the board unchanged and the clock running. A repeated action ID with identical content returns the original response without another increment; changed content is rejected.

Automatic repetition and fifty-move draws inspect the accepted current position; availability of a future draw claim does not end the game. Checkmate takes precedence. A timeout with insufficient mating material is a draw. Resignation is supported. Unsupported actions receive bounded correction. Move evidence must name a completed, authenticated inference trace whose entry, attempt, barrier, target FEN and decoded move match the action. UCI, JSON `uci` and a recorded zero-based candidate index are supported. This supports provenance review; it does not prove causal decision ownership.

Both harnesses receive every accepted position and full history. Off-turn inference is permitted; off-turn actions cannot commit. Earlier analysis for a hypothetical position can support a later action if its target FEN matches the current board. Suspension closes admission, freezes both process trees, settles clocks and cancels pending model work. Outputs that cross the suspension barrier are discarded. Resume warms both serving paths, preserves the same harness processes and clocks, and sends a new observation.

An inference worker outage suspends the pair instead of declaring a participant loss. A lost harness, failed execution barrier or expired worker lease invalidates the infrastructure attempt and holds the match. Restart cannot reconstruct private harness memory and never silently resumes it. Already accepted games, including a main draw, remain accepted; replaying a failed Armageddon preserves its phase and swapped colours.

Each bracket match has one advancing winner. A main draw starts Armageddon; a drawn Armageddon advances Black while retaining the chess draw. Only accepted main games count toward colour balance. Byes do not create a game or loss. New tournaments require two losses for elimination: if the undefeated finalist loses the first grand final, a reset final is created using the deciding game's type and time control, with its colors swapped. For N entrants the completed bracket has 2N−2 decisive matches without a reset, or 2N−1 with a reset. Teams eliminated in the same losers-bracket round share a competition rank; an eight-entry bracket ranks 1, 2, 3, 4, 5, 5, 7, 7. Existing v1 tournament snapshots retain their original no-reset policy. Exactly one hosted PvP practice tournament is allowed; final seeding depends on its published random seed, independently of practice performance.

## Isolation, persistence and limits

Containers run without network, GPU devices, host credentials or a Docker socket. A read-only mount exposes an inference-only Unix HTTP socket. Authentication independently scopes that endpoint to one entry and attempt. Containers use a read-only root, non-root UID, capability removal, no privilege escalation, bounded resources, private IPC and a bounded tmpfs. Source capture and builds belong on a separate host. Runtime image IDs, source and adapter hashes are frozen in entries.

Separate worker endpoints serve unrelated bases; requests for the same exact base reach that runtime's continuous batcher with the entry's registered adapter alias. No participant-supplied model selector reaches a worker. vLLM prefix caching is disabled. Model and tokenizer revisions, runtime, quantization, compute/cache/adapter precision and measured GPU memory shares must be fixed before approval. The vLLM launcher allocates rank-32 capacity; actual rank-1-through-32 adapter compatibility must be demonstrated, not inferred.

PostgreSQL uses an advisory transaction lock for state mutations; result acceptance, loss accounting and downstream match release happen in one transaction. SQLite/WAL serves local development. Records contain frozen policy without database credentials or host artifact-root paths. The store is intentionally simple and serializes organizer mutations; high-volume tuning requires profiling before changes to these invariants.

Operator export includes private traces, PGNs, attempts and audit events. Team endpoints reveal only that team's usage, its harness diagnostics and games involving its entries. Prompt/response reads are scoped to the originating agent. The console uses authenticated state, external static assets under a restrictive content policy, and memory-only credentials.

Withdrawal policy, adapter schedule, participant trace visibility, retention, appeals and practice feedback deadlines still require event approval. Joint placements by losers-bracket round and the swapped-color final replay are now confirmed. There is no withdrawal route, automatic rating or public participant portal in this repository. The release gate also requires a human provenance review and a published privacy policy.

The A100 GGUF preparation is documented in `deploy/runpod/README.md`. The gateway limits active requests independently per model worker while retaining the global sequence cap and team-fair queue. A saturated base does not block admission to a free base. llama.cpp entries use organizer-bound per-request LoRA slot IDs, with explicit empty adapter lists for base-only entries; aliases are not treated as separate llama.cpp models. GGUF workers remain development-only pending conversion, architecture compatibility and GPU rehearsals.
