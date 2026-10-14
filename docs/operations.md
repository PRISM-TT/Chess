# Organizer operations

## Local service and credentials

Run the arena from the repository root so configured relative paths resolve consistently. `serve` binds to loopback by default. `/health` reports basic control-plane health; it does not attest model capacity. Use the console's Release checks page or `chess-arena --config CONFIG check-release` for the configuration audit (exit 1 while incomplete).

An operator credential comes from `CHESS_OPERATOR_TOKEN` or the generated owner-only local file. Team credentials are returned once on registration, stored as hashes, and can be rotated through the operator API. Each game receives separate expiring inference credentials; these are not operator or team credentials. Set `CHESS_DATABASE_URL` to override the configured SQLite location, for example `sqlite:////srv/chess/data/arena.db`. Keep the database on persistent local disk with access restricted to the organizer.

For deployment, follow [RunPod setup](../deploy/runpod/README.md) and
[Linux organizer setup](../deploy/local/README.md). Supervise the arena locally,
the isolated builder VM separately, and the native manager on the Pod. RunPod
manager access uses full SSH forwarding; model ports are never exposed publicly.
The manager token is distinct from operator, team and game credentials.

## Capture, build and freeze

Register teams, then import `team_id,repository_url,commit_sha` CSV rows with
`chess-arena prepare`. Each exact commit supplies its root `submission.json`,
Dockerfile, vendored dependencies and optional adapter directory. Intake downloads
and validates submissions locally, builds offline in the builder VM, and loads
immutable images into the local runtime daemon. Model GGUFs remain on RunPod.

Adapter conversion uses clean pinned llama.cpp source and pinned original base
configuration files. It never imports participant Python. The source, adapter
configuration, converted GGUF, converter and base identities are frozen in a
content-addressed transfer bundle. RunPod verifies and caches it before validation.
A converted adapter that fails its live startup check cannot fall back to base-only
inference. Publish tensor schemas, dtype, byte cap and original checkpoint pins
before admitting adapters.

Preparation runs the existing private Docker validation fixture, including
handshake, inference, legal moves, correction, pondering, cancellation,
suspension/resume and shutdown. Repeated imports reuse completed capture, build,
conversion and validation stages. They verify/load images and restore missing
remote cache entries. Rows fail independently; reports contain per-row results.
Preparation never starts an event tournament.

Human provenance review remains required. `--provenance-reviewed-by REVIEWER_ID`
attests a completed review; it does not perform a scan. A successful execution
report without this attestation remains `awaiting_provenance`. A valid entry is
bound to exact source, image, adapter and release configuration. A later candidate
never overwrites an earlier tournament snapshot. The aware-UTC submission cutoff
still applies to new captures and capture retries.

The old `capture`, `build`, `load-image`, `validate` and `record-validation` commands
remain available for individual organizer operations. Shared `model-worker` and
static `gguf-worker` commands are development fixtures, not the official RunPod
execution path.

## Tournaments and incident controls

Create a tournament in the console, choose one entry per team, record the seed and start evaluation. Only one hosted practice bracket can be created. Development rehearsal brackets use the final kind to avoid consuming the actual hosted practice slot. Official mode always enforces release gates and excludes internal rehearsal entries.

Operator suspension preserves processes and clocks. Resume checks both harnesses and model paths before restarting. If a harness state is lost, invalidate the attempt with a reason, then explicitly authorize a whole-game retry. The match keeps its phase and colours. Retry does not roll back an already accepted main draw or apply another tournament loss. A late worker cannot invalidate or complete a newer attempt.

On restart, nonterminal attempts from the previous boot become invalid and their matches are held. The runner removes exact persisted Docker container names from previous boots before admitting play. Review each held attempt in the console and authorize replay only under the published recovery policy. `replay-game` denotes the approved whole-game replay outcome; an operator still initiates it. No automatic competitive recovery is claimed.

Changing the admission limit through `POST /v1/operator/capacity` stops new admissions while existing games finish. It is bounded by the configured rehearsed maximum and audited. To force an immediate reduction, suspend selected active games using the paired barrier. A queue wait itself never suspends clocks.

Export a tournament through `GET /v1/operator/tournaments/TOURNAMENT_ID/export`; it includes immutable entries, policy, game attempts, private inference traces, PGNs and audit events. Export is operator-only. Protect it as private event data. Team reports and their game PGNs are available through scoped team endpoints. Stderr is bounded and retained per harness in the attempt record and its owner's report.

## Backup and recovery

Pause or stop admissions and settle active games according to the incident policy before taking an event backup. Use Python's `sqlite3.Connection.backup()` to snapshot the configured SQLite database, including committed WAL contents. Do not copy only a live `.db` file. Preserve the artifact directory, configuration, immutable model identities, private reports and operator secrets alongside that snapshot through the organizer's approved secure backup process. Store backups outside the builder and participant mounts. Rehearse restoring the snapshot on the final Linux host.

Restore into an isolated test deployment first. Verify source/image/adapter hashes, inspect accepted results and losses, and confirm duplicate completion cannot change them. A restored move log reconstructs the board, not private harness memory; active games become held invalid attempts and require an approved replay. Record the incident and backup boundary in the operator audit. Retention periods, recovery objectives and appeal access are event policy decisions, gated before official publication.

## Official release requirements

Use an approved configuration with persistent SQLite/WAL on local disk, dedicated remote Q4_K_M workers,
pinned GGUF SHA-256 identities, runtime and compatibility patch, original adapter
checkpoint revisions, dtypes/tensor schemas, and a frozen rehearsed GPU profile.
Confirm clocks, correction/resource budgets, cutoff and whole-game replay policy.
Run `check-release` before creating an official bracket; all rehearsal flags start
false and must be supported by evidence.

Required remote checks are `dedicated_capacity`, `four_largest_workers`,
`adapter_conversion`, `remote_lifecycle`, `remote_cancellation` and
`remote_recovery`. Existing checks for pondering, cancellation, suspension,
container/build isolation, full bracket, recovery, backup/restore, tool provenance
and privacy remain. Include four largest adapted workers at full serving contexts.
A successful mock or earlier shared-worker probe does not certify these checks.

Back up the local database and original/converted adapter artifacts plus the Pod's
model manifest, configuration and persistent storage. Changing a profile requires
regenerating the local configuration and revalidating entries. Lost remote state
never silently resumes a game or penalizes a participant; use the published held
attempt/replay procedure.
