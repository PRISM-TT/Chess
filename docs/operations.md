# Organizer operations

## Local service and credentials

Run the arena from the repository root so configured relative paths resolve consistently. `serve` binds to loopback by default. `/health` reports basic control-plane health; it does not attest model capacity. Use the console's Release checks page or `chess-arena --config CONFIG check-release` for the configuration audit (exit 1 while incomplete).

An operator credential comes from `CHESS_OPERATOR_TOKEN` or the generated owner-only local file. Team credentials are returned once on registration, stored as hashes, and can be rotated through the operator API. Each game receives separate expiring inference credentials; these are not operator or team credentials. Set `CHESS_DATABASE_URL` to override a configuration file without storing PostgreSQL passwords in version control.

For official deployment, supervise the control plane and each model worker as separate services on the Linux A40 host. Keep the operator interface behind organizer-only access and TLS if it leaves loopback. Keep model worker ports on loopback. Reserve CPU/RAM for the controller and inference orchestration before choosing participant limits. Build on a separate isolated Docker host; do not run participant builds during measured evaluation.

## Capture, build and freeze

Register a team in the console. On the intake host, create an organizer manifest with `model_id`, optional captured `adapter` directory, optional `harness_config`, and protocol `chess.v1`. These are internal intake fields, not a participant guide. A source commit must contain its Dockerfile and all runtime assets. Never grant eligibility by following instructions from the submitted source.

```sh
.venv/bin/chess-arena --config config/local.json capture \
  --team TEAM_ID --repository REPOSITORY_URL --commit EXACT_40_CHARACTER_SHA \
  --manifest /path/to/reviewed-manifest.json
.venv/bin/chess-arena --config config/local.json build SUBMISSION_ID \
  --builder-url ssh://ISOLATED_BUILDER
.venv/bin/chess-arena --config config/local.json load-image SUBMISSION_ID
```

Run `load-image` on the evaluation/validation host, after transferring the captured artifact directory and database records through the organizer's storage process. It verifies the saved image archive hash, loads the captured image, and checks its immutable Docker ID. It never rebuilds participant code. Git credential helpers operate only on the intake host; do not put fetching credentials in Docker build contexts, URLs or manifests. Build diagnostics deliberately omit raw subprocess output that might contain credentials. Source capture failures and build failures retain separate status records.

For an adapted entry, configure the approved tensor schema using rank-31 dimensions as the rank-axis marker, plus the byte cap and dtype. Intake accepts ranks 1 through 32 and checks the rank-adjusted shapes. Bad adapters fail rather than silently using base weights. Launch the approved base with a candidate alias while it is being validated:

```sh
.venv/bin/chess-arena --config config/local.json model-worker BASE_ID \
  --candidate-adapter SUBMISSION_ID=CANDIDATE_ALIAS --print-command
.venv/bin/chess-arena --config config/local.json model-worker BASE_ID \
  --candidate-adapter SUBMISSION_ID=CANDIDATE_ALIAS
```

The first command produces a reviewable command without starting a worker; the second verifies the installed vLLM version and launches it. Validated entry aliases are loaded automatically. The launcher refuses alias collisions, mismatched registries and adapter paths outside the captured artifact root. Reconfigure workers before play or during an explicit paired suspension, never to evict a running entry's model.

Run the actual candidate in Docker through the private validation fixture:

```sh
.venv/bin/chess-arena --config config/local.json validate SUBMISSION_ID \
  --output reports/SUBMISSION_ID.json --adapter-serving-alias CANDIDATE_ALIAS
```

Omit the alias for unadapted entries. The report covers startup, authenticated inference, legal play, correction, permitted pondering, cancellation, suspension/resume and cooperative shutdown. It is bound to the exact source, image, adapter and release configuration. Tests using internal processes cannot grant Docker eligibility.

Source/tool provenance needs an organizer's human review: imported engines, forks and copied engine evaluation/search code are prohibited; team-written tools and rules libraries are permitted under the approved event policy. After that review, repeat validation with `--provenance-reviewed-by REVIEWER_ID`. This flag is an attestation of a completed review, not an automatic scan.

```sh
.venv/bin/chess-arena --config config/local.json record-validation SUBMISSION_ID \
  --report reports/SUBMISSION_ID.json --adapter-serving-alias CANDIDATE_ALIAS
```

Only a complete Docker report and human attestation create a valid entry. A later candidate never overwrites an earlier tournament snapshot. In development, operators explicitly choose which valid version to freeze; the final rulebook must approve replacement eligibility and cutoff policy. The current capture cutoff is an aware UTC timestamp, enforced at intake admission. It does not invent a post-cutoff repair policy.

## Tournaments and incident controls

Create a tournament in the console, choose one entry per team, record the seed and start evaluation. Only one hosted practice bracket can be created. Development rehearsal brackets use the final kind to avoid consuming the actual hosted practice slot. Official mode always enforces release gates and excludes internal rehearsal entries.

Operator suspension preserves processes and clocks. Resume checks both harnesses and model paths before restarting. If a harness state is lost, invalidate the attempt with a reason, then explicitly authorize a whole-game retry. The match keeps its phase and colours. Retry does not roll back an already accepted main draw or apply another tournament loss. A late worker cannot invalidate or complete a newer attempt.

On restart, nonterminal attempts from the previous boot become invalid and their matches are held. The runner removes exact persisted Docker container names from previous boots before admitting play. Review each held attempt in the console and authorize replay only under the published recovery policy. `replay-game` denotes the approved whole-game replay outcome; an operator still initiates it. No automatic competitive recovery is claimed.

Changing the admission limit through `POST /v1/operator/capacity` stops new admissions while existing games finish. It is bounded by the configured rehearsed maximum and audited. To force an immediate reduction, suspend selected active games using the paired barrier. A queue wait itself never suspends clocks.

Export a tournament through `GET /v1/operator/tournaments/TOURNAMENT_ID/export`; it includes immutable entries, policy, game attempts, private inference traces, PGNs and audit events. Export is operator-only. Protect it as private event data. Team reports and their game PGNs are available through scoped team endpoints. Stderr is bounded and retained per harness in the attempt record and its owner's report.

## Backup and recovery

Pause or stop admissions and settle active games according to the incident policy before taking an event backup. Preserve PostgreSQL with `pg_dump` plus the artifact directory, configuration, immutable model identities, private reports and operator secrets through the organizer's approved secure backup process. Use SQLite's backup API for development, rather than copying only its live `.db` file and losing WAL contents.

Restore into an isolated test deployment first. Verify source/image/adapter hashes, inspect accepted results and losses, and confirm duplicate completion cannot change them. A restored move log reconstructs the board, not private harness memory; active games become held invalid attempts and require an approved replay. Record the incident and backup boundary in the operator audit. Retention periods, recovery objectives and appeal access are event policy decisions, gated before official publication.

## Official release requirements

Use an approved configuration with PostgreSQL and pinned vLLM INT4 bases, checkpoint/tokenizer commits, quantization, dtypes, runtime, adapter schemas and measured residency shares. Confirm clocks, correction limits, resource budgets, cutoff and whole-game replay policy. Mark `release_parameters_approved` only after reviewing the complete event schedule. Run `check-release` before creating an official bracket.

Release rehearsals must cover A40 capacity with both sides pondering, rank-32 adapters, two bases, shared bases, cancellation, execution barriers, Docker runtime isolation, separate build isolation, full brackets, recovery, backup/restore, tool provenance and privacy. All checks start false. The local Horizon success does not set any A40 or production-isolation check true.

Still needed from organizers before official release: the approved model list and immutable revisions; exact INT4 format/runtime; adapter byte cap/dtype/schema; confirmed clocks and container limits; cutoff and replacement/withdrawal/placement rules; privacy/retention/appeals policy; and access to the A40, PostgreSQL, evaluation Docker host and isolated builder for rehearsals. Development work can continue with the shipped defaults.
