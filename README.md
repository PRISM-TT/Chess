# Chess Arena

Organizer-owned inference and tournament evaluation for Triad Tactics, implemented from the event design specification. Participant SDKs and guides live in `~/chessSDK`; personal Stockfish practice and ratings now live in the separate `~/stockfishAPI` service. See the [completeness audit](docs/completeness-audit.md).

The working development service includes authoritative chess games, normal clocks, bounded move correction, authenticated inference, long-lived harness supervision, frozen entries, persisted double elimination, Armageddon, private reports, PGN export and an operator console. Official tournaments are blocked until the release configuration and hardware rehearsals are approved.

## Run locally

Install uv 0.11.28. The project defaults to Python 3.12 on macOS or Linux;
uv creates the environment from the committed `uv.lock`:

```sh
cd ~/Chess
uv sync --locked --extra dev
uv run --locked chess-arena --config config/development.json serve
```

Open <http://127.0.0.1:8000>. Retrieve the generated operator credential with `uv run --locked chess-arena token`. It lives in `data/operator-token` with owner-only permissions; the browser holds it in memory. `CHESS_OPERATOR_TOKEN` can supply a deployment secret instead.

To run a complete internal four-entry rehearsal:

```sh
uv run --locked chess-arena demo --teams 4 --run
```

The mock model chooses deterministic legal moves solely for organizer tests. The controller always validates the harness action and never supplies a fallback move. These internal processes run without container isolation and are excluded from official entries.

## Test with Horizon

Current upstream llama.cpp supports K2 Horizon (merged October 6, 2026). The local `llama-server` and `llama-cli` builds use upstream commit `097cf33d9499b1eade67d51e16d7c75427e7b267` with Metal support, keeping the model resident and supporting concurrent requests. The gateway controls reasoning per request and defaults to disabled thinking.

Start that worker:

```sh
/Users/pixel/Downloads/llama.cpp/build/bin/llama-server \
  -m /Users/pixel/Downloads/K2-Horizon-4B-Q4_K_M.gguf \
  -c 4096 -ngl 99 -np 4 --host 127.0.0.1 --port 8081 \
  --alias horizon-dev --jinja --reasoning auto --temp 0.2 --no-webui
```

Four slots share the total context allocation, so this development registry sets a **1,024-token per-request context**. There is no organizer-imposed prompt, output or reasoning token ceiling; participants choose their own budgets or leave them uncapped within the serving context and game clock. Prompt accounting uses the server's template and tokenizer. `config/horizon-development.json` records the local GGUF hash and runtime version; update these if either artifact changes. This static local GGUF path does not qualify as the official dedicated remote runtime.

The gateway disables thinking by default for llama.cpp, including warm-up. Participants can set `reasoning_effort` to `none`, `low`, `medium`, or `high` on an inference request to adjust thinking per turn; omission or `null` selects `none`. Start the worker with `--reasoning auto` so requests can enable thinking. The gateway applies the same thinking settings to prompt token accounting and generation. This control is supported only by the llama.cpp development backend; other backends reject explicit effort values at admission. Thinking consumes the request's existing output-token allowance and the player's clock, so a small budget can expire before a final answer appears.

Move decoding excludes complete `<ifm|think>`, `<ifm|think_fast>`, `<ifm|think_faster>` and `<think>` blocks. It also handles a closing reasoning tag left in the content by the fork, such as `</ifm|think_faster>0`, without treating reasoning text as the final move. In UCI mode, a single legal SAN token such as `e4` is also parsed against the exact target position and normalized to UCI; prose, ambiguous answers, illegal SAN and invalid indices still produce no selection. Private traces retain the original content and token usage plus the decoded format.

The SDK starter explicitly sends a strict legal-move enum through `response_format` for its final answer. The gateway imposes no chess response schema: general calls default to `decoding="text"` and may return free text, custom structured output, or native `tool_calls`. Participants execute tools locally and may repeat calls during their turn. `decoding="uci"` or `"candidate_index"` identifies a final move selection for the existing action/evidence check without imposing structured output. Candidate legality and final action legality remain organizer checks. For participant-supplied scalar enums, llama.cpp can use an equivalent JSON literal grammar with thinking disabled; enabled reasoning keeps the schema path. Tool definitions and tool-result messages are included in template/token accounting and generation, and private traces retain assistant messages, schemas, usage, and reasoning controls. The organizer imposes no generation token ceiling or fixed generation wall-time timeout; participant budgets, model context and the game clock apply. See the SDK guides in `~/ChessSDK/docs/custom-agents.md` and `~/ChessSDK/docs/reasoning.md`.

In another terminal:

```sh
uv run --locked chess-arena --config config/horizon-development.json serve --port 8002
uv run --locked python scripts/rehearse_tournament.py \
  --url http://127.0.0.1:8002 --model horizon-dev \
  --report reports/horizon-tournament.json
```

The Horizon fixture uses a six-ply draw limit to exercise both main and Armageddon games quickly. Ordinary development settings have no ply limit. Tournament exports contain private prompts and should stay with organizers.

## Verification

### Local harness comparison and rating batch

With the Horizon worker above and `~/stockfishAPI` running on port 8003, run the
actual participant harness against Stockfish and display its authoritative game
in the console:

```sh
uv run --locked chess-arena --config config/horizon-development.json compare \
  --harness /Users/pixel/chessEngine --model horizon-dev \
  --stockfish-token-file /Users/pixel/stockfishAPI/data/operator-token \
  --level 10 --seconds 600 --port 8000
```

Use a separate development configuration/database for a batch, with
`max_plies: null`, a 180-second main clock on each side, and appropriate
Armageddon clocks. Add `--batch --seconds 180 --port 8004` to run a two-entry
self-play bracket followed by White/Black pairs at Stockfish API levels 3, 5 and
7. The frontend shows progress, games and the estimate. Self-play draws can add
Armageddon games. PGNs, inference evidence and reports are retained locally in
`reports/`; the batch summary is `reports/horizon-evaluation.json`.

The estimate measures the model **plus the native-search harness**, conditional
on this hardware, time control and the API's uncalibrated opponent anchors.
Self-play does not establish absolute strength and is excluded from the fit.
Completed Stockfish games use a logistic expected-score performance fit, with
an approximate profile-likelihood interval. All-win or all-loss samples have no
finite point estimate and instead report a one-sided bound. The service's
per-team incremental rating is separate from the batch performance estimate;
neither is calibrated human/FIDE Elo. Local harness execution and practice API
access are restricted to development mode.

```sh
uv run --locked --extra dev pytest -q
uv run --locked --extra dev ruff check src tests scripts
```

The automated suite covers the arena and dedicated inference lifecycle. Game fixtures cover history-sensitive draws, mate precedence, strict clock boundaries, increments, duplicate and stale actions, promotions, castling and en passant. Bracket fixtures cover 2–65 entrants, byes, duplicate worker completion, conditional final replay with swapped colors, and joint placements. Integration checks run actual local harness processes, prove they stop during suspension, and test recovery, credential boundaries and inference evidence. Horizon regressions cover reasoning-tag cleanup, per-request thinking controls, matching prompt accounting, and truncated reasoning without a fallback selection. GGUF regressions cover source-bound adapter slots, fail-closed routing and per-model admission limits.

The supplied Horizon model completed a two-entry bracket with **four games, 24 accepted moves and zero invalid moves**. All accepted moves matched authenticated Horizon outputs. A separate real-model lifecycle rehearsal passed handshake, inference, correction, off-turn pondering, cancellation, paired suspension/resume and cooperative shutdown. Reports are retained locally in `reports/horizon-smoke.json` and `reports/horizon-tournament.json`.

The updated upstream runtime completed an actual `ChessEngine` two-entry fixture with **five games, 30 accepted moves, 45 inference requests and zero invalid moves or failed requests**, including the Armageddon final replay. The replay preserved the deciding game type/time control and swapped its colors. Evidence is retained in `reports/upstream-k2-smoke.json` and `reports/upstream-k2-harness-rehearsal.json`. This six-ply local Metal fixture does not establish A100 capacity or adapter compatibility.

Docker execution, isolated builds, PostgreSQL integration, dedicated RunPod capacity and PEFT-to-GGUF LoRA serving require deployment rehearsals. Automated tests verify their command and transaction boundaries; they do not establish those hardware/runtime guarantees. No other model download is needed for the current local tests.

## Organizer operations

See [the operations runbook](docs/operations.md) for intake, separate builds, adapter workers, validation, recovery, backups and the release checklist. [Architecture and development policy](docs/architecture.md) records the implemented defaults and ownership boundaries.

Chess deployment now splits local Docker execution from dedicated RunPod
inference. [RunPod setup](deploy/runpod/README.md) downloads the four existing
approved GGUFs and starts a native worker manager; [Linux organizer setup](deploy/local/README.md)
provisions an isolated builder VM, prepares CSV submissions and runs the arena.
Each player receives a fresh llama.cpp process per game attempt, including
same-model opponents, Armageddon and replays. LoRAs are captured/converted locally,
uploaded once and cached on RunPod. Default capacity is two matches/four workers;
higher concurrency requires a measured GPU profile. The participant Unix-socket
API and normal clock accounting remain unchanged. Real dedicated GPU capacity,
adapter compatibility and Linux Docker rehearsals remain release requirements.

`.venv`, databases, captured artifacts, credentials and private reports are ignored by Git. The implementation is on `codex/chess-arena`; no participant SDK is included.
