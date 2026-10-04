# Chess Arena

Organizer-owned inference and tournament evaluation for Triad Tactics, implemented from the event design specification. Participant SDKs and guides live in `~/chessSDK`; personal Stockfish practice and ratings now live in the separate `~/stockfishAPI` service. See the [completeness audit](docs/completeness-audit.md).

The working development service includes authoritative chess games, normal clocks, bounded move correction, authenticated inference, long-lived harness supervision, frozen entries, persisted double elimination, Armageddon, private reports, PGN export and an operator console. Official tournaments are blocked until the release configuration and hardware rehearsals are approved.

## Run locally

Python 3.11+ on macOS or Linux:

```sh
cd ~/Chess
python3 -m venv .venv
.venv/bin/pip install -r requirements.lock
.venv/bin/pip install --no-deps -e .
.venv/bin/chess-arena --config config/development.json serve
```

Open <http://127.0.0.1:8000>. Retrieve the generated operator credential with `.venv/bin/chess-arena token`. It lives in `data/operator-token` with owner-only permissions; the browser holds it in memory. `CHESS_OPERATOR_TOKEN` can supply a deployment secret instead.

To run a complete internal four-entry rehearsal:

```sh
.venv/bin/chess-arena demo --teams 4 --run
```

The mock model chooses deterministic legal moves solely for organizer tests. The controller always validates the harness action and never supplies a fallback move. These internal processes run without container isolation and are excluded from official entries.

## Test with Horizon

The supplied K2-Horizon fork works. Its `llama-server` target was built from the existing checkout to keep the model resident and support concurrent requests, using the same model and disabled reasoning as the working CLI invocation.

Start that worker:

```sh
/Users/pixel/Downloads/llama.cpp-k2-horizon/build/bin/llama-server \
  -m /Users/pixel/Downloads/K2-Horizon-4B-Q4_K_M.gguf \
  -c 4096 -ngl 99 -np 4 --host 127.0.0.1 --port 8081 \
  --alias horizon-dev --jinja --reasoning off --temp 0.2 --no-webui
```

Four slots share the total context allocation, so this development registry sets a **1,024-token per-request context**, a 768-token prompt ceiling and 128-token output ceiling. Prompt limits use the server's template and tokenizer. `config/horizon-development.json` records the local GGUF hash and fork version; update these if either artifact changes. This GGUF path does not qualify as the official shared-LoRA runtime.

In another terminal:

```sh
.venv/bin/chess-arena --config config/horizon-development.json serve --port 8002
.venv/bin/python scripts/rehearse_tournament.py \
  --url http://127.0.0.1:8002 --model horizon-dev \
  --report reports/horizon-tournament.json
```

The Horizon fixture uses a six-ply draw limit to exercise both main and Armageddon games quickly. Ordinary development settings have no ply limit. Tournament exports contain private prompts and should stay with organizers.

## Verification

```sh
.venv/bin/pytest -q
.venv/bin/ruff check src tests scripts
```

Current validation: 102 automated tests pass. Game fixtures cover history-sensitive draws, mate precedence, strict clock boundaries, increments, duplicate and stale actions, promotions, castling and en passant. Bracket fixtures cover 2–65 entrants, byes, duplicate worker completion and the single grand final without reset. Integration checks run actual local harness processes, prove they stop during suspension, and test recovery, credential boundaries and inference evidence.

The supplied Horizon model completed a two-entry bracket with **four games, 24 accepted moves and zero invalid moves**. All accepted moves matched authenticated Horizon outputs. A separate real-model lifecycle rehearsal passed handshake, inference, correction, off-turn pondering, cancellation, paired suspension/resume and cooperative shutdown. Reports are retained locally in `reports/horizon-smoke.json` and `reports/horizon-tournament.json`.

Docker execution, remote builds, PostgreSQL integration and INT4/rank-31 serving on an A40 require deployment rehearsals. Automated tests verify their command and transaction boundaries; they do not establish those hardware/runtime guarantees. No other model download is needed for the current local tests.

## Organizer operations

See [the operations runbook](docs/operations.md) for intake, separate builds, adapter workers, validation, recovery, backups and the release checklist. [Architecture and development policy](docs/architecture.md) records the implemented defaults and ownership boundaries.

`.venv`, databases, captured artifacts, credentials and private reports are ignored by Git. The implementation is on `codex/chess-arena`; no participant SDK is included.
