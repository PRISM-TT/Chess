#!/usr/bin/env bash
set -euo pipefail
ARENA_SOURCE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
CHESS_ROOT="${CHESS_ROOT:-/workspace/chess}"
CHESS_UV="${CHESS_UV:-$CHESS_ROOT/tools/uv}"
[[ -x "$CHESS_UV" ]] || CHESS_UV="$(command -v uv)"
export UV_PROJECT_ENVIRONMENT="$CHESS_ROOT/venv"
exec "$CHESS_UV" run --project "$ARENA_SOURCE" --no-sync --offline "$@"
