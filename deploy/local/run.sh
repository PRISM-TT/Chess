#!/usr/bin/env bash
set -euo pipefail
ARENA_SOURCE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
CHESS_LOCAL_ROOT="${CHESS_LOCAL_ROOT:-$ARENA_SOURCE/data/local}"
CHESS_UV="${CHESS_UV:-$CHESS_LOCAL_ROOT/tools/uv}"
[[ -x "$CHESS_UV" ]] || CHESS_UV="$(command -v uv)"
export UV_PROJECT_ENVIRONMENT="$CHESS_LOCAL_ROOT/venv"
exec "$CHESS_UV" run --project "$ARENA_SOURCE" --no-sync --offline "$@"
