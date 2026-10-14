#!/usr/bin/env bash
set -euo pipefail
ARENA_SOURCE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
CHESS_LOCAL_ROOT="${CHESS_LOCAL_ROOT:-$ARENA_SOURCE/data/local}"
: "${CHESS_CONFIG:?Set the local arena configuration path}"
: "${CHESS_BUILDER_URL:?Set the isolated builder Docker endpoint, e.g. ssh://builder@chess-builder}"
exec bash "$ARENA_SOURCE/deploy/local/run.sh" chess-arena --config "$CHESS_CONFIG" prepare \
    --builder-url "$CHESS_BUILDER_URL" --runtime-source "$CHESS_LOCAL_ROOT/converter" \
    --base-configs "$CHESS_LOCAL_ROOT/base-configs" "$@"
