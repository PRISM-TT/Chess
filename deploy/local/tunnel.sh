#!/usr/bin/env bash
set -euo pipefail
: "${CHESS_RUNPOD_SSH_HOST:?Set the full-SSH host alias (not ssh.runpod.io)}"
CHESS_SSH_OPTIONS=()
if [[ -n "${CHESS_RUNPOD_SSH_PORT:-}" ]]; then
    CHESS_SSH_OPTIONS+=(-p "$CHESS_RUNPOD_SSH_PORT")
fi
if [[ -n "${CHESS_RUNPOD_SSH_KEY:-}" ]]; then
    CHESS_SSH_OPTIONS+=(-i "$CHESS_RUNPOD_SSH_KEY")
fi
exec ssh -N -T -o BatchMode=yes -o ExitOnForwardFailure=yes \
    -o ServerAliveInterval=10 -o ServerAliveCountMax=3 \
    "${CHESS_SSH_OPTIONS[@]}" -L 127.0.0.1:18080:127.0.0.1:18080 "$CHESS_RUNPOD_SSH_HOST"
