#!/usr/bin/env bash
set -euo pipefail
: "${CHESS_RUNPOD_SSH_HOST:?Set the full-SSH host alias (not ssh.runpod.io)}"
exec ssh -N -T -o BatchMode=yes -o ExitOnForwardFailure=yes \
    -o ServerAliveInterval=10 -o ServerAliveCountMax=3 \
    -L 127.0.0.1:18080:127.0.0.1:18080 "$CHESS_RUNPOD_SSH_HOST"
