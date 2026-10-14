#!/usr/bin/env bash
# Run from the unpacked organizer source on an Ubuntu RunPod PyTorch/CUDA Pod.
set -euo pipefail
umask 077
ARENA_SOURCE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
CHESS_ROOT="${CHESS_ROOT:-/workspace/chess}"
export CHESS_MODEL_DIR="$CHESS_ROOT/models"
mkdir -p "$CHESS_ROOT" "$CHESS_ROOT/reports" "$CHESS_ROOT/runtime" "$CHESS_ROOT/adapters" "$CHESS_ROOT/manager"
command -v nvidia-smi >/dev/null
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
if ! command -v nvcc >/dev/null && [[ -x /usr/local/cuda/bin/nvcc ]]; then
    export PATH="/usr/local/cuda/bin:$PATH"
fi
command -v nvcc >/dev/null || { echo 'Use a CUDA development template with nvcc.' >&2; exit 1; }
if [[ "$(id -u)" != 0 ]]; then
    echo 'Run setup as root inside the Pod so it can install compiler packages.' >&2
    exit 1
fi
apt-get update
DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
    ca-certificates git cmake ninja-build build-essential libcurl4-openssl-dev \
    python3-dev curl
source "$ARENA_SOURCE/deploy/uv.sh"
chess_require_uv "$CHESS_ROOT/tools"
export UV_PROJECT_ENVIRONMENT="$CHESS_ROOT/venv"
"$CHESS_UV" sync --project "$ARENA_SOURCE" --locked --extra runpod --python "${CHESS_PYTHON:-3.12}"
"$CHESS_UV" run --project "$ARENA_SOURCE" --no-sync --offline python "$ARENA_SOURCE/deploy/runpod/download_models.py"

build_runtime() {
    local runtime_name="$1" runtime_repo="$2" runtime_revision="$3"
    local runtime_path="$CHESS_ROOT/runtime/$runtime_name"
    if [[ ! -d "$runtime_path/.git" ]]; then
        git init "$runtime_path"
        git -C "$runtime_path" remote add origin "$runtime_repo"
    fi
    git -C "$runtime_path" fetch --depth 1 origin "$runtime_revision"
    git -C "$runtime_path" checkout --detach "$runtime_revision"
    local compatibility_patch="$ARENA_SOURCE/deploy/runpod/patches/k2-thinking-end-tags.patch"
    if ! git -C "$runtime_path" apply --reverse --check "$compatibility_patch" >/dev/null 2>&1; then
        git -C "$runtime_path" apply --check "$compatibility_patch"
        git -C "$runtime_path" apply "$compatibility_patch"
    fi
    sha256sum "$compatibility_patch" > "$CHESS_ROOT/reports/$runtime_name-patch-sha256.txt"
    cmake -S "$runtime_path" -B "$runtime_path/build" -G Ninja \
        -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCHITECTURES:-80}" -DLLAMA_OPENSSL=ON \
        -DCMAKE_BUILD_TYPE=Release
    cmake --build "$runtime_path/build" --parallel "${BUILD_JOBS:-8}" \
        --target llama-server
    "$runtime_path/build/bin/llama-server" --version > "$CHESS_ROOT/reports/$runtime_name-version.txt" 2>&1
}
build_runtime upstream https://github.com/ggml-org/llama.cpp.git \
    097cf33d9499b1eade67d51e16d7c75427e7b267
if [[ ! -f "$CHESS_ROOT/manager-config.json" ]]; then
    "$CHESS_UV" run --project "$ARENA_SOURCE" --no-sync --offline python "$ARENA_SOURCE/deploy/runpod/serve.py" --write-config \
        --profile "${CHESS_GPU_PROFILE:-$ARENA_SOURCE/deploy/runpod/gpu-profile.example.json}"
fi
echo "Setup complete. Review the GPU profile, then run: UV_PROJECT_ENVIRONMENT=$CHESS_ROOT/venv $CHESS_UV run --project $ARENA_SOURCE --no-sync --offline python $ARENA_SOURCE/deploy/runpod/serve.py --config $CHESS_ROOT/manager-config.json"
echo 'Set CHESS_RUNPOD_TOKEN first. Only the manager binds to loopback port 18080.'
echo 'The example GPU profile is unmeasured and cannot qualify an official deployment.'
