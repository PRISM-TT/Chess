#!/usr/bin/env bash
# Source this file, then call chess_require_uv TOOL_DIRECTORY.
chess_require_uv() {
    local tool_directory="$1" installed_uv
    local uv_version=0.11.28
    installed_uv="$(command -v uv || true)"
    if [[ -n "$installed_uv" && "$("$installed_uv" --version)" == "uv $uv_version "* ]]; then
        CHESS_UV="$installed_uv"
    else
        mkdir -p "$tool_directory"
        CHESS_UV="$tool_directory/uv"
        if [[ ! -x "$CHESS_UV" || "$("$CHESS_UV" --version)" != "uv $uv_version "* ]]; then
            local installer
            installer="$(mktemp)"
            curl --fail --location "https://astral.sh/uv/$uv_version/install.sh" -o "$installer"
            UV_UNMANAGED_INSTALL="$tool_directory" sh "$installer"
            rm -f "$installer"
        fi
    fi
    [[ "$("$CHESS_UV" --version)" == "uv $uv_version "* ]] || { echo 'Unexpected uv version.' >&2; return 1; }
    export CHESS_UV
}
