#!/usr/bin/env bash
# Private, update-proof build toolchain for bc250-gpu-driver (pnpm 9 + Node 24).
# Lives in ~/.local/share/steamdisc/toolchain; never touches /usr or shell rc files.
# Usage: source scripts/env.sh && gd_toolchain
set -euo pipefail

PNPM_VERSION="9.15.9"
NODE_MAJOR="24"
NODE_MIN_MINOR="12"
# SHA-256 of the upstream v9.15.9 pnpm-linux-x64 release asset.
PNPM_SHA256="38949c3009bd674780ca7d652baa9e2310f5cda07ab9160b0e2a9c4934ab0def"

export PNPM_HOME="${BC250_GD_TOOLCHAIN:-$HOME/.local/share/bc250-gpu-driver/toolchain}"
export PATH="$PNPM_HOME:$PNPM_HOME/bin:$PATH"

_node_ok() {
    command -v node >/dev/null 2>&1 && node -e '
        const [major, minor] = process.versions.node.split(".").map(Number);
        process.exit(major === Number(process.argv[1]) && minor >= Number(process.argv[2]) ? 0 : 1);
    ' "$NODE_MAJOR" "$NODE_MIN_MINOR"
}

gd_toolchain() {
    local pnpm_bin="$PNPM_HOME/pnpm" dl
    if [[ ! -x "$pnpm_bin" ]] || [[ "$("$pnpm_bin" --version 2>/dev/null)" != "$PNPM_VERSION" ]]; then
        echo "[bc250-gpu-driver] installing private pnpm $PNPM_VERSION -> $PNPM_HOME"
        mkdir -p "$PNPM_HOME"
        dl=$(mktemp "$PNPM_HOME/.pnpm-download.XXXXXX")
        curl -fL --retry 3 --output "$dl" \
            "https://github.com/pnpm/pnpm/releases/download/v$PNPM_VERSION/pnpm-linux-x64"
        printf '%s  %s\n' "$PNPM_SHA256" "$dl" | sha256sum -c - \
            || { rm -f -- "$dl"; echo "pnpm checksum mismatch" >&2; return 1; }
        install -m 0755 "$dl" "$pnpm_bin"
        rm -f -- "$dl"
    fi
    if ! _node_ok; then
        echo "[bc250-gpu-driver] installing Node.js $NODE_MAJOR via private pnpm"
        "$pnpm_bin" env use --global "$NODE_MAJOR"
    fi
    _node_ok || { echo "Node $NODE_MAJOR.$NODE_MIN_MINOR+ required" >&2; return 1; }
}

# --ignore-workspace: stray pnpm-workspace.yaml files in parent dirs must not interfere.
pnpm_gd() { "$PNPM_HOME/pnpm" --ignore-workspace "$@"; }
