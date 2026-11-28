#!/usr/bin/env bash
# Tests + typecheck + build, then pack out/bc250-gpu-driver-v<version>.zip.
# Install it from Decky: Settings -> Developer -> "Install Plugin from ZIP File".
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source scripts/env.sh
gd_toolchain

bash -n bin/bc250-gpu-driver.sh bin/build-ps5-amdgpu.sh
(cd patches && sha256sum -c --quiet SHA256SUMS)
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s tests -t . -v

if [[ -f pnpm-lock.yaml ]]; then pnpm_gd install --frozen-lockfile; else pnpm_gd install; fi
pnpm_gd run typecheck
pnpm_gd run build

python3 scripts/make_zip.py
