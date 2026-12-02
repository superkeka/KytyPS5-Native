#!/bin/bash
# Build the "PS5" amdgpu for KytyPS5 on a BC-250 running SteamOS.
#
# Source = the bc250 toolkit's patched amdgpu tree (bc250-audio-fix/valve-kernel), which
# must be exactly the source of the installed stock module (checked by srcversion), plus
# the Kyty patches in ../patches (40 CU unlock, second gfx ring, KFD EOP events, KFD VMID
# flushes over MMIO, TLB flush type knob, MTYPE_RW = C_RW_S, per-SA WGP mask). Every new
# feature is off unless its module option is set.
#
# The toolkit tree and its staged module are never modified: the AMD driver directory is
# copied and built out of tree against the prepared kernel tree.
#
#   build-ps5-amdgpu.sh [--work DIR] [--out DIR]
#   env: BC250_TOOLKIT_DRIVER_DIR (default ~/.local/share/bc250-fixes/bc250-steamos/bc250-audio-fix)
# Run as the normal user. Output: OUT/amdgpu-ps5.ko.zst (+ .sha256, KERNEL)
set -euo pipefail
export LC_ALL=C   # patch order: byte order (0024- before 0024a), not locale collation
HERE=$(cd "$(dirname "$0")" && pwd)
PATCHES=$HERE/../patches
TOOLKIT=${BC250_TOOLKIT_DRIVER_DIR:-$HOME/.local/share/bc250-fixes/bc250-steamos/bc250-audio-fix}
DATA=$HOME/.local/share/bc250-gpu-driver
WORK=$DATA/work
OUT=$DATA/out
while [ $# -gt 0 ]; do
    case "$1" in
        --work) WORK=$2; shift 2 ;;
        --out) OUT=$2; shift 2 ;;
        *) echo "usage: $0 [--work DIR] [--out DIR]" >&2; exit 2 ;;
    esac
done
TREE=$TOOLKIT/valve-kernel
REL=$(uname -r)
die() { echo "FATAL: $*" >&2; exit 1; }
step() { echo; echo "==> $*"; }

[ "$(id -u)" != 0 ] || die "build as the normal user, not root"

step "check the toolkit kernel tree"
[ -d "$TOOLKIT" ] || die "bc250 toolkit driver dir not found: $TOOLKIT"
grep -q '^VERSION' "$TREE/Makefile" 2>/dev/null || die "$TREE is not a kernel tree"
grep -qF "\"$REL\"" "$TREE/include/generated/utsrelease.h" 2>/dev/null \
    || die "the toolkit tree is not prepared for $REL -- run the toolkit's bc250-audio-fix/patch-driver.sh first"

step "verify patches"
(cd "$PATCHES" && sha256sum -c --quiet SHA256SUMS) || die "patch checksum mismatch"

step "verify the toolkit tree is the source of the installed stock driver"
INSTALLED=/usr/lib/modules/$REL/updates/amdgpu.ko.zst
[ -f "$INSTALLED" ] || die "no toolkit amdgpu installed for $REL"
TREE_KO=$TREE/drivers/gpu/drm/amd/amdgpu/amdgpu.ko
[ -f "$TREE_KO" ] || die "the toolkit tree has no built amdgpu.ko"
[ "$(modinfo -F srcversion "$INSTALLED")" = "$(modinfo -F srcversion "$TREE_KO")" ] \
    || die "the installed driver and the toolkit tree differ -- rebuild/install the toolkit driver first"
echo "srcversion $(modinfo -F srcversion "$INSTALLED") matches"

step "copy the AMD driver sources"
rm -rf "$WORK"; mkdir -p "$WORK/drivers/gpu/drm"
cp -a "$TREE/drivers/gpu/drm/amd" "$WORK/drivers/gpu/drm/"
find "$WORK" \( -name '*.o' -o -name '*.ko' -o -name '.*.cmd' -o -name '*.mod' \
    -o -name '*.mod.c' -o -name 'modules.order' -o -name '*.orig' -o -name '*.rej' \) -delete

step "apply Kyty patches"
cd "$WORK"
for p in "$PATCHES"/0*.patch; do
    patch -p1 --dry-run -s -f < "$p" >/dev/null 2>&1 || die "$(basename "$p") does not apply -- the toolkit tree drifted"
    patch -p1 -s -f --no-backup-if-mismatch < "$p"
    echo "applied $(basename "$p")"
done

step "build amdgpu (out of tree)"
# shellcheck source=/dev/null
source "$TOOLKIT/build-env.sh"
unset LOCALVERSION KERNELRELEASE KBUILD_OUTPUT ARCH SRCARCH CROSS_COMPILE LLVM LLVM_IAS KCONFIG_CONFIG
make -C "$TREE" -j"$(nproc)" M="$WORK/drivers/gpu/drm/amd/amdgpu" modules
KO=$WORK/drivers/gpu/drm/amd/amdgpu/amdgpu.ko
[ -f "$KO" ] || die "the build produced no amdgpu.ko"

step "package and verify"
mkdir -p "$OUT"
TMP=$(mktemp -d); trap 'rm -rf "$TMP"' EXIT
cp "$KO" "$TMP/amdgpu.ko"
strip --strip-debug "$TMP/amdgpu.ko"
zstd -19 -q -f "$TMP/amdgpu.ko" -o "$TMP/amdgpu-ps5.ko.zst"
# the toolkit's own guards: vermagic + task_struct ABI offsets + composition markers
"$TOOLKIT/check-module.sh" "$TMP/amdgpu-ps5.ko.zst" "$REL" || die "the module failed the toolkit guard checks"
PARAMS=$(modinfo -p "$TMP/amdgpu-ps5.ko.zst")
for prm in bc250_cc_write_mode bc250_cc_wgp_mask bc250_gfx_queues bc250_gfx_eop_events bc250_tlb_flush_type \
           bc250_mtype_rw bc250_flush_by_runlist bc250_gfx1013_fix bc250_8core_metrics bc250_amdgpu_revision; do
    grep -q "^$prm:" <<<"$PARAMS" || die "the built module lacks $prm"
done
echo "module parameters present"
mv -f "$TMP/amdgpu-ps5.ko.zst" "$OUT/amdgpu-ps5.ko.zst"
(cd "$OUT" && sha256sum amdgpu-ps5.ko.zst > amdgpu-ps5.ko.zst.sha256)
echo "$REL" > "$OUT/KERNEL"
rm -rf "$WORK"
echo
echo "OK -- $OUT/amdgpu-ps5.ko.zst built for $REL"
