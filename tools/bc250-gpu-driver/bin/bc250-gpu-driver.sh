#!/bin/bash
# bc250-gpu-driver -- choose, per boot, between the stock BC-250 amdgpu (the one
# installed in /usr/lib/modules/$REL/updates by the bc250 toolkit) and the "PS5"
# amdgpu for KytyPS5 (same driver + the Kyty patches, built by build-ps5-amdgpu.sh).
#
# Nothing on /usr, the initramfs, GRUB or the installed driver is ever modified.
# amdgpu loads from the root fs during udev coldplug (SteamOS' initramfs has no kms
# hook). On a PS5 boot an early guard writes /run/modprobe.d (RAM, gone at the next
# boot) with an "install amdgpu" line that loads the PS5 module instead; on every
# other path the stock driver loads as usual.
#
# Modes (file $D/mode):
#   steamos   stock driver (default)
#   ps5-once  PS5 driver for ONE boot: the guard writes "steamos" back to disk before
#             anything is loaded, so the boot after it is stock whatever happens
#   ps5       PS5 driver on every boot. A PS5 session that does not end in an orderly
#             shutdown/reboot (hang, power cut) makes the next boot fall back to stock.
#             Only allowed for a module that has already booted fine (confirmed).
#
# Escape hatch: "bc250.driver=stock" on the kernel command line skips the guard.
#
# Commands (root unless noted):
#   guard | session-stop | confirm         run by the systemd units
#   install-guard                          install this script + units in /etc
#   install-module FILE                    verify and stage a PS5 module
#   set steamos|ps5-once|ps5               mode for the next boot
#   off                                    the panel switch turned off (stock from the next boot)
#   set-option KEY VALUE | reset-options   PS5 driver options (whitelisted)
#   status | options                       human / machine readable (any user)
#   uninstall                              remove everything this tool installed
#
# Test mode: BC250_GD_ROOT=/tmp/fake runs every path under a fake root;
# BC250_GD_KREL / BC250_GD_VERMAGIC / BC250_GD_DEPS stub uname/modinfo.
set -u
umask 022
export LC_ALL=C

R=${BC250_GD_ROOT:-}
D=$R/etc/bc250-gpu-driver
MOD=$D/amdgpu-ps5.ko.zst
RUNCONF_DIR=$R/run/modprobe.d
RUNCONF=$RUNCONF_DIR/bc250-gpu-driver.conf
LOG=$D/log
PARAMS=$R/sys/module/amdgpu/parameters
SYSTEMD=$R/etc/systemd/system
KEEPLIST=$R/etc/atomic-update.conf.d/bc250-gpu-driver.conf
INSTALLED_SELF=$D/bc250-gpu-driver.sh
# Kyty needs these with the PS5 driver; cwsr stays off (no 40-CU wave save area patch).
BASE_OPTIONS="sched_policy=2 vm_update_mode=0 cwsr_enable=0"
# PS5 driver options the user may change (whitelist) and their recommended values
OPTION_KEYS="bc250_cc_write_mode bc250_gfx_queues bc250_gfx_eop_events bc250_tlb_flush_type"
option_values() {
    case "$1" in
        bc250_cc_write_mode)  echo "0 3" ;;   # 3 = enable every CU (40 on most boards)
        bc250_gfx_queues)     echo "1 2" ;;   # 2 = the PS5's second gfx ring
        bc250_gfx_eop_events) echo "0 1 2" ;; # 2 = EOP interrupts to KFD events + EOP log
        bc250_tlb_flush_type) echo "-1 0" ;;  # 0 = legacy TLB flush
    esac
}
option_recommended() {
    case "$1" in
        bc250_cc_write_mode) echo 3 ;; bc250_gfx_queues) echo 2 ;;
        bc250_gfx_eop_events) echo 2 ;; bc250_tlb_flush_type) echo 0 ;;
    esac
}
UNITS="bc250-gpu-driver-guard.service bc250-gpu-driver-session.service bc250-gpu-driver-confirm.service bc250-gpu-driver-confirm.timer"

testing() { [ -n "$R" ]; }
krel() { if testing; then echo "${BC250_GD_KREL:-test-kernel}"; else uname -r; fi; }
mod_vermagic() { if testing; then echo "${BC250_GD_VERMAGIC:-test-kernel}"; else modinfo -F vermagic "$1" 2>/dev/null | awk '{print $1}'; fi; }
mod_deps() { if testing; then echo "${BC250_GD_DEPS:-drm_exec,ttm}"; else modinfo -F depends "$1" 2>/dev/null; fi; }
now() { date '+%F %T'; }
log() { mkdir -p "$D"; echo "$(now) $*" >> "$LOG" 2>/dev/null; echo "$*"; }
die() { echo "ERROR: $*" >&2; exit 1; }
need_root() { testing || [ "$(id -u)" = 0 ] || die "run as root"; }
flush() { testing || sync; }

write_file() { # atomic: path content
    local tmp; tmp=$(mktemp "$(dirname "$1")/.tmp.XXXXXX") || return 1
    printf '%s\n' "$2" > "$tmp" && chmod 0644 "$tmp" && mv -f "$tmp" "$1"
}
mode() {
    local m; m=$(cat "$D/mode" 2>/dev/null)
    case "$m" in steamos|ps5-once|ps5) echo "$m" ;; *) echo steamos ;; esac
}
set_mode_file() { mkdir -p "$D"; write_file "$D/mode" "$1"; flush; }
record_boot() { # result reason
    write_file "$D/last-boot" "result=$1
reason=$2
time=$(now)
kernel=$(krel)"
}
ps5_running() { [ -e "$PARAMS/bc250_gfx_queues" ]; }
amdgpu_running() { [ -d "$R/sys/module/amdgpu" ]; }
module_sha() { sha256sum "$MOD" 2>/dev/null | awk '{print $1}'; }

# "" when the staged module is usable for this kernel, else the reason
module_problem() {
    [ -f "$MOD" ] || { echo "no PS5 module staged"; return; }
    [ -f "$MOD.sha256" ] || { echo "PS5 module checksum file missing"; return; }
    [ "$(module_sha)" = "$(cat "$MOD.sha256")" ] || { echo "PS5 module checksum mismatch"; return; }
    local vm; vm=$(mod_vermagic "$MOD")
    [ "$vm" = "$(krel)" ] || { echo "kernel changed ($vm -> $(krel)): rebuild the PS5 driver"; return; }
    echo ""
}

option_allowed() { # key value -> 0/1
    local v
    for v in $(option_values "$1"); do [ "$v" = "$2" ] && return 0; done
    return 1
}
recommended_options() {
    local k; for k in $OPTION_KEYS; do echo "$k=$(option_recommended "$k")"; done
}
ps5_options() { # " k=v k=v": the saved value when valid, else the recommended one
    local k v mine out=""
    for k in $OPTION_KEYS; do
        v=$(option_recommended "$k")
        mine=$(grep -E "^$k=" "$D/options" 2>/dev/null | tail -1 | cut -d= -f2)
        if [ -n "$mine" ] && option_allowed "$k" "$mine"; then v=$mine; fi
        out="$out $k=$v"
    done
    echo "$out"
}
amdgpu_options() {
    # what modprobe would pass the stock driver (modprobe.d + amdgpu.* from the kernel
    # command line; insmod applies neither by itself), then the PS5 set, which wins
    {
        grep -hE '^[[:space:]]*options[[:space:]]+amdgpu[[:space:]]' "$R"/etc/modprobe.d/*.conf "$R"/usr/lib/modprobe.d/*.conf 2>/dev/null \
            | sed -E 's/^[[:space:]]*options[[:space:]]+amdgpu[[:space:]]+//; s/#.*//'
        tr ' ' '\n' < "$R/proc/cmdline" 2>/dev/null | sed -n 's/^amdgpu\.//p'
        echo "$BASE_OPTIONS"
        ps5_options
    } | tr '\n' ' ' | tr -s ' ' | sed 's/^ //; s/ $//'
}

# ---------------------------------------------------------------- boot path
cmd_guard() {
    # once per boot: systemd may start the unit again later in the boot (sysinit.target
    # pulled in by later transactions); a second pass must never undo the first one
    local marker=$R/run/bc250-gpu-driver.guard-ran
    [ -e "$marker" ] && return 0
    mkdir -p "$R/run"; : > "$marker"
    rm -f "$RUNCONF"
    if grep -qw 'bc250.driver=stock' "$R/proc/cmdline" 2>/dev/null; then
        log "guard: bc250.driver=stock on the kernel command line -- stock driver"; return 0
    fi
    local m; m=$(mode)
    case "$m" in
        steamos) rm -f "$D/session-active" "$D/promote"; return 0 ;;
        ps5-once)
            # consume first: whatever happens on this boot, the next one is stock
            set_mode_file steamos ;;
        ps5)
            if [ -e "$D/session-active" ]; then
                rm -f "$D/session-active" "$D/promote"; set_mode_file steamos
                record_boot fallback "the previous PS5-driver session did not end with a clean shutdown"
                log "guard: FALLBACK to stock -- previous PS5 session did not end cleanly"
                return 0
            fi ;;
    esac
    local problem; problem=$(module_problem)
    if [ -n "$problem" ]; then
        [ "$m" = ps5 ] && set_mode_file steamos
        rm -f "$D/promote"
        record_boot fallback "$problem"
        log "guard: FALLBACK to stock -- $problem"
        return 0
    fi
    [ "$m" = ps5 ] && { touch "$D/session-active"; flush; }
    local deps; deps=$(mod_deps "$MOD" | tr ',' ' ')
    mkdir -p "$RUNCONF_DIR"
    write_file "$RUNCONF" "# bc250-gpu-driver: this boot only ($m)
install amdgpu /usr/bin/modprobe -a $deps && /usr/bin/insmod $MOD $(amdgpu_options)"
    record_boot pending "PS5 driver requested ($m)"
    log "guard: PS5 driver for this boot ($m)"
}

cmd_session_stop() { # orderly shutdown/reboot
    rm -f "$D/session-active"; flush
}

cmd_confirm() { # ~2 min after boot
    [ -f "$RUNCONF" ] || return 0
    if ps5_running; then
        record_boot confirmed "PS5 driver running"
        write_file "$D/last-ok" "sha256=$(module_sha)
kernel=$(krel)
time=$(now)"
        log "confirm: PS5 driver up (cc_write_mode=$(cat "$PARAMS/bc250_cc_write_mode" 2>/dev/null) gfx_queues=$(cat "$PARAMS/bc250_gfx_queues" 2>/dev/null))"
        if [ -e "$D/promote" ]; then
            # "every boot" was asked for: it starts now that this driver has booted fine.
            # This session counts as the first persistent one: it must end cleanly too.
            touch "$D/session-active"; set_mode_file ps5; rm -f "$D/promote"; flush
            log "confirm: PS5 driver now on every boot"
        fi
    elif amdgpu_running; then
        set_mode_file steamos; rm -f "$D/promote"
        record_boot failed "the stock driver loaded instead of the PS5 one"
        log "confirm: stock driver loaded instead of the PS5 one -- mode reset to steamos"
    else
        set_mode_file steamos; rm -f "$D/promote"
        record_boot failed "amdgpu did not load with the PS5 driver -- rebooted to stock"
        log "confirm: no amdgpu loaded -- rebooting to the stock driver"
        if testing; then echo "would reboot"; else systemctl reboot; fi
    fi
}

# ---------------------------------------------------------------- management
write_units() {
    mkdir -p "$SYSTEMD" "$(dirname "$KEEPLIST")"
    write_file "$SYSTEMD/bc250-gpu-driver-guard.service" "[Unit]
Description=BC-250 GPU driver: pick stock or PS5 amdgpu before udev loads it
DefaultDependencies=no
After=systemd-remount-fs.service
Before=systemd-udevd.service systemd-udev-trigger.service systemd-modules-load.service sysinit.target
ConditionPathExists=$D/mode

[Service]
Type=oneshot
RemainAfterExit=yes
ExecStart=/usr/bin/bash $INSTALLED_SELF guard

[Install]
WantedBy=sysinit.target"
    write_file "$SYSTEMD/bc250-gpu-driver-session.service" "[Unit]
Description=BC-250 GPU driver: mark a clean shutdown of a PS5-driver session
After=local-fs.target

[Service]
Type=oneshot
RemainAfterExit=yes
ExecStart=/usr/bin/true
ExecStop=/usr/bin/bash $INSTALLED_SELF session-stop

[Install]
WantedBy=multi-user.target"
    write_file "$SYSTEMD/bc250-gpu-driver-confirm.service" "[Unit]
Description=BC-250 GPU driver: check that the requested driver came up

[Service]
Type=oneshot
ExecStart=/usr/bin/bash $INSTALLED_SELF confirm"
    write_file "$SYSTEMD/bc250-gpu-driver-confirm.timer" "[Unit]
Description=BC-250 GPU driver: check the driver 2 minutes after boot

[Timer]
OnBootSec=120

[Install]
WantedBy=timers.target"
    write_file "$KEEPLIST" "# bc250-gpu-driver: kept across SteamOS updates
$D/
$SYSTEMD/bc250-gpu-driver-guard.service
$SYSTEMD/bc250-gpu-driver-session.service
$SYSTEMD/bc250-gpu-driver-confirm.service
$SYSTEMD/bc250-gpu-driver-confirm.timer
$SYSTEMD/sysinit.target.wants/bc250-gpu-driver-guard.service
$SYSTEMD/multi-user.target.wants/bc250-gpu-driver-session.service
$SYSTEMD/timers.target.wants/bc250-gpu-driver-confirm.timer
$KEEPLIST"
}

cmd_install_guard() {
    need_root
    mkdir -p "$D"
    local self; self=$(readlink -f "$0")
    [ "$self" = "$(readlink -f "$INSTALLED_SELF" 2>/dev/null)" ] || install -m 0755 "$self" "$INSTALLED_SELF"
    [ -f "$D/mode" ] || set_mode_file steamos
    [ -f "$D/options" ] || write_file "$D/options" "$(recommended_options)"
    # installed/updated on a running system: this boot is past the guard point, so the
    # guard must not act if systemd starts it later in this boot (it would consume ps5-once)
    if amdgpu_running; then mkdir -p "$R/run"; : > "$R/run/bc250-gpu-driver.guard-ran"; fi
    write_units
    if ! testing; then
        systemctl daemon-reload
        systemctl enable bc250-gpu-driver-guard.service bc250-gpu-driver-session.service bc250-gpu-driver-confirm.timer >/dev/null 2>&1
        systemctl start bc250-gpu-driver-session.service
    fi
    log "boot guard installed (mode: $(mode))"
}

cmd_install_module() {
    need_root
    local src=${1:-}
    [ -f "$src" ] || die "no such module: $src"
    local vm; vm=$(mod_vermagic "$src")
    [ "$vm" = "$(krel)" ] || die "module is built for $vm, running $(krel)"
    if ! testing; then
        local params; params=$(modinfo -p "$src" 2>/dev/null)
        local p
        for p in bc250_cc_write_mode bc250_gfx_queues bc250_gfx_eop_events bc250_tlb_flush_type bc250_gfx1013_fix bc250_amdgpu_revision; do
            grep -q "^$p:" <<<"$params" || die "module lacks $p: not a PS5 build of the toolkit driver"
        done
        local check=${BC250_GD_CHECK_MODULE:-}
        if [ -n "$check" ] && [ -x "$check" ]; then
            "$check" "$src" "$(krel)" >/dev/null || die "module failed the toolkit ABI guard ($check)"
        fi
    fi
    mkdir -p "$D"
    local tmp; tmp=$(mktemp "$D/.module.XXXXXX")
    cp "$src" "$tmp" && chmod 0644 "$tmp" && mv -f "$tmp" "$MOD"
    write_file "$MOD.sha256" "$(module_sha)"
    # a new module has not booted yet: persistent mode must be earned again
    rm -f "$D/last-ok"
    demote_persistent
    flush
    log "PS5 module staged for $vm (sha256 $(module_sha | cut -c1-12))"
}

proven() { grep -qx "sha256=$(module_sha)" "$D/last-ok" 2>/dev/null; }

# "every boot" was selected but the driver/options changed: test once more, then promote
demote_persistent() {
    if [ "$(mode)" = ps5 ]; then rm -f "$D/session-active"; touch "$D/promote"; set_mode_file ps5-once; fi
}

cmd_set() {
    need_root
    rm -f "$R/run/bc250-gpu-driver.off"
    [ -f "$INSTALLED_SELF" ] || testing || die "boot guard not installed"
    case "${1:-}" in
        steamos) ;;
        ps5-once)
            local p; p=$(module_problem); [ -z "$p" ] || die "$p" ;;
        ps5)
            local p; p=$(module_problem); [ -z "$p" ] || die "$p"
            if ! proven; then
                # never straight to "every boot" with an untested driver/options: one
                # next-boot-only start first, promoted by the confirm timer if it works
                rm -f "$D/session-active"; touch "$D/promote"; set_mode_file ps5-once
                log "next boot: ps5-once, then every boot once it has started successfully"
                return 0
            fi ;;
        *) die "mode must be steamos, ps5-once or ps5" ;;
    esac
    rm -f "$D/session-active" "$D/promote"
    set_mode_file "$1"
    log "next boot: $1"
}

# the PS5 switch turned off while the PS5 driver runs: stock from the next boot, and the
# panel shows "off" for the rest of this boot (marker in RAM, gone at the next boot)
cmd_off() {
    cmd_set steamos
    if ps5_running; then mkdir -p "$R/run"; : > "$R/run/bc250-gpu-driver.off"; fi
}

cmd_set_option() {
    need_root
    option_allowed "${1:-}" "${2:-}" || die "option not allowed: ${1:-}=${2:-}"
    local cur; cur=$(ps5_options | tr ' ' '\n' | sed '/^$/d' | grep -v "^$1=")
    write_file "$D/options" "$cur
$1=$2"
    # untested options: persistent mode must be earned again
    rm -f "$D/last-ok"
    demote_persistent
    log "option $1=$2 (takes effect on the next PS5 boot)"
}

cmd_reset_options() {
    need_root
    write_file "$D/options" "$(recommended_options)"
    rm -f "$D/last-ok"
    demote_persistent
    log "options reset to recommended"
}

cmd_options() { # machine readable: key=value allowed=a,b recommended=r
    local kv k
    for kv in $(ps5_options); do
        k=${kv%%=*}
        echo "$kv allowed=$(option_values "$k" | tr ' ' ',') recommended=$(option_recommended "$k")"
    done
}

cmd_status() {
    echo "Next boot      : $(mode)"
    if ps5_running; then echo "Running driver : PS5 (Kyty)"
    elif amdgpu_running; then echo "Running driver : stock"
    else echo "Running driver : none"; fi
    local p; p=$(module_problem)
    echo "PS5 module     : ${p:-ready for $(krel)}"
    echo "PS5 options    :$(ps5_options)"
    [ -f "$D/last-boot" ] && echo "Last PS5 boot  : $(grep '^result=' "$D/last-boot" | cut -d= -f2) -- $(grep '^reason=' "$D/last-boot" | cut -d= -f2-)"
    return 0
}

cmd_uninstall() {
    need_root
    testing || systemctl disable bc250-gpu-driver-guard.service bc250-gpu-driver-session.service bc250-gpu-driver-confirm.timer >/dev/null 2>&1
    local u; for u in $UNITS; do rm -f "$SYSTEMD/$u"; done
    rm -f "$KEEPLIST" "$RUNCONF"
    rm -rf "$D"
    testing || systemctl daemon-reload
    echo "removed; the stock driver is used from the next boot"
}

case "${1:-status}" in
    guard) cmd_guard ;;
    session-stop) cmd_session_stop ;;
    confirm) cmd_confirm ;;
    install-guard) cmd_install_guard ;;
    install-module) cmd_install_module "${2:-}" ;;
    set) cmd_set "${2:-}" ;;
    off) cmd_off ;;
    set-option) cmd_set_option "${2:-}" "${3:-}" ;;
    reset-options) cmd_reset_options ;;
    status) cmd_status ;;
    options) cmd_options ;;
    uninstall) cmd_uninstall ;;
    *) die "usage: $0 {install-guard|install-module FILE|set MODE|set-option K V|reset-options|status|uninstall}" ;;
esac
