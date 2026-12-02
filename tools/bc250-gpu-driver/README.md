<div align="center">

# BC-250 GPU Driver

**Switch the AMD BC-250 between its stock amdgpu and the "PS5" amdgpu for [KytyPS5](https://github.com/superkeka/KytyPS5-Native), per boot, from the Steam Quick Access Menu, with automatic fallback to the stock driver.**

[![build](https://github.com/loddi-o/bc250-gpu-driver/actions/workflows/build.yml/badge.svg)](https://github.com/loddi-o/bc250-gpu-driver/actions/workflows/build.yml)
[![release](https://img.shields.io/github/v/release/loddi-o/bc250-gpu-driver)](https://github.com/loddi-o/bc250-gpu-driver/releases/latest)
[![license](https://img.shields.io/github/license/loddi-o/bc250-gpu-driver)](LICENSE)

</div>

> **Part of KytyPS5-Native's tools.** [`tools/bc250-amdgpu`](../bc250-amdgpu/README.md) describes the
> kernel setup and the patched amdgpu for Kyty's native GPU backend; this tool delivers the same
> driver changes as a **per-boot switch in Game Mode** with automatic fallback to the stock
> driver, built on top of the [bc250-steamos toolkit](https://github.com/keyboardspecialist/bc250-steamos)'s
> patched amdgpu so its audio, metrics and GFX1013 fixes stay. Ready-made zips:
> [loddi-o/bc250-gpu-driver releases](https://github.com/loddi-o/bc250-gpu-driver/releases/latest).

---

## Contents

- [What it does](#what-it-does)
- [Safety model](#safety-model)
- [Requirements](#requirements)
- [Installation](#installation)
- [Using it](#using-it)
- [After a SteamOS update](#after-a-steamos-update)
- [Uninstalling](#uninstalling)
- [How it works](#how-it-works)
- [Command line](#command-line)
- [Troubleshooting](#troubleshooting)
- [Development](#development)
- [Credits](#credits)
- [License](#license)

## What it does

KytyPS5 runs PS5 games natively on the BC-250 (the PS5's own APU). It works on the stock
driver, but it works best with a **patched amdgpu** that sets the GPU up the way the PS5
kernel does:

| Feature | Module option | Why |
|---|---|---|
| All compute units enabled (40 on most boards, 24 on the stock driver) | `bc250_cc_write_mode=3` | ~65% more shader power; native frame generation needs the headroom |
| The PS5's second graphics ring | `bc250_gfx_queues=2` | the "main" and "AGR" rings PS5 titles submit to |
| GPU end-of-pipe interrupts delivered to Kyty | `bc250_gfx_eop_events=2` | Kyty waits on interrupts instead of polling |
| KFD VMID TLB flushes over MMIO, legacy flush type | `bc250_tlb_flush_type=0` | the KIQ route hangs under several compute processes |
| `AMDGPU_VM_MTYPE_RW` mapped `C_RW_S` | (always on) | shared memory mapped as the PS5 kernel maps it |

This plugin builds that driver **on top of the driver you already run** (the
[bc250-steamos toolkit](https://github.com/keyboardspecialist/bc250-steamos)'s patched amdgpu, so
HDMI/DP audio, 8-core metrics and the GFX1013 compute fixes stay) and lets you choose, from Game
Mode, which one the next boot loads:

- **SteamOS driver (stock)**: what you have today. The default.
- **PS5 driver: next boot only**: one boot with the PS5 driver, then back to stock automatically.
- **PS5 driver: every boot**: unlocked only after a successful "next boot only" test.

The panel shows which driver is running right now, how many compute units are active, what the
next boot will use, whether the PS5 driver matches the running kernel, and how the last PS5 boot
went.

## Safety model

The design goal is that **no choice in this plugin can leave you with an unbootable system or a
recovery to do**.

**Never touched:** `/usr` (no `steamos-readonly disable`), the initramfs, GRUB, the installed
stock driver, firmware, BIOS, clocks. The plugin only writes to `/etc/bc250-gpu-driver/`, four
systemd units in `/etc/systemd/system/`, and SteamOS' update keep list.

**How the PS5 driver is loaded:** on SteamOS amdgpu is not in the initramfs; udev loads it from
the root file system during boot. On a PS5 boot an early guard writes one line to
`/run/modprobe.d/` (a RAM file system, empty again on every boot) that tells udev to load the PS5
module instead. Nothing persists that could make a later boot load it by accident.

Every failure path ends on the stock driver:

| What happens | Result |
|---|---|
| Nothing selected | stock driver, guard does nothing |
| "Next boot only" selected | the guard writes "stock" back to disk **before** anything is loaded: the boot after it is stock whatever happens on this one |
| "Every boot" selected for a driver/options not yet tested | the first boot is a "next boot only" test; it becomes permanent only after that boot is confirmed |
| "Every boot" and a session ends without a clean shutdown (hang, crash, power cut, forced power-off) | next boot: stock driver, "every boot" switched off |
| The PS5 driver did not come up (no amdgpu two minutes after boot) | automatic reboot into the stock driver |
| The stock driver loaded instead of the PS5 one | mode reset to stock |
| SteamOS updated the kernel, or the PS5 module file is missing or damaged (sha256) | stock driver; the panel says "rebuild" |
| Options changed, or a new PS5 build installed | "every boot" is locked again until a new "next boot only" test succeeds |
| `bc250.driver=stock` on the kernel command line | the guard is skipped entirely |

So the worst case is: the screen stays black or the system freezes while testing, you hold the
power button, turn it on again, and it starts with the stock driver.

Options are a whitelist (`0/3`, `1/2`, `0/1/2`, `-1/0`); known-dangerous experiments from the
upstream notes (`fw_load_type=0`, `bc250_vcn=1`, `gpu_recovery=0`) cannot be set from the plugin.

## Requirements

- AMD BC-250 running SteamOS (tested: 3.9, kernel `7.2.7-valve2-2-neptune-72`).
- [Decky Loader](https://decky.xyz).
- The [bc250-steamos toolkit](https://github.com/keyboardspecialist/bc250-steamos)'s **patched
  amdgpu installed** for the running kernel (`bc250-audio-fix/patch-driver.sh`). Its kernel tree
  (`~/.local/share/bc250-fixes/bc250-steamos/bc250-audio-fix/valve-kernel`) is the source the PS5
  driver is built from; the build checks that it is exactly the source of the installed driver.
- For KytyPS5 itself: `ttm.pages_limit=3670016` (14 GiB GTT) and 512 MiB UMA, see KytyPS5's
  README. This plugin does not change them.
- About 1 GB of free space in your home for the build.

## Installation

1. Download `bc250-gpu-driver-v<version>.zip` from the
   [latest release](https://github.com/loddi-o/bc250-gpu-driver/releases/latest).
2. In Game Mode open the Quick Access Menu → Decky → ⚙ Settings → **Developer**, enable
   *Developer mode* if needed, then **Install Plugin from ZIP File** and pick the zip.
3. Open **BC-250 GPU Driver** in the Decky menu.

The plugin runs its backend as root (Decky's `root` flag) because it manages systemd units and
`/etc`; the build itself runs as your normal user.

## Using it

The panel is one switch:

- **GPU driver in use** shows what runs right now (SteamOS or PS5) and how many compute units
  are active.
- **PS5 driver** switch: turn it on and the plugin asks to reboot. By default the PS5 driver is
  used **for the next boot only**; the boot after it is back on the SteamOS driver.
- **Keep it** (below the switch): *Next boot only* or *Every boot*. *Every boot* never starts with
  an untested driver: the first boot is still a one-time test, and it becomes permanent only
  after that boot has worked (confirmed ~2 minutes after boot).
- Turn the switch off to go back to the SteamOS driver (the plugin asks to reboot).

**Red banner.** When the PS5 driver has to be built (first install, or after a SteamOS update
replaced the kernel) a red banner says so; tap it and a progress bar shows the build (about 4
minutes). When it finishes the banner disappears and the switch is available. Errors are shown
in red in the panel. If the bc250-steamos toolkit driver itself is missing (a SteamOS update
removes it too), the banner tells you to reinstall it with the toolkit first.

**Advanced** (button at the bottom): driver status and last PS5 boot, *Rebuild PS5 driver*, the
PS5 driver options (recommended values marked ★; a change is tested once before *Every boot*),
a KytyPS5 requirements checklist (GTT 14 GiB, 512 MiB VRAM, kyty-lodhw helper, GPU governor;
read-only), the log, and *Uninstall*.

On every PS5-driver boot the driver gets everything KytyPS5 needs from it:
`sched_policy=2 vm_update_mode=0 cwsr_enable=0` plus `bc250_cc_write_mode=3`
`bc250_gfx_queues=2` `bc250_gfx_eop_events=2` `bc250_tlb_flush_type=0` (unless you change them).

## After a SteamOS update

A SteamOS update that changes the kernel makes the PS5 module unusable for the new kernel. The
guard notices (vermagic mismatch) and boots the stock driver; the panel shows *Needs rebuild*.

1. Update the toolkit's driver for the new kernel (`bc250-audio-fix/patch-driver.sh`).
2. In the plugin: **Rebuild PS5 driver**, then test with *next boot only* again.

The plugin's files in `/etc` are on SteamOS' atomic-update keep list, so they survive updates.

## Uninstalling

**Uninstall** in the panel removes the boot guard, the PS5 module and its settings (everything
listed under [Safety model](#safety-model)); the stock driver is used from the next boot. Then
remove the plugin from Decky. Build files stay in `~/.local/share/bc250-gpu-driver/`; delete the
folder if you like.

## How it works

```
boot ─► bc250-gpu-driver-guard.service (before udev)
          mode = steamos  ─► nothing                              ─► udev loads the stock amdgpu
          mode = ps5-once ─► mode := steamos (on disk, synced)  ┐
          mode = ps5      ─► previous session unclean? ─► yes ──┼► stock, "every boot" off
                                                        no  ──┘
                             module ok for this kernel? ─► no ─► stock
                             write /run/modprobe.d/bc250-gpu-driver.conf:
                             install amdgpu modprobe -a <deps> && insmod /etc/bc250-gpu-driver/amdgpu-ps5.ko.zst <options>
                                                                ─► udev loads the PS5 amdgpu
     bc250-gpu-driver-confirm.timer (+120 s) ─► PS5 driver up? record "worked"
                                                no amdgpu?     reboot to stock
     bc250-gpu-driver-session.service ─► stop on orderly shutdown = "clean session"
```

- `bin/bc250-gpu-driver.sh` is the only code that runs at boot and the only code that changes
  system files; the Python backend reads status and calls it.
- `bin/build-ps5-amdgpu.sh` copies the toolkit's AMD driver directory, applies `patches/` (pinned
  by `SHA256SUMS`) and builds out of tree against the toolkit's prepared kernel tree. It runs the
  toolkit's own module guard (`check-module.sh`: vermagic and `task_struct` ABI offsets) and
  checks every expected module parameter. The toolkit tree and its module are never modified.
- The option string given to the PS5 module is the same the stock driver gets (`/etc/modprobe.d`
  `options amdgpu` lines and `amdgpu.*` from the kernel command line), plus
  `sched_policy=2 vm_update_mode=0 cwsr_enable=0` and the PS5 options.

## Command line

Everything the panel does is available from a terminal:

```sh
B=~/homebrew/plugins/bc250-gpu-driver/bin   # or tools/bc250-gpu-driver/bin in a checkout
bash $B/bc250-gpu-driver.sh status
sudo bash $B/bc250-gpu-driver.sh set ps5-once      # steamos | ps5-once | ps5
sudo bash $B/bc250-gpu-driver.sh set-option bc250_gfx_queues 1
bash $B/build-ps5-amdgpu.sh                          # as your user
sudo bash $B/bc250-gpu-driver.sh install-module ~/.local/share/bc250-gpu-driver/out/amdgpu-ps5.ko.zst
cat /etc/bc250-gpu-driver/log
```

## Troubleshooting

| Symptom | What to do |
|---|---|
| Black screen or freeze after choosing the PS5 driver | Hold the power button, turn on again: it starts with the stock driver. Check *Last PS5 boot* and the log. |
| Red banner "cannot be built yet" / "toolkit driver is missing" | Run the toolkit's `bc250-audio-fix/patch-driver.sh` for the running kernel, then open the panel again. |
| Build fails at "apply Kyty patches" | The toolkit tree changed upstream; open an issue with `~/.local/share/bc250-gpu-driver/build.log`. |
| *Every boot* did not become permanent | The first boot is a test; it is promoted ~2 minutes after a successful boot. Check *Advanced → Last PS5 boot*. |
| KytyPS5 `--doctor` still says 24 compute units | You are on the stock driver: check *Running now*. |
| You want the stock driver no matter what | Add `bc250.driver=stock` to the kernel command line, or tap *Uninstall*. |

## Development

```sh
source scripts/env.sh && gd_toolchain   # private pnpm 9 + Node 24, nothing system-wide
bash scripts/build-zip.sh               # tests + typecheck + build + out/bc250-gpu-driver-v<version>.zip
sudo bash scripts/install-local.sh      # install the newest zip into Decky and restart Decky
```

After a plugin update the backend refreshes the boot guard in `/etc` by itself (mode, options,
the staged module and the boot history are kept).

The boot state machine is tested against a fake root (`BC250_GD_ROOT`): `tests/test_guard.py`
covers every row of the safety table; `tests/test_core.py` covers the backend.

## Credits

- [Superkeka](https://github.com/superkeka/KytyPS5-Native): KytyPS5-Native and the BC-250 amdgpu
  work; TeeTee's community fork and packaging.
- [MastaG](https://github.com/MastaG/linux-cachyos-bc250): linux-cachyos-bc250, the split
  patches used here (second gfx ring, EOP events, TLB flushes, MTYPE).
- [duggasco](https://github.com/duggasco/bc250-40cu-unlock): the 40 CU unlock;
  ForceConstant: per-shader-array WGP mask.
- [keyboardspecialist/bc250-steamos](https://github.com/keyboardspecialist/bc250-steamos): the
  SteamOS toolkit and its patched amdgpu this builds on;
  [DryhoppedIPA](https://github.com/DryhoppedIPA/bc250-gfx1013-fix): GFX1013 compute fixes.

See [`patches/SOURCE.md`](patches/SOURCE.md) for the provenance of each patch.

## License

GPL-2.0-only, the license of this repository ([LICENSE](../../LICENSE)). The patches are Linux
kernel code under the same license.

This is unofficial community software, not affiliated with AMD, Sony or Valve. It changes how
your GPU driver is loaded; use it at your own risk.
