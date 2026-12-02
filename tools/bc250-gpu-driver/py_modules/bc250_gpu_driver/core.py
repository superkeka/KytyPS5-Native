"""BC-250 GPU Driver backend logic (runs as root under Decky).

Read-only status is computed here from the files bin/bc250-gpu-driver.sh maintains; every
change to the system goes through that script, the single implementation of the boot logic.
"""
from __future__ import annotations

import asyncio
import hashlib
import os
import pwd
import re
import stat
import subprocess
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

SAFE_PATH = "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
MODES = ("steamos", "ps5-once", "ps5")
OPTION_LABELS = {
    "bc250_cc_write_mode": ("Compute units", {"3": "All (40 CU)", "0": "Factory (24 CU)"}),
    "bc250_gfx_queues": ("Graphics rings", {"2": "Two (PS5 layout)", "1": "One (stock)"}),
    "bc250_gfx_eop_events": ("GPU interrupts to Kyty", {"2": "On + EOP log", "1": "On", "0": "Off"}),
    "bc250_tlb_flush_type": ("TLB flush type", {"0": "Legacy (recommended)", "-1": "As requested"}),
}
BUILD_STEPS = (
    "check the toolkit kernel tree",
    "verify patches",
    "verify the toolkit tree is the source of the installed stock driver",
    "copy the AMD driver sources",
    "apply Kyty patches",
    "build amdgpu (out of tree)",
    "package and verify",
)


def _read(path: str) -> str:
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            return f.read().strip()
    except OSError:
        return ""


def _kv(path: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in _read(path).splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            out[k.strip()] = v.strip()
    return out


@dataclass
class Paths:
    plugin_dir: str
    home: str
    user: str
    root: str = ""  # tests: fake root for /etc, /sys, /proc, /run

    def r(self, path: str) -> str:
        return self.root + path

    @property
    def script(self) -> str:
        return os.path.join(self.plugin_dir, "bin", "bc250-gpu-driver.sh")

    @property
    def build_script(self) -> str:
        return os.path.join(self.plugin_dir, "bin", "build-ps5-amdgpu.sh")

    @property
    def etc(self) -> str:
        return self.r("/etc/bc250-gpu-driver")

    @property
    def data(self) -> str:
        return os.path.join(self.home, ".local", "share", "bc250-gpu-driver")

    @property
    def toolkit(self) -> str:
        return os.path.join(self.home, ".local", "share", "bc250-fixes", "bc250-steamos", "bc250-audio-fix")

    @property
    def build_out(self) -> str:
        return os.path.join(self.data, "out", "amdgpu-ps5.ko.zst")

    @property
    def legacy_out(self) -> str:  # module built by hand before the plugin existed
        return os.path.join(self.home, ".local", "share", "bc250-fixes", "kyty-amdgpu", "out", "amdgpu-ps5.ko.zst")


@dataclass
class BuildState:
    running: bool = False
    step: str = ""
    step_index: int = 0
    compiled: int = 0
    expected: int = 961
    started: float = 0.0
    finished: float = 0.0
    ok: Optional[bool] = None
    message: str = ""
    tail: list[str] = field(default_factory=list)


class Service:
    def __init__(self, paths: Paths, log: Any = None, kernel: Optional[str] = None):
        self.p = paths
        self.log = log
        self.kernel = kernel or os.uname().release
        self.build = BuildState()
        self._sha_cache: dict[str, tuple[float, str]] = {}
        self._vm_cache: dict[str, tuple[float, str]] = {}
        self._build_task: Optional[asyncio.Task] = None

    # ------------------------------------------------------------ helpers
    def _env(self) -> dict[str, str]:
        env = {"PATH": SAFE_PATH, "LANG": "C", "LC_ALL": "C", "HOME": "/root"}
        if self.p.root:
            env.update(BC250_GD_ROOT=self.p.root, BC250_GD_KREL=self.kernel, BC250_GD_VERMAGIC=self.kernel)
        check = os.path.join(self.p.toolkit, "check-module.sh")
        if os.path.isfile(check):
            env["BC250_GD_CHECK_MODULE"] = check
        return env

    def run_script(self, *args: str, timeout: int = 120) -> dict[str, Any]:
        try:
            p = subprocess.run(["/usr/bin/bash", self.p.script, *args], env=self._env(),
                               capture_output=True, text=True, timeout=timeout)
        except (OSError, subprocess.TimeoutExpired) as e:
            return {"ok": False, "message": str(e)}
        msg = (p.stdout + p.stderr).strip().splitlines()
        return {"ok": p.returncode == 0, "message": msg[-1] if msg else ""}

    def _sha(self, path: str) -> str:
        try:
            mtime = os.stat(path).st_mtime
        except OSError:
            return ""
        hit = self._sha_cache.get(path)
        if hit and hit[0] == mtime:
            return hit[1]
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        self._sha_cache[path] = (mtime, h.hexdigest())
        return h.hexdigest()

    def _vermagic(self, path: str) -> str:
        if self.p.root:
            return self.kernel if os.path.isfile(path) else ""
        try:
            mtime = os.stat(path).st_mtime
        except OSError:
            return ""
        hit = self._vm_cache.get(path)
        if hit and hit[0] == mtime:
            return hit[1]
        try:
            out = subprocess.run(["modinfo", "-F", "vermagic", path], env=self._env(),
                                 capture_output=True, text=True, timeout=20).stdout.split()
        except (OSError, subprocess.TimeoutExpired):
            out = []
        vm = out[0] if out else ""
        self._vm_cache[path] = (mtime, vm)
        return vm

    # ------------------------------------------------------------ status
    def _running(self) -> dict[str, Any]:
        params = self.p.r("/sys/module/amdgpu/parameters")
        if os.path.exists(os.path.join(params, "bc250_gfx_queues")):
            driver = "ps5"
        elif os.path.isdir(self.p.r("/sys/module/amdgpu")):
            driver = "stock"
        else:
            driver = "none"
        live = {k: _read(os.path.join(params, k)) for k in OPTION_LABELS if os.path.exists(os.path.join(params, k))}
        cus = 0
        for props in sorted(os.listdir(self.p.r("/sys/class/kfd/kfd/topology/nodes")) if os.path.isdir(
                self.p.r("/sys/class/kfd/kfd/topology/nodes")) else []):
            kv: dict[str, int] = {}
            for line in _read(self.p.r(f"/sys/class/kfd/kfd/topology/nodes/{props}/properties")).splitlines():
                parts = line.split()
                if len(parts) == 2 and parts[1].lstrip("-").isdigit():
                    kv[parts[0]] = int(parts[1])
            if kv.get("simd_count", 0) > 0 and kv.get("simd_per_cu", 0) > 0:
                cus = kv["simd_count"] // kv["simd_per_cu"]
                break
        return {"driver": driver, "computeUnits": cus, "params": live,
                "ps5RequestedThisBoot": os.path.isfile(self.p.r("/run/modprobe.d/bc250-gpu-driver.conf"))}

    def _module(self) -> dict[str, Any]:
        mod = os.path.join(self.p.etc, "amdgpu-ps5.ko.zst")
        present = os.path.isfile(mod)
        sha = self._sha(mod) if present else ""
        sha_ok = present and sha == _read(mod + ".sha256")
        vm = self._vermagic(mod) if present else ""
        problem = ""
        if not present:
            problem = "No PS5 driver installed yet"
        elif not sha_ok:
            problem = "PS5 driver file is damaged: rebuild it"
        elif vm != self.kernel:
            problem = f"Built for another kernel ({vm}): rebuild it"
        last_ok = _kv(os.path.join(self.p.etc, "last-ok"))
        return {"present": present, "kernel": vm, "sha256": sha[:12], "problem": problem,
                "ready": present and not problem,
                "persistentAllowed": bool(present and not problem and last_ok.get("sha256") == sha),
                "lastOk": last_ok}

    def _candidate(self, staged_sha: str) -> dict[str, Any]:
        for path, source in ((self.p.build_out, "plugin build"), (self.p.legacy_out, "earlier manual build")):
            if os.path.isfile(path) and self._vermagic(path) == self.kernel:
                sha = self._sha(path)
                if sha and not staged_sha.startswith(sha[:12]):
                    return {"path": path, "source": source, "sha256": sha[:12]}
        return {}

    def _options(self) -> list[dict[str, Any]]:
        out = []
        p = subprocess.run(["/usr/bin/bash", self.p.script, "options"], env=self._env(),
                           capture_output=True, text=True, timeout=20)
        for line in p.stdout.splitlines():
            m = re.match(r"^(\w+)=(-?\d+) allowed=([-\d,]+) recommended=(-?\d+)$", line.strip())
            if not m:
                continue
            key, value, allowed, rec = m.groups()
            label, names = OPTION_LABELS.get(key, (key, {}))
            out.append({"key": key, "label": label, "value": value, "recommended": rec,
                        "choices": [{"value": v, "label": names.get(v, v)} for v in allowed.split(",")]})
        return out

    def guard_installed(self) -> bool:
        return os.path.isfile(os.path.join(self.p.etc, "bc250-gpu-driver.sh")) and os.path.isfile(
            self.p.r("/etc/systemd/system/bc250-gpu-driver-guard.service"))

    def guard_outdated(self) -> bool:
        """The boot guard in /etc is an older copy than the one this plugin ships."""
        return self.guard_installed() and self._sha(os.path.join(self.p.etc, "bc250-gpu-driver.sh")) != self._sha(
            self.p.script)

    def update_guard_if_outdated(self) -> Optional[dict[str, Any]]:
        """Called when the plugin loads: refresh the guard script and units after a plugin update.
        Mode, options, the staged module and the boot history are left as they are."""
        if not self.guard_outdated():
            return None
        return self.run_script("install-guard")

    def _requirements(self) -> list[dict[str, Any]]:
        """What KytyPS5 needs besides the driver (read-only: this plugin never changes boot config)."""
        cmdline = _read(self.p.r("/proc/cmdline")).split()
        gtt = next((a.split("=", 1)[1] for a in cmdline if a.startswith("ttm.pages_limit=")), "")
        vram = 0
        drm = self.p.r("/sys/class/drm")
        for card in sorted(os.listdir(drm)) if os.path.isdir(drm) else []:
            v = _read(os.path.join(drm, card, "device", "mem_info_vram_total"))
            if v.isdigit():
                vram = max(vram, int(v) >> 20)
        helper = self.p.r("/run/kyty-lodhw.sock")
        try:
            helper_ok = stat.S_ISSOCK(os.stat(helper).st_mode)
        except OSError:
            helper_ok = False
        governor = False
        if not self.p.root:
            try:
                out = subprocess.run(["systemctl", "is-active", "cyan-skillfish-governor-smu.service",
                                      "cyan-skillfish-governor.service", "oberon-governor.service"],
                                     env=self._env(), capture_output=True, text=True, timeout=10).stdout
                governor = "active" in out.split()
            except (OSError, subprocess.TimeoutExpired):
                pass
        return [
            {"label": "GTT 14 GiB (ttm.pages_limit=3670016)", "ok": gtt.isdigit() and int(gtt) >= 3670016,
             "detail": f"now {gtt or 'not set'}; set by KytyPS5 --prepare-system or the toolkit's RAM menu"},
            {"label": "VRAM 512 MiB (BIOS UMA)", "ok": vram == 512,
             "detail": f"now {vram} MiB; set in the BIOS or with bc250_memcfg"},
            {"label": "KytyPS5 GPU helper (kyty-lodhw)", "ok": helper_ok,
             "detail": "installed by KytyPS5 --prepare-system or its Decky plugin"},
            {"label": "GPU clock governor", "ok": governor,
             "detail": "cyan-skillfish-governor (toolkit: Power and thermals)"},
        ]

    def _attention(self, module: dict[str, Any], candidate: dict[str, Any], tree_ready: bool,
                   stock_ok: bool) -> dict[str, Any]:
        """The one problem the red banner shows, and whether tapping it can fix it."""
        if not stock_ok:
            return {"kind": "toolkit", "action": "",
                    "title": "The BC-250 toolkit driver is missing",
                    "detail": f"No toolkit amdgpu for kernel {self.kernel} (a SteamOS update removes it). "
                              "Reinstall it with the bc250-steamos toolkit (bc250-audio-fix/patch-driver.sh), then come back."}
        if module["ready"]:
            return {}
        if candidate:
            return {"kind": "install", "action": "fix",
                    "title": "Install the PS5 driver",
                    "detail": f"A PS5 driver build for this kernel is ready ({candidate['source']}). Tap to install it."}
        if not tree_ready:
            return {"kind": "tree", "action": "",
                    "title": "The PS5 driver cannot be built yet",
                    "detail": f"The toolkit's kernel tree is not prepared for kernel {self.kernel}. "
                              "Rebuild the toolkit driver (bc250-audio-fix/patch-driver.sh), then come back."}
        if module["present"]:
            title = "Rebuild the PS5 driver"
            detail = f"{module['problem']}. SteamOS updates replace the kernel. Tap to rebuild (about 4 minutes)."
        else:
            title = "Build the PS5 driver"
            detail = "Not built yet. Tap to build it for this kernel (about 4 minutes)."
        return {"kind": "build", "action": "fix", "title": title, "detail": detail}

    def status(self) -> dict[str, Any]:
        etc = self.p.etc
        installed = self.guard_installed()
        mode = _read(os.path.join(etc, "mode"))
        module = self._module()
        tree_ready = self.kernel in _read(os.path.join(self.p.toolkit, "valve-kernel", "include", "generated", "utsrelease.h"))
        stock_ok = bool(self.p.root) or os.path.isfile(f"/usr/lib/modules/{self.kernel}/updates/amdgpu.ko.zst")
        candidate = self._candidate(module["sha256"])
        log_lines = _read(os.path.join(etc, "log")).splitlines()[-8:]
        return {
            "kernel": self.kernel,
            "installed": installed,
            "nextBoot": mode if mode in MODES else "steamos",
            "promote": os.path.exists(os.path.join(etc, "promote")),
            "offRequested": os.path.exists(self.p.r("/run/bc250-gpu-driver.off")),
            "running": self._running(),
            "module": module,
            "candidate": candidate,
            "attention": self._attention(module, candidate, tree_ready, stock_ok),
            "requirements": self._requirements(),
            "options": self._options(),
            "lastBoot": _kv(os.path.join(etc, "last-boot")),
            "escapeHatch": "bc250.driver=stock" in _read(self.p.r("/proc/cmdline")).split(),
            "stockDriverInstalled": stock_ok,
            "toolkitTreeReady": tree_ready,
            "build": self.build_status(),
            "log": log_lines,
        }

    # ------------------------------------------------------------ actions
    def install_guard(self) -> dict[str, Any]:
        return self.run_script("install-guard")

    def ensure_guard(self) -> Optional[dict[str, Any]]:
        """Install the boot guard on first use (it does nothing until a PS5 mode is chosen)."""
        if self.guard_installed():
            return None
        res = self.install_guard()
        return None if res["ok"] else res

    def set_mode(self, mode: str) -> dict[str, Any]:
        if mode not in MODES:
            return {"ok": False, "message": "unknown mode"}
        err = self.ensure_guard()
        if err:
            return err
        return self.run_script("set", mode)

    def switch_off(self) -> dict[str, Any]:
        err = self.ensure_guard()
        if err:
            return err
        return self.run_script("off")

    def fix(self, on_done: Optional[Callable[[], Any]] = None) -> dict[str, Any]:
        """What the red banner does: install a ready build if there is one, else build."""
        err = self.ensure_guard()
        if err:
            return err
        if self._candidate(self._module()["sha256"]):
            return self.install_candidate()
        return self.start_build(on_done=on_done)

    def set_option(self, key: str, value: str) -> dict[str, Any]:
        if key not in OPTION_LABELS or not re.fullmatch(r"-?\d+", str(value)):
            return {"ok": False, "message": "option not allowed"}
        return self.run_script("set-option", key, str(value))

    def reset_options(self) -> dict[str, Any]:
        return self.run_script("reset-options")

    def install_candidate(self) -> dict[str, Any]:
        module = self._module()
        cand = self._candidate(module["sha256"])
        if not cand:
            return {"ok": False, "message": "no new PS5 driver build for this kernel"}
        return self.run_script("install-module", cand["path"])

    def uninstall(self) -> dict[str, Any]:
        return self.run_script("uninstall")

    def reboot(self) -> dict[str, Any]:
        if self.p.root:
            return {"ok": True, "message": "would reboot"}
        subprocess.Popen(["systemctl", "reboot"], env=self._env())
        return {"ok": True, "message": "rebooting"}

    # ------------------------------------------------------------ build
    def build_status(self) -> dict[str, Any]:
        b = self.build
        if b.step_index >= BUILD_STEPS.index("build amdgpu (out of tree)") + 1:
            compile_part = min(b.compiled / max(b.expected, 1), 1.0)
        else:
            compile_part = 0.0
        if b.ok:
            progress = 100.0
        else:
            before = BUILD_STEPS.index("build amdgpu (out of tree)")
            progress = min(99.0, (min(b.step_index, before) / before) * 10 + compile_part * 85
                           + (5 if b.step_index > before + 1 else 0))
        return {"running": b.running, "step": b.step, "progress": round(progress, 1), "ok": b.ok,
                "message": b.message, "tail": b.tail[-6:], "compiled": b.compiled, "expected": b.expected,
                "elapsed": int((b.finished or time.time()) - b.started) if b.started else 0}

    def start_build(self, on_done: Optional[Callable[[], Any]] = None) -> dict[str, Any]:
        if self.build.running:
            return {"ok": False, "message": "a build is already running"}
        if not self.status()["toolkitTreeReady"]:
            return {"ok": False, "message": "the toolkit kernel tree is not prepared for this kernel: "
                                            "run the toolkit's bc250-audio-fix/patch-driver.sh first"}
        expected = _read(os.path.join(self.p.data, "build-objects"))
        self.build = BuildState(running=True, started=time.time(),
                                expected=int(expected) if expected.isdigit() else 961)
        self._build_task = asyncio.get_event_loop().create_task(self._build(on_done))
        return {"ok": True, "message": "build started"}

    async def _build(self, on_done: Optional[Callable[[], Any]]) -> None:
        b = self.build
        pw = pwd.getpwnam(self.p.user)
        os.makedirs(self.p.data, exist_ok=True)
        os.chown(self.p.data, pw.pw_uid, pw.pw_gid)
        log_path = os.path.join(self.p.data, "build.log")
        cmd = ["runuser", "-u", self.p.user, "--", "/usr/bin/env", "-i", f"HOME={self.p.home}",
               f"USER={self.p.user}", f"LOGNAME={self.p.user}", f"PATH={SAFE_PATH}", "LANG=C",
               "/usr/bin/bash", self.p.build_script]
        try:
            proc = await asyncio.create_subprocess_exec(*cmd, stdout=asyncio.subprocess.PIPE,
                                                        stderr=asyncio.subprocess.STDOUT, env={"PATH": SAFE_PATH})
            with open(log_path, "w", encoding="utf-8") as logf:
                assert proc.stdout is not None
                async for raw in proc.stdout:
                    line = raw.decode("utf-8", "replace").rstrip()
                    logf.write(line + "\n")
                    if line.startswith("==> "):
                        b.step = line[4:]
                        if b.step in BUILD_STEPS:
                            b.step_index = BUILD_STEPS.index(b.step) + 1
                    elif line.lstrip().startswith("CC [M]"):
                        b.compiled += 1
                    if line.startswith(("==>", "FATAL", "applied", "OK --", "vermagic", "ABI")) or "error:" in line:
                        b.tail.append(line)
            rc = await proc.wait()
            os.chown(log_path, pw.pw_uid, pw.pw_gid)
            if rc == 0:
                with open(os.path.join(self.p.data, "build-objects"), "w") as f:
                    f.write(str(b.compiled))
                res = self.run_script("install-module", self.p.build_out)
                b.ok = res["ok"]
                b.message = "PS5 driver built and installed" if res["ok"] else f"built, but not installed: {res['message']}"
            else:
                b.ok = False
                fatal = [l for l in b.tail if l.startswith("FATAL") or "error:" in l]
                b.message = fatal[-1] if fatal else f"build failed (exit {rc}), see {log_path}"
        except Exception as e:  # never leave the UI stuck in "running"
            b.ok = False
            b.message = f"build failed: {e}"
        finally:
            b.running = False
            b.finished = time.time()
            if on_done:
                try:
                    await on_done()
                except Exception:
                    pass
