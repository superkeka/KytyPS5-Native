"""State-machine tests for bin/bc250-gpu-driver.sh, run against a fake root (BC250_GD_ROOT).

Every boot path must end on the stock driver unless the PS5 driver was explicitly requested,
is valid for the running kernel, and (for persistent mode) the previous session ended cleanly.
"""
import hashlib
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent.parent / "bin" / "bc250-gpu-driver.sh"


class FakeSystem:
    def __init__(self, root: Path):
        self.root = root
        self.env = dict(os.environ, BC250_GD_ROOT=str(root), BC250_GD_KREL="k1", BC250_GD_VERMAGIC="k1")
        (root / "proc").mkdir(parents=True)
        (root / "proc/cmdline").write_text("quiet amdgpu.sched_policy=2 amdgpu.lockup_timeout=5000,10000\n")
        (root / "etc/modprobe.d").mkdir(parents=True)
        (root / "etc/modprobe.d/kyty.conf").write_text("options amdgpu sched_policy=2 vm_update_mode=0 cwsr_enable=0\n")
        self.module_src = root / "build/amdgpu-ps5.ko.zst"
        self.module_src.parent.mkdir()
        self.module_src.write_bytes(b"fake module v1")

    @property
    def d(self) -> Path:
        return self.root / "etc/bc250-gpu-driver"

    @property
    def runconf(self) -> Path:
        return self.root / "run/modprobe.d/bc250-gpu-driver.conf"

    def run(self, *args: str, ok: bool = True, **env: str) -> subprocess.CompletedProcess:
        p = subprocess.run(["bash", str(SCRIPT), *args], env=dict(self.env, **env),
                           capture_output=True, text=True)
        if ok and p.returncode != 0:
            raise AssertionError(f"{args} failed: {p.stdout}{p.stderr}")
        if not ok and p.returncode == 0:
            raise AssertionError(f"{args} unexpectedly succeeded: {p.stdout}")
        return p

    def mode(self) -> str:
        return (self.d / "mode").read_text().strip()

    def last(self, key: str) -> str:
        for line in (self.d / "last-boot").read_text().splitlines():
            if line.startswith(key + "="):
                return line.split("=", 1)[1]
        return ""

    def boot(self, driver_loads: str = "ps5") -> None:
        """Simulate a boot: guard, then udev loads a driver, then the confirm timer."""
        for p in (self.root / "run").glob("**/*"):
            if p.is_file():
                p.unlink()
        sysmod = self.root / "sys/module/amdgpu"
        if sysmod.exists():
            for p in sorted(sysmod.rglob("*"), reverse=True):
                p.unlink() if p.is_file() else p.rmdir()
            sysmod.rmdir()
        self.run("guard")
        if driver_loads == "none":
            return
        params = sysmod / "parameters"
        params.mkdir(parents=True)
        if driver_loads == "ps5" and self.runconf.exists():
            (params / "bc250_gfx_queues").write_text("2\n")
            (params / "bc250_cc_write_mode").write_text("3\n")

    def ready(self) -> None:
        self.run("install-guard")
        self.run("install-module", str(self.module_src))


class GuardTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.s = FakeSystem(Path(self.tmp.name))

    def tearDown(self):
        self.tmp.cleanup()

    def test_default_is_stock(self):
        self.s.ready()
        self.assertEqual(self.s.mode(), "steamos")
        self.s.boot()
        self.assertFalse(self.s.runconf.exists())

    def test_once_is_consumed_before_loading(self):
        self.s.ready()
        self.s.run("set", "ps5-once")
        self.s.run("guard")
        self.assertTrue(self.s.runconf.exists())
        self.assertEqual(self.s.mode(), "steamos")  # next boot is stock whatever happens

    def test_once_then_hang_returns_to_stock(self):
        self.s.ready()
        self.s.run("set", "ps5-once")
        self.s.boot()          # PS5 boot ... hangs, no confirm, no clean shutdown
        self.s.boot()          # power cycle
        self.assertFalse(self.s.runconf.exists())

    def test_guard_runs_once_per_boot_once_mode(self):
        self.s.ready()
        self.s.run("set", "ps5-once")
        self.s.run("guard")
        self.s.run("guard")   # systemd started the unit again later in the same boot
        self.s.run("guard")
        self.assertTrue(self.s.runconf.exists())
        self.assertEqual(self.s.mode(), "steamos")

    def test_guard_runs_once_per_boot_persistent(self):
        self._persistent()
        self.s.run("session-stop")
        self.s.boot()
        self.s.run("guard")   # must not mistake its own session flag for an unclean session
        self.assertTrue(self.s.runconf.exists())
        self.assertEqual(self.s.mode(), "ps5")
        self.assertNotEqual(self.s.last("result"), "fallback")

    def test_guard_update_on_running_system_keeps_once_choice(self):
        self.s.ready()
        self.s.boot(driver_loads="stock")
        (self.s.root / "run/bc250-gpu-driver.guard-ran").unlink()  # as left by an older guard
        self.s.run("set", "ps5-once")
        self.s.run("install-guard")      # plugin update while running
        self.s.run("guard")              # systemd starts the unit again in this boot
        self.assertEqual(self.s.mode(), "ps5-once")
        self.assertFalse(self.s.runconf.exists())

    def test_switch_off_during_ps5_session(self):
        self._persistent()
        self.s.run("session-stop")
        self.s.boot()
        self.s.run("off")
        self.assertEqual(self.s.mode(), "steamos")
        self.assertTrue((self.s.root / "run/bc250-gpu-driver.off").exists())
        self.s.run("set", "steamos")      # "until reboot" from the menu: switch shows on again
        self.assertFalse((self.s.root / "run/bc250-gpu-driver.off").exists())
        self.s.run("session-stop")
        self.s.boot()
        self.assertFalse(self.s.runconf.exists())
        self.assertFalse((self.s.root / "run/bc250-gpu-driver.off").exists())

    def test_switch_off_on_stock_has_no_marker(self):
        self.s.ready()
        self.s.boot(driver_loads="stock")
        self.s.run("off")
        self.assertFalse((self.s.root / "run/bc250-gpu-driver.off").exists())

    def test_guard_unit_remains_active(self):
        self.s.ready()
        unit = (self.s.root / "etc/systemd/system/bc250-gpu-driver-guard.service").read_text()
        self.assertIn("RemainAfterExit=yes", unit)

    def test_runconf_line(self):
        self.s.ready()
        self.s.run("set", "ps5-once")
        self.s.run("guard")
        line = [l for l in self.s.runconf.read_text().splitlines() if l.startswith("install amdgpu")][0]
        self.assertIn("/usr/bin/modprobe -a drm_exec ttm && /usr/bin/insmod", line)
        self.assertIn(str(self.s.d / "amdgpu-ps5.ko.zst"), line)
        for opt in ("sched_policy=2", "cwsr_enable=0", "lockup_timeout=5000,10000",
                    "bc250_cc_write_mode=3", "bc250_gfx_queues=2", "bc250_gfx_eop_events=2", "bc250_tlb_flush_type=0"):
            self.assertIn(opt, line)

    def test_every_boot_on_untested_driver_starts_as_once(self):
        self.s.ready()
        self.s.run("set", "ps5")
        self.assertEqual(self.s.mode(), "ps5-once")
        self.assertTrue((self.s.d / "promote").exists())

    def test_every_boot_promoted_after_successful_boot(self):
        self.s.ready()
        self.s.run("set", "ps5")
        self.s.boot()
        self.assertEqual(self.s.mode(), "steamos")      # consumed like any once-boot
        self.s.run("confirm")
        self.assertEqual(self.s.mode(), "ps5")
        self.assertFalse((self.s.d / "promote").exists())
        self.s.run("session-stop")
        self.s.boot()
        self.assertTrue(self.s.runconf.exists())

    def test_every_boot_not_promoted_when_first_boot_hangs(self):
        self.s.ready()
        self.s.run("set", "ps5")
        self.s.boot()           # hangs before the confirm timer
        self.s.boot()           # power cycle
        self.assertFalse(self.s.runconf.exists())
        self.assertEqual(self.s.mode(), "steamos")
        self.assertFalse((self.s.d / "promote").exists())

    def test_hang_right_after_promotion_falls_back(self):
        self.s.ready()
        self.s.run("set", "ps5")
        self.s.boot()
        self.s.run("confirm")   # promoted ... then this same session hangs
        self.s.boot()
        self.assertFalse(self.s.runconf.exists())
        self.assertEqual(self.s.mode(), "steamos")
        self.assertEqual(self.s.last("result"), "fallback")

    def test_every_boot_not_promoted_when_driver_fails(self):
        self.s.ready()
        self.s.run("set", "ps5")
        self.s.boot(driver_loads="none")
        self.s.run("confirm")
        self.assertEqual(self.s.mode(), "steamos")
        self.assertFalse((self.s.d / "promote").exists())

    def test_stock_clears_pending_promotion(self):
        self.s.ready()
        self.s.run("set", "ps5")
        self.s.run("set", "steamos")
        self.assertFalse((self.s.d / "promote").exists())

    def _persistent(self):
        self.s.ready()
        self.s.run("set", "ps5-once")
        self.s.boot()
        self.s.run("confirm")
        self.s.run("set", "ps5")

    def test_persistent_clean_reboots_keep_ps5(self):
        self._persistent()
        for _ in range(3):
            self.s.boot()
            self.assertTrue(self.s.runconf.exists())
            self.s.run("confirm")
            self.s.run("session-stop")   # orderly reboot
        self.assertEqual(self.s.mode(), "ps5")

    def test_persistent_unclean_session_falls_back(self):
        self._persistent()
        self.s.boot()
        self.s.run("confirm")            # ran fine for a while ... then hung: no session-stop
        self.s.boot()
        self.assertFalse(self.s.runconf.exists())
        self.assertEqual(self.s.mode(), "steamos")
        self.assertEqual(self.s.last("result"), "fallback")

    def test_kernel_update_falls_back(self):
        self._persistent()
        self.s.run("session-stop")
        self.s.env["BC250_GD_KREL"] = "k2"
        self.s.boot()
        self.assertFalse(self.s.runconf.exists())
        self.assertEqual(self.s.mode(), "steamos")
        self.assertIn("kernel changed", self.s.last("reason"))

    def test_corrupt_module_falls_back(self):
        self._persistent()
        self.s.run("session-stop")
        (self.s.d / "amdgpu-ps5.ko.zst").write_bytes(b"corrupted")
        self.s.boot()
        self.assertFalse(self.s.runconf.exists())
        self.assertIn("checksum", self.s.last("reason"))

    def test_driver_failed_to_load_reboots_to_stock(self):
        self.s.ready()
        self.s.run("set", "ps5-once")
        self.s.boot(driver_loads="none")
        p = self.s.run("confirm")
        self.assertIn("would reboot", p.stdout)
        self.assertEqual(self.s.last("result"), "failed")
        self.assertEqual(self.s.mode(), "steamos")

    def test_stock_loaded_instead_resets_mode(self):
        self._persistent()
        self.s.run("session-stop")
        self.s.boot(driver_loads="stock")
        self.s.run("confirm")
        self.assertEqual(self.s.mode(), "steamos")
        self.assertEqual(self.s.last("result"), "failed")

    def test_cmdline_escape_hatch(self):
        self._persistent()
        self.s.run("session-stop")
        (self.s.root / "proc/cmdline").write_text("quiet bc250.driver=stock\n")
        self.s.boot()
        self.assertFalse(self.s.runconf.exists())

    def test_wrong_kernel_module_rejected(self):
        self.s.run("install-guard")
        self.s.run("install-module", str(self.s.module_src), ok=False, BC250_GD_VERMAGIC="other")
        self.assertFalse((self.s.d / "amdgpu-ps5.ko.zst").exists())

    def test_new_module_retests_before_every_boot(self):
        self._persistent()
        self.s.module_src.write_bytes(b"fake module v2")
        self.s.run("install-module", str(self.s.module_src))
        self.assertEqual(self.s.mode(), "ps5-once")
        self.assertTrue((self.s.d / "promote").exists())

    def test_option_whitelist(self):
        self.s.ready()
        self.s.run("set-option", "bc250_gfx_queues", "1")
        self.s.run("set-option", "bc250_gfx_queues", "7", ok=False)
        self.s.run("set-option", "gpu_recovery", "0", ok=False)
        self.s.run("set-option", "fw_load_type", "0", ok=False)
        self.assertIn("bc250_gfx_queues=1", (self.s.d / "options").read_text())

    def test_garbage_options_file_uses_recommended(self):
        self.s.ready()
        (self.s.d / "options").write_text("bc250_cc_write_mode=9\nfw_load_type=0\n; rm -rf /\n")
        self.s.run("set", "ps5-once")
        self.s.run("guard")
        line = self.s.runconf.read_text()
        self.assertIn("bc250_cc_write_mode=3", line)
        self.assertNotIn("fw_load_type", line)
        self.assertNotIn("rm -rf", line)

    def test_option_change_retests_before_every_boot(self):
        self._persistent()
        self.s.run("set-option", "bc250_gfx_eop_events", "1")
        self.assertEqual(self.s.mode(), "ps5-once")
        self.assertTrue((self.s.d / "promote").exists())
        self.s.run("set", "ps5")
        self.assertEqual(self.s.mode(), "ps5-once")     # still untested

    def test_garbage_mode_is_stock(self):
        self.s.ready()
        (self.s.d / "mode").write_text("ps5; reboot\n")
        self.s.boot()
        self.assertFalse(self.s.runconf.exists())

    def test_uninstall_removes_everything(self):
        self.s.ready()
        self.s.run("uninstall")
        self.assertFalse(self.s.d.exists())
        self.assertFalse(list((self.s.root / "etc/systemd/system").glob("bc250-gpu-driver*")))
        self.assertFalse((self.s.root / "etc/atomic-update.conf.d/bc250-gpu-driver.conf").exists())

    def test_staged_checksum_matches(self):
        self.s.ready()
        want = hashlib.sha256(b"fake module v1").hexdigest()
        self.assertEqual((self.s.d / "amdgpu-ps5.ko.zst.sha256").read_text().strip(), want)


if __name__ == "__main__":
    unittest.main()
