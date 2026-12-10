"""Backend status/actions against a fake root (no root privileges, no real /sys)."""
import os
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "py_modules"))
from bc250_gpu_driver.core import Paths, Service  # noqa: E402


class CoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.root = root
        (root / "proc").mkdir()
        (root / "proc/cmdline").write_text("quiet amdgpu.sched_policy=2\n")
        home = root / "home"
        home.mkdir()
        self.svc = Service(Paths(plugin_dir=str(REPO), home=str(home), user="nobody", root=str(root)),
                           kernel="k1")
        self.module = home / ".local/share/bc250-gpu-driver/out/amdgpu-ps5.ko.zst"
        self.module.parent.mkdir(parents=True)
        self.module.write_bytes(b"fake module")

    def tearDown(self):
        self.tmp.cleanup()

    def _sys(self, driver: str, simd: int):
        params = self.root / "sys/module/amdgpu/parameters"
        params.mkdir(parents=True, exist_ok=True)
        if driver == "ps5":
            (params / "bc250_gfx_queues").write_text("2\n")
            (params / "bc250_cc_write_mode").write_text("3\n")
        node = self.root / "sys/class/kfd/kfd/topology/nodes/1"
        node.mkdir(parents=True, exist_ok=True)
        (node / "properties").write_text(f"simd_count {simd}\nsimd_per_cu 2\n")

    def test_not_installed(self):
        s = self.svc.status()
        self.assertFalse(s["installed"])
        self.assertEqual(s["nextBoot"], "steamos")
        self.assertEqual(s["running"]["driver"], "none")

    def test_flow_install_adopt_once(self):
        self.assertTrue(self.svc.install_guard()["ok"])
        s = self.svc.status()
        self.assertTrue(s["installed"])
        self.assertEqual(s["candidate"]["source"], "plugin build")
        self.assertEqual(len(s["options"]), 4)
        self.assertTrue(self.svc.install_candidate()["ok"])
        s = self.svc.status()
        self.assertTrue(s["module"]["ready"])
        self.assertFalse(s["module"]["persistentAllowed"])
        self.assertEqual(s["candidate"], {})
        self.assertTrue(self.svc.set_mode("ps5")["ok"])
        self.assertEqual(self.svc.status()["nextBoot"], "ps5-once")   # tested once first
        self.assertTrue(self.svc.status()["promote"])
        self.assertTrue(self.svc.set_mode("ps5-once")["ok"])
        self.assertFalse(self.svc.status()["promote"])
        self.assertEqual(self.svc.status()["nextBoot"], "ps5-once")
        self.assertFalse(self.svc.set_mode("rm -rf /")["ok"])

    def test_running_driver_and_cus(self):
        self._sys("stock", 48)
        r = self.svc.status()["running"]
        self.assertEqual((r["driver"], r["computeUnits"]), ("stock", 24))
        self._sys("ps5", 80)
        r = self.svc.status()["running"]
        self.assertEqual((r["driver"], r["computeUnits"]), ("ps5", 40))
        self.assertEqual(r["params"]["bc250_gfx_queues"], "2")

    def test_option_validation(self):
        self.svc.install_guard()
        self.assertTrue(self.svc.set_option("bc250_gfx_queues", "1")["ok"])
        self.assertFalse(self.svc.set_option("bc250_gfx_queues", "1; reboot")["ok"])
        self.assertFalse(self.svc.set_option("fw_load_type", "0")["ok"])
        opts = {o["key"]: o for o in self.svc.status()["options"]}
        self.assertEqual(opts["bc250_gfx_queues"]["value"], "1")
        self.assertEqual(opts["bc250_gfx_queues"]["recommended"], "2")
        self.assertTrue(self.svc.reset_options()["ok"])
        opts = {o["key"]: o for o in self.svc.status()["options"]}
        self.assertEqual(opts["bc250_gfx_queues"]["value"], "2")

    def test_outdated_guard_is_refreshed_without_touching_state(self):
        self.svc.install_guard()
        self.svc.install_candidate()
        self.svc.set_mode("ps5-once")
        etc = self.root / "etc/bc250-gpu-driver"
        (etc / "bc250-gpu-driver.sh").write_text("#!/bin/bash\n# old version\n")
        self.assertTrue(self.svc.guard_outdated())
        self.assertTrue(self.svc.update_guard_if_outdated()["ok"])
        self.assertFalse(self.svc.guard_outdated())
        self.assertIsNone(self.svc.update_guard_if_outdated())
        s = self.svc.status()
        self.assertEqual(s["nextBoot"], "ps5-once")
        self.assertTrue(s["module"]["ready"])

    def test_attention_banner_and_fix(self):
        a = self.svc.status()["attention"]
        self.assertEqual((a["kind"], a["action"]), ("install", "fix"))   # a ready build exists
        res = self.svc.fix()
        self.assertTrue(res["ok"], res)
        s = self.svc.status()
        self.assertTrue(s["installed"])          # guard installed on first use
        self.assertTrue(s["module"]["ready"])
        self.assertEqual(s["attention"], {})

    def test_attention_build_needed_without_tree(self):
        self.module.unlink()
        a = self.svc.status()["attention"]
        self.assertEqual((a["kind"], a["action"]), ("tree", ""))

    def test_set_mode_installs_guard(self):
        self.svc.install_candidate()   # guard missing: install-module works in test mode
        self.assertTrue(self.svc.set_mode("steamos")["ok"])
        self.assertTrue(self.svc.status()["installed"])

    def test_requirements_listed(self):
        reqs = self.svc.status()["requirements"]
        self.assertEqual(len(reqs), 4)
        self.assertFalse(reqs[0]["ok"])   # no ttm.pages_limit in the fake cmdline

    def test_escape_hatch_reported(self):
        (self.root / "proc/cmdline").write_text("quiet bc250.driver=stock\n")
        self.assertTrue(self.svc.status()["escapeHatch"])

    def test_build_refused_without_toolkit_tree(self):
        res = self.svc.start_build()
        self.assertFalse(res["ok"])
        self.assertIn("patch-driver.sh", res["message"])


if __name__ == "__main__":
    unittest.main()
