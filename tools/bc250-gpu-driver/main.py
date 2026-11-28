"""BC-250 GPU Driver -- Decky Loader backend (root). The logic lives in py_modules/bc250_gpu_driver/."""
import os

import decky
from bc250_gpu_driver.core import Paths, Service

# Decky points LD_LIBRARY_PATH at its bundled libraries; system tools started from here
# must not load them.
os.environ.pop("LD_LIBRARY_PATH", None)


class Plugin:
    service: Service

    async def _main(self):
        self.service = Service(Paths(plugin_dir=decky.DECKY_PLUGIN_DIR, home=decky.DECKY_USER_HOME,
                                     user=decky.DECKY_USER), log=decky.logger)
        decky.logger.info("BC-250 GPU Driver loaded (kernel %s)", self.service.kernel)
        updated = self.service.update_guard_if_outdated()
        if updated is not None:
            self._logged("boot guard updated to this plugin version", updated)

    async def _unload(self):
        decky.logger.info("BC-250 GPU Driver unloaded")

    async def get_status(self):
        return self.service.status()

    async def install_guard(self):
        return self._logged("install-guard", self.service.install_guard())

    async def set_mode(self, mode: str):
        return self._logged(f"set {mode}", self.service.set_mode(mode))

    async def switch_off(self):
        return self._logged("off", self.service.switch_off())

    async def set_option(self, key: str, value: str):
        return self._logged(f"option {key}={value}", self.service.set_option(key, value))

    async def reset_options(self):
        return self._logged("reset-options", self.service.reset_options())

    async def install_candidate(self):
        return self._logged("install-module", self.service.install_candidate())

    async def _build_done(self):
        await decky.emit("bc250_gpu_driver_build_done", self.service.build_status())

    async def start_build(self):
        err = self.service.ensure_guard()
        if err:
            return self._logged("build", err)
        return self._logged("build", self.service.start_build(on_done=self._build_done))

    async def fix(self):
        return self._logged("fix", self.service.fix(on_done=self._build_done))

    async def get_build(self):
        return self.service.build_status()

    async def uninstall(self):
        return self._logged("uninstall", self.service.uninstall())

    async def reboot(self):
        return self._logged("reboot", self.service.reboot())

    @staticmethod
    def _logged(what: str, result: dict):
        (decky.logger.info if result.get("ok") else decky.logger.warning)("%s: %s", what, result.get("message"))
        return result
