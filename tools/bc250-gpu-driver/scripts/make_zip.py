#!/usr/bin/env python3
"""Stage the runtime files and write out/bc250-gpu-driver-v<version>.zip (Decky "Install from ZIP").

Layout matches what Decky already accepts: a single top-level folder holding
plugin.json, package.json, main.py, dist/, py_modules/, bin/, patches/, LICENSE, README.md.
Never ships a kernel module: the PS5 driver is built on the device for its own kernel.
"""
import json
import os
import stat
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PLUGIN_DIR = "bc250-gpu-driver"
FILES = ["plugin.json", "package.json", "main.py", "LICENSE", "README.md"]
TREES = ["dist", "py_modules", "bin", "patches"]
SKIP_DIRS = {"__pycache__"}
SKIP_SUFFIX = (".pyc", ".map", ".ko", ".ko.zst", ".ko.xz")


def collect() -> list[tuple[Path, str]]:
    out: list[tuple[Path, str]] = []
    for name in FILES:
        p = ROOT / name
        if name == "LICENSE" and not p.is_file():
            # inside KytyPS5-Native (tools/bc250-gpu-driver) the repository's LICENSE applies
            p = ROOT.parent.parent / "LICENSE"
        if not p.is_file():
            if name == "README.md":
                continue  # optional until the docs step
            sys.exit(f"missing runtime file: {name}")
        out.append((p, f"{PLUGIN_DIR}/{name}"))
    for tree in TREES:
        base = ROOT / tree
        if not base.is_dir():
            sys.exit(f"missing runtime dir: {tree}/ (run the build first)")
        for dirpath, dirnames, filenames in os.walk(base):
            dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
            for fn in sorted(filenames):
                if fn.endswith(SKIP_SUFFIX):
                    continue
                p = Path(dirpath) / fn
                out.append((p, f"{PLUGIN_DIR}/{p.relative_to(ROOT).as_posix()}"))
    if not (ROOT / "dist" / "index.js").is_file():
        sys.exit("dist/index.js missing: the frontend was not built")
    return out


def main() -> None:
    version = json.loads((ROOT / "package.json").read_text())["version"]
    out_dir = ROOT / "out"
    out_dir.mkdir(exist_ok=True)
    target = out_dir / f"{PLUGIN_DIR}-v{version}.zip"
    entries = collect()
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as z:
        dirs = {f"{PLUGIN_DIR}/"}
        for _, arc in entries:  # every ancestor directory, not only the direct parent
            parent = Path(arc).parent
            while str(parent) != ".":
                dirs.add(f"{parent}/")
                parent = parent.parent
        dirs = sorted(dirs)
        for d in dirs:
            zi = zipfile.ZipInfo(d, date_time=(2026, 1, 1, 0, 0, 0))
            zi.external_attr = (stat.S_IFDIR | 0o755) << 16
            z.writestr(zi, b"")
        for src, arc in entries:
            zi = zipfile.ZipInfo(arc, date_time=(2026, 1, 1, 0, 0, 0))
            zi.compress_type = zipfile.ZIP_DEFLATED
            zi.external_attr = (stat.S_IFREG | (0o755 if arc.endswith(".sh") else 0o644)) << 16
            z.writestr(zi, src.read_bytes())
    print(f"{target}  ({target.stat().st_size} bytes, {len(entries)} files)")


if __name__ == "__main__":
    main()
