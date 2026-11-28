#!/usr/bin/env bash
# Install (or update) the plugin zip into Decky without the UI, then restart Decky.
#   sudo bash scripts/install-local.sh [path/to/bc250-gpu-driver-vX.Y.Z.zip]
# Only touches ~/homebrew/plugins/bc250-gpu-driver; the boot guard is installed later from
# the plugin panel ("Install boot guard"), never by this script.
set -euo pipefail
[ "$(id -u)" = 0 ] || { echo "run with sudo" >&2; exit 1; }
HERE=$(cd "$(dirname "$0")/.." && pwd)
ZIP=${1:-$(ls -t "$HERE"/out/bc250-gpu-driver-v*.zip 2>/dev/null | head -1)}
[ -f "$ZIP" ] || { echo "no zip found (build it with scripts/build-zip.sh)" >&2; exit 1; }
USER_HOME=$(getent passwd "${SUDO_USER:-deck}" | cut -d: -f6)
PLUGINS=$USER_HOME/homebrew/plugins
[ -d "$PLUGINS" ] || { echo "Decky Loader not found ($PLUGINS)" >&2; exit 1; }

TMP=$(mktemp -d); trap 'rm -rf "$TMP"' EXIT
unzip -q "$ZIP" -d "$TMP"
[ -f "$TMP/bc250-gpu-driver/plugin.json" ] || { echo "unexpected zip layout" >&2; exit 1; }
rm -rf "$PLUGINS/bc250-gpu-driver.new"
mv "$TMP/bc250-gpu-driver" "$PLUGINS/bc250-gpu-driver.new"
chown -R root:root "$PLUGINS/bc250-gpu-driver.new"
rm -rf "$PLUGINS/bc250-gpu-driver"
mv "$PLUGINS/bc250-gpu-driver.new" "$PLUGINS/bc250-gpu-driver"
echo "installed $(basename "$ZIP") -> $PLUGINS/bc250-gpu-driver"
systemctl restart plugin_loader.service
echo "Decky restarted: open the Quick Access Menu -> Decky -> BC-250 GPU Driver"
