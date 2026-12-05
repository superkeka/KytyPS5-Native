#!/bin/bash
# Plays a PS5 game in KytyPS5-Native from a Steam shortcut (the Decky plugin adds them).
# Usage (Steam launch options): kytyps5-run.sh "<game folder or .zar>" [--keep-steam] [--console-language=<0-29>]
#
# By default Steam is unloaded while the game runs: Steam and its web helpers hold 2-3 GB of RAM that a
# big PS5 game needs (Gran Turismo 7 uses ~12.6 of 14.8 GB). It comes back on any exit. --keep-steam
# leaves Steam running (enough for smaller games; its overlay and menu stay).
# With Steam unloaded, Decky's plugins are turned off too, through Decky's own disable call (the one its
# plugin menu makes), and back on when the game is left: kytyps5-decky.py. ~/.config/KytyPS5-Native/keep-plugins
# lists plugin names to leave on (one a line; * leaves them all on). KytyPS5-Native itself always stays on.
# ~/.config/KytyPS5-Native/boot.webm plays before the game and exit.webm when the game is left from the
# in-game menu (PS button). A missing file plays nothing. Games run in HDR when gamescope outputs it;
# ~/.config/KytyPS5-Native/sdr (the plugin's HDR toggle turned off) keeps them in SDR.
# ~/.config/KytyPS5-Native/addcont/<title id> lists the game's add-ons (DLC and licences), a line each:
# <label> or <label>=<folder with its data>; a # starts a comment. A game can wait for one of them
# forever (Ghost of Yotei stays on a black loading screen without its two).
# <game folder>/addcont: a folder of add-on packages (each with its sce_sys/param.json), passed as
# --addcont-dir, the way the launcher's add-ons folder setting does.
# ~/.config/KytyPS5-Native/present-mode/<title id> holds the game's present mode while it is not Kyty's
# default (Mailbox): the word Fifo or Immediate on its first line. The plugin's game page writes it.
# ~/.config/KytyPS5-Native/vblank/<title id> and ~/.config/KytyPS5-Native/vblank-default hold the refresh
# rate Kyty gives the game, in Hz (--vblank-frequency, 30 to 360; Kyty's default is 60). The game's file wins
# over the global one. The plugin writes them.
# ~/.config/KytyPS5-Native/audio/<title id> and ~/.config/KytyPS5-Native/audio-default hold the audio
# output's channels (KYTY_AUDIO_CHANNELS): 2, 6 or 8, or auto for what the device reports. The game's
# file wins over the global one. The plugin writes them.
# Saves: ~/.local/share/KytyPS5-Native/data. Log: ~/.local/share/KytyPS5-Native/logs/<title id>.log
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
EMU=$HERE/kyty_emulator
GAME=${1:?game folder}
KEEP_STEAM=0
LANGUAGE_ARGS=
for arg in "${@:2}"; do
	case $arg in
	--keep-steam) KEEP_STEAM=1 ;;
	--console-language=*) LANGUAGE_ARGS="--console-language ${arg#*=}" ;;
	esac
done
# The title id (the log and the unit are named by it): from the game's param.json, inside the archive for
# a .zar, else the folder name.
if [ -f "$GAME" ]; then
	PARAM=$("$EMU" --zar-cat "$GAME" sce_sys/param.json 2>/dev/null)
else
	PARAM=$(cat "$GAME/sce_sys/param.json" 2>/dev/null)
fi
TITLE=$(printf '%s' "$PARAM" | grep -o '"titleId" *: *"[^"]*"' | head -1 | sed 's/.*"\([^"]*\)"$/\1/')
TITLE=${TITLE:-$(basename "$GAME" .zar)}
CONFIG=${XDG_CONFIG_HOME:-$HOME/.config}/KytyPS5-Native
SHARE=${XDG_DATA_HOME:-$HOME/.local/share}/KytyPS5-Native
mkdir -p "$SHARE/data" "$SHARE/logs"
LOG=$SHARE/logs/$TITLE.log
ADDCONT_ARGS=()
if [ -f "$CONFIG/addcont/$TITLE" ]; then
	while IFS= read -r line || [ -n "$line" ]; do
		line=$(printf '%s' "${line%%#*}" | sed 's/^[[:space:]]*//; s/[[:space:]]*$//')
		[ -n "$line" ] && ADDCONT_ARGS+=(--addcont "$line")
	done < "$CONFIG/addcont/$TITLE"
fi
[ -d "$GAME/addcont" ] && ADDCONT_ARGS+=(--addcont-dir "$GAME/addcont")
# Patches switched on in the Decky plugin. Kyty stops a game given patches for another version of
# it (the game was updated since): then they are left out.
PATCH_ARGS=()
PATCH=$CONFIG/patches/$TITLE.json
if [ -f "$PATCH" ]; then
	version_of() { grep -o "\"$1\" *: *\"[^\"]*\"" | head -1 | sed 's/.*"\([^"]*\)"$/\1/'; }
	game_version=$(printf '%s' "$PARAM" | version_of contentVersion)
	patch_version=$(version_of version < "$PATCH")
	[ -n "$patch_version" ] && [ "$patch_version" = "$game_version" ] && PATCH_ARGS=(--game-patch "$PATCH")
fi
# The game's present mode, when its page in the Decky plugin sets one; Kyty's default otherwise.
PRESENT_ARGS=()
PRESENT=$CONFIG/present-mode/$TITLE
present_mode=
if [ -f "$PRESENT" ]; then
	present_mode=$(head -1 "$PRESENT" | tr -d '[:space:]')
	case $present_mode in
	Fifo | Mailbox | Immediate) PRESENT_ARGS=(--present-mode "$present_mode") ;;
	esac
fi
# The refresh rate (--vblank-frequency) from the plugin's settings: the game's own file, else the global one.
VBLANK_ARGS=()
VBLANK_FILE=
vblank_hz=
for f in "$CONFIG/vblank/$TITLE" "$CONFIG/vblank-default"; do
	if [ -f "$f" ]; then
		VBLANK_FILE=$f
		vblank_hz=$(head -1 "$f" | tr -d '[:space:]')
		break
	fi
done
case $vblank_hz in
[0-9] | [0-9][0-9] | [0-9][0-9][0-9]) [ "$vblank_hz" -ge 30 ] && [ "$vblank_hz" -le 360 ] && VBLANK_ARGS=(--vblank-frequency "$vblank_hz") ;;
esac
# The audio output's channels (KYTY_AUDIO_CHANNELS: 2, 6 or 8) from the plugin's audio settings: the
# game's own file, else the global one; "auto" or no file leaves what the output device reports.
AUDIO_FILE=
audio_channels=
for f in "$CONFIG/audio/$TITLE" "$CONFIG/audio-default"; do
	if [ -f "$f" ]; then
		AUDIO_FILE=$f
		audio_channels=$(head -1 "$f" | tr -d '[:space:]')
		break
	fi
done
case $audio_channels in
2 | 6 | 8) export KYTY_AUDIO_CHANNELS=$audio_channels ;;
esac
# Games run on the gamescope Xwayland Steam gives them, the base layer is set on the root one (:0).
# Kyty reads gamescope's state (VRR, refresh rate) on the root one too.
export DISPLAY=${DISPLAY:-:1}
export KYTYPS5_ROOT_DISPLAY=${KYTYPS5_ROOT_DISPLAY:-:0}
ROOT_DISPLAY=$KYTYPS5_ROOT_DISPLAY

# One game at a time: two Kyty on the native path fight over the same GPU queues. The lock is held
# for the whole session (the exit video too); a second launch leaves at once, Steam untouched.
exec 9>"$SHARE/.running"
if ! flock -n 9; then
	echo "== $(date) $GAME: another game is running" >> "$LOG"
	exit 1
fi

steam_unit_active() { [ "$(systemctl --user is-active steam-launcher.service 2>/dev/null)" = active ]; }

# Unloading Steam: the rest runs in a systemd unit of its own, outside Steam's process tree (Steam is
# stopped by it), and this call returns at once, so Steam sees the shortcut as ended.
if [ "$KEEP_STEAM" = 0 ] && [ -z "${KYTYPS5_DETACHED:-}" ] && steam_unit_active; then
	unit=kytyps5-$TITLE
	systemctl --user reset-failed "$unit" 2>/dev/null
	# The unit takes the lock itself: let it go here.
	exec 9>&-
	# MemorySwapMax=0: the emulator's own memory (heaps, thread stacks, the guest program) stays in RAM, as a
	# console never pages them out; swapped, each touch was a 0.1-0.25 ms disk read on a game thread. The page
	# cache stays reclaimable. KYTYPS5_SWAP=1 lets it swap again.
	swap=MemorySwapMax=0
	[ "${KYTYPS5_SWAP:-0}" = 1 ] && swap=MemorySwapMax=infinity
	exec systemd-run --user --collect --quiet --unit="$unit" -p "$swap" -E KYTYPS5_DETACHED=1 -E DISPLAY="$DISPLAY" \
		-E KYTYPS5_ROOT_DISPLAY="$KYTYPS5_ROOT_DISPLAY" -E HOME="$HOME" "$0" "$@"
fi

APPID=${SteamAppId:-${SteamGameId:-0}}
if [ -n "${KYTYPS5_DETACHED:-}" ]; then
	# The plugins come back first, so that Steam's frontend finds them when it connects to Decky. The
	# timeout keeps a Decky that does not answer from holding Steam back.
	restore_steam() {
		systemd-run --user --collect --quiet /bin/sh -c \
			'timeout 90 python3 "$1" enable >> "$2" 2>&1; systemctl --user unmask --runtime steam-launcher.service; systemctl --user start steam-launcher.service' \
			sh "$HERE/kytyps5-decky.py" "$LOG"
	}
	trap restore_steam EXIT
	# A stop sends SIGTERM, on which bash may skip the EXIT trap: restore there too.
	trap 'trap - EXIT; restore_steam; exit 143' TERM INT HUP
	# Steam stopped while it is still starting hangs in its stop: let it have been up for 20 s first.
	started=$(systemctl --user show steam-launcher.service -p ActiveEnterTimestampMonotonic --value)
	if [ "${started:-0}" -gt 0 ]; then
		up=$(( $(awk '{printf "%d", $1 * 1000000}' /proc/uptime) - started ))
		[ "$up" -lt 20000000 ] && sleep $(( (20000000 - up) / 1000000 + 1 ))
	fi
	systemctl --user mask --runtime steam-launcher.service
	systemctl --user stop steam-launcher.service
	systemctl --user stop gamescope-mangoapp.service 2>/dev/null
	# Decky and its plugins run without Steam and hold memory the game needs: Decky turns them off, as
	# its plugin menu does (see kytyps5-decky.py), and they come back when the game is left. Steam is
	# stopped by now, so no frontend holds Decky's websocket.
	timeout 90 python3 "$HERE/kytyps5-decky.py" disable >> "$LOG" 2>&1
fi

# The window is fullscreen at the connected display's native mode, so the swapchain matches the screen.
SCREEN=${KYTYPS5_SCREEN:-$(for st in /sys/class/drm/card*-*/status; do
	[ "$(cat "$st")" = connected ] && head -1 "$(dirname "$st")/modes" && break; done)}
SCREEN=${SCREEN:-1920x1080}
# Without Steam gamescope keeps the Xwayland at 1280x800: set it the way Steam does for a game.
[ -n "${KYTYPS5_DETACHED:-}" ] && DISPLAY=$ROOT_DISPLAY xprop -root -f GAMESCOPE_XWAYLAND_MODE_CONTROL 32c \
	-set GAMESCOPE_XWAYLAND_MODE_CONTROL "1,${SCREEN%x*},${SCREEN#*x},1" 2>/dev/null

# What gamescope shows: Kyty sets the app id in KYTY_GAMESCOPE_APPID on its window (gamescope shows only
# windows of the app in front). With Steam: the shortcut's app id. Without Steam: our own ids, and the
# base layer on the root window (:0) picks the one in front.
GAME_APPID=$APPID
VIDEO_APPID=$APPID
[ -n "${KYTYPS5_DETACHED:-}" ] && GAME_APPID=424242 VIDEO_APPID=424243
front() {
	[ -n "${KYTYPS5_DETACHED:-}" ] && DISPLAY=$ROOT_DISPLAY xprop -root -f GAMESCOPECTRL_BASELAYER_APPID 32co \
		-set GAMESCOPECTRL_BASELAYER_APPID "$1" 2>/dev/null
}
# Present while a video plays: the game is not brought back in front over it.
VIDEO_FLAG=$SHARE/.video
play_video() {
	[ -f "$1" ] || return 0
	touch "$VIDEO_FLAG"
	front "$VIDEO_APPID"
	KYTY_GAMESCOPE_APPID=$VIDEO_APPID "$EMU" --play-video "$1" >> "$LOG" 2>&1
	rm -f "$VIDEO_FLAG"
}

cd "$SHARE/data"
play_video "$CONFIG/boot.webm"

# Notices Kyty shows in its trophy toast once the game is up, a line each.
NOTICE_TITLES=""
NOTICE_TEXTS=""
notice() {
	NOTICE_TITLES="${NOTICE_TITLES:+$NOTICE_TITLES$'\n'}$1"
	NOTICE_TEXTS="${NOTICE_TEXTS:+$NOTICE_TEXTS$'\n'}$2"
}
# On the PS5's APU: the kernel config the native backend wants (README, Requirements). The patched
# amdgpu (bc250_gfx_queues) brings its own queue options; GTT and the scheduler still count.
for dev in /sys/class/drm/card*/device; do
	case "$(cat "$dev/vendor" 2>/dev/null):$(cat "$dev/device" 2>/dev/null)" in
	0x1002:0x13fe | 0x1002:0x13da | 0x1002:0x13fc)
		param() { cat "/sys/module/amdgpu/parameters/$1" 2>/dev/null; }
		off=""
		# The limit ttm runs with: a command line can hold ttm.pages_limit twice and the last one wins.
		[ "$(cat /sys/module/ttm/parameters/pages_limit 2>/dev/null)" = 3670016 ] || off="$off, GTT 14 GiB"
		[ "$(param sched_policy)" = 2 ] || off="$off, sched_policy=2"
		if [ ! -e /sys/module/amdgpu/parameters/bc250_gfx_queues ]; then
			[ "$(param vm_update_mode)" = 0 ] || off="$off, vm_update_mode=0"
			[ "$(param cwsr_enable)" = 0 ] || off="$off, cwsr_enable=0"
		fi
		[ -n "$off" ] && notice "Not the recommended kernel config" "Off: ${off#, }. Kernel config in the Decky plugin"
		break ;;
	esac
done
# The Decky plugin leaves this when a newer release is out.
[ -s "$CONFIG/update-available" ] &&
	notice "KytyPS5-Native update available" "$(head -1 "$CONFIG/update-available"): update it in the Decky plugin"
[ -n "$NOTICE_TITLES" ] && export KYTY_NOTICE_TITLE="$NOTICE_TITLES" KYTY_NOTICE_TEXT="$NOTICE_TEXTS"

# HDR, unless the Decky plugin's HDR toggle is off ($CONFIG/sdr; on by default again since ASTRO BOT's
# washed-out HDR, issue #7, was fixed in c7fe8da4): when gamescope outputs HDR (Steam's display setting),
# Kyty gets an HDR10 swapchain.
# With Steam stopped, the gamescope WSI layer (which offers the HDR10 formats) is asked for here; Kyty
# falls back to SDR when the surface offers no HDR10 format.
HDR_ARGS=
if [ ! -e "$CONFIG/sdr" ] &&
	[ "$(DISPLAY=$ROOT_DISPLAY xprop -root GAMESCOPE_DISPLAY_HDR_ENABLED 2>/dev/null | awk '{print $NF}')" = 1 ]; then
	# The layer talks to gamescope over its own Wayland socket: Steam gives a game its name, this
	# unit (Steam stopped) reads it where gamescope-session leaves its environment.
	: "${GAMESCOPE_WAYLAND_DISPLAY:=$(sed -n 's/^GAMESCOPE_WAYLAND_DISPLAY=//p' \
		"${XDG_RUNTIME_DIR:-/run/user/$(id -u)}/gamescope-environment" 2>/dev/null)}"
	if [ -n "$GAMESCOPE_WAYLAND_DISPLAY" ]; then
		HDR_ARGS=--hdr
		export ENABLE_GAMESCOPE_WSI=1 GAMESCOPE_WAYLAND_DISPLAY
	fi
fi
MARKER=$SHARE/data/.exit-$TITLE
rm -f "$MARKER" "$VIDEO_FLAG"
front "$GAME_APPID"
{
	echo "== $(date) $GAME"
	[ ${#ADDCONT_ARGS[@]} -gt 0 ] && echo "add-ons: ${ADDCONT_ARGS[*]}"
	if [ ${#PATCH_ARGS[@]} -gt 0 ]; then
		echo "patches from $PATCH"
	elif [ -f "$PATCH" ]; then
		echo "patches in $PATCH are for version '$patch_version', the game is '$game_version': left out"
	fi
	if [ ${#VBLANK_ARGS[@]} -gt 0 ]; then
		echo "refresh rate from $VBLANK_FILE: $vblank_hz Hz"
	elif [ -n "$VBLANK_FILE" ]; then
		echo "refresh rate in $VBLANK_FILE is '$vblank_hz', not 30 to 360: left out"
	fi
	if [ -n "${KYTY_AUDIO_CHANNELS:-}" ]; then
		echo "audio channels from $AUDIO_FILE: $KYTY_AUDIO_CHANNELS"
	elif [ -n "$AUDIO_FILE" ] && [ "$audio_channels" != auto ]; then
		echo "audio channels in $AUDIO_FILE are '$audio_channels', not 2, 6, 8 or auto: left out"
	fi
	if [ ${#PRESENT_ARGS[@]} -gt 0 ]; then
		echo "present mode from $PRESENT: $present_mode"
	elif [ -f "$PRESENT" ]; then
		echo "present mode in $PRESENT is '$present_mode', not Fifo, Mailbox or Immediate: left out"
	fi
	SDL_JOYSTICK_ALLOW_BACKGROUND_EVENTS=1 KYTY_EXIT_MARKER="$MARKER" KYTY_GAMESCOPE_APPID=$GAME_APPID "$EMU" --game "$GAME" \
		--screen-width "${SCREEN%x*}" --screen-height "${SCREEN#*x}" --fullscreen --no-splash --skip-notice-screen $HDR_ARGS $LANGUAGE_ARGS \
		"${ADDCONT_ARGS[@]}" "${PATCH_ARGS[@]}" "${PRESENT_ARGS[@]}" "${VBLANK_ARGS[@]}"
	echo "== exit=$?"
} >> "$LOG" 2>&1 &
EMUPID=$!
# The exit video starts as soon as the user leaves from the menu, while the game shuts down.
( while :; do
	[ -e "$MARKER" ] && { play_video "$CONFIG/exit.webm"; rm -f "$MARKER"; break; }
	kill -0 $EMUPID 2>/dev/null || break
	sleep 0.1
done ) &
WATCH=$!
# Without Steam nothing else sets the base layer; keep the game in front unless the user left or a
# video plays.
while kill -0 $EMUPID 2>/dev/null; do
	sleep 2
	[ ! -e "$MARKER" ] && [ ! -e "$VIDEO_FLAG" ] && front "$GAME_APPID"
done
wait $EMUPID
wait $WATCH
