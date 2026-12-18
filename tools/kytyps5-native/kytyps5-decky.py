#!/usr/bin/env python3
"""Turns the Decky plugins off while a game runs, and back on after it.

Usage: kytyps5-decky.py disable | enable | list

Decky Loader keeps every plugin's backend running, with Steam or without it, and a big PS5 game needs
that memory. This asks Decky itself to disable each plugin, the same call as its plugin menu makes, so a
plugin stops the way it does there (no process is killed, Decky is not restarted). Enable undoes exactly
what disable did: a plugin that was already off stays off.

What it turned off is kept in ~/.local/share/KytyPS5-Native/plugins-disabled.json until it is turned back
on, so a game that ended badly (a crash, a power cut) is followed by an enable at the next launch.

~/.config/KytyPS5-Native/keep-plugins lists plugin names to leave on, one a line (a line starting with #
is a comment); a line with * leaves every plugin on, which turns this off. The plugin's Plugins tab writes
it. KytyPS5-Native is always left on.

It never fails a launch: any error is printed and the exit status stays 0.
"""
import asyncio
import base64
import json
import os
import struct
import sys
import time
import urllib.parse

DECKY = os.environ.get("KYTYPS5_DECKY_URL", "http://127.0.0.1:1337")
ALWAYS_KEEP = {"KytyPS5-Native"}
SHARE = os.path.join(os.environ.get("XDG_DATA_HOME") or os.path.expanduser("~/.local/share"), "KytyPS5-Native")
CONFIG = os.path.join(os.environ.get("XDG_CONFIG_HOME") or os.path.expanduser("~/.config"), "KytyPS5-Native")
STATE = os.path.join(SHARE, "plugins-disabled.json")
KEEP = os.path.join(CONFIG, "keep-plugins")

# Decky's websocket messages (decky_loader/wsrouter.py).
CALL, REPLY, DISCARD, RECEIVED, ERROR = 0, 1, 2, 3, -1


def say(text):
    print(f"decky: {text}", flush=True)


def read_keep():
    keep = set(ALWAYS_KEEP)
    try:
        with open(KEEP) as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#"):
                    keep.add(line)
    except OSError:
        pass
    return keep


def read_state():
    try:
        with open(STATE) as f:
            names = json.load(f)
        return [n for n in names if isinstance(n, str)]
    except (OSError, ValueError):
        return []


def write_state(names):
    if not names:
        try:
            os.remove(STATE)
        except OSError:
            pass
        return
    os.makedirs(SHARE, exist_ok=True)
    tmp = STATE + ".tmp"
    with open(tmp, "w") as f:
        json.dump(names, f)
    os.replace(tmp, STATE)


def first_line(head):
    return head.split(b"\r\n", 1)[0].decode(errors="replace")


class WebSocket:
    """A text-only websocket client (RFC 6455) on asyncio streams: no aiohttp, which neither the system
    Python nor the AppImage's has, so this runs with any python3."""

    def __init__(self, reader, writer):
        self.reader, self.writer = reader, writer

    @classmethod
    async def connect(cls, host, port, path):
        reader, writer = await asyncio.wait_for(asyncio.open_connection(host, port), 3)
        key = base64.b64encode(os.urandom(16)).decode()
        writer.write((f"GET {path} HTTP/1.1\r\nHost: {host}:{port}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
                      f"Sec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n").encode())
        await writer.drain()
        head = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), 5)
        if not head.startswith(b"HTTP/1.1 101"):
            writer.close()
            raise ConnectionError("websocket refused: " + first_line(head))
        return cls(reader, writer)

    async def _send(self, opcode, payload):
        mask = os.urandom(4)
        n = len(payload)
        head = bytes([0x80 | opcode])
        head += bytes([0x80 | n]) if n < 126 else bytes([0x80 | 126]) + struct.pack(">H", n) if n < 65536 else \
            bytes([0x80 | 127]) + struct.pack(">Q", n)
        self.writer.write(head + mask + bytes(b ^ mask[i % 4] for i, b in enumerate(payload)))
        await self.writer.drain()

    async def send_json(self, data):
        await self._send(0x1, json.dumps(data).encode())

    async def receive_json(self):
        """The next text message, as JSON; pings are answered, a close ends it with ConnectionError."""
        message = b""
        while True:
            b0, b1 = await self.reader.readexactly(2)
            n = b1 & 0x7F
            if n == 126:
                n = struct.unpack(">H", await self.reader.readexactly(2))[0]
            elif n == 127:
                n = struct.unpack(">Q", await self.reader.readexactly(8))[0]
            mask = await self.reader.readexactly(4) if b1 & 0x80 else None
            payload = await self.reader.readexactly(n)
            if mask:
                payload = bytes(b ^ mask[i % 4] for i, b in enumerate(payload))
            opcode = b0 & 0x0F
            if opcode == 0x8:
                raise ConnectionError("Decky closed the connection")
            if opcode == 0x9:
                await self._send(0xA, payload)
                continue
            if opcode in (0x0, 0x1, 0x2):
                message += payload
                if b0 & 0x80:
                    if opcode == 0x2:  # (binary: not Decky's)
                        message = b""
                        continue
                    return json.loads(message)

    async def close(self):
        try:
            await self._send(0x8, b"")
        except OSError:
            pass
        self.writer.close()


async def http_get(host, port, path):
    reader, writer = await asyncio.wait_for(asyncio.open_connection(host, port), 3)
    try:
        writer.write(f"GET {path} HTTP/1.1\r\nHost: {host}:{port}\r\nConnection: close\r\n\r\n".encode())
        await writer.drain()
        data = await asyncio.wait_for(reader.read(), 5)
    finally:
        writer.close()
    head, _, body = data.partition(b"\r\n\r\n")
    if not head.startswith(b"HTTP/1.1 200") and not head.startswith(b"HTTP/1.0 200"):
        raise ConnectionError(path + ": " + first_line(head))
    if b"transfer-encoding: chunked" in head.lower():  # (one chunk is enough for a token)
        size, _, rest = body.partition(b"\r\n")
        body = rest[:int(size, 16)]
    return body.decode()


class Decky:
    """One websocket to Decky Loader, the way its own frontend talks to it."""

    async def __aenter__(self):
        url = urllib.parse.urlsplit(DECKY)
        host, port = url.hostname, url.port or 80
        last = None
        # Right after a boot Decky may still be starting.
        for _ in range(10):
            try:
                token = (await http_get(host, port, "/auth/token")).strip()
                self.ws = await WebSocket.connect(host, port, "/ws?" + urllib.parse.urlencode({"auth": token}))
                # Decky keeps the answer to an id until it hears it was received, over connections too: ids that
                # were not used before, so that a connection lost half way does not answer for the next one.
                self.next_id = time.time_ns() // 1000
                return self
            except (OSError, asyncio.TimeoutError, asyncio.IncompleteReadError, ConnectionError) as e:
                last = e
                await asyncio.sleep(1)
        raise ConnectionError(f"Decky is not reachable ({last})")

    async def __aexit__(self, *exc):
        await self.ws.close()

    async def call(self, route, *args, timeout=30):
        result = (await self.call_each(route, [args], timeout))[0]
        if isinstance(result, Exception):
            raise result
        return result

    async def call_each(self, route, calls, timeout=30, done=None):
        """One call of route per argument list, all at once: Decky runs each in a task of its own.

        Returns the results in the order of calls, an exception where a call failed. done(index, result) is
        called as each one ends.
        """
        waiting = {}
        results = [None] * len(calls)

        def finish(index, result):
            results[index] = result
            if done is not None:
                done(index, result)

        for index, args in enumerate(calls):
            self.next_id += 1
            waiting[self.next_id] = index
            await self.ws.send_json({"type": CALL, "id": self.next_id, "route": route, "args": list(args)})

        async def answers():
            while waiting:
                data = await self.ws.receive_json()
                # Events Decky emits on its own (plugin loaded, disabled...) are not an answer.
                if not isinstance(data, dict) or data.get("id") not in waiting or \
                        data.get("type") not in (REPLY, DISCARD, ERROR):
                    continue
                index = waiting.pop(data["id"])
                if data["type"] == ERROR:
                    finish(index, RuntimeError((data.get("error") or {}).get("message") or data.get("error")))
                else:
                    finish(index, data.get("result"))
                await self.ws.send_json({"type": RECEIVED, "id": data["id"]})

        try:
            await asyncio.wait_for(answers(), timeout)
        except (asyncio.TimeoutError, asyncio.IncompleteReadError, OSError) as e:
            for index in waiting.values():
                finish(index, ConnectionError(str(e) or "Decky did not answer in time"))
        return results


async def list_plugins(decky):
    return await decky.call("loader/get_plugins")


async def off_now(decky, plugins):
    """The plugins that are off at this moment, whoever turned them off.

    Decky's own list (disabled) only knows the ones that were off when Decky started: a plugin turned off
    from its menu since is written in its disabled_plugins setting and nowhere else. Both are read, and
    an error is not caught: not knowing what is off, nothing is turned off (a plugin the user turned off
    must never be turned back on).
    """
    off = {p["name"] for p in plugins if p.get("disabled")}
    off.update(await decky.call("utilities/settings/get", "disabled_plugins", []))
    return off


async def disable():
    keep = read_keep()
    if "*" in keep:
        say("keep-plugins has *: every plugin stays on")
        return
    # What a game that ended badly left off is turned back on first, so the snapshot below is the user's.
    await enable()
    async with Decky() as decky:
        plugins = await list_plugins(decky)
        off = await off_now(decky, plugins)
        names = [p["name"] for p in plugins if p["name"] not in off and p["name"] not in keep]
        if not names:
            return
        # Written before the calls: a stop half done is still turned back on after the game.
        state = read_state()
        write_state(state + [n for n in names if n not in state])

        def done(index, result):
            failed = isinstance(result, Exception)
            say(f"{names[index]}: " + (f"could not turn off ({result})" if failed else "off"))

        # All at once: Decky gives a plugin that does not stop when asked 5 s before it kills it, and one by
        # one those add up to half a minute of black screen before the game.
        await decky.call_each("utilities/disable_plugin", [(n,) for n in names], done=done)


async def sync_flags(decky):
    """Makes Decky's plugin list say what its disabled_plugins setting says.

    Steam's frontend shows a plugin as off only if that list says so when the frontend starts, and Decky's
    disable call (its menu's, as ours) does not update the list. Steam starts again after every game, so
    a plugin the user had turned off would show as on, as if it had been started again. Reloading a plugin
    that is in the setting makes Decky build it again as disabled, without starting it.
    """
    off = await decky.call("utilities/settings/get", "disabled_plugins", [])
    for p in await list_plugins(decky):
        if p["name"] in off and not p.get("disabled"):
            await decky.call("loader/reload_plugin", p["name"])
            say(f"{p['name']}: kept off")


async def enable():
    state = read_state()
    async with Decky() as decky:
        for name in list(state):
            try:
                await decky.call("utilities/enable_plugin", name)
                say(f"{name}: on")
            except RuntimeError as e:
                # Decky answered: a plugin uninstalled since is not coming back, do not keep asking.
                say(f"{name}: could not turn on ({e})")
            state.remove(name)
            write_state(state)
        await sync_flags(decky)


async def show():
    async with Decky() as decky:
        plugins = await list_plugins(decky)
        off = await off_now(decky, plugins)
        for p in plugins:
            say(f"{p['name']}: {'off' if p['name'] in off else 'on'}")
    say(f"turned off by us: {read_state() or 'none'}")


def main():
    command = sys.argv[1] if len(sys.argv) > 1 else ""
    work = {"disable": disable, "enable": enable, "list": show}.get(command)
    if work is None:
        print(__doc__)
        return
    try:
        asyncio.run(work())
    except Exception as e:  # noqa: BLE001 - never fail a launch
        say(f"{command}: {e}")


if __name__ == "__main__":
    main()
