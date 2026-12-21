# KytyPS5-Native

PS5 games natively on the PS5/BC-250 chip under Linux.

A fork of [KytyPS5](https://github.com/KytyPS5/KytyPS5) for the AMD BC-250, a board with the PS5's APU
("Oberon", GPU gfx1013). A game's shaders run on the GPU unmodified. Its command buffers run as written,
except for the few packets stock Linux cannot take. Vulkan only shows the finished frame. It will likely
run on a PS5 under Linux too.

> [!IMPORTANT]
> Not affiliated with Sony Interactive Entertainment or PlayStation. No games or system software are
> distributed. Use only game files you obtained legally.

## Install

### Decky plugin (SteamOS, Bazzite, CachyOS Handheld)

1. Install [Decky Loader](https://decky.xyz) and turn on its developer mode
2. Download the latest `KytyPS5-Native-*-Decky.zip` from [Releases](https://github.com/superkeka/KytyPS5-Native/releases)
3. Decky settings > Developer > Install Plugin from ZIP File
4. In the plugin: Kernel config > Apply and reboot, then Install, then pick the games folder

Games show up in the Steam library under Non-Steam as "Game (PS5)". The PS / Xbox button, Share+Options
together or F10 opens the in-game menu, where you can resume, turn on monitoring or exit the game. The
plugin updates KytyPS5-Native and itself.

<table align="center">
  <tr>
    <td align="center">
      <a href="docs/screenshots/steam-home.jpg"><img src="docs/screenshots/steam-home.jpg" width="300" alt="PS5 games on the Steam home screen"></a>
    </td>
    <td align="center">
      <a href="docs/screenshots/plugin-game-page.jpg"><img src="docs/screenshots/plugin-game-page.jpg" width="300" alt="A game's page in the plugin"></a>
    </td>
  </tr>
</table>

Each game has a page in the plugin. It also opens from the game's menu in the library
(KytyPS5-Native...). On it you switch the game's add-ons and patches on and off and choose its present
mode. The patches are cheats from the
[HEN Cheats Collection](https://github.com/TeeKay87/HEN-Cheats-Collection) made for the game's exact
version. The present mode is Mailbox by default; FIFO suits a game that runs faster than the display.

### Any distribution

Download the latest `KytyPS5-Native-*-Linux-x86_64.tar.gz` from
[Releases](https://github.com/superkeka/KytyPS5-Native/releases) and unpack it.

```bash
sudo ./install-helper.sh   # the root helper as a service (LOD statistics, KFD TLB flushes)
./kyty_launcher
```

On the BC-250 native mode turns on by itself; `KYTY_NATIVE_GPU=0` turns it off. To run a game without the
launcher, use `kyty_emulator --game /path/to/game`. `kyty_emulator --help` lists the options.

## Status

<table align="center">
  <tr>
    <td align="center">
      <strong>Gran Turismo 7</strong> (60 fps in races)<br>
      <img src="docs/screenshots/bc250-gran-turismo-7.jpg" width="300" alt="Gran Turismo 7 running natively on the BC-250">
    </td>
    <td align="center">
      <strong>ASTRO BOT</strong> (levels playable)<br>
      <img src="docs/screenshots/bc250-astro-bot.jpg" width="300" alt="ASTRO BOT running natively on the BC-250">
    </td>
  </tr>
  <tr>
    <td align="center">
      <strong>Stray</strong> (60 fps)<br>
      <img src="docs/screenshots/bc250-stray.jpg" width="300" alt="Stray running natively on the BC-250">
    </td>
    <td align="center">
      <strong>My First Gran Turismo</strong> (60 fps)<br>
      <img src="docs/screenshots/bc250-my-first-gran-turismo.jpg" width="300" alt="My First Gran Turismo running natively on the BC-250">
    </td>
  </tr>
  <tr>
    <td align="center">
      <strong>Dead Cells</strong> (60 fps)<br>
      <img src="docs/screenshots/bc250-dead-cells.jpg" width="300" alt="Dead Cells running natively on the BC-250">
    </td>
    <td align="center">
      <strong>Demon's Souls</strong> (playable)<br>
      <img src="docs/screenshots/bc250-demons-souls.jpg" width="300" alt="Demon's Souls running natively on the BC-250">
    </td>
  </tr>
</table>

## Requirements

- BC-250 running Linux with the stock amdgpu driver
- VRAM 512 MB and GTT 14 GiB. A larger VRAM takes RAM away from games. Without the GTT limit, games that
  use over 8 GiB of memory stall while loading
  - VRAM: on the modded P3.00 "Chipset Menu" BIOS, Chipset > GFX Configuration > UMA Frame Buffer
    Size. On the stock BIOS, `sudo ./bc250memcfg UMA_SIZE 512` with
    [bc250_memcfg](https://github.com/fanoush/bc250_memcfg), no flashing
  - GTT: `ttm.pages_limit=3670016` on the kernel command line
- `options amdgpu sched_policy=2 vm_update_mode=0 cwsr_enable=0` in a file under `/etc/modprobe.d/`.
  Without them expect lower performance or hangs. If one is missing, a notice at launch names it

The plugin sets the GTT limit and the amdgpu options for you. If you set them by hand, rebuild the
initramfs if amdgpu loads from it, then reboot.

## Build

You need Clang, CMake, Ninja, glslang and the SDL3 development libraries. On an immutable system, build
inside a [Distrobox](https://distrobox.it/) container.

```bash
git submodule update --init --recursive
cmake -S . -B _Build/linux-no-qt -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ -DKYTY_BUILD_LAUNCHER=OFF
cmake --build _Build/linux-no-qt --target kyty_emulator --parallel
```

The helper `kyty-lodhw` is built with the emulator.

## Native backend

Code: [`src/graphics/native_gpu`](src/graphics/native_gpu).

How a frame gets to the GPU:

1. A scan walks the packet headers of the game's command buffer. It finds the segments the GPU's command
   processor can run as written and the cuts between them: an interrupt, a wait on a word the CPU writes,
   a register table it cannot load in that form.
2. The segments run where they are, in the game's memory. Only the cuts are written anew.
3. When the GPU is done, its interrupt wakes the game and the finished frame goes to the display.

Read more:

- [How it works](docs/how-it-works.md): what runs where, and what is different from an emulator
- [Streamed DCBs](docs/native-gpu-streamed-dcbs.md): how the GPU starts on a buffer before its scan ends
- [Debugging GPU hangs](docs/native-gpu-hang-debugging.md)
- [PS5 legacy GCN mode](docs/ps5-legacy-gcn-mode.md): how the PS5 runs PS4 games
- [`tools/bc250-native-probe`](tools/bc250-native-probe/README.md): hardware probes
- [`tools/bc250-frame-diff`](tools/bc250-frame-diff/README.md): native and Vulkan frames compared

## License

[GNU General Public License version 2](LICENSE) (`GPL-2.0-only`). Based on
[Kyty](https://github.com/InoriRus/Kyty) (MIT, notice in [`LICENSES/Kyty-MIT.txt`](LICENSES/Kyty-MIT.txt)).
Third-party components keep their own licenses.

## Thanks

- [KytyPS5](https://github.com/KytyPS5/KytyPS5): the PS5 compatibility layer this fork builds on
- [InoriRus/Kyty](https://github.com/InoriRus/Kyty): the original Kyty
- [shadps4-emu/shadPS4](https://github.com/shadps4-emu/shadPS4): PS4 memory, GPU aliasing, cache
  coherency and AVPlayer reference
