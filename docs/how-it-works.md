# How it works

The BC-250 carries the PS5's own APU, so most of a PS5 game runs on it directly. The game's code runs
on the CPU, its shaders run on the GPU unmodified, and its command buffers are executed from the
memory the game wrote them into. Kyty supplies the system libraries the game calls. The native backend
(`src/graphics/native_gpu`) passes the game's GPU work to the hardware through the stock Linux driver.

```mermaid
flowchart LR
    G[Game: x86-64 code,<br/>shaders, command buffers] --> K[Kyty: system libraries]
    K --> S[Scan: segments and cuts]
    S -->|segments, in place| GPU[GPU: gfx ring and<br/>hardware compute queues]
    S -->|cuts, rewritten| GPU
    GPU -->|end-of-pipe interrupt| K
    GPU --> D[Display buffer] --> V[Vulkan: present]
```

## What is different from an emulator

| | A GPU emulator | Here |
|---|---|---|
| Shaders | recompiled to another instruction set | run unmodified: the GPU is the same gfx1013 |
| Draw calls | decoded and issued again through a graphics API | the game's buffer is called where it lies, as an indirect buffer |
| Textures, vertex data | copied into host objects and watched for changes | read by the GPU from the game's memory, at the same addresses |
| Render state | tracked and rebuilt by the emulator | kept by the GPU's command processor |
| Async compute | turned into passes of the graphics API | one hardware queue per compute queue of the game |
| Finished work | polled | signalled by the GPU's end-of-pipe interrupt |

There is no shader cache, no texture cache and no second renderer.

## One address space

A game address means the same to the CPU and to the GPU. Game memory is backed by GPU buffers in
16 MiB blocks, mapped into the process and into the GPU's address space at the game's own address. A
pointer in a command buffer, a descriptor or shader data is valid as it stands.

Direct memory is resident on the GPU from its allocation. Mapping it later only binds views, so no
memory is made resident while a frame is drawn. A mapping call returns once the GPU's page tables are
written, as a game expects of it. Holes in sparse ranges read zeros and drop writes instead of faulting.

## Command buffers run in place

`SafeForms::BufferScan` walks the packet headers of a buffer, follows its indirect buffers and chains,
and splits it into segments and cuts.

A segment is a run of packets the command processor executes as written. It is called where it lies, as
an indirect buffer in the game's memory, with nothing copied or changed.

A cut is a place that cannot run as written under stock Linux: an interrupt, a wait on a word the CPU
writes, or a register table the command processor cannot load in that form. `Pm4Forwarder` writes new
packets for the cuts and for nothing else.

The GPU starts on a buffer while the rest of it is still being scanned
([streamed DCBs](native-gpu-streamed-dcbs.md)). The command processor shadows register state itself, so
a later buffer inherits what the GPU actually ran.

If the scan meets a form it has no rule for, the game stops with exit code 71 and the log names the
form and its address.

## Shaders run unmodified

Both GPUs execute the same instruction set, so a shader binary runs from the game's memory as it is. A
scanner reads every shader once and reports any instruction this board is known to execute differently.
One such opcode is known, `v_dot2c_f32_f16`. None of 9,996 shaders from six games uses it, so nothing is
patched.

## Compute and interrupts

Each asynchronous compute queue of a game gets a hardware queue of its own, a KFD user-mode queue. Work
is submitted by writing a pointer to a doorbell, with no system call, and runs beside graphics.

When a piece of GPU work ends, the GPU raises an end-of-pipe interrupt, which wakes the waiting thread.

## Display

A display buffer the game registered as compressed stays compressed while it is drawn. Right before each
flip a small compute pass, written in the GPU's assembly (`displayCopy.s`), makes the plain copy that is
shown. Uncompressed buffers are shown as they are. Vulkan presents the finished frame.

`KYTY_DIRECT_PRESENT=1` scans the game's buffer out with no copy, where the window system allows it.

## When something goes wrong

On this board a stuck GPU job must be stopped before the kernel starts its own recovery. A watchdog
notices a stalled graphics job or a GPU page fault well inside the kernel's timeout, stops the game's
GPU work and ends the game with exit code 70. The board stays up, and the log says what stopped
([debugging GPU hangs](native-gpu-hang-debugging.md)).

Graphics buffers carry exit guards for this. A stop flips one word and releases the waits the game gave
the GPU, and the command processor leaves the buffer by itself. Compute queues are destroyed.

## How it is checked

The packet forms the backend relies on were run on the board first; the probes are in
[`tools/bc250-native-probe`](../tools/bc250-native-probe/README.md).

The scan and the forwarder only transform data, so their tests run on any machine
(`tests/NativeGpu*Tests.cpp`).

`native_gpu_frame_replay` replays a game's recorded buffers, with the memory they read, off the GPU. It
counts what the backend's CPU work on a frame costs, so two builds can be compared.
