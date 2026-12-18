# How it works

The BC-250 carries the PS5's own APU. So a PS5 game here is not emulated at the GPU level: its code
runs on the CPU natively, its shaders run on the GPU unmodified, and its command buffers are
executed from the memory the game wrote them into. Kyty supplies the system libraries the game
calls; the native backend (`src/graphics/native_gpu`) connects the game's GPU work to the hardware
through the stock Linux driver.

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
| Draw calls | decoded and issued again through a graphics API | the game's buffer runs where it lies, called as an indirect buffer |
| Textures, vertex data | copied into host objects and watched for changes | read by the GPU from the game's memory, at the same addresses |
| Render state | tracked and rebuilt by the emulator | kept by the GPU's command processor itself |
| Async compute | turned into passes of the graphics API | a hardware queue per compute queue of the game |
| Finished work | polled | signalled by the GPU's end-of-pipe interrupt |

There is no shader cache, no texture cache and no second renderer.

## One address space

A game address means the same to the CPU and to the GPU. Game memory is backed by GPU buffers
(16 MiB blocks) that are mapped into the process and into the GPU's address space at the game's own
address, so a pointer in a command buffer, in a descriptor or in shader data is valid as it stands.

Direct memory is resident on the GPU from its allocation, so mapping it only binds views and nothing
is made resident while a frame is drawn. A mapping call returns once the GPU's page tables are
written, as a game expects of it. Holes in sparse ranges read zeros and drop writes instead of
faulting.

## Command buffers run in place

1. **Scan.** `SafeForms::BufferScan` walks the packet headers of a buffer, follows its indirect
   buffers and chains, and splits it into *segments* the command processor runs as written and the
   *cuts* between them.
2. **Segments** are called where they are, each as an indirect buffer in the game's memory. Nothing
   in them is copied or changed.
3. **Cuts** are the few places that cannot run as written under stock Linux: an interrupt, a wait on
   a word the CPU writes, a register table the command processor cannot load in that form.
   `Pm4Forwarder` writes only these.

The GPU starts on a buffer while the scan of its rest still goes on
([streamed DCBs](native-gpu-streamed-dcbs.md)), so the scan does not stand between the game and the
GPU. Register state is shadowed by the command processor, so what a later buffer inherits is what
the GPU actually ran, not a copy kept on the CPU.

A form with no rule is never guessed at and never drawn another way: the game stops (exit code 71)
and the log names the form and its address.

## Shaders run unmodified

Both GPUs execute the same instruction set, so a shader binary is loaded from the game's memory and
run as it is. A scanner reads every shader once and reports anything this board is known to execute
differently. One opcode is known (`v_dot2c_f32_f16`); none of 9,996 shaders from six games uses it,
and nothing is patched.

## Compute and interrupts

Each asynchronous compute queue of a game gets a hardware queue of its own (a KFD user-mode queue):
work is submitted by writing a pointer to a doorbell, with no system call, and runs beside graphics
instead of waiting behind it.

When a piece of GPU work ends, the GPU raises an end-of-pipe interrupt and the waiting thread is
woken by it instead of polling for the result.

## Display

A display buffer stays as the game made it. One the game registered compressed stays compressed
while it is drawn; a small compute pass, written in the GPU's own assembly
(`displayCopy.s`), produces the plain copy right before each flip. Buffers that are not compressed
are shown as they are. Vulkan only presents the finished frame. `KYTY_DIRECT_PRESENT=1` scans the
game's buffer out directly, with no copy at all, where the window system allows it.

## When something goes wrong

A stuck GPU job on this board must never reach the kernel's own recovery. A watchdog notices a
stalled graphics job or a GPU page fault well inside the kernel's timeout, stops the game's GPU work
where it stands and ends the game (exit code 70). Graphics buffers carry exit guards for this: a stop
flips one word, releases the waits the game gave the GPU, and the command processor leaves the
buffer by itself; the compute queues are simply destroyed. The board stays up, and the log says what stopped
([debugging GPU hangs](native-gpu-hang-debugging.md)).

## How it is checked

- **On the hardware.** [`tools/bc250-native-probe`](../tools/bc250-native-probe/README.md) holds the
  probes behind the rules: the packet forms the backend relies on were run on the board first.
- **Without the hardware.** The scan and the forwarder are plain data transforms, tested on any
  machine (`tests/NativeGpu*Tests.cpp`).
- **On recorded frames.** A game's buffers for a few frames, with the memory they read, are replayed
  off the GPU to see what the backend's CPU work on a frame costs from build to build
  (`native_gpu_frame_replay`).
