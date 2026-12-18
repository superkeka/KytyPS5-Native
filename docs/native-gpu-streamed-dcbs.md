# Streamed DCBs: the GPU starts while the scan goes on

How the native backend (`src/graphics/native_gpu`) gets a title's graphics command buffer (DCB) onto
the gfx ring before the whole of it is scanned, and what each part does.

## What runs

A title's buffer runs from the title's own memory. `SafeForms::BufferScan` walks its packet headers,
following INDIRECT_BUFFER calls and chains, and builds a plan: segments the CP runs as written, each an
IB2, and the cuts between them (an interrupt, a wait on a word the CPU writes, a register table the CP
cannot load as written). `Pm4Forwarder` writes the packets of the cuts and the calls of the segments.
A form the plan has no cut for stops the session: the log names the form and its address.

## Where a DCB is cut into parts

The CP waits for nobody while it has work. Before it waits for the next part it writes that part's
number into the scratch page (`kStreamDryOffset`), so the scan knows that the CP has read everything
handed over so far (`StreamDryLocked`). The scan asks at the entry and the exit of each IB of the
buffer; when the CP is out of work, the plan built so far is a part of its own and goes to the ring,
and the scan goes on after it. While the CP has work the scan runs on, so a buffer the GPU would not
start earlier stays in one part.

A part never ends inside a COND_EXEC's range or behind a gate. What the buffer's GPU work writes is
noted at the buffer's end, for the scans of the buffers after it.

## The stream

The parts of one DCB run as one IB (`Shadow::StreamBegin`, `StreamFlushLocked`):

```
head CS:   [part 0] [WRITE_DATA dry = 1 (PFP)] [WAIT_REG_MEM counter >= 1 (PFP)] [CHAIN -> trampoline 1, 8 dw]
slot A:    [WRITE_DATA done = 1] [part 1] [WRITE_DATA dry = 2] [WAIT counter >= 2] [CHAIN -> trampoline 2]
slot B:    [WRITE_DATA done = 2] [part 2]                        (last: no wait, no chain)
trampoline n (scratch page): [INDIRECT_BUFFER CHAIN -> slot of part n, exact size] [NOP]...
```

1. The first part goes in an ordinary CS that ends with a WAIT_REG_MEM on a counter in the scratch page
   (uncached, so the CPU's store reaches the CP) and a chain to trampoline 1. The wait runs on the PFP,
   which parses nothing past it until the counter is raised.
2. Each later part is copied to a free IB slot (`NativeSubmitter::WriteStreamIb`; it never waits for a
   busy slot: the submission still running may be the very one whose CP waits for this part). Its
   trampoline gets a chain to it with the exact size, then the counter is raised. The CP, already
   waiting, goes on.
3. The last part ends without a wait: its trampoline chains to it, the CP returns to the ring, and the
   head CS's fence follows.

The CP thus sees one continuous stream: no preamble between parts, no context switch, no new job.
The slots stay taken until the head CS completes.

Why trampolines: an INDIRECT_BUFFER packet carries the size of its target, and the size of part n is
known only once the part is laid out. The chain at the end of part n-1 goes to a fixed 8-dword
trampoline, and the trampoline, written when part n is ready, carries the exact size.

### Rules that keep it from hanging

Each was a hang before it was a rule.

- **Preamble from the start state.** `Forward` builds a buffer's preamble from the committed shadow,
  i.e. the state where the buffer *ends*. For a whole DCB that is harmless (the title sets what it needs
  at the start of a frame); a part's first draws continue the previous part's pass and got the targets
  and formats of its last draws: vertex waves stuck exporting.
  Parts take their preamble from the start state (`SetPreambleFromStart`); streamed parts after the
  first have none at all (`SetNoPreamble`).
- **A trampoline is reused only once the CP is past it.** There are 60 trampolines; the worker runs
  far ahead of the GPU. Each streamed part starts with a PFP WRITE_DATA of
  its number, and `PublishStreamLocked` waits until the CP has entered the part that last used the
  trampoline it is about to rewrite.
- **One stream at a time.** A stream still open when the next DCB in parts of the same round begins is
  ended first. With two open chains, the first CP followed a trampoline nobody had written yet (the PFP
  then parsed zeros).
- **Never block while the CP waits for us.** A submission that would wait for a busy slot while a stream
  is open ends the stream first (`NativeSubmitter::SetBeforeBlockingWait`). A compute IB took a slot of
  the stream, waited for the stream's head to finish, and the head waited for a part that came only
  after that submission.
- **A full gfx batch during a stream is the stream's next part**, not a CS of its own queued behind it.
- **The chain always ends.** The worker flushes once more after its pump loop if a stream is still
  open, so the CP is never left waiting.

When something does not fit (no free slot, a part longer than a slot, a buffer created since the head
CS and so missing from its BO list), the chain is ended there and the rest goes as ordinary CSs.

## Diagnostics

| | |
|---|---|
| `KYTY_NATIVE_GPU_ACB_AHEAD=0` | the title's compute buffers wait for the rest of the DCB instead of going between its parts |
| `KYTY_NATIVE_GPU_FLIP_STATS=1` | per-flip report: `direct path per flip` (DCBs, parts, IB2s, waits, scan and layout time), `streamed DCB chunks so far` |
| `KYTY_NATIVE_GPU_FLIP_TRACE=1` | `flips.csv` with `dcb_latency_ms` (title's submission to the GPU's end), `game_gap_ms` (that to its next DCB), `acb_gap_ms`, `acb_latency_max_ms`, `irq_timeouts` |
| `KYTY_LOG_SUBMITS=1`, `KYTY_LONG_WAITS=<ms>` | the title's DCB/ACB submissions and blocking waits with thread names and CLOCK_MONOTONIC times |

`KYTY_NATIVE_GPU_FLIP_TRACE=gpu` reads the GPU clock with COPY_DATA around each span. With GFXOFF on,
such a read on a ring that idles stops the CP, and a stream idles while it waits for the next part:
use `=1` with the stream.

A hang in a stream shows in the CP registers (see `native-gpu-hang-debugging.md`; `umr -f navi10`
reads them on the BC-250): `CP_IB1_BASE` at `0x400003fd7840 + 32 * (n % 60)` is trampoline n
(`kIbVa + kIbSize - kScratchSize + 2112`), and a PFP header of `0xc0053c00` followed by `0xc0023f00`
is the stream's wait and chain.
