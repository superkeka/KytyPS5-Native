# Streamed DCBs: the GPU starts while the scan goes on

The native backend (`src/graphics/native_gpu`) puts a title's graphics command buffer (DCB) on the gfx
ring in parts, before the whole of it is scanned. This page describes the parts and the rules that keep
them from hanging the ring.

## What runs

A title's buffer runs from the title's own memory. `SafeForms::BufferScan` walks its packet headers,
follows INDIRECT_BUFFER calls and chains, and builds a plan. The plan holds the segments the CP runs as
written, each an IB2, and the cuts between them: an interrupt, a wait on a word the CPU writes, a register
table the CP cannot load as written. `Pm4Forwarder` writes the packets of the cuts and the calls of the
segments. A form the plan has no cut for stops the session, and the log names the form and its address.

## Where a DCB is cut into parts

A buffer is cut only when the CP has run out of work. Before the CP waits for the next part it writes
that part's number into the scratch page (`kStreamDryOffset`), which tells the scan that everything handed
over so far has been read (`StreamDryLocked`). The scan checks this at the entry and the exit of each IB
of the buffer. If the CP is out of work, the plan built so far goes to the ring as a part and the scan
goes on after it. If the CP still has work, the scan runs on, and a buffer the GPU would not start earlier
stays in one part.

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
2. Each later part is copied to a free IB slot by `NativeSubmitter::WriteStreamIb`. It never waits for a
   busy slot, because the submission holding that slot may be the one whose CP waits for this part. The
   part's trampoline gets a chain to it with the exact size, then the counter is raised and the waiting CP
   goes on.
3. The last part ends without a wait: its trampoline chains to it, the CP returns to the ring, and the
   head CS's fence follows.

The CP sees one continuous stream, with no preamble, context switch or new job between parts. The slots
stay taken until the head CS completes.

The trampolines are there because an INDIRECT_BUFFER packet carries the size of its target, and the size
of part n is known only once the part is laid out. The chain at the end of part n-1 goes to a fixed
8-dword trampoline. The trampoline is written when part n is ready and carries the exact size.

### Rules that keep it from hanging

Each of these rules was added after a hang.

- Parts take their preamble from the start state (`SetPreambleFromStart`), and streamed parts after the
  first have none (`SetNoPreamble`). `Forward` builds a buffer's preamble from the committed shadow, which
  is the state where the buffer *ends*. A whole DCB does not mind, since the title sets what it needs at
  the start of a frame. The first draws of a part continue the previous part's pass, though; they got the
  targets and formats of the part's last draws, and vertex waves stuck exporting.
- A trampoline is reused only once the CP is past it. There are 60 trampolines, and the worker runs far
  ahead of the GPU. Each streamed part starts with a PFP WRITE_DATA of its number, and
  `PublishStreamLocked` waits until the CP has entered the part that last used the trampoline it is about
  to rewrite.
- Only one stream is open at a time. A stream still open when the next DCB in parts of the same round
  begins is ended first. With two open chains, the first CP followed a trampoline that had not been
  written yet, and the PFP parsed zeros.
- The worker never blocks while the CP waits for it. A submission that would wait for a busy slot while a
  stream is open ends the stream first (`NativeSubmitter::SetBeforeBlockingWait`). In the hang, a compute
  IB took a slot of the stream and waited for the stream's head to finish, while the head waited for a
  part that came only after that submission.
- A full gfx batch during a stream becomes the stream's next part. As a CS of its own it would queue
  behind the stream.
- If a stream is still open after the worker's pump loop, the worker flushes once more, so the CP is never
  left waiting.

The chain is ended early when there is no free slot, when a part is longer than a slot, or when a buffer
was created after the head CS and so is missing from its BO list. The rest then goes as ordinary CSs.

## Diagnostics

| | |
|---|---|
| `KYTY_NATIVE_GPU_ACB_AHEAD=0` | the title's compute buffers wait for the rest of the DCB instead of going between its parts |
| `KYTY_NATIVE_GPU_FLIP_STATS=1` | per-flip report: `direct path per flip` (DCBs, parts, IB2s, waits, scan and layout time), `streamed DCB chunks so far` |
| `KYTY_NATIVE_GPU_FLIP_TRACE=1` | `flips.csv` with `dcb_latency_ms` (title's submission to the GPU's end), `game_gap_ms` (that to its next DCB), `acb_gap_ms`, `acb_latency_max_ms`, `irq_timeouts` |
| `KYTY_LOG_SUBMITS=1`, `KYTY_LONG_WAITS=<ms>` | the title's DCB/ACB submissions and blocking waits with thread names and CLOCK_MONOTONIC times |

Use `KYTY_NATIVE_GPU_FLIP_TRACE=1` with the stream. The other value, `gpu`, reads the GPU clock with
COPY_DATA around each span. With GFXOFF on, such a read on an idle ring stops the CP, and a stream idles
while it waits for the next part.

A hang in a stream shows in the CP registers (see `native-gpu-hang-debugging.md`; `umr -f navi10`
reads them on the BC-250): `CP_IB1_BASE` at `0x400003fd7840 + 32 * (n % 60)` is trampoline n
(`kIbVa + kIbSize - kScratchSize + 2112`), and a PFP header of `0xc0053c00` followed by `0xc0023f00`
is the stream's wait and chain.
