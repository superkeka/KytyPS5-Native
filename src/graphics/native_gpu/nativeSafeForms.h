#ifndef EMULATOR_SRC_GRAPHICS_NATIVE_GPU_NATIVESAFEFORMS_H_
#define EMULATOR_SRC_GRAPHICS_NATIVE_GPU_NATIVESAFEFORMS_H_

// Which PM4 a stock BC-250 CP runs as written.
//
// A graphics buffer (DCB) the stock gfx ring would run straight from guest memory, as an IB1 with CP shadowing in load
// mode, must not hold a form the stock CP runs otherwise than the title means it or a wait that may never be released:
// a hang with load shadowing is a MODE1 reset, and the board does not come back from it. Such a buffer goes to the
// forwarder instead. This module only reads: it walks a buffer by its headers, follows its INDIRECT_BUFFERs and
// chains, and names every dangerous form it meets with the reason. It knows nothing of the rest of Kyty
// (standard library only), so it runs off the board on recorded buffers (tests/NativeGpuSafeForms*.cpp).
//
// Three verdicts per buffer:
//   strict   any wait or REWIND with CACHE_POLICY LRU or STREAM is dangerous;
//   relaxed  a wait whose word only the GPU writes, earlier in the same buffer, with a value that releases it, and the
//            SDK barrier (below) are safe: the stock CP releases them as amdgpu's own fence waits are (a RELEASE_MEM
//            and a WAIT_REG_MEM on the same ring, through GL2);
//   any GPU  relaxed, and a wait on a word some other buffer's GPU work writes is safe too (another ring or a buffer
//            not yet submitted: the scan cannot see that it will run).
// The writer of a word is what the walk saw: nothing proves the CPU does not write it as well.

#include <array>
#include <bitset>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace Libs::Graphics::NativeGpu::SafeForms {

enum class Ring : uint8_t {
	Dcb, // the gfx ring (amdgpu CS)
	Acb, // a compute queue (KFD)
};

// Every form the scan names, dangerous or not. FormInfo says why and under which rule it is dangerous.
enum Form : uint8_t {
	// Opcodes the stock CP does not run as the title means them.
	kMemSemaphore,    // 0x39
	kMultiInst,       // 0x3A
	kLodStats,        // 0x8E
	kOp6b,            // 0x6b
	kUnknownOpcode,   // an opcode outside the list the stock CP is known to run
	kNotType3,        // a type-0 or type-1 header
	kMultiIndirect,   // 0x2C / 0x38
	kEventIndex6,     // RELEASE_MEM / EVENT_WRITE EVENT_INDEX 6 with DATA_SEL outside {1, 2, 5}, on the gfx ring
	kGraphicsOnAcb,   // a graphics-only opcode in a compute buffer
	kPacketTruncated, // a packet running past the end of its buffer
	// Waits and REWIND (0x3C / 0x93 / 0x59), by who writes the polled word.
	kWaitCpu,           // LRU/STREAM, no GPU writer seen: the CPU or unknown
	kWaitGpuOther,      // LRU/STREAM, the GPU writes it in another buffer (another ring or queue)
	kWaitGpuUnproven,   // LRU/STREAM, the GPU writes it earlier in this buffer, but not a value known to release it
	kWaitGpuSame,       // LRU/STREAM, the GPU writes it earlier in this buffer, a value that releases it
	kSdkBarrier,        // the SDK barrier: label in a NOP, zeroed, RELEASE_MEM 1, 0x342 tag, wait == 1, tag 0
	kRewind,            // REWIND read with LRU/STREAM (the CPU sets its valid bit)
	kWaitBypass,        // a wait with NOA/BYPASS (the CP sees the CPU's write)
	kRewindBypass,      // a REWIND inside an IB with NOA/BYPASS
	// Registers.
	kRegisterSource,    // a wait on a register, COPY_DATA from a register or performance counter
	kRegisterDest,      // COPY_DATA into a register or performance counter
	kRegisterWrite,     // WRITE_DATA into a register outside context / SH / allowed UCONFIG (or any, on MEC)
	kDmaRegister,       // DMA_DATA with a register source or destination (SAS / DAS)
	kDmaPreopAcb,       // DMA_DATA of the previous atomic's result (SAS pre-op) in a compute buffer
	kSetConfig,         // 0x68
	kUconfigOff,        // 0x79 / 0x7A outside the allowed list
	kUconfigMarker,     // 0x79 on SQ_THREAD_TRACE_USERDATA_0..7 (the 0x342 tags) in a graphics buffer
	kUconfigMarkerAcb,  // the same in a compute buffer (or a WRITE_DATA to them)
	kTableUconfigOff,   // a 0x64 table that loads a UCONFIG register outside the allowed list
	kTableUnreadable,   // a 0x64 table the scan could not read
	// INDIRECT_BUFFER (0x3F, and COND_INDIRECT_BUFFER, its 14-dword form).
	kIndirectTitleForm, // a graphics IB or chain with VMID != 0 (the title's form, VMID 0xF)
	kIndirectAcb,       // any IB or chain in a compute buffer
	kIndirectUnreadable,// a target the scan could not read, a malformed one, or past the walk's limits
	// The rest.
	kIntRelease,        // RELEASE_MEM INT_SEL != 0 in a graphics buffer
	kContextControl,    // 0x28
	kClearStatePushPop, // CLEAR_STATE push or pop not paired inside the buffer, or nested
	kDispatchTunnelAcb, // a compute DISPATCH with initiator bit 13 (TUNNEL_ENABLE)
	kClockRead,         // COPY_DATA SRC_SEL 9 / RELEASE_MEM DATA_SEL 3
	kTagStandIn,        // a NOP standing in for a tag packet (StandInForTag): safe, counted
	// An opcode the stock CP has a handler for, banned (Opcode(op).why says why), one form per class.
	kOpDriverOwned,     // state the kernel driver owns
	kOpNotUnderstood,   // the stock handler's effect could not be told
	kOpNotProbed,       // runs on stock; not probed
	kOpNotTracked,      // changes state or memory the scan does not track yet
	kOpReadsRegister,   // the stock handler reads a register
	kOpStoppedRing,     // stopped the gfx ring when probed
	kOpHangs,           // the stock handler spins on it
	kFormCount
};

enum class Rule : uint8_t {
	Strict,
	Relaxed,
	AnyGpu,
};

struct FormInfo {
	const char* name;    // short, stable (the scanner's tables)
	const char* reason;  // why
	bool        strict;  // dangerous under Rule::Strict
	bool        relaxed; // dangerous under Rule::Relaxed
	bool        any_gpu; // dangerous under Rule::AnyGpu
};

const FormInfo& Info(Form f);
bool            Dangerous(Form f, Rule r);

// ---- Type-3 opcodes, from the stock CP's handlers ----
//
// Every opcode with a handler in the stock PFP or ME image runs as written, unless the table bans it with a reason.
// What makes an opcode need work or a ban is ours, not the CP's: register state the copy keeps (Options::keep_ctx, the
// draw state, the UCONFIG list), memory the GPU writes (BufferResult::gpu_writes), state the kernel driver owns, and
// control flow (skipping or repeating what follows).
enum class OpClass : uint8_t {
	NoHandler,     // no stock graphics handler, nothing of ours: an unknown opcode
	Known,         // known before the table: the scan and the forwarder take it form by form
	AsWritten,     // runs as written and touches none of the above (with Opcode::form: in the forms PacketClass takes)
	Tracked,       // runs as written; the scan and the forwarder note what it sets or writes (likewise)
	DriverOwned,   // banned: state the kernel driver owns
	NotUnderstood, // banned: the stock handler's effect could not be told
	NotProbed,     // banned: runs on stock; not probed
	NotTracked,    // banned: changes state or memory not tracked yet
	ReadsRegister, // banned: the stock handler reads a register (a register read from a user IB stopped the ring)
	StoppedRing,   // banned: stopped the gfx ring when probed
	Hangs,         // banned: the stock handler spins on it
};
constexpr bool Banned(OpClass c) {
	return c >= OpClass::DriverOwned;
}
const char* OpClassName(OpClass c);

struct Opcode {
	bool        gfx   = false;              // the stock PFP or ME has a handler
	bool        mec   = false;              // the stock MEC has one
	OpClass     cls   = OpClass::NoHandler; // on the gfx ring
	OpClass     other = OpClass::NoHandler; // form: the class of the forms not run (why names them)
	bool        form  = false;              // runs in some forms only (PacketClass)
	bool        acb   = false;              // runs in a compute buffer (else: graphics-only, or a compute handler not probed)
	const char* why   = "";                 // a ban's reason; with form, the forms refused and why
};
// The table's entry for an opcode (0..255).
const Opcode& OpcodeInfo(uint32_t op);
// Graphics-only: not run in a compute buffer (OpcodeInfo(op).acb), for an opcode the scan runs at all.
bool GraphicsOnly(uint32_t op);
// The class a packet of the opcode falls into on the gfx ring: its form decides for those with Opcode::form.
// `b` holds its body, `n` dwords. AsWritten / Tracked: runs; Known / NoHandler: the caller's.
OpClass PacketClass(uint32_t op, const uint32_t* b, uint32_t n);
// The form a banned class is named with (kOpDriverOwned ...), kFormCount for a class that runs.
Form ClassForm(OpClass c);
// SET_SH_REG_INDEX INDEX 3: the SH offsets whose value the stock ME ANDs with the kernel's CU mask.
bool CuMaskedSh(uint32_t reg);

struct Finding {
	uint64_t va;     // the packet's header
	uint64_t addr;   // the polled word, the IB target or the table, if any
	uint32_t detail; // per form: the register, the opcode's first body dword, the IB control, a REWIND's valid bit...
	Form     form;
	uint8_t  op;     // the opcode (0 for a non-type-3 header)
	bool     title;  // false: dwords libSceAgc's builders wrote (Options::hle says so)
};

// What the GPU writes in memory, as the walk saw it: bytes [lo, hi), by the packet at `va`.
struct GpuWrite {
	uint64_t lo, hi;
	uint64_t va    = 0;
	bool     block = false; // a WRITE_DATA of more than two dwords: one write, however long (titles build their data with it)
};

// ---- The plan of a graphics buffer run from guest memory ----
//
// The buffer is cut into segments, runs of dwords the stock CP executes as written (each an IB2 from guest memory), and
// cuts between them: a packet the passthrough replaces with what the forwarder gives for it today, a packet the passthrough drops
// (INDIRECT_BUFFER, REWIND: their targets and what follows come as segments of their own), a point after a wait, or a
// gate the worker opens. The passthrough is Kyty's small buffer calling the segments in order; the title's memory is never
// written. Items in walk order, with the dwords each puts into the stream: segments and replaced packets together give
// the dwords the CP runs for the buffer, in its order.
//
// For the passthrough (measured on the board): a gate has to hold the PFP, not only the ME (the PFP fetches the next IB2 ahead of the
// CPU's write): WAIT_REG_MEM with ENGINE PFP, or an ACQUIRE_MEM right after it. After a gate the CPU may have written
// the segments that follow: an ACQUIRE_MEM GL2_INV over the 256-byte blocks holding them comes before their first call
// (write-back not needed). Bytes of a segment the GPU wrote before (a label in a command buffer) keep the GPU's value
// whatever the CPU writes there later, write-back and invalidation included: such a segment is refused (Refuse::GpuWrote).
enum class Item : uint8_t {
	Segment,       // dw dwords from va, as written
	// Cuts that replace their packet (dw = the packet, or the COND_EXEC and its range when `cond`).
	Interrupt,     // RELEASE_MEM with INT_SEL != 0: the forwarder's release and a tracker point; a flip when IsFlip
	WaitUntilSafe, // WaitUntilSafeForRendering's WAIT_REG_MEM_64 (== 0, BYPASS, then the end tag and its NOP): the flip logic's
	Context,       // CONTEXT_CONTROL and/or CLEAR_STATE push (1) / pop (2): Kyty's emulation through S and P
	GateWait,      // a wait on a word the CPU writes or no GPU work was seen writing: a stream gate the worker opens
	GateLod,       // GET_LOD_STATS: a gate, the report made by the helper
	Table,         // a register table (0x9F, 0x63, 0x64) the CP may not load as written (TableAsWritten): the forwarder's
	Packet,        // a packet the passthrough emits in its own form: DRAW_(INDEX_)INDIRECT_MULTI after PFP_SYNC_ME, a marker NOP on MEC
	// A COND_EXEC whose range has no layout as written or as one cut (an IB call in it, a wait the passthrough cuts at): the range's
	// items lie between the two, and the count in the passthrough is what the passthrough has for them.
	CondBegin,     // the COND_EXEC
	CondEnd,       // the end of its range (packet_dw 0): one filler dword
	// Cuts that drop their packet (dw = 0, packet_dw its size).
	Call,          // INDIRECT_BUFFER call: not run; its target follows as segments, then the caller
	Chain,         // INDIRECT_BUFFER chain: not run; its target follows, the caller does not come back
	Rewind,        // REWIND already valid at the scan: dropped
	GateRewind,    // REWIND not valid yet: a gate; the plan ends here, the rest is planned once it is valid
	// A point (dw = 0): the segment before it ends with a wait another ring's GPU work releases; the passthrough puts
	// PFP_SYNC_ME, the exit guard and a quiet tracker point after it.
	AfterWait,
	Count
};

// The stage of the direct path that first lays out the item: 2, 3 or 4.
uint32_t ItemStage(Item k);
const char* ItemName(Item k);

struct PlanItem {
	uint64_t va        = 0; // the segment's or the cut packet's first dword (the COND_EXEC when cond)
	uint64_t addr      = 0; // a wait's polled word, an IB's target, a REWIND's control dword, a release's address
	uint32_t dw        = 0; // dwords it puts into the stream (see Item)
	uint32_t packet_dw = 0; // the packet(s) it stands for in guest memory (a segment: dw)
	uint32_t detail    = 0; // the packet's first body dword (a wait's or IB's control, RELEASE_MEM's dword 2, CLEAR_STATE's command)
	uint32_t ctx       = 0; // Interrupt: the context id (RELEASE_MEM dword 7); Context: kSlotEmpty for a pop with nothing pushed
	Item     kind      = Item::Segment;
	uint8_t  op        = 0; // the packet's opcode (the COND_EXEC's range: the packet that made the cut)
	bool     cond      = false; // the cut is a COND_EXEC with all of its range (the cut packet sits inside it)
};
constexpr uint32_t kSlotEmpty = 1u; // PlanItem::ctx of a Context pop: the slot was empty (the pop does nothing then)

// A flip: an interrupt whose context id has bit 27 (a kernel context) and category 0.
constexpr bool IsFlip(const PlanItem& i) {
	return i.kind == Item::Interrupt && ((i.ctx >> 27u) & 1u) != 0 && ((i.ctx >> 20u) & 0x7fu) == 0u;
}

// A wait the plan cuts at: released at exit by a GPU write (AfterWait), or checked on the CPU before the gate opens (GateWait).
struct PlanWait {
	uint64_t va;      // the packet
	uint64_t addr;    // the polled word
	uint64_t ref;
	uint64_t mask;
	uint32_t control; // function [2:0], space [5:4], engine [8] (1: PFP), cache policy [26:25]
	bool     wide;    // WAIT_REG_MEM_64
	Item     kind;    // AfterWait or GateWait (Plan::waits); Segment or AfterWait (Plan::segment_waits)
	uint32_t packet_dw = 0; // the packet's dwords
	uint32_t item      = 0; // Plan::segment_waits: the segment (index into Plan::items) the packet lies in
};

// A register or CP draw state write of a segment's packet (Options::keep_ctx, keep_sh), for the copy the heads set from.
struct PlanReg {
	enum Space : uint8_t { kContext, kSh, kUconfig, kDraw };
	// kDraw fields (PlanDrawState's, one dword each).
	enum : uint32_t { kNumInstances, kIndexBaseLo, kIndexBaseHi, kIndexSize, kDrawBaseLo, kDrawBaseHi, kDispatchBaseLo, kDispatchBaseHi };
	uint32_t item  = 0; // the segment (index into Plan::items)
	uint32_t reg   = 0; // context and SH: offset from their base; UCONFIG: from 0xC000; kDraw: the field
	uint32_t value = 0;
	Space    space = kContext;
};

// State the CP does not shadow, as the buffer leaves it (EmitPreambleState's list): the head of a job sets it.
struct PlanDrawState {
	enum : uint32_t { kNumInstances = 1, kIndexBase = 2, kIndexSize = 4, kDrawBase = 8, kDispatchBase = 16 };
	uint32_t set           = 0; // which fields the buffer wrote
	uint32_t num_instances = 0;
	uint64_t index_base    = 0;
	uint32_t index_size    = 0;
	uint64_t draw_base     = 0;
	uint64_t dispatch_base = 0;
};

// Why a buffer cannot run from guest memory: the session stops with the reason.
enum class Refuse : uint8_t {
	None,
	Form,         // a dangerous form no cut stands for (Plan::form)
	CondRange,    // a COND_EXEC range without a layout (Plan::refuse_cond)
	CondIndirect, // COND_INDIRECT_BUFFER (AgcCbBranch): decided by the CP at run time
	ChainLoop,    // a chain to a buffer the chain went through already
	NotGraphics,  // a compute buffer: not planned here
	GpuWrote,     // a segment's packet (not a NOP's body) lies on bytes GPU work submitted before wrote (Options::gpu_wrote)
};
const char* RefuseName(Refuse r);

// Refuse::CondRange: what the range has no layout for, and the packet it was found at.
enum class CondWhy : uint8_t {
	None,
	Chain,        // a chain or an always-taken branch: where the CP goes on depends on the flag
	Gate,         // a REWIND not valid yet, or GET_LOD_STATS: the CPU has to act, only where the CP runs the range
	Overlap,      // a COND_EXEC in it whose range ends past it, with packets the passthrough replaces
	InsidePacket, // it ends inside a packet
	PastBuffer,   // the buffer ends before the range
};
const char* CondWhyName(CondWhy w);
struct CondRefusal {
	CondWhy  why = CondWhy::None;
	uint64_t at  = 0; // the packet
	uint64_t end = 0; // the range's end
	uint64_t buffer_va = 0, buffer_end = 0; // the buffer the COND_EXEC is in
};

struct RegWrite {
	uint32_t reg; // offset from 0xC000
	uint32_t value;
};

struct Plan {
	bool                  built = false;
	std::vector<PlanItem> items;
	std::vector<RegWrite> uconfig;     // UCONFIG writes on the allowed list, in walk order: 0x79, 0x7A, 0x64 tables, WRITE_DATA
	PlanDrawState         draw;
	std::vector<PlanWait> waits;       // AfterWait and GateWait, in walk order
	// Options::keep_ctx set: the memory waits segments hold outside a COND_EXEC's range (Segment: the waits the scan
	// proved GPU work releases, AfterWait), and the register writes the copy keeps, both in walk order with their segment.
	std::vector<PlanWait> segment_waits;
	std::vector<PlanReg>  regs;
	Refuse                refuse      = Refuse::None;
	Form                  form        = kFormCount; // Refuse::Form: which
	uint64_t              refuse_va   = 0;
	uint8_t               refuse_op   = 0;  // Refuse::Form: the packet's opcode, where a packet refused it
	CondRefusal           refuse_cond;         // Refuse::CondRange
	bool                  slot_pushed = false; // the push/pop slot after the buffer (Options::slot_pushed before it)
	bool                  partial     = false; // ends at a GateRewind
	bool                  stop_valid  = false; // ... at Options::stop_va, which was valid at the scan
	std::array<uint32_t, static_cast<size_t>(Item::Count)> counts {};
	uint64_t              segment_dw  = 0;     // dwords run as written
	uint64_t              cut_dw      = 0;     // dwords the passthrough replaces

	uint32_t Count(Item k) const { return counts[static_cast<size_t>(k)]; }
	// Runs from guest memory once step `stage` (2..4) lays out all of its items.
	bool Direct(uint32_t stage) const;
	// The first item step `stage` does not lay out yet, Item::Count if none.
	Item FirstLater(uint32_t stage) const;
	// As new, the vectors' storage kept for the next scan.
	void Clear();
};

std::string Describe(const PlanItem& i);
// Refuse::Form's form by name; a banned opcode's with the opcode and the table's reason.
std::string RefusedForm(const Plan& p);

// libSceAgc's UCONFIG reset table (ResetQueue op 4/0x800, SET_UCONFIG_REG_INDIRECT) starts with two (0xa2, 0) pairs.
// 0xC0A2 has no name in the stock register list and no SET of it from an IB has been tried.
// The table HLE writes therefore repeats its first other pair in their place: same size, same
// count, the packet in the buffer as libSceAgc writes it. `pairs` holds count {register, value} pairs; returns how many
// were replaced (0 when the table has no other register).
constexpr uint32_t kUconfigUnnamed = 0xa2u;
uint32_t ReplaceUnnamedUconfig(uint32_t* pairs, uint32_t count);

struct Options {
	Ring ring = Ring::Dcb;
	// ScanBuffer also builds BufferResult::plan (graphics buffers). Off: the scan is as before, the plan stays empty.
	bool plan = false;
	// A compute buffer's plan as well (else Refuse::NotGraphics): its segments, the waits they hold and the SH writes
	// they keep, for a buffer that goes to a compute queue as written (AcbDirect).
	bool acb_plan = false;
	// Every packet walked by itself, none a batch at a time: the same plan, slower (the tests compare the two).
	bool one_by_one = false;
	// Whether a push left the slot full before this buffer (Plan::slot_pushed of the one before it on the ring).
	bool slot_pushed = false;
	// The plan: true when GPU work submitted before this buffer wrote any of the bytes [lo, hi). A segment's packets on
	// such bytes refuse the buffer (Refuse::GpuWrote); NOP bodies do not count. Unset: nothing did.
	std::function<bool(uint64_t lo, uint64_t hi)> gpu_wrote;
	// Reads guest memory: returns the bytes it could read from va, at most `bytes`. Needed for IB targets and tables.
	std::function<size_t(uint64_t va, void* dst, size_t bytes)> read;
	// A pointer through which the `dwords` dwords at va stay readable for the scan (no copy), or nullptr: `read` copies
	// them. Unset: always `read`.
	std::function<const uint32_t*(uint64_t va, uint64_t dwords)> view;
	// True when the dword at va is libSceAgc's (only for Finding::title; nothing else depends on it).
	std::function<bool(uint64_t va)> hle;
	// True when GPU work outside this buffer writes the 4 bytes at addr (kWaitGpuOther); unset: nobody does.
	std::function<bool(uint64_t addr)> gpu_elsewhere;
	// The UCONFIG registers a graphics buffer may set as written (register offset from 0xC000). Unset: DefaultUconfigAllowed.
	std::function<bool(uint32_t reg)> uconfig_allowed;
	// The plan also records (Plan::regs, Plan::segment_waits) the context and SH registers set here (offsets from 0x400
	// always), from SETs and from 0x9F and 0x63 tables, the allowed UCONFIG ones and the CP draw state. Unset: none.
	const std::bitset<1024>* keep_ctx = nullptr;
	const std::bitset<1024>* keep_sh  = nullptr;
	// The REWIND at this address ends the plan, valid or not (a GateRewind): the job was cut there, and what follows it is
	// the next job's. 0: none.
	uint64_t stop_va = 0;
	// BufferScan: asked where the CP enters or leaves an IB or a chain, whether what is planned so far goes to the GPU now,
	// ahead of the rest. Unset: the buffer is planned whole.
	std::function<bool()> part;
	uint32_t max_depth  = 8;         // IB and COND_IB nesting
	uint64_t max_dwords = 1u << 26u; // dwords walked in all, before the walk gives up (kIndirectUnreadable)
};

struct BufferResult {
	std::vector<Finding>                findings;
	std::array<uint32_t, kFormCount>    counts {};
	std::vector<GpuWrite>               gpu_writes; // in walk order
	uint64_t                            dwords  = 0; // walked
	uint32_t                            targets = 0; // IB and chain targets entered
	Plan                                plan;        // Options::plan

	bool Has(Form f) const { return counts[f] != 0; }
	bool Dangerous(Rule r) const;
	// The first dangerous finding under r, or nullptr.
	const Finding* FirstDangerous(Rule r) const;
	// As new, the vectors' storage kept for the next scan.
	void Clear();
};

// The UCONFIG registers Pm4Forwarder::UconfigAllowed passes on the gfx ring with its defaults (probes uconfig-w and
// AgcInit's reset defaults): what a graphics buffer may set as written.
bool DefaultUconfigAllowed(uint32_t reg);
// SQ_THREAD_TRACE_USERDATA_0..7: libSceAgc's 0x342 / 0x343 tags.
constexpr bool UconfigMarker(uint32_t reg) {
	return reg >= 0x340u && reg <= 0x347u;
}

// ---- libSceAgc's tags in a compute buffer ----
//
// libSceAgc writes profiler tags around its packets: a SET_UCONFIG_REG of SQ_THREAD_TRACE_USERDATA_2 (0x342; with a
// second value, USERDATA_3 too) and, for a longer payload, a WRITE_DATA to register 0xc343 (one address). A compute
// queue on the stock MEC stops on a write to those registers. In a compute buffer the builders therefore write a NOP of
// the same size in place of each such packet, with the packet's body unchanged: nothing reaches the registers (no
// thread trace runs, so the write did nothing either), the buffer keeps libSceAgc's size and layout, and whatever finds
// a packet by its body (the packet patchers, WaitUntilSafeForRendering's form) finds it in either form.
//
// The stand-in is a plain NOP (header bits 7:0 zero, as AgcCbNop's) told from any other by its first body dword: the
// tag register 0x342 (SET_UCONFIG_REG form), or WRITE_DATA's control 0x06010000 followed by register 0xc343. No other
// NOP libSceAgc or Kyty writes starts so: AgcCbNop leaves its body as it was, Kyty's own NOPs carry a type in bits 7:2.
constexpr uint32_t kTagRegister        = 0x342u;      // SQ_THREAD_TRACE_USERDATA_2
constexpr uint32_t kTagPayloadControl  = 0x06010000u; // WRITE_DATA: one address, to a register, WR_CONFIRM
constexpr uint32_t kTagPayloadRegister = 0xc343u;     // SQ_THREAD_TRACE_USERDATA_3, as WRITE_DATA addresses it

// The NOP header that stands in for a tag packet with header h: the same size.
constexpr uint32_t TagStandInHeader(uint32_t h) {
	return 0xc0001000u | (h & 0x3fff0000u);
}
constexpr bool PlainNop(uint32_t h) {
	return (h & ~0x3fff0000u) == 0xc0001000u;
}
// A tag packet as libSceAgc writes it: SET_UCONFIG_REG of 0x342 with one or two values (header bit 2 either way).
// `b` holds the body, `n` dwords of it readable.
constexpr bool TagAsWritten(uint32_t h, const uint32_t* b, size_t n) {
	const uint32_t len = ((h >> 16u) & 0x3fffu) + 1u;
	return (h & ~0x3fff0004u) == 0xc0007900u && (len == 2u || len == 3u) && n >= 1 && b[0] == kTagRegister;
}
// Its stand-in: a plain NOP of 3 or 4 dwords whose body starts with 0x342.
constexpr bool TagStandIn(uint32_t h, const uint32_t* b, size_t n) {
	const uint32_t len = ((h >> 16u) & 0x3fffu) + 1u;
	return PlainNop(h) && (len == 2u || len == 3u) && n >= 1 && b[0] == kTagRegister;
}
// Either form.
constexpr bool Tag(uint32_t h, const uint32_t* b, size_t n) {
	return TagAsWritten(h, b, n) || TagStandIn(h, b, n);
}
// The WRITE_DATA of a tag's payload to 0xc343, and its stand-in.
constexpr bool TagPayloadAsWritten(uint32_t h, const uint32_t* b, size_t n) {
	return (h & ~0x3fff0004u) == 0xc0003700u && n >= 3 && b[0] == kTagPayloadControl && b[1] == kTagPayloadRegister && b[2] == 0u;
}
constexpr bool TagPayloadStandIn(uint32_t h, const uint32_t* b, size_t n) {
	return PlainNop(h) && n >= 3 && b[0] == kTagPayloadControl && b[1] == kTagPayloadRegister && b[2] == 0u;
}

// The packet at p (`n` dwords readable from it) in its compute-buffer form: a SET_UCONFIG_REG of SQ_THREAD_TRACE_USERDATA_0..7
// or a WRITE_DATA to registers 0xc340..0xc347 becomes its stand-in, in place. Returns whether it did.
inline bool StandInForTag(uint32_t* p, size_t n) {
	if (n < 3 || (p[0] >> 30u) != 3u) {
		return false;
	}
	const uint32_t h   = p[0];
	const uint32_t op  = (h >> 8u) & 0xffu;
	const uint32_t len = ((h >> 16u) & 0x3fffu) + 2u;
	if (len > n) {
		return false;
	}
	bool tag = false;
	if (op == 0x79u && len >= 3u) {
		const uint32_t reg = p[1] & 0xffffu;
		tag                = (p[1] >> 16u) == 0u && UconfigMarker(reg) && UconfigMarker(reg + (len - 3u));
	} else if (op == 0x37u && len >= 5u) {
		const uint32_t dst  = (p[1] >> 8u) & 0xfu;
		const uint32_t span = ((p[1] >> 16u) & 1u) != 0 ? 1u : len - 4u;
		tag                 = dst == 0u && p[3] == 0u && p[2] >= 0xc340u && p[2] + span <= 0xc348u;
	}
	if (tag) {
		p[0] = TagStandInHeader(h);
	}
	return tag;
}

// DISPATCH_INITIATOR bit 13: TUNNEL_ENABLE to the stock MEC, while the MEC a title is built for ignores it. A dispatch in
// a compute buffer gets its initiator without it.
constexpr uint32_t kDispatchTunnel = 1u << 13u;
constexpr uint32_t ComputeInitiator(uint32_t initiator) {
	return initiator & ~kDispatchTunnel;
}

// A compute buffer runs on its queue as written once step `stage` is in: 1, the builders' forms above (the tags and
// bit 13); waits whose word the GPU writes, in the buffer or elsewhere, go as written (a stuck compute queue is
// destroyed at exit without harm). 2, also the ring-level forms: an IB or chain laid out as ring entries, a gate
// before a wait on a word the CPU writes and at a REWIND.
bool AcbDirect(const BufferResult& r, uint32_t stage);

// A whole buffer from va, `dwords` long, with what it calls and chains to.
BufferResult ScanBuffer(uint64_t va, uint32_t dwords, const Options& opt);
// The same into `res` (cleared first): a scan per buffer reuses its storage, a fresh one faults its pages in every time.
void ScanBuffer(uint64_t va, uint32_t dwords, const Options& opt, BufferResult* res);

// A buffer's scan taken in parts (Options::part), each planned as a buffer of its own while the walk keeps what it knows
// of the ones before. Options and storage live here between the parts.
class BufferScan {
public:
	BufferScan();
	~BufferScan();
	BufferScan(const BufferScan&)            = delete;
	BufferScan& operator=(const BufferScan&) = delete;
	// Plans the buffer up to its first part's end. True when there is more after it (Next).
	bool Begin(uint64_t va, uint32_t dwords, Options opt);
	// The part after the last one, over its Result.
	bool                              Next();
	[[nodiscard]] const BufferResult& Result() const;

private:
	struct Impl;
	std::unique_ptr<Impl> m_impl;
};

// One packet out of its buffer (no writers known: a wait is kWaitCpu; no reader: a 0x64 table is unreadable unless
// opt.read is set). `packet` is the header and its body; returns the forms found in it.
std::vector<Finding> ClassifyPacket(std::span<const uint32_t> packet, uint64_t va, const Options& opt);

std::string Describe(const Finding& f);

// The bytes GPU work of earlier buffers wrote (BufferResult::gpu_writes), for Options::gpu_wrote: each byte with its
// latest write, the scan that found it numbered by the caller (`mark`, from 1, growing), its frame and packet.
//
// A GPU write puts a dirty line in GL2. A CPU store to the same byte while the line is dirty is lost: the write-back
// puts the GPU's bytes over it, and a CP fetch then gets the GPU's value (the bytes next to it keep the CPU's). The
// write-back at the end of the writer's buffer (its last tracker release writes GL2 back) ends that: a CPU store after
// it stays, and the next buffer's cache invalidation drops the old line, so what the CP fetches is what the CPU reads.
// Only writes of buffers the GPU has not finished (mark above the caller's `finished`) can still overwrite what the CPU
// wrote since; older ones are history. Merged per mark, never across marks.
class GpuWrittenBytes {
public:
	struct Write {
		uint64_t lo = 0, hi = 0;
		uint64_t mark   = 0;
		uint64_t frame  = 0;
		uint64_t packet = 0; // the writing packet's address
	};
	void Note(uint64_t lo, uint64_t hi, uint64_t mark, uint64_t frame, uint64_t packet);
	// The lowest range overlapping [lo, hi) written by a scan after `finished` (0: any).
	[[nodiscard]] bool First(uint64_t lo, uint64_t hi, uint64_t finished, Write* out = nullptr) const;
	// Drops every range of scans up to `finished`; returns how many.
	size_t DropFinished(uint64_t finished);
	[[nodiscard]] size_t Size() const { return m_ranges.size(); }
	void                 Clear() { m_ranges.clear(); }

private:
	struct Range {
		uint64_t hi, mark, frame, packet;
	};
	std::map<uint64_t, Range> m_ranges; // by first byte, disjoint
};

} // namespace Libs::Graphics::NativeGpu::SafeForms

#endif // EMULATOR_SRC_GRAPHICS_NATIVE_GPU_NATIVESAFEFORMS_H_
