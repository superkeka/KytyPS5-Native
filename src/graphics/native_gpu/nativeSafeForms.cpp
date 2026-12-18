#include "graphics/native_gpu/nativeSafeForms.h"

#include <algorithm>
#include <cstdio>
#include <array>
#include <optional>
#include <span>
#include <utility>

namespace Libs::Graphics::NativeGpu::SafeForms {

namespace {

// Type-3 opcodes (src/graphics/guest_gpu/pm4.h; kept here so the module builds without the rest of Kyty).
constexpr uint32_t kNop               = 0x10;
constexpr uint32_t kClearState        = 0x12;
constexpr uint32_t kDispatchDirect    = 0x15;
constexpr uint32_t kDispatchIndirect  = 0x16;
constexpr uint32_t kAtomicMem         = 0x1E;
constexpr uint32_t kContextControlOp  = 0x28;
constexpr uint32_t kDrawIndirect      = 0x24;
constexpr uint32_t kDrawIndexIndirect = 0x25;
constexpr uint32_t kDrawIndex2        = 0x27;
constexpr uint32_t kDrawIndirectMulti = 0x2C;
constexpr uint32_t kDrawIndexAuto     = 0x2D;
constexpr uint32_t kWriteData         = 0x37;
constexpr uint32_t kDrawIdxIndMulti   = 0x38;
constexpr uint32_t kMemSemaphoreOp    = 0x39;
constexpr uint32_t kDrawIdxMultiInst  = 0x3A;
constexpr uint32_t kWaitRegMem        = 0x3C;
constexpr uint32_t kIndirectBuffer    = 0x3F;
constexpr uint32_t kCopyData          = 0x40;
constexpr uint32_t kCondWrite         = 0x45;
constexpr uint32_t kEventWrite        = 0x46;
constexpr uint32_t kReleaseMem        = 0x49;
constexpr uint32_t kDmaData           = 0x50;
constexpr uint32_t kAcquireMem        = 0x58;
constexpr uint32_t kRewindOp          = 0x59;
constexpr uint32_t kLoadUconfigReg    = 0x5E;
constexpr uint32_t kLoadShReg         = 0x5F;
constexpr uint32_t kLoadContextReg    = 0x61;
constexpr uint32_t kSetShRegIndirect  = 0x63;
constexpr uint32_t kSetUcRegIndirect  = 0x64;
constexpr uint32_t kSetConfigReg      = 0x68;
constexpr uint32_t kOp6bCode          = 0x6B;
constexpr uint32_t kSetUconfigReg     = 0x79;
constexpr uint32_t kSetUconfigRegIdx  = 0x7A;
constexpr uint32_t kGetLodStats       = 0x8E;
constexpr uint32_t kIndexAttrIndirect = 0x91;
constexpr uint32_t kWaitRegMem64      = 0x93;
constexpr uint32_t kSetCtxRegIndirect = 0x9F;

constexpr uint32_t kSetBase           = 0x11;
constexpr uint32_t kIndexBufferSize   = 0x13;
constexpr uint32_t kCondExec          = 0x22;
constexpr uint32_t kIndexBase         = 0x26;
constexpr uint32_t kNumInstances      = 0x2F;
constexpr uint32_t kSetContextReg     = 0x69;
constexpr uint32_t kSetShReg          = 0x76;
constexpr uint32_t kIndexType         = 0x2A;
constexpr uint32_t kStrmoutUpdate     = 0x34;
constexpr uint32_t kSetCtxRegIndex    = 0x6A;
constexpr uint32_t kScratchRamWrite   = 0x7D;
constexpr uint32_t kDrawMultiPreamble = 0x8F;
constexpr uint32_t kDmaFillMulti      = 0x9A;
constexpr uint32_t kSetShRegIndex     = 0x9B;

constexpr uint32_t kMarkerReg = 0x342; // SQ_THREAD_TRACE_USERDATA_2: libSceAgc's tag
constexpr uint32_t kMaxIbDw   = 0xFFFFFu; // an INDIRECT_BUFFER's size field: a longer segment is two

// clang-format off
constexpr FormInfo kInfo[kFormCount] = {
	{"MEM_SEMAPHORE", "0x39: on the gfx ring the board dies", true, true, true},
	{"DRAW_INDEX_MULTI_INST", "0x3A: the stock ME slices by 8, without UNROLLED_INST the board dies", true, true, true},
	{"GET_LOD_STATS", "0x8E: unknown to the stock ME, an endless loop", true, true, true},
	{"0x6b", "0x6b: an endless loop of the stock ME", true, true, true},
	{"unknown opcode", "an opcode the stock CP is not known to run: an endless loop of the ME", true, true, true},
	{"not type 3", "a type-0/1 header writes registers directly", true, true, true},
	{"DRAW_(INDEX_)INDIRECT_MULTI", "0x2C/0x38: killed the board in a harness; the stock PFP follows them with 0x4F and the primitive type of the 0x7A slot", true, true, true},
	{"EVENT_INDEX 6 bad DATA_SEL", "EVENT_INDEX 6 with DATA_SEL outside {1,2,5} on the gfx ME: OPCODE_ERROR and an endless loop", true, true, true},
	{"graphics opcode on MEC", "MEC has no handler (0x5D: one not probed): the queue stops", true, true, true},
	{"packet past the buffer", "a packet runs past the end of its buffer: the CP reads what follows", true, true, true},
	{"wait LRU/STREAM: CPU or unknown", "no GPU writer seen: on NC a CPU write is not visible to an LRU/STREAM poll, and a hang with load shadowing is MODE1", true, true, true},
	{"wait LRU/STREAM: GPU elsewhere", "another buffer's GPU work writes it: released only if that work runs, which the scan cannot see", true, true, false},
	{"wait LRU/STREAM: GPU here, value unproven", "the GPU writes it earlier in the buffer, but not a value known to release the wait", true, true, true},
	{"wait LRU/STREAM: GPU here", "only the GPU writes it, earlier in this buffer, a value that releases it: released as amdgpu's fence wait is (relaxed)", true, false, false},
	{"SDK barrier", "label in a NOP of the buffer, zeroed with confirmation, RELEASE_MEM 1, wait == 1 between 0x342 tags: GPU only, in one buffer (relaxed)", true, false, false},
	{"REWIND LRU/STREAM", "the CPU sets the valid bit (RewindPatchSetRewindState); on NC the CP may not see it", true, true, true},
	{"wait NOA/BYPASS", "the CP sees a CPU write (labelvis); as written only if StopGpu can release it", false, false, false},
	{"REWIND NOA/BYPASS", "inside an IB with NOA/BYPASS: the CP sees the CPU's write", false, false, false},
	{"register source", "a register read by a wait or COPY_DATA stops gfx", true, true, true},
	{"register destination", "COPY_DATA into a register: any register space, not probed", true, true, true},
	{"WRITE_DATA register", "WRITE_DATA into a register outside context, SH and the allowed UCONFIG (or any on MEC): not probed", true, true, true},
	{"DMA_DATA register", "DMA_DATA with a register source or destination (SAS/DAS): not probed", true, true, true},
	{"DMA_DATA pre-op on MEC", "the previous atomic's result (SAS pre-op) on MEC: the board dies", true, true, true},
	{"SET_CONFIG_REG", "0x68: SET_CONFIG_REG of 0x20ad from an IB killed the board", true, true, true},
	{"SET_UCONFIG_REG off the list", "UCONFIG outside the allowed list: the uconfig probe took the board down", true, true, true},
	{"0x342 tag (gfx)", "SET_UCONFIG_REG of SQ_THREAD_TRACE_USERDATA: runs on the gfx ring as written", false, false, false},
	{"0x342 tag on MEC", "SQ_THREAD_TRACE_USERDATA on a compute ring stops it", true, true, true},
	{"0x64 table off the list", "the table loads a UCONFIG register outside the allowed list; the header does not show it", true, true, true},
	{"0x64 table unreadable", "the table could not be read: its registers are unknown", true, true, true},
	{"0x3F title form", "INDIRECT_BUFFER with VMID != 0 (the title's form): not run on stock; zeroing VMID is the probed form", true, true, true},
	{"0x3F on MEC", "a chain on MEC took the board down; ACB chains are unrolled", true, true, true},
	{"0x3F target unreadable", "an IB or chain target the scan could not read or that is malformed: its contents are unknown", true, true, true},
	{"RELEASE_MEM INT_SEL", "an interrupt from gfx does not reach the title on stock; the tracker raises it", true, true, true},
	{"CONTEXT_CONTROL / LOAD_*_REG", "changes the shadow set or bases Kyty's preamble enabled", true, true, true},
	{"CLEAR_STATE push/pop", "push/pop not paired inside the buffer, or nested: the stock slot has depth 1 and pop does not empty it", true, true, true},
	{"DISPATCH TUNNEL on MEC", "initiator bit 13 is TUNNEL_ENABLE to the stock MEC; the title does not mean it", true, true, true},
	{"GPU clock read", "COPY_DATA SRC_SEL 9 / RELEASE_MEM DATA_SEL 3: runs; only first in a job after idle is open; a title's buffer is never first", false, false, false},
	{"tag stand-in (NOP)", "a NOP of a tag packet's size and body in its place: the CP skips it", false, false, false},
	{"opcode: driver-owned", "state the kernel driver owns: a title's library never builds it", true, true, true},
	{"opcode: effect not understood", "the stock handler's effect could not be told", true, true, true},
	{"opcode: not probed", "runs on stock; not probed", true, true, true},
	{"opcode: effect not tracked yet", "changes state or memory the copy and the scan do not track yet", true, true, true},
	{"opcode: reads a register", "the stock handler reads a register; a register read from a user IB stopped the ring", true, true, true},
	{"opcode: stopped the ring", "stopped the gfx ring when probed", true, true, true},
	{"opcode: the handler spins", "the stock handler spins on it: an endless loop", true, true, true},
};
// clang-format on

// The opcode table. gfx and mec: a handler in the stock PFP or ME image, in the stock MEC image. The Known ones keep the
// verdicts the scan had for them before the table: acb is false for the graphics-only ones, and for 0x5D, whose MEC
// handler was not probed; true for SET_BASE, 0x63, 0x64 and 0x7A, which run in a compute buffer in the forwarder's forms.
// The rest: from the stock handlers and the probes (one benign form each, a user IB on the gfx ring); none is probed on MEC.
struct OpcodeEntry {
	uint8_t     op;
	bool        gfx, mec;
	OpClass     cls, other;
	bool        form, acb;
	const char* why;
};
// clang-format off
constexpr OpcodeEntry kOpcodeEntries[] = {
	{0x01, true, false, OpClass::DriverOwned, OpClass::DriverOwned, false, false, "writes registers at any address from its first body dword, as a type-0 header does"},
	{0x02, false, true, OpClass::NoHandler, OpClass::NoHandler, false, false, ""}, // MEC only
	{0x03, true, false, OpClass::NotUnderstood, OpClass::NotUnderstood, false, false, "a PFP-internal form of INCR_UPDT_STATE; what the ME makes of it could not be told"},
	{0x04, true, true, OpClass::NotProbed, OpClass::NotProbed, false, false, "runs on stock (skips its body, as NOP); not probed"},
	{0x05, true, true, OpClass::NotTracked, OpClass::NotTracked, false, false, "an INDIRECT_BUFFER under another opcode: the scan does not follow its target"},
	{0x06, true, false, OpClass::NotUnderstood, OpClass::NotUnderstood, false, false, "SET_CONTEXT_REG's PFP path under an opcode the stock ME has no handler for"},
	{0x07, false, true, OpClass::NoHandler, OpClass::NoHandler, false, false, ""}, // MEC only
	{0x08, true, false, OpClass::NotUnderstood, OpClass::NotUnderstood, false, false, "SET_SH_REG's PFP path under an opcode the stock ME has no handler for"},
	{0x09, true, true, OpClass::NotUnderstood, OpClass::NotUnderstood, false, false, "SET_SH_REG_OFFSET's PFP path under an opcode the stock ME has no handler for"},
	{0x0A, true, true, OpClass::NotUnderstood, OpClass::NotUnderstood, false, false, "sends its body dword to the ME raw, as the ME's next dword"},
	{0x0B, true, true, OpClass::DriverOwned, OpClass::DriverOwned, false, false, "writes CP registers by raw offset and the ME's working data"},
	{0x0C, true, true, OpClass::NotProbed, OpClass::NotProbed, false, false, "runs on stock (a VGT event, 0x0E); not probed"},
	{0x0D, true, true, OpClass::NotUnderstood, OpClass::NotUnderstood, false, false, "a PFP routine over its IB stack and fetch state"},
	{0x0E, true, true, OpClass::NotUnderstood, OpClass::NotUnderstood, false, false, "internal sub-commands: most spin, one writes an end-of-pipe event"},
	{0x10, true, true, OpClass::Known, OpClass::Known, false, true, ""},
	{0x11, true, false, OpClass::Known, OpClass::Known, false, true, ""},
	{0x12, true, false, OpClass::Known, OpClass::Known, false, false, ""},
	{0x13, true, false, OpClass::Known, OpClass::Known, false, false, ""},
	{0x14, true, false, OpClass::NotUnderstood, OpClass::NotUnderstood, false, false, "SET_SH_REG_INDEX's PFP path under an opcode the stock ME has no handler for"},
	{0x15, true, true, OpClass::Known, OpClass::Known, false, true, ""},
	{0x16, true, true, OpClass::Known, OpClass::Known, false, true, ""},
	{0x17, true, true, OpClass::NotUnderstood, OpClass::NotUnderstood, false, false, "the microcode's end-of-IB bookkeeping; the ME spins on a count that does not match"},
	{0x18, true, false, OpClass::NotUnderstood, OpClass::NotUnderstood, false, false, "stores into the ME's working data; its use could not be told"},
	{0x1A, true, false, OpClass::NotUnderstood, OpClass::NotUnderstood, false, false, "stores into the ME's data, or waits on an ME flag and writes CP_APPEND_* registers"},
	{0x1B, true, false, OpClass::NotUnderstood, OpClass::NotUnderstood, false, false, "SET_CONTEXT_REG_INDEX's PFP path under an opcode the stock ME has no handler for"},
	{0x1C, true, false, OpClass::NotProbed, OpClass::NotProbed, false, false, "runs on stock (skips its body, as NOP); not probed"},
	{0x1D, true, true, OpClass::NotTracked, OpClass::NotTracked, false, false, "a GDS atomic: needs the job's GDS partition, which the scan does not see; its read-back and wait forms read registers"},
	{0x1E, true, true, OpClass::Known, OpClass::Known, false, true, ""},
	{0x1F, true, false, OpClass::NotTracked, OpClass::NotTracked, false, false, "polls 16 pairs until each has bit 63 (a wait the scan does not prove released) and writes 8 bytes"},
	{0x20, true, false, OpClass::Known, OpClass::Known, false, false, ""},
	{0x21, true, false, OpClass::ReadsRegister, OpClass::ReadsRegister, false, false, "reads the register it changes; a register read from a user IB stopped the ring"},
	{0x22, true, true, OpClass::Known, OpClass::Known, false, true, ""},
	{0x23, true, false, OpClass::StoppedRing, OpClass::StoppedRing, false, false, "stopped the gfx ring when probed (the packet after it never ran)"},
	{0x24, true, false, OpClass::Known, OpClass::Known, false, false, ""},
	{0x25, true, false, OpClass::Known, OpClass::Known, false, false, ""},
	{0x26, true, false, OpClass::Known, OpClass::Known, false, false, ""},
	{0x27, true, false, OpClass::Known, OpClass::Known, false, false, ""},
	{0x28, true, false, OpClass::Known, OpClass::Known, false, false, ""},
	{0x2A, true, false, OpClass::Tracked, OpClass::NotUnderstood, true, false, "a body other than one dword: the CP would take the rest for packets"},
	{0x2C, true, false, OpClass::Known, OpClass::Known, false, false, ""},
	{0x2D, true, false, OpClass::Known, OpClass::Known, false, false, ""},
	{0x2F, true, false, OpClass::Known, OpClass::Known, false, false, ""},
	{0x30, true, false, OpClass::NotProbed, OpClass::NotProbed, false, false, "a count of 0 draws 2^32 times; not probed"},
	{0x33, true, false, OpClass::NotTracked, OpClass::NotTracked, false, false, "the constant engine's IB: the scan does not follow it"},
	{0x34, true, false, OpClass::AsWritten, OpClass::NotTracked, true, false, "a source other than none, the store to memory or another length: offsets from memory or a register read, a write not tracked yet"},
	{0x35, true, false, OpClass::Known, OpClass::Known, false, false, ""},
	{0x37, true, true, OpClass::Known, OpClass::Known, false, true, ""},
	{0x38, true, false, OpClass::Known, OpClass::Known, false, false, ""},
	{0x39, true, true, OpClass::Known, OpClass::Known, false, true, ""},
	{0x3A, true, false, OpClass::Known, OpClass::Known, false, false, ""},
	{0x3C, true, true, OpClass::Known, OpClass::Known, false, true, ""},
	{0x3F, true, true, OpClass::Known, OpClass::Known, false, true, ""},
	{0x40, true, true, OpClass::Known, OpClass::Known, false, true, ""},
	{0x42, true, false, OpClass::Known, OpClass::Known, false, false, ""},
	{0x44, true, false, OpClass::DriverOwned, OpClass::DriverOwned, false, false, "engine initialisation: the kernel driver's"},
	{0x45, true, true, OpClass::Known, OpClass::Known, false, true, ""},
	{0x46, true, true, OpClass::Known, OpClass::Known, false, true, ""},
	{0x49, true, true, OpClass::Known, OpClass::Known, false, true, ""},
	{0x4A, true, false, OpClass::DriverOwned, OpClass::DriverOwned, false, false, "the kernel driver's preamble marks; it also counts in the microcode's IB bookkeeping"},
	{0x4C, true, false, OpClass::DriverOwned, OpClass::DriverOwned, false, false, "the PFP's internal packets to the ME"},
	{0x4D, true, false, OpClass::DriverOwned, OpClass::DriverOwned, false, false, "the PFP's internal packets to the ME"},
	{0x4E, true, false, OpClass::DriverOwned, OpClass::DriverOwned, false, false, "the PFP's internal packets to the ME"},
	{0x4F, true, false, OpClass::DriverOwned, OpClass::DriverOwned, false, false, "the PFP's internal packets to the ME"},
	{0x50, true, true, OpClass::Known, OpClass::Known, false, true, ""},
	{0x51, true, false, OpClass::ReadsRegister, OpClass::ReadsRegister, false, false, "reads the register it changes; a register read from a user IB stopped the ring"},
	{0x52, true, false, OpClass::DriverOwned, OpClass::DriverOwned, false, false, "context switching: the kernel driver's"},
	{0x53, true, false, OpClass::DriverOwned, OpClass::DriverOwned, false, false, "context switching: the kernel driver's"},
	{0x55, true, false, OpClass::NotUnderstood, OpClass::NotUnderstood, false, false, "the PFP hands it on in an internal form whose effect could not be told"},
	{0x58, true, true, OpClass::Known, OpClass::Known, false, true, ""},
	{0x59, true, true, OpClass::Known, OpClass::Known, false, true, ""},
	{0x5B, true, false, OpClass::DriverOwned, OpClass::DriverOwned, false, false, "page tables: the kernel driver's"},
	{0x5C, false, true, OpClass::NoHandler, OpClass::NoHandler, false, false, ""}, // MEC only
	{0x5D, true, true, OpClass::Known, OpClass::Known, false, false, ""},
	{0x5E, true, false, OpClass::Known, OpClass::Known, false, false, ""},
	{0x5F, true, false, OpClass::Known, OpClass::Known, false, false, ""},
	{0x60, true, false, OpClass::DriverOwned, OpClass::DriverOwned, false, false, "config registers: the kernel driver's"},
	{0x61, true, false, OpClass::Known, OpClass::Known, false, false, ""},
	{0x62, false, true, OpClass::NoHandler, OpClass::NoHandler, false, false, ""}, // MEC only
	{0x63, true, false, OpClass::Known, OpClass::Known, false, true, ""},
	{0x64, true, false, OpClass::Known, OpClass::Known, false, true, ""},
	{0x68, true, true, OpClass::Known, OpClass::Known, false, true, ""},
	{0x69, true, false, OpClass::Known, OpClass::Known, false, false, ""},
	{0x6A, true, false, OpClass::Tracked, OpClass::Hangs, true, false, "an INDEX other than 0 or 2: the stock PFP spins"},
	{0x6B, false, false, OpClass::Known, OpClass::Known, false, true, ""},
	{0x71, true, false, OpClass::Hangs, OpClass::Hangs, false, false, "no PFP handler: the ME waits on a fetch the PFP never started, or traps"},
	{0x72, true, false, OpClass::Hangs, OpClass::Hangs, false, false, "no PFP handler: the ME waits on a fetch the PFP never started, or traps"},
	{0x74, true, false, OpClass::Hangs, OpClass::Hangs, false, false, "no PFP handler: the ME waits on a fetch the PFP never started, or traps"},
	{0x75, true, false, OpClass::DriverOwned, OpClass::DriverOwned, false, false, "pipe locks: the kernel driver's"},
	{0x76, true, true, OpClass::Known, OpClass::Known, false, true, ""},
	{0x77, true, false, OpClass::NotTracked, OpClass::NotTracked, false, false, "the value is the base of the IB the CP runs it from plus an offset: a segment is not the title's IB"},
	{0x78, false, true, OpClass::NoHandler, OpClass::NoHandler, false, false, ""}, // MEC only
	{0x79, true, true, OpClass::Known, OpClass::Known, false, true, ""},
	{0x7A, true, false, OpClass::Known, OpClass::Known, false, true, ""},
	{0x7D, true, true, OpClass::AsWritten, OpClass::DriverOwned, true, false, "a slot outside 0x5C-0x99: the microcode's own working data"},
	{0x7E, true, true, OpClass::NotTracked, OpClass::NotTracked, false, false, "writes SCRATCH_REG1 and SCRATCH_REG5, UCONFIG registers off the allowed list, from an index the handler does not mask"},
	{0x85, true, false, OpClass::DriverOwned, OpClass::DriverOwned, false, false, "the constant engine's counter protocol"},
	{0x86, true, true, OpClass::DriverOwned, OpClass::DriverOwned, false, false, "waits on the constant engine's counter: without its IB it never returns"},
	{0x8B, true, false, OpClass::DriverOwned, OpClass::DriverOwned, false, false, "buffer switching: the kernel driver's"},
	{0x8C, true, true, OpClass::NotProbed, OpClass::NotProbed, false, false, "needs a dispatch-draw setup; not probed"},
	{0x8D, true, true, OpClass::NotProbed, OpClass::NotProbed, false, false, "needs a dispatch-draw setup; not probed"},
	{0x8E, false, false, OpClass::Known, OpClass::Known, false, false, ""},
	{0x8F, true, false, OpClass::AsWritten, OpClass::NotUnderstood, true, false, "a body other than three dwords: the CP would take the rest for packets"},
	{0x90, true, false, OpClass::DriverOwned, OpClass::DriverOwned, false, false, "secure-frame control: the kernel driver's"},
	{0x91, true, false, OpClass::Known, OpClass::Known, false, false, ""},
	{0x93, true, true, OpClass::Known, OpClass::Known, false, true, ""},
	{0x94, true, false, OpClass::DriverOwned, OpClass::DriverOwned, false, false, "preemption: the kernel driver's"},
	{0x95, true, true, OpClass::DriverOwned, OpClass::DriverOwned, false, false, "HDP flush: the kernel driver's"},
	{0x96, false, true, OpClass::NoHandler, OpClass::NoHandler, false, false, ""}, // MEC only
	{0x97, false, true, OpClass::NoHandler, OpClass::NoHandler, false, false, ""}, // MEC only
	{0x98, true, true, OpClass::DriverOwned, OpClass::DriverOwned, false, false, "TLB invalidation: the kernel driver's"},
	{0x99, false, true, OpClass::NoHandler, OpClass::NoHandler, false, false, ""}, // MEC only
	{0x9A, true, true, OpClass::Tracked, OpClass::NotTracked, true, false, "a source other than data, a destination other than memory, a register address, COUNT 0 or another length: not tracked"},
	{0x9B, true, true, OpClass::Tracked, OpClass::NotTracked, true, false, "INDEX 3 on a CU-mask register: the ME ANDs the value with the kernel's CU mask, which the copy does not know"},
	{0x9F, true, false, OpClass::Known, OpClass::Known, false, false, ""},
	{0xA0, false, true, OpClass::NoHandler, OpClass::NoHandler, false, false, ""}, // MEC only
	{0xA1, false, true, OpClass::NoHandler, OpClass::NoHandler, false, false, ""}, // MEC only
	{0xA2, false, true, OpClass::NoHandler, OpClass::NoHandler, false, false, ""}, // MEC only
	{0xA3, false, true, OpClass::NoHandler, OpClass::NoHandler, false, false, ""}, // MEC only
	{0xA4, false, true, OpClass::NoHandler, OpClass::NoHandler, false, false, ""}, // MEC only
	{0xA5, false, true, OpClass::NoHandler, OpClass::NoHandler, false, false, ""}, // MEC only
	{0xA6, false, true, OpClass::NoHandler, OpClass::NoHandler, false, false, ""}, // MEC only
	{0xA7, true, false, OpClass::NotUnderstood, OpClass::NotUnderstood, false, false, "resets the PFP's fetch state, then spins unless an internal flag is set"},
	{0xA8, true, false, OpClass::NotProbed, OpClass::NotProbed, false, false, "runs on stock (skips its body, as NOP); not probed"},
	{0xA9, true, true, OpClass::NotUnderstood, OpClass::NotUnderstood, false, false, "sets the address a later internal end-of-pipe write goes to"},
	{0xAA, false, true, OpClass::NoHandler, OpClass::NoHandler, false, false, ""}, // MEC only
	{0xAD, false, true, OpClass::NoHandler, OpClass::NoHandler, false, false, ""}, // MEC only
};
// clang-format on

constexpr std::array<Opcode, 256> MakeOpcodes() {
	std::array<Opcode, 256> t {};
	for (const OpcodeEntry& e: kOpcodeEntries) {
		t[e.op] = {e.gfx, e.mec, e.cls, e.other, e.form, e.acb, e.why};
	}
	return t;
}
constexpr std::array<Opcode, 256> kOpcodes = MakeOpcodes();

// libSceAgc's DMA_DATA of an ATOMIC_MEM's pre-op value (nativePm4.cpp DmaAtomicResult).
bool DmaAtomicResult(uint32_t control, uint32_t src_lo, uint32_t src_hi, uint32_t command) {
	const uint32_t src_sel = (control >> 29u) & 0x3u;
	const uint32_t dst_sel = (control >> 20u) & 0x3u;
	const bool     preop   = src_lo == 0x30148u || src_lo == 0x30150u || src_lo == 0x30158u || src_lo == 0x30174u || src_lo == 0x3017cu ||
	                   src_lo == 0x30184u;
	return preop && src_hi == 0 && src_sel == 0 && (dst_sel == 0 || dst_sel == 3) && (command & (3u << 26u)) == (1u << 26u);
}

bool Compare(uint64_t value, uint64_t ref, uint32_t function) {
	switch (function) {
		case 1: return value < ref;
		case 2: return value <= ref;
		case 3: return value == ref;
		case 4: return value != ref;
		case 5: return value >= ref;
		case 6: return value > ref;
		default: return false;
	}
}

constexpr uint64_t Addr(uint32_t lo, uint32_t hi) {
	return (static_cast<uint64_t>(hi) << 32u) | lo;
}

constexpr uint32_t Op(uint32_t h) {
	return (h >> 8u) & 0xffu;
}

constexpr uint32_t kPolicyTop = 4; // a top-level REWIND: the submission's fetch policy

// COND_INDIRECT_BUFFER's first body dword: a mode (bits 1:0) and compare function 0 (bits 10:8): the branch is always
// taken.
constexpr bool AlwaysBranch(const uint32_t* b) {
	return ((b[0] >> 8u) & 7u) == 0u && (b[0] & 3u) != 0u;
}

// Dword address -> index, open addressing: the scan notes every GPU write of a buffer here (Walker::Latest), a node
// allocation per write in a node-based map cost more than the rest of noting it.
class DwordIndex {
public:
	void Put(uint64_t key, uint32_t value) {
		Slot& s = Claim(key);
		s.value = value;
	}
	// True when the key was not there.
	bool Insert(uint64_t key) {
		const size_t before = m_count;
		(void)Claim(key);
		return m_count != before;
	}
	bool Get(uint64_t key, uint32_t* value) const {
		if (m_slots.empty()) {
			return false;
		}
		const Slot& s = m_slots[Find(key)];
		if (s.gen != m_gen) {
			return false;
		}
		*value = s.value;
		return true;
	}
	// Empty again without touching the slots: theirs of earlier generations read as free.
	void Clear() {
		m_count = 0;
		if (++m_gen == 0) {
			std::fill(m_slots.begin(), m_slots.end(), Slot {});
			m_gen = 1;
		}
	}

private:
	struct Slot {
		uint64_t key   = 0;
		uint32_t value = 0;
		uint32_t gen   = 0; // the slot is taken when this is m_gen
	};
	size_t Find(uint64_t key) const {
		const size_t mask = m_slots.size() - 1u;
		for (size_t i = static_cast<size_t>((key >> 2u) * 0x9e3779b97f4a7c15ull >> 40u) & mask;; i = (i + 1u) & mask) {
			if (m_slots[i].gen != m_gen || m_slots[i].key == key) {
				return i;
			}
		}
	}
	Slot& Claim(uint64_t key) {
		if (2u * (m_count + 1u) > m_slots.size()) {
			Grow();
		}
		Slot& s = m_slots[Find(key)];
		if (s.gen != m_gen) {
			s = {key, 0, m_gen};
			m_count++;
		}
		return s;
	}
	void Grow() {
		std::vector<Slot> old = std::move(m_slots);
		m_slots.assign(old.empty() ? 256u : old.size() * 2u, Slot {});
		for (const Slot& o: old) {
			if (o.gen == m_gen) {
				m_slots[Find(o.key)] = o;
			}
		}
	}
	std::vector<Slot> m_slots;
	size_t            m_count = 0;
	uint32_t          m_gen   = 1;
};

class Walker {
public:
	// A buffer's dwords: in place (Options::view) or a copy (Options::read).
	struct Words {
		std::vector<uint32_t> own;
		const uint32_t*       at = nullptr;
		size_t                n  = 0;
		Words() = default;
		explicit Words(std::vector<uint32_t> v): own(std::move(v)), at(own.data()), n(own.size()) {}
		Words(const uint32_t* p, size_t count): at(p), n(count) {}
		Words(Words&& o) noexcept: own(std::move(o.own)), at(own.empty() ? o.at : own.data()), n(o.n) {}
		Words& operator=(Words&& o) noexcept {
			own = std::move(o.own);
			at  = own.empty() ? o.at : own.data();
			n   = o.n;
			return *this;
		}
		Words(const Words&)            = delete;
		Words& operator=(const Words&) = delete;
		[[nodiscard]] size_t          size() const { return n; }
		[[nodiscard]] const uint32_t* data() const { return at; }
		const uint32_t&               operator[](size_t i) const { return at[i]; }
	};

	void Walk(uint64_t va, Words words) {
		Start(va, std::move(words));
		(void)Go();
	}

	// Walks on to the buffer's end (false), or to where Options::part takes what is planned so far (true): the plan is then
	// as a buffer's that ended there, and after NextPart the walk goes on. Only where the CP enters or leaves an IB or a
	// chain, outside a COND_EXEC's range, with something to run in the part and something left after it.
	bool Go() {
		while (!m_stack.empty()) {
			Step();
			if (std::exchange(m_edge, false) && m_opt.part && PlanOpen() && !m_cond_active && PartHolds() && m_opt.part()) {
				PlanFinish();
				return true;
			}
		}
		Finish();
		PlanFinish();
		return false;
	}
	// The plan of the next part, what the walk knows of the buffer kept (its writes, the slot, the IBs it is in).
	// The memory views are taken again: the title's memory may have changed under them since.
	void NextPart() {
		m_res.Clear();
		m_res.plan.built = true;
		m_nop_bodies.clear();
		m_edge = false;
		for (Frame& f: m_stack) {
			if (f.w.own.empty() && f.w.n != 0) {
				if (const uint32_t* at = m_opt.view ? m_opt.view(f.va, f.w.n) : nullptr; at != nullptr) {
					f.w.at = at;
				} else {
					PlanRefuse(Refuse::Form, f.va, kIndirectUnreadable);
				}
			}
		}
	}

	void Start(uint64_t va, Words words) { m_stack.push_back({va, std::move(words), 0, kPolicyTop, 0, true}); }

	// The whole buffer could not be read: the plan refuses it.
	void PlanUnreadable(uint64_t va) {
		if (m_plan != nullptr) {
			PlanRefuse(Refuse::Form, va, kIndirectUnreadable);
		}
	}

private:
	struct Frame {
		uint64_t              va;
		Words                 w;
		size_t                pos;
		uint32_t              policy; // CACHE_POLICY of the IB that brought the CP here (kPolicyTop at the top)
		uint32_t              depth;
		bool                  top;
		std::array<size_t, 4> last {}; // the frame's last packets, a ring
		uint32_t              nlast  = 0; // packets noted
		void                  Last(size_t p) { last[nlast++ & 3u] = p; }
		[[nodiscard]] size_t  LastAt(uint32_t back) const { return last[(nlast - 1u - back) & 3u]; } // 0: the newest
		bool                  begun  = false; // a packet other than a NOP seen at the top
	};
	struct Cell {
		uint64_t lo, hi;
		bool     known;
		uint32_t value; // when known: every dword of [lo, hi) holds it
		uint64_t data;  // not 0: a block, whose dwords the packet holds from here on
	};
	// A page's writes, newest first (PageLinks).
	struct PageLink {
		uint32_t cell; // in m_cells
		uint32_t next; // the one before it in m_page_links, or kNoLink
	};
	static constexpr uint32_t kNoLink    = ~0u;
	static constexpr uint64_t kPageBytes = 4096u;
	static constexpr uint64_t kPagedMax  = 65536u; // a longer write is in m_wide_cells

	void Add(uint64_t va, Form f, uint32_t op, uint64_t addr = 0, uint32_t detail = 0) {
		const bool title = !m_opt.hle || !m_opt.hle(va);
		m_res.findings.push_back({va, addr, detail, f, static_cast<uint8_t>(op), title});
		m_res.counts[f]++;
	}

	// The dwords at va: in place (Options::view), else copied into `tmp`. False when they could not all be read.
	bool Look(uint64_t va, uint64_t dwords, std::vector<uint32_t>* tmp, std::span<const uint32_t>* out) {
		if (const uint32_t* in_place = m_opt.view && dwords != 0 ? m_opt.view(va, dwords) : nullptr; in_place != nullptr) {
			*out = {in_place, static_cast<size_t>(dwords)};
			return true;
		}
		const bool ok = ReadWords(va, dwords, tmp);
		*out          = {tmp->data(), tmp->size()};
		return ok;
	}

	bool ReadWords(uint64_t va, uint64_t dwords, std::vector<uint32_t>* out) {
		out->assign(dwords, 0);
		if (dwords == 0) {
			return true;
		}
		if (!m_opt.read) {
			out->clear();
			return false;
		}
		const size_t got = m_opt.read(va, out->data(), dwords * 4u) / 4u;
		out->resize(got);
		return got == dwords;
	}

	// `data`: a block's dwords, where the packet holds them.
	void Write(uint64_t lo, uint64_t bytes, bool known, uint32_t value, uint64_t data = 0) {
		if (bytes == 0) {
			return;
		}
		m_res.gpu_writes.push_back({lo, lo + bytes, m_packet_va, data != 0});
		const auto idx = static_cast<uint32_t>(m_cells.size());
		m_cells.push_back({lo, lo + bytes, known, value, data});
		// Latest's index: a write of one or two whole dwords by its dwords, a longer one by its pages, and the longest
		// (fills and copies, few) in m_wide_cells.
		if ((lo & 3u) == 0 && (bytes == 4u || bytes == 8u)) {
			for (uint64_t a = lo; a < lo + bytes; a += 4u) {
				m_cell_at.Put(a, idx);
			}
		} else if (bytes <= kPagedMax) {
			for (uint64_t page = lo & ~(kPageBytes - 1u); page < lo + bytes; page += kPageBytes) {
				uint32_t before = kNoLink;
				(void)m_page_at.Get(page, &before);
				m_page_at.Put(page, static_cast<uint32_t>(m_page_links.size()));
				m_page_links.push_back({idx, before});
			}
		} else {
			m_wide_cells.push_back(idx);
		}
	}
	// `at`: where the packet holds v.
	void WriteDwords(uint64_t lo, const uint32_t* v, uint32_t n, bool one_addr, uint64_t at = 0) {
		if (one_addr) {
			Write(lo, 4, n != 0, n != 0 ? v[n - 1] : 0);
			return;
		}
		if (n > 2u && at != 0) {
			Write(lo, 4ull * n, true, 0, at);
			return;
		}
		for (uint32_t i = 0; i < n; i++) {
			Write(lo + 4ull * i, 4, true, v[i]);
		}
	}

	// The value the GPU left in the dword at a, as the walk saw it so far: 0 none, 1 unknown, 2 known.
	// The newest write touching the dword decides: a dword or two written whole by their dwords (m_cell_at), the
	// others (its page's in m_page_links, and m_wide_cells) walked newest first down to that one.
	int Latest(uint64_t a, uint32_t* value) const {
		int64_t newest = -1;
		if (uint32_t at = 0; m_cell_at.Get(a, &at)) {
			newest = at;
		}
		const auto touches = [&](uint32_t i) { return a < m_cells[i].hi && a + 4 > m_cells[i].lo; };
		for (auto it = m_wide_cells.rbegin(); it != m_wide_cells.rend() && static_cast<int64_t>(*it) > newest; ++it) {
			if (touches(*it)) {
				newest = *it;
				break;
			}
		}
		uint32_t link = kNoLink;
		(void)m_page_at.Get(a & ~(kPageBytes - 1u), &link);
		for (; link != kNoLink && static_cast<int64_t>(m_page_links[link].cell) > newest; link = m_page_links[link].next) {
			if (touches(m_page_links[link].cell)) {
				newest = m_page_links[link].cell;
				break;
			}
		}
		if (newest < 0) {
			return 0;
		}
		const Cell& c = m_cells[static_cast<size_t>(newest)];
		if (a < c.lo || a + 4 > c.hi) {
			return 1; // partly covered
		}
		if (c.data != 0) {
			return ((a - c.lo) & 3u) == 0 && ReadDword(c.data + (a - c.lo), value) ? 2 : 1;
		}
		*value = c.value;
		return c.known ? 2 : 1;
	}
	bool ReadDword(uint64_t va, uint32_t* value) const {
		if (const uint32_t* in_place = m_opt.view ? m_opt.view(va, 1) : nullptr; in_place != nullptr) {
			*value = *in_place;
			return true;
		}
		return m_opt.read && m_opt.read(va, value, 4) == 4u;
	}

	Form WaitWriter(uint64_t addr, bool wide, uint32_t function, uint64_t ref, uint64_t mask) const {
		uint32_t lo_v = 0, hi_v = 0;
		const int lo = Latest(addr, &lo_v);
		const int hi = wide ? Latest(addr + 4, &hi_v) : 2;
		if (lo == 0 && (!wide || hi == 0)) {
			const bool elsewhere = m_opt.gpu_elsewhere && (m_opt.gpu_elsewhere(addr) || (wide && m_opt.gpu_elsewhere(addr + 4)));
			return elsewhere ? kWaitGpuOther : kWaitCpu;
		}
		if (lo != 2 || hi != 2) {
			return kWaitGpuUnproven;
		}
		const uint64_t value = wide ? Addr(lo_v, hi_v) : lo_v;
		return Compare(value & mask, ref, function) ? kWaitGpuSame : kWaitGpuUnproven;
	}

	// The SDK barrier around the wait at f.w[p]: NOP holding the label, a confirmed zero write, RELEASE_MEM of 1 at end of
	// pipe, the 0x342 begin tag, WAIT_REG_MEM == 1, the 0x342 end tag, back to back in one buffer.
	bool SdkBarrier(const Frame& f, size_t p) const {
		const auto& w = f.w;
		if (f.nlast < 4 || p + 7 > w.size() || w[p] != 0xc0053c00u) {
			return false;
		}
		const uint32_t ctl   = w[p + 1];
		const uint64_t label = Addr(w[p + 2], w[p + 3]);
		if ((ctl & 7u) != 3u || ((ctl >> 4u) & 3u) != 1u || ((ctl >> 6u) & 3u) != 0u || w[p + 4] != 1u || w[p + 5] != 0xffffffffu ||
		    (label & 3u) != 0u) {
			return false;
		}
		// The end tag right after (as written or its compute-buffer stand-in, as all tags here).
		const size_t e = p + 7;
		if (e + 3 > w.size() || ((w[e] >> 16u) & 0x3fffu) != 1u || !Tag(w[e], w.data() + e + 1, 2) || w[e + 2] != 0xc8000000u) {
			return false;
		}
		const size_t tag = f.LastAt(0), rel = f.LastAt(1), zero = f.LastAt(2), nop = f.LastAt(3);
		// The begin tag: 0x342 = 0xc801xxxx (and maybe 0x343).
		if (!Tag(w[tag], w.data() + tag + 1, w.size() - tag - 1) || (w[tag + 2] >> 16u) != 0xc801u) {
			return false;
		}
		// RELEASE_MEM: 32-bit data 1 to the label, no interrupt.
		if (w[rel] != 0xc0064900u || ((w[rel + 2] >> 29u) & 7u) != 1u || ((w[rel + 2] >> 24u) & 7u) != 0u ||
		    Addr(w[rel + 3], w[rel + 4]) != label || w[rel + 5] != 1u) {
			return false;
		}
		// The zero: WRITE_DATA with WR_CONFIRM to memory, or DMA_DATA of immediate 0 with CP_SYNC, 4 bytes.
		bool zeroed = false;
		if (w[zero] == 0xc0033700u) {
			const uint32_t c   = w[zero + 1];
			const uint32_t dst = (c >> 8u) & 0xfu;
			zeroed = (dst == 1u || dst == 2u || dst == 5u) && ((c >> 20u) & 1u) != 0 && Addr(w[zero + 2], w[zero + 3]) == label &&
			         w[zero + 4] == 0u;
		} else if (w[zero] == 0xc0055000u) {
			const uint32_t c = w[zero + 1];
			zeroed = (c >> 31u) != 0 && ((c >> 29u) & 3u) == 2u && (((c >> 20u) & 3u) == 0u || ((c >> 20u) & 3u) == 3u) && w[zero + 2] == 0u &&
			         Addr(w[zero + 4], w[zero + 5]) == label && (w[zero + 6] & (3u << 26u)) == 0u && (w[zero + 6] & 0x3ffffffu) == 4u;
		}
		if (!zeroed) {
			return false;
		}
		// The NOP holding the label in its body.
		if (Op(w[nop]) != kNop || (w[nop] >> 30u) != 3u) {
			return false;
		}
		const uint64_t nop_va  = f.va + 4ull * nop;
		const uint64_t nop_len = ((w[nop] >> 16u) & 0x3fffu) + 2u;
		return label >= nop_va + 4u && label + 4u <= nop_va + 4u * nop_len;
	}

	void Wait(const Frame& f, size_t p, uint64_t va, const uint32_t* b, bool wide) {
		const uint32_t ctl      = b[0];
		const uint32_t function = ctl & 7u;
		const uint32_t space    = (ctl >> 4u) & 3u;
		const uint32_t policy   = (ctl >> 25u) & 3u;
		const uint64_t addr     = Addr(b[1], b[2]) & ~3ull;
		if (function == 0u) {
			return; // ALWAYS: no wait
		}
		if (space == 0u) {
			Add(va, kRegisterSource, wide ? kWaitRegMem64 : kWaitRegMem, b[1], ctl);
			return;
		}
		const uint64_t ref  = wide ? Addr(b[3], b[4]) : b[3];
		const uint64_t mask = wide ? Addr(b[5], b[6]) : b[4];
		if (policy >= 2u) {
			Add(va, kWaitBypass, wide ? kWaitRegMem64 : kWaitRegMem, addr, ctl);
			if (m_plan != nullptr) {
				// The plan places a BYPASS wait by its writer as well: the policy does not say who releases it.
				m_wait_writer = function == 7u ? kWaitCpu : WaitWriter(addr, wide, function, ref, mask);
			}
			return;
		}
		if (!wide && SdkBarrier(f, p)) {
			Add(va, kSdkBarrier, kWaitRegMem, addr, ctl);
			return;
		}
		Add(va, function == 7u ? kWaitCpu : WaitWriter(addr, wide, function, ref, mask), wide ? kWaitRegMem64 : kWaitRegMem, addr, ctl);
	}

	void Uconfig(uint64_t va, uint32_t op, uint32_t reg0, uint32_t count) {
		bool off = false, marker = false;
		for (uint32_t i = 0; i < count; i++) {
			const uint32_t reg = reg0 + i;
			if (UconfigMarker(reg)) {
				marker = true;
			} else if (!Allowed(reg)) {
				off = true;
			}
		}
		if (off) {
			Add(va, kUconfigOff, op, 0, reg0);
		}
		if (marker) {
			Add(va, Acb() ? kUconfigMarkerAcb : kUconfigMarker, op, 0, reg0);
		}
	}

	bool Acb() const { return m_opt.ring == Ring::Acb; }
	bool Allowed(uint32_t reg) const {
		if (Acb()) {
			return reg == 0x380u || reg == 0x381u; // TA_CS_BC_BASE_ADDR(_HI): probe uconfig-w ran them on a compute ring
		}
		return m_opt.uconfig_allowed ? m_opt.uconfig_allowed(reg) : DefaultUconfigAllowed(reg);
	}

	void Table(uint64_t va, uint32_t op, const uint32_t* b, uint32_t n) {
		if (op != kSetUcRegIndirect || n < 4) {
			return; // 0x9F and 0x63 load context and SH registers only: no difference on stock (regindex)
		}
		const uint64_t addr  = Addr(b[0] & 0xfffffffcu, b[1]);
		const uint32_t pairs = b[3] & 0x3fffu;
		if (addr == 0 || pairs == 0) {
			return;
		}
		std::span<const uint32_t> t;
		if (bool readable = true; !TableWords(b, n, &t, &readable)) {
			Add(va, kTableUnreadable, op, addr, pairs);
			return;
		}
		bool off = false, marker = false;
		uint32_t first_off = 0;
		for (size_t i = 0; i + 1 < t.size(); i += 2) {
			if (t[i] == 0xffffffffu) {
				continue;
			}
			const uint32_t reg = t[i] & 0xffffu;
			if (UconfigMarker(reg)) {
				marker = true;
			} else if (!Allowed(reg)) {
				if (!off) {
					first_off = reg;
				}
				off = true;
			} else if (m_plan != nullptr) {
				m_plan->uconfig.push_back({reg, t[i + 1]});
			}
		}
		if (off) {
			Add(va, kTableUconfigOff, op, addr, first_off);
		}
		if (marker && Acb()) {
			Add(va, kUconfigMarkerAcb, op, addr, kMarkerReg);
		}
	}

	// An IB or chain target (t: address lo, hi, control) entered at `depth`. Returns the frame to enter, if any.
	bool Target(uint64_t va, uint32_t op, const uint32_t* t, uint32_t depth, Frame* out) {
		const uint32_t ctl  = t[2];
		const uint64_t addr = Addr(t[0], t[1]) & ~3ull;
		const uint32_t size = ctl & 0xfffffu;
		if (Acb()) {
			Add(va, kIndirectAcb, op, addr, ctl);
		} else if (((ctl >> 24u) & 0xfu) != 0u) {
			Add(va, kIndirectTitleForm, op, addr, ctl);
		}
		if (!m_follow || size == 0 || addr == 0) {
			return false;
		}
		if (depth > m_opt.max_depth || m_res.dwords + size > m_opt.max_dwords) {
			Add(va, kIndirectUnreadable, op, addr, ctl);
			return false;
		}
		if (m_plan != nullptr) {
			// The plan lays out what the CP runs: an IB called twice runs twice. A chain back into a buffer the chain went
			// through never ends.
			const bool chain = depth == m_stack.back().depth; // a chain or a branch: the CP does not come back
			if (chain && !m_chained.Insert(addr)) {
				PlanRefuse(Refuse::ChainLoop, va);
				return false;
			}
			(void)m_entered.Insert(addr);
		} else if (!m_entered.Insert(addr)) {
			return false; // walked already (the same IB called twice)
		}
		Words w;
		if (const uint32_t* in_place = m_opt.view ? m_opt.view(addr, size) : nullptr; in_place != nullptr) {
			w = Words(in_place, size);
		} else {
			std::vector<uint32_t> copy;
			if (!ReadWords(addr, size, &copy)) {
				Add(va, kIndirectUnreadable, op, addr, ctl);
			}
			w = Words(std::move(copy));
		}
		m_res.targets++;
		*out = Frame {addr, std::move(w), 0, (ctl >> 28u) & 3u, depth, false};
		return true;
	}

	void PushPop(uint64_t va, uint32_t cmd) {
		if (cmd == 1u) {
			if (m_push) {
				Add(m_push_va, kClearStatePushPop, kClearState, 0, 1); // nested
				m_push_nested = true;
			}
			m_push    = true;
			m_push_va = va;
		} else if (cmd == 2u) {
			if (!m_push || m_push_nested) {
				Add(va, kClearStatePushPop, kClearState, 0, 2); // a pop of a push made before the buffer, or nested
			}
			m_push        = false;
			m_push_nested = false;
		}
	}

	void Finish() {
		if (m_push) {
			Add(m_push_va, kClearStatePushPop, kClearState, 0, 1); // a push the buffer leaves open
		}
	}

	// Most of a buffer is register writes of which the copy keeps nothing: the packets go a batch at a time, their headers
	// read first (and what the tables and IBs among them name brought into the cache meanwhile: each lies elsewhere in
	// the title's memory, just written by another core), then each of those only extends the run the CP executes as
	// written, and the others are walked one by one.
	void Step() {
		if (m_cond_active) {
			CondDue();
		}
		const size_t at = m_stack.size() - 1u;
		{
			const Frame& f = m_stack[at];
			if (f.pos >= f.w.size()) {
				m_stack.pop_back();
				m_edge = true;
				return;
			}
		}
		struct Header {
			uint32_t        pos, len, op;
			const uint32_t* table; // a register table in place, all of it (0x9F, 0x63)
			bool            plain; // packets in a row that run as written and leave nothing to note (Plain): len is all of theirs
		};
		std::array<Header, 32> batch;
		size_t                 count = 0;
		const uint32_t* const  w     = m_stack[at].w.data();
		const size_t           size  = m_stack[at].w.size();
		size_t                 end   = m_stack[at].pos;
		const bool             batched = !m_opt.one_by_one && m_plan != nullptr && PlanOpen() && !m_cond_active && m_opt.keep_ctx != nullptr && m_opt.keep_sh != nullptr &&
		                   (m_opt.stop_va == 0 || m_opt.stop_va < m_stack[at].va || m_opt.stop_va >= m_stack[at].va + 4ull * size);
		while (batched && count < batch.size() && end < size) {
			const uint32_t h = w[end];
			if ((h >> 30u) != 3u || (h & 0x3fffff00u) == 0x3fff1000u) {
				break; // a filler dword, or not a type-3 packet: one by one
			}
			const uint32_t len = ((h >> 16u) & 0x3fffu) + 2u;
			if (end + len > size) {
				break;
			}
			const uint32_t op = Op(h);
			if (Plain(op, w + end + 1u, len - 1u)) {
				if (count != 0 && batch[count - 1u].plain) {
					batch[count - 1u].len += len;
				} else {
					batch[count++] = {static_cast<uint32_t>(end), len, op, nullptr, true};
				}
				end += len;
				continue;
			}
			batch[count++] = {static_cast<uint32_t>(end), len, op, nullptr, false};
			end += len;
			if (op == kCondExec) {
				break; // the packets of its range are walked one by one
			}
			if (op == kIndirectBuffer || op == kSetCtxRegIndirect || op == kSetShRegIndirect || op == kSetUcRegIndirect) {
				batch[count - 1u].table = Fetch(op, w + (end - len), len);
				if (op == kIndirectBuffer) {
					break; // the walk goes into its target
				}
			}
		}
		if (count == 0) {
			Single(m_stack[at]);
			return;
		}
		size_t run = 0, run_end = 0; // [run, run_end): packets not placed yet, as written (empty: run == run_end)
		for (size_t i = 0; i < count; i++) {
			const Header&         k = batch[i];
			const uint32_t* const b = w + k.pos + 1u;
			Frame&                f = m_stack[at];
			if (k.plain && !PlanOpen()) {
				f.begun = true;
				f.Last(k.pos);
				m_res.dwords += k.len;
				continue;
			}
			if (k.plain || (PlanOpen() && !m_cond_active && RunsAsWritten(k.op, w[k.pos], b, k.len - 1u, k.table))) {
				if (run == run_end) {
					run = k.pos;
				}
				run_end = k.pos + k.len;
				f.begun = true;
				f.Last(k.pos);
				m_res.dwords += k.len;
				continue;
			}
			if (run != run_end) {
				Segment(f.va + 4ull * run, static_cast<uint32_t>(run_end - run));
				Attach(&m_run_regs, false);
				run = run_end = 0;
			}
			f.pos = k.pos;
			Single(f);
			if (m_stack.size() != at + 1u || m_stack[at].pos != k.pos + k.len) {
				return; // the walk went into an IB, or the frame ended
			}
		}
		if (run != run_end) {
			Segment(m_stack[at].va + 4ull * run, static_cast<uint32_t>(run_end - run));
			Attach(&m_run_regs, false);
		}
		m_stack[at].pos = end;
	}

	// Most packets: register writes of which the copy keeps nothing, draws and dispatches.
	bool Plain(uint32_t op, const uint32_t* b, uint32_t n) const {
		switch (op) {
			case kSetShReg: return !AnyKept(false, b[0] & 0xffffu, n - 1u);
			case kSetContextReg: return !Acb() && !AnyKept(true, b[0] & 0xffffu, n - 1u);
			case kDispatchDirect:
			case kDispatchIndirect: return !Acb() || (b[n - 1u] & kDispatchTunnel) == 0u;
			case kDrawIndirect:
			case kDrawIndexIndirect:
			case kDrawIndex2:
			case kDrawIndexAuto: return !Acb();
			case kAcquireMem: return true;
			default: return false;
		}
	}

	// Whether the packet runs as written whatever it holds but for what is looked at here, so that the walk has nothing
	// more to ask of it: register writes, tables of plain pairs and the draw state. What the copy
	// keeps of it goes into m_run_regs. `table`: Step's. The same answers as Packet and PlanPacket give one by one.
	bool RunsAsWritten(uint32_t op, uint32_t h, const uint32_t* b, uint32_t n, const uint32_t* table) {
		if (op == kSetShReg) {
			KeepSet(false, b, n, &m_run_regs);
			return true;
		}
		if (Acb()) {
			return false;
		}
		switch (op) {
			case kSetContextReg: KeepSet(true, b, n, &m_run_regs); return true;
			case kEventWrite: return ((b[0] >> 8u) & 0xfu) != 6u;
			case kNumInstances:
			case kIndexBase:
			case kIndexBufferSize:
			case kSetBase:
				Draw(h, op, b, n);
				KeepDraw(h, op, b, n, &m_run_regs);
				return true;
			case kSetCtxRegIndirect:
			case kSetShRegIndirect: {
				if (table == nullptr || b[2] != 0x80000000u || (b[0] & 3u) != 0) {
					return false;
				}
				const bool     ctx   = op == kSetCtxRegIndirect;
				const auto&    keep  = (*m_keep_one)[ctx ? 0 : 1];
				const uint32_t dw    = 2u * (b[3] & 0x3fffu);
				uint32_t       high  = 0;
				uint32_t       found = 0;
				for (uint32_t i = 0; i < dw; i += 2) {
					high |= table[i];
					found |= keep[std::min(table[i] & 0xffffu, 1024u)];
				}
				if ((high & 0x70000000u) != 0 || (found & kNopOffset) != 0) {
					return false; // not all of it PlainPair
				}
				for (uint32_t i = 0; found != 0 && i < dw; i += 2) {
					if (const uint32_t reg = table[i] & 0xffffu; keep[std::min(reg, 1024u)] != 0) {
						m_run_regs.push_back({0, reg, table[i + 1], ctx ? PlanReg::kContext : PlanReg::kSh});
					}
				}
				return true;
			}
			default: return false;
		}
	}

	// The first lines of what a table or IB packet names, into the cache. Returns where it is when all of it is in place.
	const uint32_t* Fetch(uint32_t op, const uint32_t* packet, uint32_t len) const {
		if (!m_opt.view || len < (op == kIndirectBuffer ? 4u : 5u)) {
			return nullptr;
		}
		const uint64_t addr   = Addr(packet[1] & 0xfffffffcu, packet[2]);
		const uint64_t dwords = op == kIndirectBuffer ? packet[3] & 0xfffffu : 2ull * (packet[4] & 0x3fffu);
		if (addr == 0 || dwords == 0) {
			return nullptr;
		}
		const uint32_t* t = m_opt.view(addr, dwords);
		for (uint64_t i = 0; t != nullptr && i < std::min<uint64_t>(dwords, 64u); i += 16u) {
			__builtin_prefetch(t + i);
		}
		return t;
	}

	// One packet at the frame's position.
	void Single(Frame& f) {
		const size_t   p  = f.pos;
		const uint64_t va = f.va + 4ull * p;
		m_packet_va       = va;
		const uint32_t h  = f.w[p];
		const uint32_t type = h >> 30u;
		if (type == 2u) { // filler
			PlanAsIs(va, 1);
			f.pos++;
			m_res.dwords++;
			return;
		}
		if (type != 3u) {
			Add(va, kNotType3, 0, 0, h);
			PlanRefuse(Refuse::Form, va, kNotType3);
			const size_t len = type == 0u ? ((h >> 16u) & 0x3fffu) + 2u : 1u;
			f.pos += len;
			m_res.dwords += len;
			return;
		}
		if ((h & 0x3fffff00u) == 0x3fff1000u) { // the one-dword NOP
			PlanAsIs(va, 1);
			f.pos++;
			m_res.dwords++;
			return;
		}
		const uint32_t op  = Op(h);
		const size_t   len = ((h >> 16u) & 0x3fffu) + 2u;
		if (p + len > f.w.size()) {
			Add(va, kPacketTruncated, op, 0, static_cast<uint32_t>(len));
			PlanRefuse(Refuse::Form, va, kPacketTruncated);
			m_res.dwords += f.w.size() - p;
			f.pos = f.w.size();
			return;
		}
		m_res.dwords += len;
		const uint32_t* b = f.w.data() + p + 1;
		const uint32_t  n = static_cast<uint32_t>(len - 1);
		const bool      first = f.top && !f.begun && op != kNop;
		if (op != kNop) {
			f.begun = true;
		}
		std::vector<Frame> enter; // frames to walk next, in order
		bool               chain = false; // the frame ends here
		const size_t       found = m_res.findings.size();
		m_wait_writer            = kFormCount;
		const size_t       uc_at = m_plan != nullptr ? m_plan->uconfig.size() : 0u; // a 0x64 table's go in from Packet
		Packet(f, p, va, op, b, n, first, &enter, &chain);
		if (m_plan != nullptr) {
			PlanPacket(f, p, va, h, op, b, n, found, uc_at);
		}
		// Remember the packet for the barrier match, then move on (Packet does not touch the stack).
		f.Last(p);
		f.pos = p + len;
		m_edge = m_edge || chain || !enter.empty();
		if (chain) {
			m_stack.pop_back();
		}
		for (auto it = enter.rbegin(); it != enter.rend(); ++it) {
			m_stack.push_back(std::move(*it));
		}
	}

	void Packet(Frame& f, size_t p, uint64_t va, uint32_t op, const uint32_t* b, uint32_t n, bool first, std::vector<Frame>* enter,
	            bool* chain) {
		const Opcode& code = kOpcodes[op];
		if (code.cls != OpClass::Known) [[unlikely]] { // the Known ones have no forms of the table's
			if (code.cls == OpClass::NoHandler) {
				Add(va, kUnknownOpcode, op, 0, n >= 1 ? b[0] : 0);
				return;
			}
			if (const OpClass c = PacketClass(op, b, n); Banned(c)) {
				Add(va, ClassForm(c), op, 0, n >= 1 ? b[0] : 0);
				return;
			}
		}
		if (Acb() && !code.acb) { // graphics-only (GraphicsOnly)
			Add(va, kGraphicsOnAcb, op, 0, n >= 1 ? b[0] : 0);
			return;
		}
		switch (op) {
			case kMemSemaphoreOp: Add(va, kMemSemaphore, op); break;
			case kDrawIdxMultiInst: Add(va, kMultiInst, op); break;
			case kGetLodStats: Add(va, kLodStats, op); break;
			case kOp6bCode: Add(va, kOp6b, op, 0, n >= 1 ? b[0] : 0); break;
			case kDrawIndirectMulti:
			case kDrawIdxIndMulti: Add(va, kMultiIndirect, op); break;
			case kSetConfigReg: Add(va, kSetConfig, op, 0, n >= 1 ? (b[0] & 0xffffu) : 0); break;
			case kContextControlOp:
			case kLoadUconfigReg:
			case kLoadShReg:
			case kLoadContextReg: Add(va, kContextControl, op, 0, n >= 2 ? b[1] : 0); break;
			case kClearState:
				if (n >= 1 && (b[0] & 0xfu) != 0u) {
					PushPop(va, b[0] & 0xfu);
				}
				break;
			case kWaitRegMem:
				if (n >= 6) {
					Wait(f, p, va, b, false);
				} else {
					Add(va, kPacketTruncated, op);
				}
				break;
			case kWaitRegMem64:
				if (n >= 7) {
					Wait(f, p, va, b, true);
				} else {
					Add(va, kPacketTruncated, op);
				}
				break;
			case kRewindOp:
				if (n >= 1) {
					const bool lru = f.policy <= 1u || f.policy == kPolicyTop;
					Add(va, lru ? kRewind : kRewindBypass, op, va + 4u, b[0] >> 31u);
					if ((b[0] >> 31u) == 0u) {
						*chain = true; // the CP waits here; what follows is not written yet
					}
				}
				break;
			case kCopyData:
				if (n >= 1) {
					const uint32_t src = b[0] & 0xfu;
					const uint32_t dst = (b[0] >> 8u) & 0xfu;
					if (src == 0u || src == 4u) {
						Add(va, kRegisterSource, op, n >= 3 ? Addr(b[1], b[2]) : 0, b[0]);
					}
					if (src == 9u) {
						Add(va, kClockRead, op, 0, first ? 1u : 0u);
					}
					if (dst == 0u || dst == 4u) {
						Add(va, kRegisterDest, op, n >= 5 ? Addr(b[3], b[4]) : 0, b[0]);
					} else if ((dst == 1u || dst == 2u || dst == 5u) && n >= 5) {
						const bool wide = ((b[0] >> 16u) & 1u) != 0;
						if (src == 5u) {
							WriteDwords(Addr(b[3], b[4]) & ~3ull, b + 1, wide ? 2u : 1u, false);
						} else {
							Write(Addr(b[3], b[4]) & ~3ull, wide ? 8u : 4u, false, 0);
						}
					}
				}
				break;
			case kWriteData:
				if (n >= 3) {
					const uint32_t dst = (b[0] >> 8u) & 0xfu;
					const uint32_t cnt = n - 3u;
					if (dst == 1u || dst == 2u || dst == 5u) {
						WriteDwords(Addr(b[1], b[2]) & ~3ull, b + 3, cnt, ((b[0] >> 16u) & 1u) != 0, va + 16u);
					} else if (dst == 0u) {
						// A register write (probe regforms ran one in each space on the gfx ring; the forwarder refuses it on MEC).
						const uint32_t reg  = b[1];
						const uint32_t span = ((b[0] >> 16u) & 1u) != 0 ? 1u : std::max(cnt, 1u);
						const bool     cx   = reg >= 0xa000u && reg + span <= 0xb000u;
						const bool     sh   = reg >= 0x2c00u && reg + span <= 0x3000u;
						const bool     uc   = reg >= 0xc000u && reg + span <= 0x10000u;
						bool           bad  = b[2] != 0u || !(cx || sh || uc) || (Acb() && !uc);
						bool           tag  = false;
						if (!bad && uc) {
							for (uint32_t i = 0; i < span; i++) {
								const uint32_t r = reg - 0xc000u + i;
								if (UconfigMarker(r)) {
									tag = true;
								} else if (Acb() || !Allowed(r)) {
									bad = true;
								}
							}
						}
						if (tag) {
							Add(va, Acb() ? kUconfigMarkerAcb : kUconfigMarker, op, 0, reg);
						}
						if (bad) {
							Add(va, kRegisterWrite, op, 0, reg);
						}
					}
				}
				break;
			case kReleaseMem:
				if (n >= 2) {
					const uint32_t index    = (b[0] >> 8u) & 0xfu;
					const uint32_t data_sel = (b[1] >> 29u) & 7u;
					const uint32_t int_sel  = (b[1] >> 24u) & 7u;
					if (!Acb() && index == 6u && data_sel != 1u && data_sel != 2u && data_sel != 5u) {
						Add(va, kEventIndex6, op, 0, b[1]);
					}
					if (data_sel == 3u) {
						Add(va, kClockRead, op, 0, first ? 1u : 0u);
					}
					if (int_sel != 0u) {
						Add(va, kIntRelease, op, n >= 4 ? Addr(b[2], b[3]) : 0, b[1]);
					}
					if (data_sel != 0u && n >= 6) {
						const uint64_t a = Addr(b[2], b[3]) & ~3ull;
						if (data_sel == 1u) {
							WriteDwords(a, b + 4, 1, false);
						} else if (data_sel == 2u) {
							WriteDwords(a, b + 4, 2, false);
						} else {
							Write(a, 8, false, 0);
						}
					}
				}
				break;
			case kEventWrite:
				if (!Acb() && n >= 1 && ((b[0] >> 8u) & 0xfu) == 6u) {
					Add(va, kEventIndex6, op, 0, b[0]);
				}
				break;
			case kDmaData:
				if (n >= 6) {
					const uint32_t cmd = b[5];
					if ((cmd & (3u << 26u)) != 0u) {
						if (DmaAtomicResult(b[0], b[1], b[2], cmd)) {
							if (Acb()) {
								Add(va, kDmaPreopAcb, op, Addr(b[3], b[4]), b[1]);
							}
						} else {
							Add(va, kDmaRegister, op, Addr(b[3], b[4]), cmd);
						}
					}
					const uint32_t dst = (b[0] >> 20u) & 3u;
					if ((dst == 0u || dst == 3u) && (cmd & (1u << 27u)) == 0u) {
						const uint64_t a     = Addr(b[3], b[4]) & ~3ull;
						const uint32_t bytes = cmd & 0x3ffffffu;
						const bool     imm   = ((b[0] >> 29u) & 3u) == 2u;
						Write(a, bytes, imm, imm ? b[1] : 0);
					}
				}
				break;
			case kAtomicMem:
				if (n >= 3) {
					Write(Addr(b[1], b[2]) & ~7ull, 8, false, 0);
				}
				break;
			case kDmaFillMulti: { // CONTROL, STRIDE, COUNT, DST_LO, DST_HI, COMMAND: zeros (SRC_SEL DATA, source 0), PacketClass
				const uint64_t dst    = Addr(b[3], b[4]);
				const uint64_t bytes  = b[5] & 0x3ffffffu;
				const uint64_t stride = b[1];
				const bool     whole  = (dst & 3u) == 0 && (bytes & 3u) == 0;
				if (b[2] <= 64u) {
					for (uint32_t i = 0; i < b[2]; i++) {
						Write(dst + stride * i, bytes, whole, 0);
					}
				} else { // one write over all of it, its words not known
					Write(dst, stride * (b[2] - 1u) + bytes, false, 0);
				}
				break;
			}
			case kCondWrite:
				if (n >= 7) {
					Write(Addr(b[5], b[6]) & ~3ull, 4, false, 0);
				}
				break;
			case kSetUconfigReg:
			case kSetUconfigRegIdx:
				if (n >= 2) {
					Uconfig(va, op, b[0] & 0xffffu, n - 1u);
				}
				break;
			case kSetCtxRegIndirect:
			case kSetShRegIndirect:
			case kSetUcRegIndirect: Table(va, op, b, n); break;
			case kNop:
				if (TagStandIn(f.w[p], b, n) || TagPayloadStandIn(f.w[p], b, n)) {
					Add(va, kTagStandIn, op);
				}
				break;
			case kDispatchDirect:
			case kDispatchIndirect:
				if (Acb() && n >= 1 && (b[n - 1] & kDispatchTunnel) != 0u) {
					Add(va, kDispatchTunnelAcb, op, 0, b[n - 1]);
				}
				break;
			case kIndirectBuffer: {
				if (n == 3u) {
					// A chain replaces the buffer (same level); an IB is a call.
					*chain = ((b[2] >> 20u) & 1u) != 0;
					Frame t;
					if (Target(va, op, b, *chain ? f.depth : f.depth + 1, &t)) {
						enter->push_back(std::move(t));
					}
				} else if (n == 13u && m_plan != nullptr && AlwaysBranch(b)) {
					// The plan follows what the CP runs: an always-taken branch is a jump to its then target.
					*chain = true;
					Frame t;
					if (Target(va, op, b + 7, f.depth, &t)) {
						enter->push_back(std::move(t));
					}
				} else if (n == 13u) {
					// COND_INDIRECT_BUFFER: a conditional chain without return, then and else. Walk both, and on.
					for (const uint32_t* t: {b + 7, b + 10}) {
						Frame g;
						if (Target(va, op, t, f.depth, &g)) {
							enter->push_back(std::move(g));
						}
					}
				} else {
					Add(va, kIndirectUnreadable, op, 0, n);
				}
				break;
			}
			default: break;
		}
	}

	// Go: an item of the plan runs something, and a buffer the walk is in has packets left. Not behind a gate: what is
	// held on the CPU is checked again as the gate opens, with all that follows it in the buffer.
	bool PartHolds() const {
		return !m_gated && std::any_of(m_stack.begin(), m_stack.end(), [](const Frame& f) { return f.pos < f.w.size(); }) &&
		       std::any_of(m_plan->items.rbegin(), m_plan->items.rend(),
		                   [](const PlanItem& i) { return i.kind != Item::Call && i.kind != Item::Chain; });
	}

	// ---- The plan (Options::plan) ----

	// What the plan does with one packet, weakest first: the strongest of its forms wins.
	enum class Act : uint8_t { AsIs, After, Cut, Drop, Gate, Refuse };
	struct Action {
		Act      act  = Act::AsIs;
		Item     kind = Item::Segment;
		Form     form = kFormCount; // Act::Refuse
		PlanItem item;              // the cut (va, packet_dw and op filled in by PlanPacket)
		// In a COND_EXEC's range: where its writes end in m_cond_regs, and its wait.
		size_t                  regs_end = 0;
		std::optional<PlanWait> wait     = std::nullopt;
	};
	// The range of a COND_EXEC, in walk order. One holds the ranges that begin in it.
	struct CondRange {
		uint64_t va = 0, end = 0;             // the COND_EXEC, the range's end
		uint64_t frame_va = 0, frame_end = 0; // the buffer it is in
		size_t   depth = 0;                   // the walk's stack there: what IBs called from the range hold lies deeper
		size_t   first = 0, last = 0;         // its packets in m_cond
		bool     slot  = false;               // the push/pop slot before it
	};
public:
	// What a walk keeps of its storage for the next one (as BufferResult::Clear).
	struct Scratch {
		std::vector<Frame>           stack;
		std::vector<Cell>            cells;
		DwordIndex                   cell_at;    // Latest: a dword's newest whole one- or two-dword write
		std::vector<uint32_t>        wide_cells; // ... the longest writes, in order
		DwordIndex                   page_at;    // ... and a page's newest other write, in page_links
		std::vector<PageLink>        page_links;
		DwordIndex                   entered;
		DwordIndex                   chained;
		std::vector<Action>          cond;
		std::vector<CondRange>       cond_ranges;
		std::vector<size_t>          cond_open;
		std::vector<PlanReg>         cond_regs;
		std::vector<PlanReg>         pkt_regs;
		std::vector<PlanReg>         run_regs;
		std::vector<uint32_t>        table;
		std::vector<std::pair<uint64_t, uint64_t>> nop_bodies;
		struct KeepSets { // AnyKept's counts, made once per pair of sets: the graphics buffers' and the compute ones'
			std::array<std::array<uint16_t, 1025>, 2> pre {};
			std::array<std::array<uint8_t, 1025>, 2>  one {}; // RunsAsWritten: 1 kept (Kept), kNopOffset (PlainPair)
			std::bitset<1024>                         ctx, sh;
			bool                                      made = false;
		};
		std::array<KeepSets, 2> keep;
		size_t                  keep_at = 0;

		void Clear() {
			stack.clear();
			cells.clear();
			cell_at.Clear();
			wide_cells.clear();
			page_at.Clear();
			page_links.clear();
			entered.Clear();
			chained.Clear();
			cond.clear();
			cond_ranges.clear();
			cond_open.clear();
			cond_regs.clear();
			pkt_regs.clear();
			run_regs.clear();
			nop_bodies.clear();
		}
		void Keep(const std::bitset<1024>* ctx, const std::bitset<1024>* sh) {
			if (ctx == nullptr || sh == nullptr) {
				return;
			}
			for (size_t k = 0; k < keep.size(); k++) {
				if (keep[k].made && keep[k].ctx == *ctx && keep[k].sh == *sh) {
					keep_at = k;
					return;
				}
			}
			keep_at     = keep[0].made && !keep[1].made ? 1u : 0u;
			KeepSets& s = keep[keep_at];
			for (size_t r = 0; r < 1024u; r++) {
				s.pre[0][r + 1u] = static_cast<uint16_t>(s.pre[0][r] + (ctx->test(r) ? 1u : 0u));
				s.pre[1][r + 1u] = static_cast<uint16_t>(s.pre[1][r] + (sh->test(r) ? 1u : 0u));
			}
			for (size_t r = 0; r <= 1024u; r++) {
				s.one[0][r] = r == 1024u || ctx->test(r) ? 1u : 0u;
				s.one[1][r] = r == 1024u || sh->test(r) ? 1u : 0u;
			}
			s.one[1][0x280] |= kNopOffset;
			s.ctx  = *ctx;
			s.sh   = *sh;
			s.made = true;
		}
	};

	Walker(const Options& opt, BufferResult& res, bool follow, Scratch& s):
	    m_opt(opt), m_res(res), m_follow(follow), m_stack(s.stack), m_cells(s.cells), m_cell_at(s.cell_at), m_wide_cells(s.wide_cells),
	    m_page_at(s.page_at), m_page_links(s.page_links),
	    m_entered(s.entered), m_chained(s.chained), m_cond(s.cond), m_cond_ranges(s.cond_ranges), m_cond_open(s.cond_open), m_cond_regs(s.cond_regs), m_pkt_regs(s.pkt_regs), m_run_regs(s.run_regs), m_table(s.table),
	    m_nop_bodies(s.nop_bodies) {
		s.Clear();
		s.Keep(opt.keep_ctx, opt.keep_sh);
		m_keep_pre = &s.keep[s.keep_at].pre;
		m_keep_one = &s.keep[s.keep_at].one;
		if (opt.plan) {
			m_plan        = &res.plan;
			m_plan->built = true;
			m_slot        = opt.slot_pushed;
			if (Acb() && !opt.acb_plan) {
				PlanRefuse(Refuse::NotGraphics, 0);
			}
		}
	}
private:
	// A register table the CP may load as written: the packet's third dword the plain form
	// (0x80000000), the table dword-aligned, and no pair the CP would take otherwise: a selector in the offset's high
	// bits, the list's sentinel or NOP offsets. Else the forwarder loads it (Item::Table). An unreadable one: as written,
	// the CP reads what is there.
	bool TableAsWritten(uint32_t op, const uint32_t* b, uint32_t n) {
		if (n < 4) {
			return true;
		}
		const uint64_t addr  = Addr(b[0] & 0xfffffffcu, b[1]);
		const uint32_t pairs = b[3] & 0x3fffu;
		if (addr == 0 || pairs == 0) {
			return true;
		}
		if (b[2] != 0x80000000u || (b[0] & 3u) != 0) {
			return false;
		}
		std::span<const uint32_t> t;
		if (bool readable = true; !TableWords(b, n, &t, &readable)) {
			return true;
		}
		if (m_tab_checked == m_packet_va) {
			return m_tab_plain;
		}
		for (size_t i = 0; i + 1 < t.size(); i += 2) {
			if (!PlainPair(op, t[i])) {
				return false;
			}
		}
		return true;
	}
	// A table pair's first dword the CP takes as the register it names: no selector in the high bits, not the list's
	// sentinel nor a NOP offset.
	static bool PlainPair(uint32_t op, uint32_t raw) {
		return (raw & 0x70000000u) == 0 && raw != 0xffffffffu && (op != kSetShRegIndirect || raw != 0x280u) &&
		       (op != kSetUcRegIndirect || raw != 0xA2u);
	}

	static void Stronger(Action* a, Act act, Item kind, Form form = kFormCount) {
		if (act > a->act) {
			a->act  = act;
			a->kind = kind;
			a->form = form;
		}
	}

	void PlanRefuse(Refuse why, uint64_t va, Form form = kFormCount, uint8_t op = 0) {
		if (m_plan == nullptr || m_plan->refuse != Refuse::None) {
			return;
		}
		m_plan->refuse    = why;
		m_plan->form      = form;
		m_plan->refuse_va = va;
		m_plan->refuse_op = op;
		m_plan_done       = true;
	}

	void PlanRefuseCond(CondWhy why, uint64_t at, const CondRange& r) {
		if (PlanOpen()) {
			m_plan->refuse_cond = {why, at, r.end, r.frame_va, r.frame_end};
		}
		PlanRefuse(Refuse::CondRange, r.va);
	}

	bool PlanOpen() const { return m_plan != nullptr && !m_plan_done; }

	// dwords from va run as written: they extend the last segment when they follow it in memory.
	void Segment(uint64_t va, uint32_t dw) {
		auto& items = m_plan->items;
		if (!items.empty()) {
			PlanItem& last = items.back();
			if (last.kind == Item::Segment && last.va + 4ull * last.dw == va && last.dw + dw <= kMaxIbDw) {
				last.dw += dw;
				last.packet_dw += dw;
				return;
			}
		}
		PlanItem s;
		s.va        = va;
		s.dw        = dw;
		s.packet_dw = dw;
		items.push_back(s);
	}

	void Cut(const PlanItem& c) {
		auto& items = m_plan->items;
		m_gated     = m_gated || c.kind == Item::GateWait || c.kind == Item::GateLod;
		// CONTEXT_CONTROL and the CLEAR_STATE push or pop right after it are one cut (libSceAgc writes them as a pair).
		if (c.kind == Item::Context && c.op == kClearState && !c.cond && !items.empty()) {
			PlanItem& last = items.back();
			if (last.kind == Item::Context && last.op == kContextControlOp && !last.cond && last.va + 4ull * last.packet_dw == c.va) {
				last.dw += c.dw;
				last.packet_dw += c.packet_dw;
				last.detail = c.detail;
				last.ctx    = c.ctx;
				return;
			}
		}
		items.push_back(c);
	}

	void PlanAsIs(uint64_t va, uint32_t dw) {
		if (!PlanOpen()) {
			return;
		}
		Action a;
		a.item.va        = va;
		a.item.packet_dw = dw;
		Place(a);
	}

	// A packet's action into the plan, or with the COND_EXEC's range it is in, once that is complete (CondResolve).
	void Place(const Action& a) {
		if (!m_cond_active) {
			Emit(a);
			return;
		}
		if (!CondHolds(a.item.va, a.item.va + 4ull * a.item.packet_dw)) {
			return;
		}
		if (a.item.kind == Item::Chain && a.act == Act::Drop && m_stack.size() == CondInner().depth) {
			PlanRefuseCond(CondWhy::Chain, a.item.va, CondInner()); // skipped or not, the CP goes on in another place
			return;
		}
		if (a.act == Act::Gate && a.item.kind != Item::GateWait) {
			PlanRefuseCond(CondWhy::Gate, a.item.va, CondInner());
			return;
		}
		m_cond_regs.insert(m_cond_regs.end(), m_pkt_regs.begin(), m_pkt_regs.end());
		m_pkt_regs.clear();
		m_cond.push_back(a);
		m_cond.back().regs_end = m_cond_regs.size();
		if (std::exchange(m_pkt_wait_set, false)) {
			m_cond.back().wait = m_pkt_wait;
		}
	}

	[[nodiscard]] const CondRange& CondInner() const { return m_cond_ranges[m_cond_open.back()]; }

	// Whether no open range ends inside the packet [va, end): the CP would go on in the middle of it.
	bool CondHolds(uint64_t va, uint64_t end) {
		for (const size_t i: m_cond_open) {
			if (const CondRange& r = m_cond_ranges[i]; r.depth == m_stack.size() && r.end < end) {
				PlanRefuseCond(CondWhy::InsidePacket, va, r);
				return false;
			}
		}
		return true;
	}

	void CondBegin(const Frame& f, uint64_t va, uint32_t count) {
		CondRange r;
		r.va        = va;
		r.end       = va + 4ull * (5u + count);
		r.frame_va  = f.va;
		r.frame_end = f.va + 4ull * f.w.size();
		r.depth     = m_stack.size();
		r.first     = m_cond.size();
		r.slot      = m_slot;
		if (r.end > r.frame_end) {
			PlanRefuseCond(CondWhy::PastBuffer, r.frame_end, r);
			return;
		}
		if (m_cond_active && !CondHolds(va, va + 20u)) {
			return;
		}
		for (const size_t i: m_cond_open) {
			m_cond_overlap = m_cond_overlap || (m_cond_ranges[i].depth == r.depth && m_cond_ranges[i].end < r.end);
		}
		m_cond_active = true;
		m_cond_open.push_back(m_cond_ranges.size());
		m_cond_ranges.push_back(r);
	}

	// The open ranges that end where the walk stands are complete; with the last of them, all of what they hold is placed.
	void CondDue() {
		if (!PlanOpen()) {
			return;
		}
		const Frame&   f  = m_stack.back();
		const uint64_t va = f.va + 4ull * f.pos;
		std::erase_if(m_cond_open, [&](size_t i) {
			CondRange& r = m_cond_ranges[i];
			if (r.depth != m_stack.size() || r.end > va) {
				return false;
			}
			r.last = m_cond.size();
			m_slot = m_slot || r.slot; // a pop in it may have been skipped
			return true;
		});
		if (m_cond_open.empty()) {
			CondResolve();
			m_cond_active  = false;
			m_cond_overlap = false;
			m_cond.clear();
			m_cond_ranges.clear();
			m_cond_regs.clear();
		}
	}

	// The register writes and the wait of the packet just placed go with the segment it extends or opens (Plan::regs,
	// Plan::segment_waits).
	void Attach(std::vector<PlanReg>* regs, bool wait) {
		const auto item = static_cast<uint32_t>(m_plan->items.size() - 1u);
		for (PlanReg& r: *regs) {
			r.item = item;
			if (r.space == PlanReg::kDraw && r.reg < m_draw_at.size()) {
				// The draw state is put back as it stands at the segment's end: the last write of each is enough.
				uint32_t& at = m_draw_at[r.reg];
				if (at < m_plan->regs.size() && m_plan->regs[at].item == item && m_plan->regs[at].space == PlanReg::kDraw && m_plan->regs[at].reg == r.reg) {
					m_plan->regs[at].value = r.value;
					continue;
				}
				at = static_cast<uint32_t>(m_plan->regs.size());
			}
			m_plan->regs.push_back(r);
		}
		regs->clear();
		if (wait && m_pkt_wait_set) {
			m_pkt_wait.item = item;
			m_plan->segment_waits.push_back(m_pkt_wait);
		}
		m_pkt_wait_set = false;
	}

	void Emit(const Action& a) {
		switch (a.act) {
			case Act::AsIs:
				Segment(a.item.va, a.item.packet_dw);
				Attach(&m_pkt_regs, true);
				break;
			case Act::After:
				Segment(a.item.va, a.item.packet_dw);
				m_pkt_wait.kind = Item::AfterWait;
				Attach(&m_pkt_regs, true);
				Cut(a.item);
				break;
			case Act::Cut:
			case Act::Gate:
			case Act::Drop:
				Cut(a.item);
				m_pkt_regs.clear(); // the forwarder's copy takes a cut's own writes
				m_pkt_wait_set = false;
				break;
			case Act::Refuse: PlanRefuse(a.form == kFormCount ? Refuse::CondIndirect : Refuse::Form, a.item.va, a.form, a.item.op); break;
		}
	}

	// A COND_EXEC that is in no other's range is complete, with every range in it.
	void CondResolve() {
		for (const Action& a: m_cond) {
			if (a.act == Act::Refuse) {
				Emit(a);
				return;
			}
		}
		if (!m_cond_overlap) {
			CondLay(0, false);
			return;
		}
		// Ranges that end in another's middle: as written, or not at all.
		if (CondCut(0, m_cond.size(), nullptr) != Act::AsIs) {
			PlanRefuseCond(CondWhy::Overlap, m_cond_ranges[0].va, m_cond_ranges[0]);
			return;
		}
		uint64_t end = 0;
		for (const CondRange& r: m_cond_ranges) {
			end = std::max(end, r.end);
		}
		Segment(m_cond_ranges[0].va, static_cast<uint32_t>((end - m_cond_ranges[0].va) / 4u));
		Attach(&m_cond_regs, false);
	}

	// What the packets [first, last) of m_cond are in all: AsIs, Cut (some replaced where they stand, the first of them
	// in `cut`), or Drop: one leaves the buffer's order or its place (an IB call, a wait the passthrough cuts at).
	Act CondCut(size_t first, size_t last, const Action** cut) const {
		Act act = Act::AsIs;
		for (size_t i = first; i < last; i++) {
			const Action& a = m_cond[i];
			if (a.act == Act::After || a.act == Act::Drop || a.act == Act::Gate) {
				return Act::Drop;
			}
			if (a.act == Act::Cut && act == Act::AsIs) {
				act = Act::Cut;
				if (cut != nullptr) {
					*cut = &a;
				}
			}
		}
		return act;
	}

	// Lays out range `n`, and returns the range after it and all in it. As written when nothing in it is cut; one cut of
	// the COND_EXEC and all of its range when packets in it are replaced where they stand; else the COND_EXEC in the passthrough,
	// over what the passthrough has for the range: the CP reads the flag once, as it does for the title's, and skips all of it or
	// runs all of it. `copy`: no segment (a compute queue's segments are IBs of its ring, past the reach of a COND_EXEC in
	// the passthrough), every packet goes into the passthrough.
	size_t CondLay(size_t n, bool copy) {
		const CondRange r   = m_cond_ranges[n];
		const Action*   cut = nullptr;
		const Act       act = CondCut(r.first, r.last, &cut);
		const auto      dw  = static_cast<uint32_t>((r.end - r.va) / 4u);
		const size_t    regs_from = r.first == 0 ? 0 : m_cond[r.first - 1u].regs_end;
		if (act != Act::Drop) {
			if (act == Act::AsIs && !copy) {
				m_pkt_regs.assign(m_cond_regs.begin() + static_cast<std::ptrdiff_t>(regs_from),
				                  m_cond_regs.begin() + static_cast<std::ptrdiff_t>(m_cond[r.last - 1u].regs_end));
				// A wait in it stays in its segment: the CP skips it with the range.
				Segment(r.va, dw);
				Attach(&m_pkt_regs, false);
			} else {
				PlanItem c = cut != nullptr ? cut->item : PlanItem {};
				c.kind      = cut != nullptr ? c.kind : Item::Packet;
				c.va        = r.va;
				c.dw        = dw;
				c.packet_dw = dw;
				c.cond      = true;
				Cut(c); // the passthrough's copy of it has its own writes
			}
			while (++n < m_cond_ranges.size() && m_cond_ranges[n].first < r.last) {
			}
			return n;
		}
		PlanItem c;
		c.kind      = Item::CondBegin;
		c.va        = r.va;
		c.dw        = 5;
		c.packet_dw = 5;
		c.op        = kCondExec;
		Cut(c);
		n++;
		for (size_t i = r.first; i < r.last;) {
			if (n < m_cond_ranges.size() && m_cond_ranges[n].first == i) {
				const size_t last = m_cond_ranges[n].last;
				n                 = CondLay(n, copy || Acb());
				i                 = last;
				continue;
			}
			Action a = m_cond[i];
			if (Acb() && a.act != Act::Drop) {
				a.act       = Act::Cut;
				a.item.kind = a.item.kind == Item::Segment || a.item.kind == Item::AfterWait ? Item::Packet : a.item.kind;
				a.item.dw   = a.item.packet_dw;
			}
			m_pkt_regs.assign(m_cond_regs.begin() + static_cast<std::ptrdiff_t>(i == 0 ? 0 : m_cond[i - 1u].regs_end),
			                  m_cond_regs.begin() + static_cast<std::ptrdiff_t>(a.regs_end));
			m_pkt_wait_set = a.wait.has_value();
			if (a.wait) {
				m_pkt_wait = *a.wait;
			}
			Emit(a);
			i++;
		}
		c.kind      = Item::CondEnd;
		c.va        = r.end;
		c.dw        = 1; // a filler: what follows it in the passthrough is behind the range
		c.packet_dw = 0;
		Cut(c);
		return n;
	}

	void Draw(uint32_t h, uint32_t op, const uint32_t* b, uint32_t n) {
		PlanDrawState& d = m_plan->draw;
		switch (op) {
			case kNumInstances:
				if (n >= 1) {
					d.num_instances = b[0];
					d.set |= PlanDrawState::kNumInstances;
				}
				break;
			case kIndexBase:
				if (n >= 2) {
					d.index_base = Addr(b[0], b[1]);
					d.set |= PlanDrawState::kIndexBase;
				}
				break;
			case kIndexBufferSize:
				if (n >= 1) {
					d.index_size = b[0];
					d.set |= PlanDrawState::kIndexSize;
				}
				break;
			case kIndexAttrIndirect:
				if (std::array<uint32_t, 4> e {}; IndexEntry(b, n, &e)) {
					d.index_base = Addr(e[0], e[1]);
					d.index_size = e[2];
					d.set |= PlanDrawState::kIndexBase | PlanDrawState::kIndexSize;
				}
				break;
			case kSetBase:
				if (n >= 3 && (b[0] & 0xfu) == 1u) {
					// The dispatch base is a second one, set with the compute shader type (header bit 1).
					if ((h & 2u) != 0) {
						d.dispatch_base = Addr(b[1], b[2]);
						d.set |= PlanDrawState::kDispatchBase;
					} else {
						d.draw_base = Addr(b[1], b[2]);
						d.set |= PlanDrawState::kDrawBase;
					}
				}
				break;
			default: break;
		}
	}

	void UconfigWrites(uint32_t op, const uint32_t* b, uint32_t n) {
		auto put = [&](uint32_t reg, uint32_t value) {
			if (!UconfigMarker(reg) && Allowed(reg)) {
				m_plan->uconfig.push_back({reg, value});
			}
		};
		if ((op == kSetUconfigReg || op == kSetUconfigRegIdx) && n >= 2) {
			for (uint32_t i = 0; i + 1 < n; i++) {
				put((b[0] & 0xffffu) + i, b[1 + i]);
			}
		} else if (op == kWriteData && n >= 4 && ((b[0] >> 8u) & 0xfu) == 0u && b[2] == 0u && b[1] >= 0xc000u && b[1] < 0x10000u) {
			const bool one = ((b[0] >> 16u) & 1u) != 0;
			for (uint32_t i = 0; i + 3 < n; i++) {
				put(b[1] - 0xc000u + (one ? 0u : i), b[3 + i]);
			}
		}
	}

	// WaitUntilSafeForRendering (nativePm4.cpp WaitUntilSafeWait, WaitFlipPadFollows): WAIT_REG_MEM_64 == 0 in memory,
	// then the end tag 0x342 = 0xcb000020 | index (or its stand-in) and the padding NOP (R_ZERO).
	static bool WaitUntilSafe(const Frame& f, size_t p, uint32_t op, const uint32_t* b, uint32_t n) {
		if (op != kWaitRegMem64 || n < 8 || (b[0] & 0x17u) != 0x13u || b[3] != 0u || b[4] != 0u) {
			return false;
		}
		const size_t at = p + n + 1;
		const auto&  w  = f.w;
		if (at + 4u > w.size() || ((w[at] >> 16u) & 0x3fffu) != 1u || !Tag(w[at], w.data() + at + 1, 2) || (w[at + 2] & ~0x1fu) != 0xcb000020u) {
			return false;
		}
		const uint32_t nop = w[at + 3];
		const size_t   len = (nop & 0x3fffff00u) == 0x3fff1000u ? 1u : ((nop >> 16u) & 0x3fffu) + 2u;
		return (nop >> 30u) == 3u && Op(nop) == kNop && ((nop >> 2u) & 0x3fu) == 0u && at + 3u + len <= w.size();
	}

	void PlanWaitNote(uint64_t va, const uint32_t* b, bool wide, Item kind) {
		m_plan->waits.push_back({va, Addr(b[1], b[2]) & ~3ull, wide ? Addr(b[3], b[4]) : b[3], wide ? Addr(b[5], b[6]) : b[4], b[0], wide, kind});
	}

	void Keep(PlanReg::Space space, uint32_t reg, uint32_t value) {
		PlanReg r;
		r.space = space;
		r.reg   = reg;
		r.value = value;
		m_pkt_regs.push_back(r);
	}
	static bool Kept(const std::bitset<1024>* keep, uint32_t reg) { return reg >= 1024u || keep->test(reg); }
	// Whether the copy keeps any of `count` registers from `reg0` (Kept): the packet's header decides, its body is read
	// only then.
	bool AnyKept(bool ctx, uint32_t reg0, uint32_t count) const {
		if (reg0 + count > 1024u) {
			return true;
		}
		const auto& pre = (*m_keep_pre)[ctx ? 0 : 1];
		return pre[reg0 + count] != pre[reg0];
	}

	// The registers of a SET_CONTEXT_REG or SET_SH_REG the copy keeps.
	void KeepSet(bool ctx, const uint32_t* b, uint32_t n, std::vector<PlanReg>* out) const {
		const uint32_t reg0 = b[0] & 0xffffu;
		if (n < 2 || !AnyKept(ctx, reg0, n - 1u)) {
			return;
		}
		for (uint32_t i = 1; i < n; i++) {
			if (const uint32_t reg = reg0 + (i - 1u); Kept(ctx ? m_opt.keep_ctx : m_opt.keep_sh, reg)) {
				out->push_back({0, reg, b[i], ctx ? PlanReg::kContext : PlanReg::kSh});
			}
		}
	}
	// The CP draw state a packet sets, for the copy.
	static void KeepDraw(uint32_t h, uint32_t op, const uint32_t* b, uint32_t n, std::vector<PlanReg>* out) {
		const auto put = [out](uint32_t reg, uint32_t value) { out->push_back({0, reg, value, PlanReg::kDraw}); };
		if (op == kNumInstances && n >= 1) {
			put(PlanReg::kNumInstances, b[0]);
		} else if (op == kIndexBase && n >= 2) {
			put(PlanReg::kIndexBaseLo, b[0]);
			put(PlanReg::kIndexBaseHi, b[1]);
		} else if (op == kIndexBufferSize && n >= 1) {
			put(PlanReg::kIndexSize, b[0]);
		} else if (op == kSetBase && n >= 3 && (b[0] & 0xfu) == 1u) {
			const bool cs = (h & 2u) != 0;
			put(cs ? PlanReg::kDispatchBaseLo : PlanReg::kDrawBaseLo, b[1]);
			put(cs ? PlanReg::kDispatchBaseHi : PlanReg::kDrawBaseHi, b[2]);
		}
	}

	// The 16-byte entry an INDEX_ATTRIBUTES_INDIRECT names, at its address + INDEX * 16: {index base lo, hi, index buffer
	// size, index type}, as the CP reads it. False: address 0, or the entry could not be read.
	bool IndexEntry(const uint32_t* b, uint32_t n, std::array<uint32_t, 4>* e) const {
		const uint64_t table = n >= 3 ? Addr(b[0] & ~0xfu, b[1]) : 0;
		if (table == 0) {
			return false;
		}
		const uint64_t at = table + 16ull * (b[2] & 0xffffu);
		if (const uint32_t* in_place = m_opt.view ? m_opt.view(at, 4) : nullptr; in_place != nullptr) {
			std::copy_n(in_place, 4, e->begin());
			return true;
		}
		return m_opt.read && m_opt.read(at, e->data(), 16) == 16u;
	}

	// The register table of a 0x9F, 0x63 or 0x64 packet, read once for the packet (the copy's writes, the forms in it and
	// whether the CP may load it as written all come from the one read). False: none, or unreadable (`t` empty).
	bool TableWords(const uint32_t* b, uint32_t n, std::span<const uint32_t>* t, bool* readable) {
		*t        = {};
		*readable = true;
		if (n < 4) {
			return false;
		}
		const uint64_t addr  = Addr(b[0] & 0xfffffffcu, b[1]);
		const uint32_t pairs = b[3] & 0x3fffu;
		if (addr == 0 || pairs == 0) {
			return false;
		}
		if (m_tab_packet != m_packet_va) {
			m_tab_packet   = m_packet_va;
			m_tab_readable = Look(addr, uint64_t {pairs} * 2u, &m_table, &m_tab);
		}
		*t        = m_tab;
		*readable = m_tab_readable;
		return m_tab_readable;
	}

	// What of the packet the copy keeps (Options::keep_ctx): into m_pkt_regs, and its memory wait into m_pkt_wait.
	// `uc_at`: where the packet's UCONFIG writes begin in Plan::uconfig.
	void PlanKeep(uint64_t va, uint32_t h, uint32_t op, const uint32_t* b, uint32_t n, size_t uc_at) {
		m_pkt_regs.clear();
		m_pkt_wait_set = false;
		if (m_opt.keep_ctx == nullptr || m_opt.keep_sh == nullptr) {
			return;
		}
		for (size_t i = uc_at; i < m_plan->uconfig.size(); i++) {
			Keep(PlanReg::kUconfig, m_plan->uconfig[i].reg, m_plan->uconfig[i].value);
		}
		switch (op) {
			case kSetContextReg:
			case kSetShReg: KeepSet(op == kSetContextReg, b, n, &m_pkt_regs); break;
			case kSetCtxRegIndirect:
			case kSetShRegIndirect: {
				const bool                ctx = op == kSetCtxRegIndirect;
				std::span<const uint32_t> t;
				if (bool readable = true; !TableWords(b, n, &t, &readable)) {
					break; // the CP reads what is there; nothing of it is kept
				}
				bool plain = true; // TableAsWritten's question, answered in the same pass
				for (size_t i = 0; i + 1 < t.size(); i += 2) {
					const uint32_t raw = t[i];
					const uint32_t reg = raw & 0xffffu;
					plain              = plain && PlainPair(op, raw);
					if (raw != 0xffffffffu && Kept(ctx ? m_opt.keep_ctx : m_opt.keep_sh, reg)) {
						Keep(ctx ? PlanReg::kContext : PlanReg::kSh, reg, t[i + 1]);
					}
				}
				m_tab_checked = m_packet_va;
				m_tab_plain   = plain;
				break;
			}
			case kNumInstances:
			case kIndexBase:
			case kIndexBufferSize:
			case kSetBase: KeepDraw(h, op, b, n, &m_pkt_regs); break;
			case kIndexType: // VGT_INDEX_TYPE, kept as 0x91 keeps it
				if (n >= 1) {
					Keep(PlanReg::kUconfig, 0x243u, b[0]);
				}
				break;
			case kSetCtxRegIndex: KeepSet(true, b, n, &m_pkt_regs); break;   // INDEX 0 or 2 (PacketClass): SET_CONTEXT_REG
			case kSetShRegIndex:                                             // INDEX 3: SET_SH_REG of no CU-mask register
				if (n >= 1 && (b[0] >> 28u) == 3u) {
					KeepSet(false, b, n, &m_pkt_regs);
				}
				break;
			case kIndexAttrIndirect:
				// INDEX_BASE and INDEX_BUFFER_SIZE from the entry, and the CP's copy of VGT_INDEX_TYPE, which the copy keeps as
				// the UCONFIG register (the heads set it with SET_UCONFIG_REG_INDEX 2).
				if (std::array<uint32_t, 4> e {}; IndexEntry(b, n, &e)) {
					Keep(PlanReg::kDraw, PlanReg::kIndexBaseLo, e[0]);
					Keep(PlanReg::kDraw, PlanReg::kIndexBaseHi, e[1]);
					Keep(PlanReg::kDraw, PlanReg::kIndexSize, e[2]);
					Keep(PlanReg::kUconfig, 0x243u, e[3]);
				}
				break; // unreadable: the CP reads what is there; nothing of it is kept
			case kWaitRegMem:
			case kWaitRegMem64: {
				const bool wide = op == kWaitRegMem64;
				if (n >= (wide ? 8u : 6u) && (b[0] & 0x10u) != 0) {
					m_pkt_wait     = {va, Addr(b[1], b[2]) & (wide ? ~7ull : ~3ull), wide ? Addr(b[3], b[4]) : b[3], wide ? Addr(b[5], b[6]) : b[4],
					                  b[0], wide, Item::Segment, n + 1u, 0};
					m_pkt_wait_set = true;
				}
				break;
			}
			default: break;
		}
	}

	// The forms the CP must not get as written, but whose packet the passthrough turns into ones it runs (Pm4Forwarder): cut.
	bool PassthroughRewrites(Form form, uint32_t op, const uint32_t* b, uint32_t n) const {
		switch (form) {
			case kMemSemaphore: return n == 3u;                       // ATOMIC_MEM, and a wait before the subtract
			case kMultiInst: return n == 8u;                          // one instanced draw
			case kUconfigMarkerAcb:                                   // left out
			case kDispatchTunnelAcb: return true;                     // without bit 13
			case kDmaPreopAcb: return n >= 6u && b[1] == 0x30174u;    // COPY_DATA of the atomic's result
			case kUconfigOff:                                         // without the registers off the list
			case kTableUconfigOff: return !Acb();
			case kEventIndex6:                                        // a release without data gets a store into our scratch
				return op == kReleaseMem && n == 7u && ((b[1] >> 29u) & 7u) == 0u;
			case kRegisterWrite: {                                    // the SETs of its registers
				const uint32_t span = n > 3u ? n - 3u : 1u;
				return !Acb() && n > 3u && b[2] == 0u &&
				       ((b[1] >= 0xa000u && b[1] + span <= 0xb000u) || (b[1] >= 0x2c00u && b[1] + span <= 0x3000u) ||
				        (b[1] >= 0xc000u && b[1] + span <= 0x10000u));
			}
			default: return false;
		}
	}

	void PlanPacket(const Frame& f, size_t p, uint64_t va, uint32_t h, uint32_t op, const uint32_t* b, uint32_t n, size_t found, size_t uc_at) {
		UconfigWrites(op, b, n);
		Draw(h, op, b, n);
		if (!PlanOpen()) {
			return;
		}
		if (m_opt.stop_va != 0 && va == m_opt.stop_va) {
			// The job was cut here (a REWIND, or the call that reaches one): a REWIND gate ends the plan, however the packet
			// reads now. stop_valid: the scan alone would have gone on.
			Action a;
			a.item.va        = va;
			a.item.packet_dw = n + 1u;
			a.item.dw        = 0;
			a.item.op        = static_cast<uint8_t>(op);
			a.item.addr      = va + 4u;
			a.item.kind      = Item::GateRewind;
			a.act            = Act::Gate;
			a.kind           = Item::GateRewind;
			m_plan->stop_valid = op != kRewindOp || (n >= 1 && (b[0] >> 31u) != 0);
			Place(a);
			m_plan->partial = true;
			m_plan_done     = true;
			return;
		}
		PlanKeep(va, h, op, b, n, uc_at);
		if (op == kNop && n != 0 && m_opt.gpu_wrote) {
			m_nop_bodies.emplace_back(va + 4u, va + 4ull * (n + 1u));
		}
		Action a;
		a.item.va        = va;
		a.item.packet_dw = n + 1u;
		a.item.dw        = n + 1u;
		a.item.op        = static_cast<uint8_t>(op);
		a.item.detail    = n >= 1 ? b[0] : 0u;
		// The forms the scan found in the packet.
		for (size_t i = found; i < m_res.findings.size(); i++) {
			const Finding& x = m_res.findings[i];
			switch (x.form) {
				case kSdkBarrier:
				case kWaitGpuSame:
				case kUconfigMarker:
				case kClockRead:
				case kWaitBypass:         // by its writer, below
				case kRewind:             // by the packet, below
				case kRewindBypass:
				case kIndirectTitleForm:  // every INDIRECT_BUFFER is cut, below
				case kIndirectAcb:        // on MEC too: its target's segments become IBs of the queue's ring
				case kClearStatePushPop:  // every push and pop is cut, below
					break;
				case kIntRelease:
					Stronger(&a, Act::Cut, Item::Interrupt);
					a.kind = a.act == Act::Cut ? Item::Interrupt : a.kind; // not a Packet when it is rewritten too
					break;
				case kContextControl:
					if (op == kContextControlOp) {
						Stronger(&a, Act::Cut, Item::Context);
					} else {
						Stronger(&a, Act::Refuse, Item::Segment, x.form); // LOAD_*_REG of the title's
					}
					break;
				case kWaitGpuOther: Stronger(&a, Act::After, Item::AfterWait); break;
				case kWaitCpu:
				case kWaitGpuUnproven: Stronger(&a, Act::Gate, Item::GateWait); break;
				case kLodStats: Stronger(&a, Act::Gate, Item::GateLod); break;
				case kMultiIndirect: Stronger(&a, Act::Cut, Item::Packet); break;
				default:
					if (PassthroughRewrites(x.form, op, b, n)) {
						Stronger(&a, Act::Cut, x.form == kTableUconfigOff ? Item::Table : Item::Packet);
					} else if (Info(x.form).strict) {
						Stronger(&a, Act::Refuse, Item::Segment, x.form);
					}
					break;
			}
		}
		if (op == kNop && Acb() && ((h >> 2u) & 0x3fu) != 0u) {
			Stronger(&a, Act::Cut, Item::Packet); // a marker NOP: the passthrough acts on it, MEC never sees it
		}
		switch (op) {
			case kWaitRegMem:
			case kWaitRegMem64:
				if (WaitUntilSafe(f, p, op, b, n)) {
					a.act  = a.act == Act::Refuse ? Act::Refuse : Act::Cut;
					a.kind = a.act == Act::Cut ? Item::WaitUntilSafe : a.kind;
				} else if (m_wait_writer != kFormCount) { // NOA / BYPASS
					if (m_wait_writer == kWaitGpuOther) {
						Stronger(&a, Act::After, Item::AfterWait);
					} else if (m_wait_writer != kWaitGpuSame) {
						Stronger(&a, Act::Gate, Item::GateWait);
					}
				}
				if (a.act != Act::Refuse && n >= 6) {
					a.item.addr = Addr(b[1], b[2]) & ~3ull;
					if (a.kind == Item::AfterWait || a.kind == Item::GateWait) {
						PlanWaitNote(va, b, op == kWaitRegMem64, a.kind);
					}
				}
				break;
			case kReleaseMem:
				if (n >= 4) {
					a.item.detail = b[1];
					a.item.addr   = Addr(b[2], b[3]);
					a.item.ctx    = n >= 7 ? b[6] : 0u;
				}
				break;
			case kContextControlOp:
				a.item.addr = n >= 2 ? Addr(b[0], b[1]) : 0u;
				a.item.detail = 0;
				break;
			case kClearState:
				if (n >= 1 && ((b[0] & 0xfu) == 1u || (b[0] & 0xfu) == 2u)) {
					Stronger(&a, Act::Cut, Item::Context);
					if ((b[0] & 0xfu) == 2u && !m_slot) {
						a.item.ctx = kSlotEmpty;
					}
					m_slot = (b[0] & 0xfu) == 1u;
				}
				break;
			case kIndirectBuffer:
				if (n == 3u) {
					Stronger(&a, Act::Drop, ((b[2] >> 20u) & 1u) != 0 ? Item::Chain : Item::Call);
					a.item.addr = Addr(b[0], b[1]) & ~3ull;
					a.item.detail = b[2];
				} else if (n == 13u && AlwaysBranch(b)) {
					// libSceAgc's AgcCbBranch with compare function 0: taken whatever memory holds, and the CP does not come
					// back from it. Laid out as a chain.
					Stronger(&a, Act::Drop, Item::Chain);
					a.item.addr   = Addr(b[7], b[8]) & ~3ull;
					a.item.detail = b[0];
				} else if (n == 13u) {
					Stronger(&a, Act::Refuse, Item::Segment); // a branch on memory: COND_INDIRECT_BUFFER (form kFormCount)
				}
				break;
			case kSetCtxRegIndirect:
			case kSetShRegIndirect:
			case kSetUcRegIndirect:
				if (!TableAsWritten(op, b, n)) {
					Stronger(&a, Act::Cut, Item::Table);
				}
				break;
			case kRewindOp:
				if (n >= 1) {
					const bool valid = (b[0] >> 31u) != 0;
					Stronger(&a, valid ? Act::Drop : Act::Gate, valid ? Item::Rewind : Item::GateRewind);
					a.item.addr = va + 4u;
				}
				break;
			case kCondExec:
				if (n == 4u && (b[3] & 0x3fffu) != 0u && a.act == Act::AsIs) {
					CondBegin(f, va, b[3] & 0x3fffu); // placed with its range, once that is complete (CondResolve)
					return;
				}
				break;
			default: break;
		}
		a.item.kind = a.kind;
		if (a.act == Act::Drop || a.kind == Item::GateRewind || a.kind == Item::AfterWait) {
			a.item.dw = 0; // nothing of its own in the stream: dropped, or a point after the segment
		}
		if (a.act == Act::AsIs) {
			a.item.kind = Item::Segment;
		}
		Place(a);
		if (a.kind == Item::GateRewind && a.act == Act::Gate) {
			m_plan->partial = true;
			m_plan_done     = true; // what follows is not written yet
		}
	}

	void PlanFinish() {
		if (m_plan == nullptr) {
			return;
		}
		m_plan->slot_pushed = m_slot;
		if (m_plan->refuse != Refuse::None) {
			return;
		}
		for (const PlanItem& i: m_plan->items) {
			m_plan->counts[static_cast<size_t>(i.kind)]++;
			(i.kind == Item::Segment ? m_plan->segment_dw : m_plan->cut_dw) += i.dw;
		}
		if (m_opt.gpu_wrote) {
			GpuWroteCheck();
		}
	}

	// Segments against bytes earlier GPU work wrote, NOP bodies left out. Most segments touch none: only those that do
	// are looked at packet by packet.
	void GpuWroteCheck() {
		bool sorted = false;
		for (const PlanItem& i: m_plan->items) {
			const uint64_t end = i.va + 4ull * i.dw;
			if (i.kind != Item::Segment || !m_opt.gpu_wrote(i.va, end)) {
				continue;
			}
			if (!sorted) {
				std::sort(m_nop_bodies.begin(), m_nop_bodies.end());
				sorted = true;
			}
			uint64_t at = i.va;
			for (auto it = std::lower_bound(m_nop_bodies.begin(), m_nop_bodies.end(), std::pair<uint64_t, uint64_t> {i.va, 0});
			     it != m_nop_bodies.end() && it->first < end; ++it) {
				if (it->second > end || it->first < at) {
					continue;
				}
				if (it->first > at && m_opt.gpu_wrote(at, it->first)) {
					PlanRefuse(Refuse::GpuWrote, at);
					return;
				}
				at = it->second;
			}
			if (at < end && m_opt.gpu_wrote(at, end)) {
				PlanRefuse(Refuse::GpuWrote, at);
				return;
			}
		}
	}

	const Options&               m_opt;
	BufferResult&                m_res;
	bool                         m_follow;
	std::vector<Frame>&          m_stack;
	std::vector<Cell>&           m_cells;
	DwordIndex&                  m_cell_at;
	std::vector<uint32_t>&       m_wide_cells;
	DwordIndex&                  m_page_at;
	std::vector<PageLink>&       m_page_links;
	DwordIndex&                  m_entered;
	bool                         m_push        = false;
	bool                         m_push_nested = false;
	uint64_t                     m_push_va     = 0;
	bool                         m_gated       = false; // a gate in the plan (Cut)
	bool                         m_edge        = false; // the last step entered or left an IB or a chain (Go)
	uint64_t                     m_packet_va   = 0; // the packet being walked (GpuWrite::va)
	// The plan.
	Plan*                        m_plan        = nullptr;
	bool                         m_plan_done   = false;
	bool                         m_slot        = false;      // the push/pop slot, in ring order
	Form                         m_wait_writer = kFormCount; // the writer class of a NOA/BYPASS wait just walked
	DwordIndex&                  m_chained;
	bool                         m_cond_active  = false; // in a COND_EXEC's range
	bool                         m_cond_overlap = false; // a range in it ends past the one it began in
	std::vector<Action>&         m_cond;        // the packets in it (but the COND_EXECs), not placed yet
	std::vector<CondRange>&      m_cond_ranges; // it and the ranges in it
	std::vector<size_t>&         m_cond_open;   // ... the ones not complete
	std::vector<PlanReg>&        m_cond_regs;   // the writes of those packets
	std::vector<PlanReg>&        m_pkt_regs;   // the packet's (PlanKeep)
	std::vector<PlanReg>&        m_run_regs;   // ... of the packets Step takes together (RunsAsWritten)
	std::array<uint32_t, 8>      m_draw_at {}; // Attach: where in Plan::regs each draw state's last write is
	PlanWait                     m_pkt_wait {};
	bool                         m_pkt_wait_set = false;
	std::vector<uint32_t>&       m_table;              // TableWords' copy, when the table is not in a view
	std::span<const uint32_t>    m_tab;                // ... and the packet's table, read once
	uint64_t                     m_tab_packet = ~0ull; // the packet m_tab is of
	bool                         m_tab_readable = false;
	uint64_t                     m_tab_checked  = ~0ull; // PlanKeep went over it: whether every pair is a PlainPair
	bool                         m_tab_plain    = true;
	const std::array<std::array<uint16_t, 1025>, 2>* m_keep_pre = nullptr; // AnyKept: kept context, SH registers below each offset
	static constexpr uint8_t     kNopOffset = 2;
	const std::array<std::array<uint8_t, 1025>, 2>*  m_keep_one = nullptr;
	std::vector<std::pair<uint64_t, uint64_t>>& m_nop_bodies; // Options::gpu_wrote: the NOP bodies walked, [lo, hi)
};

} // namespace

const char* OpClassName(OpClass c) {
	switch (c) {
		case OpClass::NoHandler: return "unknown opcode";
		case OpClass::Known: return "known";
		case OpClass::AsWritten: return "as written";
		case OpClass::Tracked: return "tracked";
		case OpClass::DriverOwned: return "driver-owned";
		case OpClass::NotUnderstood: return "effect not understood";
		case OpClass::NotProbed: return "not probed";
		case OpClass::NotTracked: return "effect not tracked yet";
		case OpClass::ReadsRegister: return "reads a register";
		case OpClass::StoppedRing: return "stopped the ring when probed";
		case OpClass::Hangs: return "the handler spins";
	}
	return "?";
}

const Opcode& OpcodeInfo(uint32_t op) {
	return kOpcodes[op & 0xffu];
}

bool GraphicsOnly(uint32_t op) {
	const Opcode& o = OpcodeInfo(op);
	return o.cls != OpClass::NoHandler && !o.acb;
}

bool CuMaskedSh(uint32_t reg) {
	switch (reg) {
		case 0x001: case 0x007: case 0x041: case 0x046: case 0x081: case 0x087: case 0x101: case 0x107:
		case 0x216: case 0x217: case 0x219: case 0x21A: return true;
		default: return false;
	}
}

// The forms the table's form opcodes run in, by what their stock handlers read: a body of another length than the
// handler takes leaves the rest to be read as packets.
OpClass PacketClass(uint32_t op, const uint32_t* b, uint32_t n) {
	const Opcode& o = OpcodeInfo(op);
	if (!o.form) {
		return o.cls;
	}
	bool runs = false;
	switch (op) {
		case kIndexType: runs = n == 1u; break;
		case kDrawMultiPreamble: runs = n == 3u; break;
		case kScratchRamWrite: // a slot of 0x35C-0x399, which no stock handler uses
			runs = n == 2u && (b[0] & 0xffu) >= 0x5Cu && (b[0] & 0xffu) <= 0x99u;
			break;
		case kStrmoutUpdate: runs = n == 5u && (b[0] & 7u) == 6u; break; // source none, no store
		case kSetCtxRegIndex: runs = n >= 2u && ((b[0] >> 28u) == 0u || (b[0] >> 28u) == 2u); break;
		case kSetShRegIndex:
			runs = n >= 1u;
			if (runs && (b[0] >> 28u) == 3u) { // the others the PFP drops
				for (uint32_t i = 0; i + 1u < n; i++) {
					runs = runs && !CuMaskedSh((b[0] & 0xffffu) + i);
				}
			}
			break;
		case kDmaFillMulti: // SRC_SEL DATA (the source address 0: zeros), DST_SEL memory, no register address, COUNT >= 1
			runs = n == 6u && ((b[0] >> 29u) & 3u) == 2u && ((b[0] >> 20u) & 3u) == 0u && b[2] != 0u && (b[5] & (3u << 26u)) == 0u;
			break;
		default: break;
	}
	return runs ? o.cls : o.other;
}

Form ClassForm(OpClass c) {
	switch (c) {
		case OpClass::DriverOwned: return kOpDriverOwned;
		case OpClass::NotUnderstood: return kOpNotUnderstood;
		case OpClass::NotProbed: return kOpNotProbed;
		case OpClass::NotTracked: return kOpNotTracked;
		case OpClass::ReadsRegister: return kOpReadsRegister;
		case OpClass::StoppedRing: return kOpStoppedRing;
		case OpClass::Hangs: return kOpHangs;
		default: return kFormCount;
	}
}

std::string RefusedForm(const Plan& p) {
	if (p.form >= kFormCount) {
		return "";
	}
	std::string s = Info(p.form).name;
	if (p.form >= kOpDriverOwned) {
		s += " (0x";
		const char* hex = "0123456789abcdef";
		s += hex[p.refuse_op >> 4u];
		s += hex[p.refuse_op & 0xfu];
		s += ": ";
		s += OpcodeInfo(p.refuse_op).why;
		s += ")";
	}
	return s;
}

const FormInfo& Info(Form f) {
	return kInfo[f < kFormCount ? f : kUnknownOpcode];
}

bool Dangerous(Form f, Rule r) {
	const FormInfo& i = Info(f);
	switch (r) {
		case Rule::Strict: return i.strict;
		case Rule::Relaxed: return i.relaxed;
		case Rule::AnyGpu: return i.any_gpu;
	}
	return true;
}

bool BufferResult::Dangerous(Rule r) const {
	return FirstDangerous(r) != nullptr;
}

const Finding* BufferResult::FirstDangerous(Rule r) const {
	for (const Finding& f: findings) {
		if (SafeForms::Dangerous(f.form, r)) {
			return &f;
		}
	}
	return nullptr;
}

bool AcbDirect(const BufferResult& r, uint32_t stage) {
	for (const Finding& f: r.findings) {
		if (!Info(f.form).strict) {
			continue;
		}
		switch (f.form) {
			case kWaitGpuSame:
			case kWaitGpuOther:
			case kSdkBarrier: break; // the GPU releases it; a stuck compute queue does not take the board down
			case kWaitCpu:
			case kWaitGpuUnproven:
			case kRewind:
			case kIndirectAcb:
			case kIntRelease:
			case kMemSemaphore: // these as the passthrough rewrites them: the plan has the last word
			case kUconfigMarkerAcb:
			case kDispatchTunnelAcb:
			case kDmaPreopAcb:
				if (stage < 2u) {
					return false;
				}
				break;
			default: return false;
		}
	}
	return true;
}

bool DefaultUconfigAllowed(uint32_t reg) {
	switch (reg) {
		case 0x242: case 0x243: case 0x24A: case 0x24B: case 0x25B: case 0x25F: case 0x262: // per-draw GE state
		case 0x25C: case 0x25D: case 0x25E: case 0x260: case 0x380: case 0x381:             // probe uconfig-w
		case 0x248: case 0x383: case 0x384:                                                 // primitive-state tables
			return true;
		default:
			// AgcInit's reset defaults, run one by one on the gfx ring.
			return (reg >= 0x35u && reg <= 0x3Cu) || (reg >= 0x2BBu && reg <= 0x2BFu) || (reg >= 0x2C4u && reg <= 0x2D3u) ||
			       (reg >= 0x2E4u && reg <= 0x2EBu) || (reg >= 0x41Du && reg <= 0x41Fu);
	}
}

BufferResult ScanBuffer(uint64_t va, uint32_t dwords, const Options& opt) {
	BufferResult res;
	ScanBuffer(va, dwords, opt, &res);
	return res;
}

namespace {

// The walk of a buffer up to its first part (Walker::Go).
bool StartScan(Walker& walker, uint64_t va, uint32_t dwords, const Options& opt, BufferResult& res) {
	if (const uint32_t* in_place = opt.view && dwords != 0 ? opt.view(va, dwords) : nullptr; in_place != nullptr) {
		walker.Start(va, Walker::Words(in_place, dwords));
		return walker.Go();
	}
	std::vector<uint32_t> w(dwords, 0);
	size_t                got = 0;
	if (opt.read && dwords != 0) {
		got = opt.read(va, w.data(), uint64_t {dwords} * 4u) / 4u;
	}
	w.resize(got);
	if (got != dwords) {
		res.findings.push_back({va, va, dwords, kIndirectUnreadable, 0, true});
		res.counts[kIndirectUnreadable]++;
		walker.PlanUnreadable(va);
	}
	walker.Start(va, Walker::Words(std::move(w)));
	return walker.Go();
}

} // namespace

void ScanBuffer(uint64_t va, uint32_t dwords, const Options& opt, BufferResult* out) {
	out->Clear();
	static thread_local Walker::Scratch scratch;
	Walker                              walker(opt, *out, true, scratch);
	if (StartScan(walker, va, dwords, opt, *out)) {
		walker.PlanUnreadable(va); // Options::part is for a BufferScan
	}
}

struct BufferScan::Impl {
	Options               opt;
	BufferResult          res;
	Walker::Scratch       scratch;
	std::optional<Walker> walker;
	bool                  more = false;
};

BufferScan::BufferScan(): m_impl(std::make_unique<Impl>()) {}
BufferScan::~BufferScan() = default;

const BufferResult& BufferScan::Result() const {
	return m_impl->res;
}

bool BufferScan::Begin(uint64_t va, uint32_t dwords, Options opt) {
	Impl& i = *m_impl;
	i.res.Clear();
	i.opt = std::move(opt);
	i.walker.emplace(i.opt, i.res, true, i.scratch);
	i.more = StartScan(*i.walker, va, dwords, i.opt, i.res);
	return i.more;
}

bool BufferScan::Next() {
	Impl& i = *m_impl;
	if (!i.more) {
		return false;
	}
	i.walker->NextPart();
	i.more = i.walker->Go();
	return i.more;
}

void Plan::Clear() {
	built = false;
	items.clear();
	uconfig.clear();
	draw = {};
	waits.clear();
	segment_waits.clear();
	regs.clear();
	refuse      = Refuse::None;
	form        = kFormCount;
	refuse_va   = 0;
	refuse_op   = 0;
	refuse_cond = {};
	slot_pushed = partial = stop_valid = false;
	counts                             = {};
	segment_dw = cut_dw = 0;
}

void BufferResult::Clear() {
	findings.clear();
	counts = {};
	gpu_writes.clear();
	dwords  = 0;
	targets = 0;
	plan.Clear();
}

uint32_t ItemStage(Item k) {
	switch (k) {
		case Item::Segment:
		case Item::Interrupt:
		case Item::WaitUntilSafe:
		case Item::Packet: return 2;
		case Item::Context:
		case Item::Call:
		case Item::Chain:
		case Item::AfterWait: return 3;
		case Item::GateWait:
		case Item::GateLod:
		case Item::Table:
		case Item::CondBegin:
		case Item::CondEnd:
		case Item::Rewind:
		case Item::GateRewind:
		case Item::Count: return 4;
	}
	return 4;
}

const char* ItemName(Item k) {
	switch (k) {
		case Item::Segment: return "segment";
		case Item::Interrupt: return "interrupt";
		case Item::WaitUntilSafe: return "WaitUntilSafe";
		case Item::Context: return "push/pop";
		case Item::GateWait: return "gate: CPU wait";
		case Item::GateLod: return "gate: 0x8E";
		case Item::Table: return "register table";
		case Item::Packet: return "passthrough packet";
		case Item::CondBegin: return "COND_EXEC";
		case Item::CondEnd: return "COND_EXEC's end";
		case Item::Call: return "IB call";
		case Item::Chain: return "IB chain";
		case Item::Rewind: return "REWIND";
		case Item::GateRewind: return "gate: REWIND";
		case Item::AfterWait: return "after a GPU wait";
		case Item::Count: break;
	}
	return "?";
}

const char* RefuseName(Refuse r) {
	switch (r) {
		case Refuse::None: return "none";
		case Refuse::Form: return "form";
		case Refuse::CondRange: return "COND_EXEC range";
		case Refuse::CondIndirect: return "COND_INDIRECT_BUFFER";
		case Refuse::ChainLoop: return "chain loop";
		case Refuse::NotGraphics: return "compute buffer";
		case Refuse::GpuWrote: return "segment on bytes the GPU wrote";
	}
	return "?";
}

const char* CondWhyName(CondWhy w) {
	switch (w) {
		case CondWhy::None: return "none";
		case CondWhy::Chain: return "a chain";
		case CondWhy::Gate: return "a packet the CPU acts on";
		case CondWhy::Overlap: return "a range in it ends past its end";
		case CondWhy::InsidePacket: return "it ends inside a packet";
		case CondWhy::PastBuffer: return "it ends past the buffer";
	}
	return "?";
}

Item Plan::FirstLater(uint32_t stage) const {
	for (size_t k = 0; k < counts.size(); k++) {
		if (counts[k] != 0 && ItemStage(static_cast<Item>(k)) > stage) {
			return static_cast<Item>(k);
		}
	}
	return Item::Count;
}

bool Plan::Direct(uint32_t stage) const {
	return built && refuse == Refuse::None && FirstLater(stage) == Item::Count;
}

std::string Describe(const PlanItem& i) {
	char line[200];
	std::snprintf(line, sizeof(line), "0x%llx %s: %u dw (packet %u) op 0x%02x%s detail 0x%x ctx 0x%x addr 0x%llx",
	              static_cast<unsigned long long>(i.va), ItemName(i.kind), i.dw, i.packet_dw, i.op, i.cond ? " cond" : "", i.detail, i.ctx,
	              static_cast<unsigned long long>(i.addr));
	return line;
}

uint32_t ReplaceUnnamedUconfig(uint32_t* pairs, uint32_t count) {
	const uint32_t* other = nullptr;
	for (uint32_t i = 0; i < count; i++) {
		if ((pairs[2u * i] & 0xffffu) != kUconfigUnnamed) {
			other = pairs + 2u * i;
			break;
		}
	}
	if (other == nullptr) {
		return 0;
	}
	const uint32_t reg = other[0], value = other[1];
	uint32_t       replaced = 0;
	for (uint32_t i = 0; i < count; i++) {
		if ((pairs[2u * i] & 0xffffu) == kUconfigUnnamed) {
			pairs[2u * i]      = reg;
			pairs[2u * i + 1u] = value;
			replaced++;
		}
	}
	return replaced;
}

std::vector<Finding> ClassifyPacket(std::span<const uint32_t> packet, uint64_t va, const Options& opt) {
	BufferResult    res;
	Walker::Scratch scratch;
	Walker          walker(opt, res, false, scratch);
	walker.Walk(va, Walker::Words(packet.data(), packet.size()));
	return std::move(res.findings);
}

std::string Describe(const Finding& f) {
	char line[256];
	std::snprintf(line, sizeof(line), "0x%llx op 0x%02x %s%s: %s (addr 0x%llx, detail 0x%x)", static_cast<unsigned long long>(f.va), f.op,
	              Info(f.form).name, f.title ? " [title]" : " [libSceAgc]", f.form >= kOpDriverOwned ? OpcodeInfo(f.op).why : Info(f.form).reason,
	              static_cast<unsigned long long>(f.addr),
	              f.detail);
	return line;
}

void GpuWrittenBytes::Note(uint64_t lo, uint64_t hi, uint64_t mark, uint64_t frame, uint64_t packet) {
	if (hi <= lo) {
		return;
	}
	// The bytes of [lo, hi) leave the ranges that held them: a range across lo keeps its head, one across hi its tail.
	auto it = m_ranges.lower_bound(lo);
	if (it != m_ranges.begin()) {
		auto before = std::prev(it);
		if (before->second.hi > lo) {
			const Range whole = before->second;
			before->second.hi = lo;
			if (whole.hi > hi) {
				Range tail = whole;
				m_ranges.emplace(hi, tail);
			}
		}
	}
	it = m_ranges.lower_bound(lo);
	while (it != m_ranges.end() && it->first < hi) {
		if (it->second.hi > hi) {
			const Range tail = it->second;
			m_ranges.erase(it);
			m_ranges.emplace(hi, tail);
			break;
		}
		it = m_ranges.erase(it);
	}
	// Joined with a neighbour of the same scan that touches it.
	if (auto next = m_ranges.find(hi); next != m_ranges.end() && next->second.mark == mark) {
		hi = next->second.hi;
		m_ranges.erase(next);
	}
	if (auto at = m_ranges.lower_bound(lo); at != m_ranges.begin()) {
		auto before = std::prev(at);
		if (before->second.hi == lo && before->second.mark == mark) {
			lo = before->first;
			m_ranges.erase(before);
		}
	}
	m_ranges[lo] = Range {hi, mark, frame, packet};
}

bool GpuWrittenBytes::First(uint64_t lo, uint64_t hi, uint64_t finished, Write* out) const {
	auto it = m_ranges.upper_bound(lo);
	if (it != m_ranges.begin() && std::prev(it)->second.hi > lo) {
		--it;
	}
	for (; it != m_ranges.end() && it->first < hi; ++it) {
		if (it->second.mark > finished) {
			if (out != nullptr) {
				*out = Write {it->first, it->second.hi, it->second.mark, it->second.frame, it->second.packet};
			}
			return true;
		}
	}
	return false;
}

size_t GpuWrittenBytes::DropFinished(uint64_t finished) {
	return std::erase_if(m_ranges, [&](const auto& r) { return r.second.mark <= finished; });
}

} // namespace Libs::Graphics::NativeGpu::SafeForms
