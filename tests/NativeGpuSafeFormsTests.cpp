// The safe-forms scan (graphics/native_gpu/nativeSafeForms.h) on synthetic PM4: one or more packets per form of rule
// 7.2, both rings, and the walk through IBs, chains and REWIND. CPU only.

#include "graphics/native_gpu/nativePm4.h"
#include "graphics/native_gpu/nativeSafeForms.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <vector>

namespace SF = Libs::Graphics::NativeGpu::SafeForms;

// nativePm4.cpp is linked only for Pm4Forwarder::UconfigAllowed (the list the module mirrors).

namespace {

int g_checks = 0;

void Check(bool value, const char* message) {
	g_checks++;
	if (!value) {
		std::fprintf(stderr, "NativeGpuSafeFormsTests: failed: %s\n", message);
		std::abort();
	}
}

uint32_t Pkt3(uint32_t op, uint32_t body) {
	return 0xC0000000u | ((body - 1u) << 16u) | (op << 8u);
}

// Guest memory: buffers at fixed addresses.
struct Memory {
	std::map<uint64_t, std::vector<uint32_t>> blocks;

	// Options::view: the dwords in place when one block holds them all.
	const uint32_t* View(uint64_t va, uint64_t dwords) const {
		for (const auto& [base, w]: blocks) {
			if (va >= base && (va - base) % 4u == 0 && va + 4ull * dwords <= base + 4ull * w.size()) {
				return w.data() + (va - base) / 4u;
			}
		}
		return nullptr;
	}

	size_t Read(uint64_t va, void* dst, size_t bytes) const {
		for (const auto& [base, w]: blocks) {
			const uint64_t end = base + 4ull * w.size();
			if (va >= base && va < end) {
				const size_t n = std::min<size_t>(bytes, end - va);
				std::memcpy(dst, reinterpret_cast<const uint8_t*>(w.data()) + (va - base), n);
				return n;
			}
		}
		return 0;
	}
};

constexpr uint64_t kTop    = 0x100000000ull;
constexpr uint64_t kIb     = 0x200000000ull;
constexpr uint64_t kIb2    = 0x210000000ull;
constexpr uint64_t kTable  = 0x300000000ull;
constexpr uint64_t kLabel  = 0x400000000ull;

struct Scan {
	Memory          mem;
	SF::Options     opt;
	SF::BufferResult res;

	explicit Scan(SF::Ring ring = SF::Ring::Dcb) {
		opt.ring = ring;
		opt.read = [this](uint64_t va, void* dst, size_t bytes) { return mem.Read(va, dst, bytes); };
		// SF_TESTS_IN_PLACE=1: every walk reads in place where it can (Options::view), as the shadow's scan does.
		if (const char* v = std::getenv("SF_TESTS_IN_PLACE"); v != nullptr && v[0] == '1') {
			opt.view = [this](uint64_t va, uint64_t dwords) { return mem.View(va, dwords); };
		}
	}
	const SF::BufferResult& Run(const std::vector<uint32_t>& top) {
		mem.blocks[kTop] = top;
		res              = SF::ScanBuffer(kTop, static_cast<uint32_t>(top.size()), opt);
		return res;
	}
	uint32_t Count(SF::Form f) const { return res.counts[f]; }
	// Nothing but `f` (and the safe forms) found.
	bool Only(SF::Form f) const {
		for (size_t i = 0; i < SF::kFormCount; i++) {
			if (i != f && res.counts[i] != 0 && SF::Info(static_cast<SF::Form>(i)).strict) {
				return false;
			}
		}
		return res.counts[f] != 0;
	}
	bool Clean() const { return !res.Dangerous(SF::Rule::Strict); }
};

void Append(std::vector<uint32_t>& v, std::initializer_list<uint32_t> w) {
	v.insert(v.end(), w);
}

uint32_t Lo(uint64_t a) {
	return static_cast<uint32_t>(a);
}
uint32_t Hi(uint64_t a) {
	return static_cast<uint32_t>(a >> 32u);
}

std::vector<uint32_t> Wait(uint64_t addr, uint32_t function, uint32_t ref, uint32_t policy = 0, uint32_t space = 1) {
	return {Pkt3(0x3C, 6), function | (space << 4u) | (policy << 25u), Lo(addr), Hi(addr), ref, 0xffffffffu, 0x19};
}
std::vector<uint32_t> Wait64(uint64_t addr, uint32_t function, uint64_t ref) {
	return {Pkt3(0x93, 8), function | (1u << 4u), Lo(addr), Hi(addr), Lo(ref), Hi(ref), 0xffffffffu, 0xffffffffu, 0x19};
}
std::vector<uint32_t> WriteData(uint64_t addr, uint32_t value, uint32_t control = 0x00100500u) {
	return {Pkt3(0x37, 4), control, Lo(addr), Hi(addr), value};
}
std::vector<uint32_t> ReleaseMem(uint64_t addr, uint32_t data_sel, uint64_t data, uint32_t int_sel = 0, uint32_t index = 5) {
	return {Pkt3(0x49, 7), 0x14u | (index << 8u), (data_sel << 29u) | (int_sel << 24u) | (1u << 16u), Lo(addr), Hi(addr), Lo(data),
	        Hi(data), 0};
}
std::vector<uint32_t> Ib(uint64_t addr, uint32_t size, uint32_t vmid = 0, bool chain = false, uint32_t policy = 0) {
	return {Pkt3(0x3F, 3), Lo(addr), Hi(addr), size | (chain ? 1u << 20u : 0u) | (1u << 23u) | (vmid << 24u) | (policy << 28u)};
}

std::vector<uint32_t> Cat(std::initializer_list<std::vector<uint32_t>> parts) {
	std::vector<uint32_t> out;
	for (const auto& p: parts) {
		out.insert(out.end(), p.begin(), p.end());
	}
	return out;
}

void TestInfo() {
	for (size_t i = 0; i < SF::kFormCount; i++) {
		const SF::FormInfo& f = SF::Info(static_cast<SF::Form>(i));
		Check(f.name != nullptr && f.name[0] != '\0' && f.reason != nullptr && f.reason[0] != '\0', "every form has a name and a reason");
		Check((!f.any_gpu || f.relaxed) && (!f.relaxed || f.strict), "strict >= relaxed >= any GPU");
	}
	Check(!SF::Dangerous(SF::kSdkBarrier, SF::Rule::Relaxed) && SF::Dangerous(SF::kSdkBarrier, SF::Rule::Strict), "barrier: relaxed only");
	Check(!SF::Dangerous(SF::kWaitGpuSame, SF::Rule::Relaxed), "GPU-here wait: safe when relaxed");
	Check(SF::Dangerous(SF::kWaitGpuOther, SF::Rule::Relaxed) && !SF::Dangerous(SF::kWaitGpuOther, SF::Rule::AnyGpu),
	      "GPU-elsewhere wait: safe only under any GPU");
	Check(SF::Dangerous(SF::kWaitCpu, SF::Rule::AnyGpu) && SF::Dangerous(SF::kRewind, SF::Rule::AnyGpu), "CPU wait and REWIND: always");
}

void TestUconfigList() {
	using Libs::Graphics::NativeGpu::Pm4Forwarder;
	for (uint32_t reg = 0; reg < 0x4000u; reg++) {
		if (SF::DefaultUconfigAllowed(reg) != Pm4Forwarder::UconfigAllowed(reg)) {
			std::fprintf(stderr, "UCONFIG 0x%x: module %d, forwarder %d\n", reg, SF::DefaultUconfigAllowed(reg), Pm4Forwarder::UconfigAllowed(reg));
			Check(false, "the module's UCONFIG list is the forwarder's (with its defaults)");
		}
	}
	Check(!SF::DefaultUconfigAllowed(0x342) && SF::UconfigMarker(0x342) && SF::UconfigMarker(0x343) && !SF::UconfigMarker(0x348),
	      "0x342 is a tag, not on the list");
}

void TestOpcodes() {
	struct Case {
		uint32_t op;
		SF::Form form;
	};
	for (const Case c: {Case {0x39, SF::kMemSemaphore}, Case {0x3A, SF::kMultiInst}, Case {0x8E, SF::kLodStats}, Case {0x6B, SF::kOp6b},
	                    Case {0x2C, SF::kMultiIndirect}, Case {0x38, SF::kMultiIndirect}, Case {0x8B, SF::kOpDriverOwned},
	                    Case {0x8C, SF::kOpNotProbed}, Case {0x47, SF::kUnknownOpcode}, Case {0x68, SF::kSetConfig},
	                    Case {0x28, SF::kContextControl}, Case {0x5F, SF::kContextControl}, Case {0x61, SF::kContextControl}}) {
		Scan s;
		s.Run({Pkt3(c.op, 2), 0x20ad, 0});
		Check(s.Only(c.form), "a dangerous opcode on the gfx ring");
		Check(s.res.Dangerous(SF::Rule::Strict) && s.res.Dangerous(SF::Rule::AnyGpu), "dangerous under every rule");
	}
	{
		Scan s;
		s.Run({0x00002000u, 0x1});
		Check(s.Only(SF::kNotType3), "a type-0 header");
	}
	{
		Scan s;
		s.Run({0x80000000u, 0xffff1000u, Pkt3(0x10, 3), 1, 2, 3, Pkt3(0x2D, 2), 3, 2});
		Check(s.Clean() && s.res.dwords == 9, "fillers, the one-dword NOP, a NOP and a draw: nothing");
	}
	{
		Scan s;
		s.Run({Pkt3(0x2D, 4), 3, 2});
		Check(s.Only(SF::kPacketTruncated), "a packet past the end of the buffer");
	}
	{
		Scan s(SF::Ring::Acb);
		s.Run({Pkt3(0x2D, 2), 3, 2});
		Check(s.Only(SF::kGraphicsOnAcb), "a draw in a compute buffer");
		s.Run({Pkt3(0x8E, 2), 0, 0});
		Check(s.Only(SF::kGraphicsOnAcb), "GET_LOD_STATS in a compute buffer: graphics-only");
		s.Run({Pkt3(0x5D, 4), 0x40000003u, 0, 1, 1});
		Check(s.Only(SF::kGraphicsOnAcb), "PRIME_UTCL2 in a compute buffer: graphics-only");
		s.Run({Pkt3(0x91, 3), Lo(kTable), Hi(kTable), 0});
		Check(s.Only(SF::kGraphicsOnAcb), "INDEX_ATTRIBUTES_INDIRECT in a compute buffer: graphics-only");
	}
	{
		// The library's forms on the gfx ring (probes op5d, op91): known to the stock CP, nothing to name.
		Scan s;
		s.Run({Pkt3(0x5D, 4), 0x40000000u | (1u << 3u) | 3u, 0, 1, 1});
		Check(s.Clean() && s.res.findings.empty(), "PRIME_UTCL2 on the gfx ring");
		s.Run({Pkt3(0x91, 3), Lo(kTable), Hi(kTable), 0});
		Check(s.Clean() && s.res.findings.empty(), "INDEX_ATTRIBUTES_INDIRECT on the gfx ring, its entry unreadable or not");
	}
	{
		// EVENT_INDEX 6: DATA_SEL 0 on gfx is OPCODE_ERROR; DATA_SEL 1 is fine; on MEC index 6 is an EOP.
		Scan s;
		s.Run(ReleaseMem(kLabel, 0, 0, 0, 6));
		Check(s.Only(SF::kEventIndex6), "RELEASE_MEM EVENT_INDEX 6 without data on gfx");
		s.Run(ReleaseMem(kLabel, 1, 1, 0, 6));
		Check(s.Clean(), "EVENT_INDEX 6 with DATA_SEL 1");
		s.Run({Pkt3(0x46, 1), 0x28u | (6u << 8u)});
		Check(s.Only(SF::kEventIndex6), "EVENT_WRITE EVENT_INDEX 6 on gfx");
		Scan a(SF::Ring::Acb);
		a.Run(ReleaseMem(kLabel, 0, 0, 0, 6));
		Check(a.Clean(), "EVENT_INDEX 6 on MEC runs as an EOP");
	}
}

void TestWaits() {
	{
		Scan s;
		s.Run(Wait(kLabel, 3, 1));
		Check(s.Only(SF::kWaitCpu) && s.res.Dangerous(SF::Rule::Relaxed) && s.res.Dangerous(SF::Rule::AnyGpu), "a wait nobody on the GPU writes");
		Check(s.res.findings[0].addr == kLabel, "the finding names the polled word");
	}
	{
		Scan s;
		s.Run(Cat({WriteData(kLabel, 1), Wait(kLabel, 3, 1)}));
		Check(s.Only(SF::kWaitGpuSame) && !s.res.Dangerous(SF::Rule::Relaxed) && s.res.Dangerous(SF::Rule::Strict),
		      "WRITE_DATA 1, then wait == 1: GPU only, relaxed-safe");
	}
	{
		Scan s;
		s.Run(Cat({WriteData(kLabel, 0), Wait(kLabel, 3, 1)}));
		Check(s.Only(SF::kWaitGpuUnproven) && s.res.Dangerous(SF::Rule::AnyGpu), "a zero written, then wait == 1: the CPU may be the releaser");
	}
	{
		Scan s;
		s.Run(Cat({Wait(kLabel, 3, 1), WriteData(kLabel, 1)}));
		Check(s.Only(SF::kWaitCpu), "the GPU write after the wait does not release it");
	}
	{
		Scan s;
		s.Run(Cat({ReleaseMem(kLabel, 2, 0x500000001ull), Wait64(kLabel, 3, 0x500000001ull)}));
		Check(s.Only(SF::kWaitGpuSame), "64-bit RELEASE_MEM, then the 64-bit wait on it");
		s.Run(Cat({ReleaseMem(kLabel, 1, 1), Wait64(kLabel, 3, 0x1ull)}));
		Check(s.Only(SF::kWaitGpuUnproven), "only the low half written by the GPU");
		s.Run(Cat({ReleaseMem(kLabel, 1, 7), Wait(kLabel, 5, 5)}));
		Check(s.Only(SF::kWaitGpuSame), "GREATER_EQUAL: 7 >= 5");
		s.Run(Cat({ReleaseMem(kLabel, 3, 0), Wait(kLabel, 5, 5)}));
		Check(s.Only(SF::kWaitGpuUnproven) && s.Count(SF::kClockRead) == 1, "a clock written: value unknown");
	}
	{
		Scan s;
		s.Run(Cat({{Pkt3(0x1E, 8), 0x40000267u, Lo(kLabel), Hi(kLabel), 1, 0, 0, 0, 6}, Wait(kLabel, 3, 1)}));
		Check(s.Only(SF::kWaitGpuUnproven), "after ATOMIC_MEM the value is unknown");
	}
	{
		Scan s;
		// DMA_DATA of immediate 1 over 64 bytes, then a wait on a word inside.
		s.Run(Cat({{Pkt3(0x50, 6), (2u << 29u) | (3u << 20u) | (1u << 31u), 1, 0, Lo(kLabel), Hi(kLabel), 64}, Wait(kLabel + 8, 3, 1)}));
		Check(s.Only(SF::kWaitGpuSame), "DMA_DATA fill releases a wait inside it");
	}
	{
		Scan s;
		s.opt.gpu_elsewhere = [](uint64_t a) { return a == kLabel; };
		s.Run(Wait(kLabel, 3, 1));
		Check(s.Only(SF::kWaitGpuOther) && s.res.Dangerous(SF::Rule::Relaxed) && !s.res.Dangerous(SF::Rule::AnyGpu),
		      "another ring's GPU writer: safe only under any GPU");
	}
	{
		Scan s;
		s.Run(Wait(kLabel, 3, 1, 3));
		Check(s.Count(SF::kWaitBypass) == 1 && s.Clean(), "a BYPASS wait is not on the list");
		s.Run(Wait(kLabel, 3, 1, 1));
		Check(s.Only(SF::kWaitCpu), "STREAM counts as LRU");
		s.Run(Wait(0x2000, 3, 1, 0, 0));
		Check(s.Only(SF::kRegisterSource), "a wait on a register");
		s.Run(Wait(kLabel, 0, 1));
		Check(s.res.findings.empty(), "function ALWAYS is no wait");
		s.Run(Wait(kLabel, 7, 1));
		Check(s.Only(SF::kWaitCpu), "the reserved function stays dangerous");
	}
}

// A WRITE_DATA of more than two dwords is one write, and a wait on a dword of it reads the packet's.
void TestWriteBlocks() {
	const auto block = [](uint64_t addr, const std::vector<uint32_t>& data) {
		std::vector<uint32_t> v = {Pkt3(0x37, 3u + static_cast<uint32_t>(data.size())), 0x00100500u, Lo(addr), Hi(addr)};
		v.insert(v.end(), data.begin(), data.end());
		return v;
	};
	for (const bool in_place: {false, true}) {
		Scan s;
		if (in_place) {
			s.opt.view = [&s](uint64_t va, uint64_t dwords) { return s.mem.View(va, dwords); };
		}
		const auto one = block(kLabel, {1, 2, 3, 4});
		s.Run(Cat({{Pkt3(0x2F, 1), 1}, one, Wait(kLabel + 8, 3, 3)}));
		Check(s.Only(SF::kWaitGpuSame), "a wait on the block's third dword, met");
		Check(s.res.gpu_writes.size() == 1 && s.res.gpu_writes[0].lo == kLabel && s.res.gpu_writes[0].hi == kLabel + 16 &&
		          s.res.gpu_writes[0].va == kTop + 8 && s.res.gpu_writes[0].block,
		      "the block is one write");
		s.Run(Cat({one, Wait(kLabel + 8, 3, 9)}));
		Check(s.Only(SF::kWaitGpuUnproven), "... not met");
		s.Run(Cat({one, Wait(kLabel + 16, 3, 4)}));
		Check(s.Only(SF::kWaitCpu), "a wait right behind the block");
		s.Run(Cat({one, Wait64(kLabel + 8, 3, 0x400000003ull)}));
		Check(s.Only(SF::kWaitGpuSame), "a 64-bit wait on two of its dwords");
		s.Run(Cat({one, WriteData(kLabel + 8, 7), Wait(kLabel + 8, 3, 7)}));
		Check(s.Only(SF::kWaitGpuSame), "a later write of the dword decides");
		s.Run(Cat({WriteData(kLabel + 8, 7), one, Wait(kLabel + 8, 3, 7)}));
		Check(s.Only(SF::kWaitGpuUnproven), "an earlier one does not");
		s.Run(Cat({one, block(kLabel + 4, {5, 6, 7}), Wait(kLabel + 8, 3, 6)}));
		Check(s.Only(SF::kWaitGpuSame), "the newer of two blocks decides");
		s.Run(Cat({block(kLabel + 4096 - 8, {1, 2, 3, 4}), Wait(kLabel + 4096 + 4, 3, 4)}));
		Check(s.Only(SF::kWaitGpuSame), "a block across a page");
		// DMA_DATA of immediate 5 over 1 MiB between the block and the wait, and before both.
		const std::vector<uint32_t> fill = {Pkt3(0x50, 6), (2u << 29u) | (3u << 20u) | (1u << 31u), 5, 0, Lo(kLabel), Hi(kLabel), 0x100000};
		s.Run(Cat({one, fill, Wait(kLabel + 8, 3, 5)}));
		Check(s.Only(SF::kWaitGpuSame), "a long fill over the block decides");
		s.Run(Cat({fill, one, Wait(kLabel + 8, 3, 3)}));
		Check(s.Only(SF::kWaitGpuSame), "the block over a long fill does");
		s.Run(Cat({WriteData(kLabel, 1), {Pkt3(0x37, 5), 0x00100500u, Lo(kLabel + 8), Hi(kLabel + 8), 1, 0}}));
		Check(s.res.gpu_writes.size() == 3 && !s.res.gpu_writes[1].block, "one or two dwords are labels, each its own write");
	}
	// Data built with thousands of blocks, and as many waits on a label written before them.
	std::vector<uint32_t> many = WriteData(kLabel, 1);
	const std::vector<uint32_t> data(60, 2u);
	for (uint32_t i = 0; i < 4000; i++) {
		const auto b = block(kLabel + 0x1000 + 240ull * i, data);
		many.insert(many.end(), b.begin(), b.end());
		const auto w = Wait(kLabel, 3, 1);
		many.insert(many.end(), w.begin(), w.end());
	}
	Scan s;
	s.Run(many);
	Check(s.Only(SF::kWaitGpuSame) && s.res.counts[SF::kWaitGpuSame] == 4000 && s.res.gpu_writes.size() == 4001, "thousands of blocks");
}

// The SDK barrier: NOP holding the label, zero, RELEASE_MEM 1, 0x342 begin tag, wait == 1, end tag.
std::vector<uint32_t> Barrier(uint64_t base, bool dma, uint32_t rel_data = 1, bool confirm = true, bool end_tag = true, uint32_t label_dw = 2) {
	const uint64_t label = base + 4ull * label_dw;
	std::vector<uint32_t> v = {Pkt3(0x10, 9), 1, 0xdead, 3, 1, 1, 1, 0xd00, 0x750, 1};
	if (dma) {
		Append(v, {Pkt3(0x50, 6), (1u << 31u) | (2u << 29u) | (3u << 20u), 0, 0, Lo(label), Hi(label), 4});
	} else {
		const auto w = WriteData(label, 0, confirm ? 0x00100200u : 0x00000200u);
		v.insert(v.end(), w.begin(), w.end());
	}
	const auto r = ReleaseMem(label, 1, rel_data);
	v.insert(v.end(), r.begin(), r.end());
	Append(v, {Pkt3(0x79, 3) | 4u, 0x342, 0xc8010005u, Lo(label)});
	const auto w = Wait(label, 3, 1);
	v.insert(v.end(), w.begin(), w.end());
	if (end_tag) {
		Append(v, {Pkt3(0x79, 2) | 4u, 0x342, 0xc8000000u});
	}
	return v;
}

void TestBarrier() {
	for (bool dma: {false, true}) {
		Scan s;
		s.Run(Barrier(kTop, dma));
		Check(s.Count(SF::kSdkBarrier) == 1 && s.Count(SF::kUconfigMarker) == 2, "the barrier and its two tags");
		Check(s.res.Dangerous(SF::Rule::Strict) && !s.res.Dangerous(SF::Rule::Relaxed), "the barrier: strict sends it, relaxed passes it");
		s.opt.hle = [](uint64_t) { return false; };
		s.Run(Barrier(kTop, dma));
		Check(s.res.findings[0].title, "no libSceAgc range: the title's dwords");
		s.opt.hle = [](uint64_t) { return true; };
		s.Run(Barrier(kTop, dma));
		Check(!s.res.findings[0].title, "libSceAgc's dwords");
	}
	{
		Scan s;
		s.Run(Barrier(kTop, false, 1, false));
		Check(s.Count(SF::kSdkBarrier) == 0 && s.Count(SF::kWaitGpuSame) == 1, "no WR_CONFIRM on the zero: not the template");
		s.Run(Barrier(kTop, false, 1, true, false));
		Check(s.Count(SF::kSdkBarrier) == 0 && s.Count(SF::kWaitGpuSame) == 1, "no end tag: not the template");
		s.Run(Barrier(kTop, false, 1, true, true, 12));
		Check(s.Count(SF::kSdkBarrier) == 0, "label outside the NOP: not the template");
		s.Run(Barrier(kTop, false, 2));
		Check(s.Count(SF::kSdkBarrier) == 0 && s.Count(SF::kWaitGpuUnproven) == 1, "RELEASE_MEM 2, wait == 1: never released by the GPU");
	}
	{
		Scan s(SF::Ring::Acb);
		s.Run(Barrier(kTop, true));
		Check(s.Count(SF::kSdkBarrier) == 1 && s.Count(SF::kUconfigMarkerAcb) == 2 && s.res.Dangerous(SF::Rule::Relaxed),
		      "on MEC the tags themselves are dangerous");
	}
}

void TestRewind() {
	{
		Scan s;
		s.Run({Pkt3(0x59, 1), 0x00000000u, Pkt3(0x39, 2), 0, 0});
		Check(s.Only(SF::kRewind) && s.Count(SF::kMemSemaphore) == 0, "a REWIND not yet valid: the CP waits, the rest is not written");
		Check(s.res.findings[0].detail == 0 && s.res.findings[0].addr == kTop + 4, "REWIND polls its own body dword");
		s.Run({Pkt3(0x59, 1), 0x80000000u, Pkt3(0x39, 2), 0, 0});
		Check(s.Count(SF::kRewind) == 1 && s.Count(SF::kMemSemaphore) == 1, "a valid REWIND: the walk goes on");
	}
	{
		Scan s;
		s.mem.blocks[kIb] = {Pkt3(0x59, 1), 0x80000000u};
		s.Run(Ib(kIb, 2, 0, false, 3));
		Check(s.Count(SF::kRewindBypass) == 1 && s.Clean(), "REWIND in a BYPASS IB");
		s.Run(Ib(kIb, 2, 0, false, 1));
		Check(s.Only(SF::kRewind), "REWIND in a STREAM IB");
	}
}

void TestRegisters() {
	{
		Scan s;
		s.Run({Pkt3(0x40, 5), 0x00000500u, 0x2000, 0, Lo(kLabel), Hi(kLabel)});
		Check(s.Only(SF::kRegisterSource), "COPY_DATA from a register");
		s.Run({Pkt3(0x40, 5), 0x00000504u, 0x0, 0, Lo(kLabel), Hi(kLabel)});
		Check(s.Only(SF::kRegisterSource), "COPY_DATA from a performance counter");
		s.Run({Pkt3(0x40, 5), 0x00000001u, Lo(kLabel), Hi(kLabel), 0x2000, 0});
		Check(s.Only(SF::kRegisterDest), "COPY_DATA into a register");
		s.Run({Pkt3(0x40, 5), 0x00010509u, 0, 0, Lo(kLabel), Hi(kLabel)});
		Check(s.Count(SF::kClockRead) == 1 && s.res.findings[0].detail == 1 && s.Clean(), "a clock read, first in the buffer: safe, noted");
		s.Run(Cat({{Pkt3(0x2D, 2), 3, 2}, ReleaseMem(kLabel, 3, 0)}));
		Check(s.Count(SF::kClockRead) == 1 && s.res.findings[0].detail == 0 && s.Clean(), "a clock read later in the buffer");
	}
	{
		Scan s;
		s.Run({Pkt3(0x37, 4), 0x00000000u, 0xa1b3, 0, 1});
		Check(s.Clean(), "WRITE_DATA into a context register");
		s.Run({Pkt3(0x37, 4), 0x00000000u, 0x2e00, 0, 1});
		Check(s.Clean(), "WRITE_DATA into an SH register");
		s.Run({Pkt3(0x37, 4), 0x00000000u, 0xc242, 0, 1});
		Check(s.Clean(), "WRITE_DATA into an allowed UCONFIG register");
		s.Run({Pkt3(0x37, 4), 0x00000000u, 0x2200, 0, 1});
		Check(s.Only(SF::kRegisterWrite), "WRITE_DATA into a config register");
		s.Run({Pkt3(0x37, 4), 0x00000000u, 0xc100, 0, 1});
		Check(s.Only(SF::kRegisterWrite), "WRITE_DATA into UCONFIG off the list");
		s.Run({Pkt3(0x37, 4), 0x00000000u, 0xc343, 0, 1});
		Check(s.Count(SF::kUconfigMarker) == 1 && s.Clean(), "WRITE_DATA of the 0x343 tag on gfx");
		Scan a(SF::Ring::Acb);
		a.Run({Pkt3(0x37, 4), 0x00000000u, 0xc343, 0, 1});
		Check(a.Only(SF::kUconfigMarkerAcb), "the 0x343 tag on MEC");
		a.Run({Pkt3(0x37, 4), 0x00000000u, 0x2e00, 0, 1});
		Check(a.Only(SF::kRegisterWrite), "WRITE_DATA into a register on MEC");
	}
	{
		// DMA_DATA: the pre-op form (SAS, source 0x30148) runs on gfx, not on MEC; another register transfer is unprobed.
		const std::vector<uint32_t> preop = {Pkt3(0x50, 6), 0x00000000u, 0x30148, 0, Lo(kLabel), Hi(kLabel), (1u << 26u) | 4u};
		const std::vector<uint32_t> das   = {Pkt3(0x50, 6), 0x00000000u, Lo(kLabel), Hi(kLabel), 0x2000, 0, (1u << 27u) | 4u};
		Scan s;
		s.Run(preop);
		Check(s.Clean(), "the atomic's pre-op result on gfx");
		s.Run(das);
		Check(s.Only(SF::kDmaRegister), "DMA_DATA into a register");
		Scan a(SF::Ring::Acb);
		a.Run(preop);
		Check(a.Only(SF::kDmaPreopAcb), "the pre-op result on MEC");
	}
}

void TestUconfig() {
	Scan s;
	s.Run({Pkt3(0x79, 3), 0x242, 4, 0});
	Check(s.Clean(), "VGT_PRIMITIVE_TYPE and VGT_INDEX_TYPE");
	s.Run({Pkt3(0x79, 2) | 4u, 0x342, 0xc8000000u});
	Check(s.Count(SF::kUconfigMarker) == 1 && s.Clean(), "the 0x342 tag on gfx runs as written");
	s.Run({Pkt3(0x79, 2), 0x0a2, 1});
	Check(s.Only(SF::kUconfigOff), "UCONFIG off the list");
	s.Run({Pkt3(0x79, 3), 0x341, 1, 1});
	Check(s.Count(SF::kUconfigMarker) == 1 && s.Count(SF::kUconfigOff) == 0, "0x341..0x342: tags only");
	s.Run({Pkt3(0x7A, 2), 0x20000243u, 1});
	Check(s.Clean(), "SET_UCONFIG_REG_INDEX of VGT_INDEX_TYPE");
	s.opt.uconfig_allowed = [](uint32_t reg) { return reg == 0x0a2; };
	s.Run({Pkt3(0x79, 2), 0x0a2, 1});
	Check(s.Clean(), "the caller's list replaces the default");
	Scan a(SF::Ring::Acb);
	a.Run({Pkt3(0x79, 2), 0x342, 0xce800000u});
	Check(a.Only(SF::kUconfigMarkerAcb), "0x342 on MEC stops the queue");
	a.Run({Pkt3(0x79, 2), 0x242, 4});
	Check(a.Only(SF::kUconfigOff), "geometry state on MEC");
	a.Run({Pkt3(0x79, 3), 0x380, 1, 2});
	Check(a.Clean(), "TA_CS_BC_BASE_ADDR on MEC");
}

void TestTables() {
	const std::vector<uint32_t> load = {Pkt3(0x64, 4), Lo(kTable), Hi(kTable), 0x80000000u, 3u};
	Scan s;
	s.mem.blocks[kTable] = {0x242, 4, 0xffffffffu, 0, 0x25b, 1};
	s.Run(load);
	Check(s.Clean(), "a UCONFIG table on the list (a skipped pair too)");
	s.mem.blocks[kTable] = {0x242, 4, 0x0a2, 0, 0x25b, 1};
	s.Run(load);
	Check(s.Only(SF::kTableUconfigOff) && s.res.findings[0].detail == 0x0a2 && s.res.findings[0].addr == kTable, "a table off the list");
	s.mem.blocks[kTable] = {0x242, 4};
	s.Run(load);
	Check(s.Only(SF::kTableUnreadable), "a table cut short");
	s.mem.blocks.erase(kTable);
	s.Run(load);
	Check(s.Only(SF::kTableUnreadable), "a table not in memory");
	s.Run({Pkt3(0x9F, 4), Lo(kTable), Hi(kTable), 0x80000000u, 3u});
	Check(s.Clean(), "a context table: no difference on stock (regindex)");
	s.Run({Pkt3(0x63, 4), Lo(kTable), Hi(kTable), 0x80000000u, 3u});
	Check(s.Clean(), "an SH table");
	Scan a(SF::Ring::Acb);
	a.mem.blocks[kTable] = {0x342, 4, 0x380, 0, 0xffffffffu, 0};
	a.Run(load);
	Check(a.Count(SF::kUconfigMarkerAcb) == 1, "a tag in a compute table");
	a.mem.blocks[kTable] = {0x242, 4};
	a.Run({Pkt3(0x64, 4), Lo(kTable), Hi(kTable), 0x80000000u, 1u});
	Check(a.Only(SF::kTableUconfigOff), "geometry state in a compute table");
}

void TestIndirect() {
	{
		Scan s;
		s.mem.blocks[kIb] = {Pkt3(0x39, 2), 0, 0};
		s.Run(Cat({Ib(kIb, 3), {Pkt3(0x3A, 2), 0, 0}}));
		Check(s.Count(SF::kIndirectTitleForm) == 0 && s.Count(SF::kMemSemaphore) == 1 && s.Count(SF::kMultiInst) == 1 && s.res.targets == 1,
		      "an IB with VMID 0 is walked, and the caller goes on after it");
		s.Run(Cat({Ib(kIb, 3, 0xF), {Pkt3(0x3A, 2), 0, 0}}));
		Check(s.Count(SF::kIndirectTitleForm) == 1 && s.Count(SF::kMemSemaphore) == 1, "the title's form (VMID 0xF), walked too");
		s.Run(Cat({Ib(kIb, 3, 0, true), {Pkt3(0x3A, 2), 0, 0}}));
		Check(s.Count(SF::kMemSemaphore) == 1 && s.Count(SF::kMultiInst) == 0, "after a chain the buffer does not go on");
		s.Run(Ib(kIb + 0x1000, 3));
		Check(s.Only(SF::kIndirectUnreadable), "an IB target not in memory");
		s.Run(Ib(kIb, 0));
		Check(s.Clean() && s.res.targets == 0, "a size-0 IB is skipped");
	}
	{
		// A chain back to itself: the walk ends.
		Scan s;
		s.mem.blocks[kIb] = Ib(kIb, 4, 0, true);
		s.Run(Ib(kIb, 4, 0, true));
		Check(s.Clean() && s.res.targets == 1, "a chain loop ends");
	}
	{
		// Depth: IB in IB in IB... past max_depth.
		Scan s;
		s.opt.max_depth = 2;
		s.mem.blocks[kIb]  = Ib(kIb2, 4);
		s.mem.blocks[kIb2] = Ib(kLabel, 4);
		s.mem.blocks[kLabel] = {Pkt3(0x10, 1), 0};
		s.Run(Ib(kIb, 4));
		Check(s.Only(SF::kIndirectUnreadable), "nesting past the limit");
	}
	{
		// COND_INDIRECT_BUFFER: then and else both walked, the caller goes on.
		Scan s;
		s.mem.blocks[kIb]  = {Pkt3(0x39, 2), 0, 0};
		s.mem.blocks[kIb2] = {Pkt3(0x3A, 2), 0, 0};
		s.Run({Pkt3(0x3F, 13), 1, Lo(kLabel), Hi(kLabel), 1, 0, 1, 0, Lo(kIb), Hi(kIb), 3u | (1u << 23u), Lo(kIb2), Hi(kIb2),
		       3u | (0xFu << 24u), Pkt3(0x8E, 2), 0, 0});
		Check(s.Count(SF::kMemSemaphore) == 1 && s.Count(SF::kMultiInst) == 1 && s.Count(SF::kLodStats) == 1 &&
		          s.Count(SF::kIndirectTitleForm) == 1,
		      "COND_IB: both targets and on");
		s.Run({Pkt3(0x3F, 5), 0, 0, 0, 0, 0});
		Check(s.Only(SF::kIndirectUnreadable), "a 0x3F of neither form");
	}
	{
		// A write in the IB releases a wait after it in the caller.
		Scan s;
		s.mem.blocks[kIb] = WriteData(kLabel, 1);
		s.Run(Cat({Ib(kIb, 5), Wait(kLabel, 3, 1)}));
		Check(s.Only(SF::kWaitGpuSame), "the writer inside the called IB");
	}
	{
		Scan a(SF::Ring::Acb);
		a.mem.blocks[kIb] = {Pkt3(0x10, 1), 0};
		a.Run(Ib(kIb, 2));
		Check(a.Only(SF::kIndirectAcb), "an IB on MEC, even with VMID 0");
		a.Run(Ib(kIb, 2, 0xF, true));
		Check(a.Only(SF::kIndirectAcb), "the AcbJump chain on MEC");
	}
}

void TestRest() {
	{
		Scan s;
		s.Run(ReleaseMem(kLabel, 1, 1, 2));
		Check(s.Only(SF::kIntRelease), "RELEASE_MEM INT_SEL 2 on gfx");
		s.Run(ReleaseMem(kLabel, 0, 0, 4));
		Check(s.Only(SF::kIntRelease), "INT_SEL 4 without data");
		Scan a(SF::Ring::Acb);
		a.Run(ReleaseMem(kLabel, 1, 1, 2));
		Check(a.Only(SF::kIntRelease), "INT_SEL on MEC: cut, the passthrough raises it");
	}
	{
		Scan s;
		const std::vector<uint32_t> push = {Pkt3(0x12, 1), 1}, pop = {Pkt3(0x12, 1), 2}, clear = {Pkt3(0x12, 1), 0};
		s.Run(Cat({push, {Pkt3(0x2D, 2), 3, 2}, pop}));
		Check(s.Clean(), "a push and its pop in the buffer");
		s.Run(clear);
		Check(s.Clean(), "a plain CLEAR_STATE");
		s.Run(pop);
		Check(s.Only(SF::kClearStatePushPop), "a pop of a push before the buffer");
		s.Run(push);
		Check(s.Only(SF::kClearStatePushPop), "a push left open");
		s.Run(Cat({push, push, pop, pop}));
		Check(s.Count(SF::kClearStatePushPop) >= 2, "nested push/pop");
	}
	{
		Scan a(SF::Ring::Acb);
		a.Run({Pkt3(0x15, 4), 1, 1, 1, 0x2041});
		Check(a.Only(SF::kDispatchTunnelAcb), "DISPATCH_DIRECT with TUNNEL_ENABLE on MEC");
		a.Run({Pkt3(0x15, 4), 1, 1, 1, 0x0041});
		Check(a.Clean(), "without bit 13");
		a.Run({Pkt3(0x16, 3), Lo(kLabel), Hi(kLabel), 0x2041});
		Check(a.Only(SF::kDispatchTunnelAcb), "DISPATCH_INDIRECT with bit 13");
		Scan s;
		s.Run({Pkt3(0x15, 4), 1, 1, 1, 0x2041});
		Check(s.Clean(), "bit 13 on gfx: no TUNNEL form");
	}
}

// libSceAgc's tags in a compute buffer: NOPs of the same size and body, which the scanner counts as safe and which still
// make the forms the tags are part of.
std::vector<uint32_t> StandIns(std::vector<uint32_t> v) {
	for (size_t p = 0; p < v.size();) {
		const size_t len = ((v[p] >> 16u) & 0x3fffu) + 2u;
		SF::StandInForTag(v.data() + p, v.size() - p);
		p += len;
	}
	return v;
}

void TestTagStandIns() {
	{
		std::vector<uint32_t> t3 = {0xc0017904u, 0x342u, 0xc2000000u};
		Check(SF::StandInForTag(t3.data(), t3.size()) && t3[0] == 0xc0011000u && t3[1] == 0x342u && t3[2] == 0xc2000000u,
		      "a 3-dword tag: a 3-dword NOP, its body kept");
		Check(SF::TagStandIn(t3[0], t3.data() + 1, 2) && SF::Tag(t3[0], t3.data() + 1, 2) && !SF::TagAsWritten(t3[0], t3.data() + 1, 2),
		      "and it is the stand-in");
		std::vector<uint32_t> t4 = {0xc0027900u, 0x342u, 0xc1008000u, 0x6261u};
		Check(SF::StandInForTag(t4.data(), t4.size()) && t4[0] == 0xc0021000u, "a 4-dword tag: a 4-dword NOP");
		std::vector<uint32_t> wd = {0xc0043700u, 0x06010000u, 0xc343u, 0u, 1u, 2u};
		Check(SF::StandInForTag(wd.data(), wd.size()) && wd[0] == 0xc0041000u && SF::TagPayloadStandIn(wd[0], wd.data() + 1, 5),
		      "the payload's WRITE_DATA to 0xc343: a NOP of its size");
		std::vector<uint32_t> other = {0xc0017900u, 0x240u, 1u};
		Check(!SF::StandInForTag(other.data(), other.size()) && other[0] == 0xc0017900u, "another UCONFIG register is left");
		std::vector<uint32_t> over = {0xc0027900u, 0x347u, 1u, 2u};
		Check(!SF::StandInForTag(over.data(), over.size()), "a run past 0x347 is left");
		const auto mem = WriteData(kLabel, 1);
		std::vector<uint32_t> m(mem.begin(), mem.end());
		Check(!SF::StandInForTag(m.data(), m.size()), "a WRITE_DATA to memory is left");
		std::vector<uint32_t> cut = {0xc0027900u, 0x342u, 1u};
		Check(!SF::StandInForTag(cut.data(), cut.size()), "a packet cut off is left");
		Check(!SF::TagStandIn(0xc0011004u, t3.data() + 1, 2), "a NOP with a type in bits 7:2 is no stand-in");
		const uint32_t zero[2] = {0u, 0u};
		Check(!SF::TagStandIn(0xc0011000u, zero, 2), "nor a NOP with another body");
	}
	{
		Scan a(SF::Ring::Acb);
		a.Run(StandIns({0xc0017900u, 0x342u, 0xc2000000u, 0xc0043700u, 0x06010000u, 0xc343u, 0u, 1u, 2u}));
		Check(a.Clean() && a.Count(SF::kTagStandIn) == 2 && a.Count(SF::kUconfigMarkerAcb) == 0, "stand-ins on MEC: counted, safe");
		Check(SF::AcbDirect(a.res, 1), "an ACB of stand-ins goes as written");
	}
	{
		Scan a(SF::Ring::Acb);
		a.Run(StandIns(Barrier(kTop, true)));
		Check(a.Count(SF::kSdkBarrier) == 1 && a.Count(SF::kTagStandIn) == 2 && a.Count(SF::kUconfigMarkerAcb) == 0,
		      "the barrier with its tags as stand-ins is still the barrier");
		Check(SF::AcbDirect(a.res, 1), "and goes as written");
		a.Run(Barrier(kTop, true));
		Check(!SF::AcbDirect(a.res, 1) && SF::AcbDirect(a.res, 2), "with the tags as written the passthrough leaves them out");
	}
	{
		Check(SF::ComputeInitiator(0xa079u) == 0x8079u && SF::ComputeInitiator(0x41u) == 0x41u, "bit 13 off, the rest kept");
		Scan a(SF::Ring::Acb);
		a.Run({Pkt3(0x15, 4), 1, 1, 1, SF::ComputeInitiator(0x2041u)});
		Check(a.Clean(), "a dispatch with the compute initiator");
	}
	{
		Scan a(SF::Ring::Acb);
		a.Run(Wait(kLabel, 3, 1));
		Check(!SF::AcbDirect(a.res, 1) && SF::AcbDirect(a.res, 2), "a wait on a word the CPU writes: as written only with the ring-level gate");
		a.Run(Cat({WriteData(kLabel, 1), Wait(kLabel, 3, 1)}));
		Check(SF::AcbDirect(a.res, 1), "a wait the buffer's own GPU write releases: as written");
		a.Run({Pkt3(0x15, 4), 1, 1, 1, 0x2041});
		Check(!SF::AcbDirect(a.res, 1) && SF::AcbDirect(a.res, 2), "bit 13 never as written");
	}
	{
		// A compute buffer's plan (acb_plan): segments, a wait on another ring's work cut after its segment, its own
		// GPU writer's wait kept in it, the SH writes kept.
		static const std::bitset<1024> none, all = std::bitset<1024>().set();
		Scan a(SF::Ring::Acb);
		a.opt.plan     = true;
		a.opt.keep_ctx = &none;
		a.opt.keep_sh  = &all;
		a.opt.gpu_elsewhere = [](uint64_t addr) { return addr == kLabel; };
		const std::vector<uint32_t> buf = Cat({{Pkt3(0x76, 2), 0x240u, 7u}, Wait(kLabel, 3, 1), WriteData(kLabel + 8, 1), Wait(kLabel + 8, 3, 1),
		                                       {Pkt3(0x15, 4), 1, 1, 1, 0x41u}});
		a.Run(buf);
		Check(a.res.plan.refuse == SF::Refuse::NotGraphics, "no compute buffer's plan without acb_plan");
		a.opt.acb_plan = true;
		a.Run(buf);
		const SF::Plan& p = a.res.plan;
		Check(SF::AcbDirect(a.res, 1) && p.refuse == SF::Refuse::None && p.Count(SF::Item::AfterWait) == 1 && p.Count(SF::Item::Segment) == 2 &&
		          p.segment_dw == buf.size(),
		      "acb plan: two segments, cut after the other ring's wait");
		bool other = false, own = false;
		for (const SF::PlanWait& w: p.segment_waits) {
			other = other || (w.addr == kLabel && w.kind == SF::Item::AfterWait && w.item == 0);
			own   = own || (w.addr == kLabel + 8 && w.kind == SF::Item::Segment && w.item == 2);
		}
		Check(other && own, "acb plan: each wait with its segment");
		Check(p.regs.size() == 1 && p.regs[0].space == SF::PlanReg::kSh && p.regs[0].reg == 0x240u && p.regs[0].value == 7u,
		      "acb plan: the SH write kept");
	}
}

void TestPacket() {
	SF::Options opt;
	const auto  wait = Wait(kLabel, 3, 1);
	auto        f    = SF::ClassifyPacket(wait, kTop, opt);
	Check(f.size() == 1 && f[0].form == SF::kWaitCpu, "one packet: a wait has no writer");
	const auto ib = Ib(kIb, 4, 0xF);
	f             = SF::ClassifyPacket(ib, kTop, opt);
	Check(f.size() == 1 && f[0].form == SF::kIndirectTitleForm, "one packet: the title's IB form, not followed");
	const std::vector<uint32_t> load = {Pkt3(0x64, 4), Lo(kTable), Hi(kTable), 0, 1};
	f                                = SF::ClassifyPacket(load, kTop, opt);
	Check(f.size() == 1 && f[0].form == SF::kTableUnreadable, "one packet: a table without a reader");
	f = SF::ClassifyPacket(std::vector<uint32_t> {Pkt3(0x2D, 2), 3, 2}, kTop, opt);
	Check(f.empty(), "one packet: a draw");
	Check(!SF::Describe(SF::Finding {kTop, kLabel, 1, SF::kSdkBarrier, 0x3C, true}).empty(), "Describe");
}

// ---- The plan (Options::plan) ----

struct PlanScan: Scan {
	explicit PlanScan(SF::Ring ring = SF::Ring::Dcb): Scan(ring) { opt.plan = true; }
	const SF::Plan& P() const { return res.plan; }
	// The dwords the plan puts into the stream, read back from memory in item order.
	std::vector<uint32_t> Stream() const {
		std::vector<uint32_t> out;
		for (const SF::PlanItem& i: res.plan.items) {
			if (i.kind == SF::Item::CondEnd) {
				out.insert(out.end(), i.dw, 0xffff1000u);
				continue;
			}
			std::vector<uint32_t> w(i.dw);
			Check(mem.Read(i.va, w.data(), 4ull * i.dw) == 4ull * i.dw, "an item's dwords are in memory");
			out.insert(out.end(), w.begin(), w.end());
		}
		return out;
	}
	std::vector<SF::Item> Kinds() const {
		std::vector<SF::Item> k;
		for (const SF::PlanItem& i: res.plan.items) {
			k.push_back(i.kind);
		}
		return k;
	}
};

using K = SF::Item;

std::vector<uint32_t> Draw() {
	return {Pkt3(0x2D, 2), 3, 2};
}
// A COND_EXEC on kLabel over `range` (or over the first `count` dwords behind it).
std::vector<uint32_t> CondExec(const std::vector<uint32_t>& range, uint32_t count = 0) {
	return Cat({{Pkt3(0x22, 4), Lo(kLabel), Hi(kLabel), 0, count != 0 ? count : static_cast<uint32_t>(range.size())}, range});
}

void TestPlanBasics() {
	{
		PlanScan s;
		const auto top = Cat({Draw(), {0x80000000u, 0xffff1000u}, Draw()});
		s.Run(top);
		Check(s.P().built && s.P().refuse == SF::Refuse::None && s.Kinds() == std::vector<K> {K::Segment}, "draws: one segment");
		Check(s.P().items[0].va == kTop && s.P().items[0].dw == top.size() && s.Stream() == top, "the segment is the buffer");
		Check(s.P().Direct(2) && s.P().segment_dw == top.size() && s.P().cut_dw == 0, "direct from stage 2");
	}
	{
		Scan s; // plan off: nothing built, the findings as before
		s.Run(Cat({Draw(), ReleaseMem(kLabel, 1, 1, 2)}));
		PlanScan p;
		p.Run(Cat({Draw(), ReleaseMem(kLabel, 1, 1, 2)}));
		Check(!s.res.plan.built && s.res.plan.items.empty() && s.res.findings.size() == p.res.findings.size(), "no plan unless asked");
	}
	{
		PlanScan s(SF::Ring::Acb);
		s.Run(Draw());
		Check(s.P().refuse == SF::Refuse::NotGraphics && !s.P().Direct(4), "a compute buffer has no plan here");
	}
}

void TestPlanInterrupts() {
	PlanScan s;
	auto flip = ReleaseMem(kLabel, 2, 0x500000001ull, 2);
	flip[7]   = 0x08000005u; // context id: bit 27, category 0
	const auto top = Cat({Draw(), ReleaseMem(kLabel, 0, 0, 4), Draw(), flip, Draw()});
	s.Run(top);
	Check(s.Kinds() == std::vector<K> {K::Segment, K::Interrupt, K::Segment, K::Interrupt, K::Segment}, "two interrupts cut");
	Check(s.Stream() == top, "segments and the replaced releases give the buffer");
	Check(!SF::IsFlip(s.P().items[1]) && SF::IsFlip(s.P().items[3]) && s.P().items[3].dw == 8 && s.P().items[3].addr == kLabel,
	      "the flip by its context id");
	Check(s.P().Direct(2) && s.P().Count(K::Interrupt) == 2 && s.P().cut_dw == 16, "interrupts: stage 2");
	auto other = flip;
	other[7]   = 0x08200005u; // category 2: an event of the title's
	s.Run(other);
	Check(!SF::IsFlip(s.P().items[0]), "category 2 is no flip");
}

void TestPlanWaitUntilSafe() {
	PlanScan s;
	const std::vector<uint32_t> wait = {Pkt3(0x93, 8), 0x06000113u, Lo(kLabel), Hi(kLabel), 0, 0, 0xffffffffu, 0xffffffffu, 0x19};
	const std::vector<uint32_t> pad  = {Pkt3(0x79, 2) | 4u, 0x342, 0xcb000021u, Pkt3(0x10, 3), 0, 0, 0};
	const auto top = Cat({Draw(), wait, pad, Draw()});
	s.Run(top);
	Check(s.Kinds() == std::vector<K> {K::Segment, K::WaitUntilSafe, K::Segment} && s.P().items[1].dw == 9, "WaitUntilSafe: the wait cut");
	Check(s.Stream() == top && s.P().Direct(2) && s.P().waits.empty(), "the end tag and the NOP stay in the segment");
	s.Run(Cat({Draw(), wait, Draw()}));
	Check(s.Count(SF::kWaitBypass) == 1 && s.Kinds() == std::vector<K> {K::Segment, K::GateWait, K::Segment},
	      "the same wait without the tag: a BYPASS wait nobody on the GPU writes, a gate");
	const auto stand_in = Cat({Draw(), wait, StandIns(pad), Draw()});
	s.Run(stand_in);
	Check(s.Kinds() == std::vector<K> {K::Segment, K::WaitUntilSafe, K::Segment} && s.P().items[1].dw == 9,
	      "WaitUntilSafe with the end tag's stand-in: the wait cut as well");
}

void TestPlanContext() {
	const std::vector<uint32_t> push = {Pkt3(0x28, 2), 0, 0x80018001u, Pkt3(0x12, 1), 1};
	const std::vector<uint32_t> pop  = {Pkt3(0x28, 2), 0, 0x80018003u, Pkt3(0x12, 1), 2};
	{
		PlanScan s;
		const auto top = Cat({push, Draw(), pop});
		s.Run(top);
		Check(s.Kinds() == std::vector<K> {K::Context, K::Segment, K::Context}, "push and pop: CONTEXT_CONTROL and CLEAR_STATE one cut each");
		Check(s.P().items[0].dw == 5 && s.P().items[0].detail == 1 && s.P().items[2].detail == 2 && s.P().items[2].ctx == 0, "their commands");
		Check(s.Stream() == top && !s.P().Direct(2) && s.P().Direct(3) && s.P().FirstLater(2) == K::Context, "push/pop: stage 3");
		Check(!s.P().slot_pushed, "the slot empty after the pop");
	}
	{
		PlanScan s;
		s.Run(Cat({Draw(), pop}));
		Check(s.P().items[1].ctx == SF::kSlotEmpty, "a pop with nothing pushed does nothing");
		s.opt.slot_pushed = true;
		s.Run(Cat({Draw(), pop}));
		Check(s.P().items[1].ctx == 0, "a pop of a push made in a buffer before");
		s.opt.slot_pushed = false;
		s.Run(push);
		Check(s.P().slot_pushed, "a push left open: the next buffer's slot");
		s.Run({Pkt3(0x12, 1), 2});
		Check(s.Kinds() == std::vector<K> {K::Context} && s.P().items[0].ctx == SF::kSlotEmpty, "a lone pop");
		s.Run({Pkt3(0x12, 1), 0});
		Check(s.Kinds() == std::vector<K> {K::Segment}, "a plain CLEAR_STATE runs as written");
	}
	{
		PlanScan s;
		s.Run({Pkt3(0x5F, 2), 0, 0});
		Check(s.P().refuse == SF::Refuse::Form && s.P().form == SF::kContextControl, "the title's LOAD_SH_REG: refused");
	}
}

void TestPlanCondExec() {
	// libSceAgc's push: COND_EXEC on the flags word over its RELEASE_MEM INT_SEL 4.
	const std::vector<uint32_t> cond = {Pkt3(0x22, 4), Lo(kLabel), Hi(kLabel), 0, 8};
	auto                        rel  = ReleaseMem(0, 0, 0, 4);
	rel[7]                           = 0x08100001u;
	{
		PlanScan s;
		const auto top = Cat({Draw(), cond, rel, Draw()});
		s.Run(top);
		Check(s.Kinds() == std::vector<K> {K::Segment, K::Interrupt, K::Segment}, "COND_EXEC and the release in it: one cut");
		Check(s.P().items[1].cond && s.P().items[1].dw == 13 && s.P().items[1].va == kTop + 12 && s.P().items[1].op == 0x49, "the cut is the range");
		Check(s.Stream() == top, "the range in the stream as written");
	}
	{
		PlanScan s;
		const auto top = Cat({Draw(), cond, {Pkt3(0x10, 7), 0, 0, 0, 0, 0, 0, 0}, Draw()});
		s.Run(top);
		Check(s.Kinds() == std::vector<K> {K::Segment} && s.Stream() == top, "nothing cut in the range: as written");
	}
	{
		// A draw with its own context: the check, the push, the draw, the check, the pop and the flag's clear, in the range of
		// the draw's own COND_EXEC. Every cut is replaced where it stands: one cut of all of it.
		PlanScan s;
		const std::vector<uint32_t> dma = {Pkt3(0x50, 6), 0xc0300000u, 0, 0, Lo(kLabel), Hi(kLabel), 4};
		const auto block = Cat({cond, rel, {Pkt3(0x28, 2), 0, 0x80018001u}, {Pkt3(0x12, 1), 1}, Draw(), {Pkt3(0x28, 2), 0, 0x80018003u}, cond, rel,
		                        {Pkt3(0x12, 1), 2}, dma});
		const auto top   = Cat({Draw(), CondExec(block), Draw()});
		s.Run(top);
		Check(s.Kinds() == std::vector<K> {K::Segment, K::Interrupt, K::Segment} && s.P().items[1].cond && s.P().items[1].dw == 5 + block.size(),
		      "ranges in a range: one cut of the outer one");
		Check(s.Stream() == top && !s.P().slot_pushed && s.P().Direct(4), "and in the stream as written");
		s.Run(Cat({CondExec(Cat({Draw(), CondExec(Draw()), Draw()})), Draw()}));
		Check(s.Kinds() == std::vector<K> {K::Segment}, "nothing cut in either range: as written");
	}
	const auto end = std::vector<uint32_t> {0xffff1000u};
	{
		// An IB call in a range: its target runs where the CP would call it, inside the range.
		PlanScan s;
		s.mem.blocks[kIb] = Cat({Draw(), CondExec(Draw())});
		const auto call   = Ib(kIb, 11);
		const auto range  = Cat({Draw(), call, {Pkt3(0x2D, 2), 6, 2}});
		s.Run(Cat({Draw(), CondExec(range), Draw()}));
		Check(s.Kinds() == std::vector<K> {K::Segment, K::CondBegin, K::Segment, K::Call, K::Segment, K::Segment, K::CondEnd, K::Segment},
		      "an IB call in a range: laid out between its begin and end");
		Check(s.P().items[4].va == kIb && s.P().items[4].dw == 11 && s.P().items[1].dw == 5 && s.P().items[6].dw == 1 && s.P().Direct(4),
		      "the target as written, its own COND_EXEC in it");
		Check(s.Stream() == Cat({Draw(), {Pkt3(0x22, 4), Lo(kLabel), Hi(kLabel), 0, static_cast<uint32_t>(range.size())}, Draw(), s.mem.blocks[kIb],
		                         {Pkt3(0x2D, 2), 6, 2}, end, Draw()}),
		      "the dwords in the CP's order");
		s.Run(CondExec(call));
		Check(s.Kinds() == std::vector<K> {K::CondBegin, K::Call, K::Segment, K::CondEnd}, "the call is all of the range and ends the buffer");
		// A chain in the called IB goes on in the range.
		s.mem.blocks[kIb]          = Cat({Draw(), Ib(kIb + 0x1000, 3, 0, true)});
		s.mem.blocks[kIb + 0x1000] = Draw();
		s.Run(Cat({CondExec(Ib(kIb, 7)), Draw()}));
		Check(s.Kinds() == std::vector<K> {K::CondBegin, K::Call, K::Segment, K::Chain, K::Segment, K::CondEnd, K::Segment}, "a chain in a called IB");
		// A range in the called IB that calls on.
		s.mem.blocks[kIb] = CondExec(Ib(kIb + 0x1000, 3));
		s.Run(Cat({CondExec(Cat({Ib(kIb, 9), Draw()})), Draw()}));
		Check(s.Kinds() == std::vector<K> {K::CondBegin, K::Call, K::CondBegin, K::Call, K::Segment, K::CondEnd, K::Segment, K::CondEnd, K::Segment},
		      "a range in an IB a range calls");
	}
	{
		// A wait another ring releases: cut at, inside the range; what the copy keeps stays with its segment. Ranges in it by
		// what they hold.
		PlanScan s;
		std::bitset<1024> all;
		all.set();
		s.opt.keep_ctx = s.opt.keep_sh = &all;
		s.opt.gpu_elsewhere            = [](uint64_t a) { return a == kLabel; };
		const auto sh = [](uint32_t v) { return std::vector<uint32_t> {Pkt3(0x76, 2), 0x10, v}; };
		s.Run(Cat({sh(1), CondExec(Cat({sh(2), Wait(kLabel, 3, 1), sh(3), CondExec(sh(4)), CondExec(Cat({cond, rel})), sh(5)})), sh(6)}));
		Check(s.Kinds() == std::vector<K> {K::Segment, K::CondBegin, K::Segment, K::AfterWait, K::Segment, K::Interrupt, K::Segment, K::CondEnd, K::Segment},
		      "a wait of another ring's in a range: the point after it inside");
		Check(s.P().segment_waits.size() == 1 && s.P().segment_waits[0].item == 2 && s.P().segment_waits[0].kind == K::AfterWait, "the wait with its segment");
		const std::vector<std::pair<uint32_t, uint32_t>> want = {{0, 1}, {2, 2}, {4, 3}, {4, 4}, {6, 5}, {8, 6}};
		bool ok = s.P().regs.size() == want.size();
		for (size_t i = 0; ok && i < want.size(); i++) {
			ok = s.P().regs[i].item == want[i].first && s.P().regs[i].value == want[i].second;
		}
		Check(ok, "the writes with theirs");
		Check(s.P().items[4].dw == 3 + 8 && s.P().items[5].cond && s.P().items[5].dw == 18, "a range in it as written, one as a cut");
	}
	{
		// A wait the CPU releases goes into the passthrough; a REWIND already valid is dropped.
		PlanScan s;
		s.Run(Cat({CondExec(Cat({Draw(), Wait(kLabel, 3, 1), {Pkt3(0x59, 1), 0x80000000u}, Draw()})), Draw()}));
		Check(s.Kinds() == std::vector<K> {K::CondBegin, K::Segment, K::GateWait, K::Rewind, K::Segment, K::CondEnd, K::Segment},
		      "a CPU wait and a REWIND in a range");
	}
	{
		// The push a range may have left or popped.
		PlanScan s;
		s.Run(Cat({{Pkt3(0x12, 1), 1}, CondExec({Pkt3(0x12, 1), 2})}));
		Check(s.P().slot_pushed, "a pop in a range: the slot may still be full");
		s.Run(Cat({CondExec({Pkt3(0x12, 1), 1}), CondExec({Pkt3(0x12, 1), 2})}));
		Check(s.P().refuse == SF::Refuse::None && s.P().items[1].ctx == 0, "a push in a range, its pop in another");
	}
	{
		// A compute buffer: its segments are IBs of the queue's ring, so a range the passthrough lays out is copied into it.
		PlanScan s(SF::Ring::Acb);
		std::bitset<1024> all;
		all.set();
		s.opt.keep_ctx = s.opt.keep_sh = &all;
		s.opt.acb_plan                 = true;
		s.opt.gpu_elsewhere            = [](uint64_t a) { return a == kLabel; };
		const std::vector<uint32_t> cs = {Pkt3(0x15, 4), 1, 1, 1, 1};
		s.mem.blocks[kIb]              = cs;
		const auto range               = Cat({cs, Wait(kLabel, 3, 1), Ib(kIb, 5), CondExec(cs)});
		s.Run(Cat({cs, CondExec(range), cs}));
		Check(s.Kinds() == std::vector<K> {K::Segment, K::CondBegin, K::Packet, K::Packet, K::Call, K::Packet, K::Packet, K::CondEnd, K::Segment},
		      "a compute buffer's range: no segment in it");
		Check(s.Stream() == Cat({cs, {Pkt3(0x22, 4), Lo(kLabel), Hi(kLabel), 0, static_cast<uint32_t>(range.size())}, cs, Wait(kLabel, 3, 1), cs, CondExec(cs), end, cs}) &&
		          s.P().segment_waits.empty() && s.P().items[6].cond,
		      "its packets in the CP's order");
		s.Run(Cat({cs, CondExec(cs), cs}));
		Check(s.Kinds() == std::vector<K> {K::Segment}, "nothing cut in a compute buffer's range: as written");
	}
	{
		// Without a layout.
		PlanScan   s;
		const auto why = [&](const std::vector<uint32_t>& top, SF::CondWhy w, const char* what) {
			s.Run(top);
			Check(s.P().refuse == SF::Refuse::CondRange && s.P().refuse_cond.why == w && !s.P().Direct(4), what);
		};
		s.mem.blocks[kIb] = Draw();
		why(Cat({CondExec(Draw(), 9), Draw()}), SF::CondWhy::PastBuffer, "a range past the end of the buffer: refused");
		why(Cat({CondExec(Draw(), 2), Draw()}), SF::CondWhy::InsidePacket, "a range that ends inside a packet: refused");
		why(Cat({CondExec(Cat({Draw(), Ib(kIb, 3, 0, true)})), Draw()}), SF::CondWhy::Chain, "a chain in a range: refused");
		why(Cat({CondExec(Cat({Draw(), {Pkt3(0x59, 1), 0u}})), Draw()}), SF::CondWhy::Gate, "a REWIND not valid in a range: refused");
		why(Cat({CondExec(Cat({CondExec(rel, 11)})), Draw()}), SF::CondWhy::Overlap, "a range in it past its end, with a cut: refused");
		s.Run(Cat({CondExec(CondExec(Draw(), 6)), Draw(), Draw()}));
		Check(s.Kinds() == std::vector<K> {K::Segment} && s.P().items[0].dw == 19, "the same with nothing cut: as written");
	}
}

void TestPlanIndirect() {
	{
		PlanScan s;
		s.mem.blocks[kIb] = Cat({Draw(), Draw()});
		const auto top    = Cat({Draw(), Ib(kIb, 6, 0xF), Draw(), Ib(kIb, 6, 0xF), Draw()});
		s.Run(top);
		Check(s.Kinds() == std::vector<K> {K::Segment, K::Call, K::Segment, K::Segment, K::Call, K::Segment, K::Segment},
		      "calls: dropped, their target laid out each time");
		Check(s.P().items[1].dw == 0 && s.P().items[1].packet_dw == 4 && s.P().items[1].addr == kIb && s.P().items[2].va == kIb, "the call");
		const auto want = Cat({Draw(), Draw(), Draw(), Draw(), Draw(), Draw(), Draw()});
		Check(s.Stream() == want && s.P().Direct(3) && !s.P().Direct(2), "the stream is the flattened one: targets inlined, 0x3F gone");
	}
	{
		PlanScan s;
		s.mem.blocks[kIb] = Draw();
		s.Run(Cat({Draw(), Ib(kIb, 3, 0xF, true), Draw()}));
		Check(s.Kinds() == std::vector<K> {K::Segment, K::Chain, K::Segment} && s.Stream() == Cat({Draw(), Draw()}),
		      "a chain: the caller does not come back");
		s.mem.blocks[kIb] = Cat({Draw(), Ib(kIb, 7, 0, true)});
		s.Run(Ib(kIb, 7, 0, true));
		Check(s.P().refuse == SF::Refuse::ChainLoop, "a chain loop: refused");
		s.Run(Ib(kIb + 0x1000, 3));
		Check(s.P().refuse == SF::Refuse::Form && s.P().form == SF::kIndirectUnreadable, "a target not in memory: refused");
	}
	{
		// AgcCbBranch always taken: a jump; on memory: refused.
		PlanScan s;
		s.mem.blocks[kIb] = Draw();
		const std::vector<uint32_t> branch = {Pkt3(0x3F, 13), 1, Lo(kLabel), Hi(kLabel), 0, 0, 0, 0, Lo(kIb), Hi(kIb), 3, 0, 0, 0};
		s.Run(Cat({Draw(), branch, Draw()}));
		Check(s.Kinds() == std::vector<K> {K::Segment, K::Chain, K::Segment} && s.Stream() == Cat({Draw(), Draw()}) && s.P().items[1].packet_dw == 14,
		      "an always-taken branch: a chain to its then target");
		auto on_memory = branch;
		on_memory[1]   = 1u | (3u << 8u);
		s.Run(on_memory);
		Check(s.P().refuse == SF::Refuse::CondIndirect, "a branch on memory: the forwarder's");
	}
}

void TestPlanRewind() {
	PlanScan s;
	const auto top = Cat({Draw(), {Pkt3(0x59, 1), 0x80000000u}, Draw()});
	s.Run(top);
	Check(s.Kinds() == std::vector<K> {K::Segment, K::Rewind, K::Segment} && s.P().items[1].addr == kTop + 16 && s.P().items[1].dw == 0,
	      "a valid REWIND: dropped");
	Check(s.Stream() == Cat({Draw(), Draw()}) && !s.P().Direct(3) && s.P().Direct(4), "REWIND: stage 4");
	s.Run(Cat({Draw(), {Pkt3(0x59, 1), 0u}, Draw()}));
	Check(s.Kinds() == std::vector<K> {K::Segment, K::GateRewind} && s.P().partial, "not valid: a gate, the plan ends there");
	// Options::stop_va: the job was cut there; the plan ends at it however it reads now.
	s.opt.stop_va = kTop + 12;
	s.Run(top);
	Check(s.Kinds() == std::vector<K> {K::Segment, K::GateRewind} && s.P().partial && s.P().stop_valid && s.P().items[1].va == kTop + 12,
	      "a valid REWIND where the job was cut: a gate, the plan ends there");
	s.mem.blocks[kIb] = Cat({Draw(), {Pkt3(0x59, 1), 0u}, Draw()});
	const auto call   = Cat({Draw(), Ib(kIb, 8), Draw()});
	s.opt.stop_va     = kTop + 12;
	s.Run(call);
	Check(s.Kinds() == std::vector<K> {K::Segment, K::GateRewind} && s.P().stop_valid && s.P().items[1].va == kTop + 12,
	      "the call that reaches a REWIND where the job was cut: the plan ends at the call");
	s.opt.stop_va = 0;
	s.Run(top);
	Check(!s.P().stop_valid, "no cut: nothing");
}

void TestPlanWaits() {
	{
		PlanScan s;
		const auto top = Cat({WriteData(kLabel, 1), Wait(kLabel, 3, 1), Draw()});
		s.Run(top);
		Check(s.Kinds() == std::vector<K> {K::Segment} && s.P().waits.empty() && s.P().Direct(2), "a GPU-here wait runs in the segment");
		// A wider write (DMA_DATA of an immediate) over the label after it, then before it: the newest decides.
		const std::vector<uint32_t> dma = {Pkt3(0x50, 6), 2u << 29u, 5, 0, Lo(kLabel - 4), Hi(kLabel - 4), 16};
		s.Run(Cat({WriteData(kLabel, 1), dma, Wait(kLabel, 3, 1), Draw()}));
		Check(s.Kinds() == std::vector<K> {K::Segment, K::GateWait, K::Segment}, "a newer wide write the wait does not meet: a gate");
		s.Run(Cat({dma, WriteData(kLabel, 1), Wait(kLabel, 3, 1), Draw()}));
		Check(s.Kinds() == std::vector<K> {K::Segment}, "a newer dword write the wait meets: in the segment");
		const std::vector<uint32_t> dma1 = {Pkt3(0x50, 6), 2u << 29u, 1, 0, Lo(kLabel - 4), Hi(kLabel - 4), 16};
		s.Run(Cat({WriteData(kLabel, 7), dma1, Wait(kLabel, 3, 1), Draw()}));
		Check(s.Kinds() == std::vector<K> {K::Segment}, "a newer wide write the wait meets: in the segment");
	}
	{
		PlanScan s;
		s.opt.gpu_elsewhere = [](uint64_t a) { return a == kLabel; };
		const auto top      = Cat({Draw(), Wait(kLabel, 3, 1), Draw()});
		s.Run(top);
		Check(s.Kinds() == std::vector<K> {K::Segment, K::AfterWait, K::Segment} && s.P().items[0].dw == 10 && s.P().items[1].dw == 0,
		      "another ring's writer: the wait ends the segment, a point after it");
		Check(s.P().waits.size() == 1 && s.P().waits[0].kind == K::AfterWait && s.P().waits[0].addr == kLabel && s.P().waits[0].ref == 1 &&
		          s.P().waits[0].mask == 0xffffffffu,
		      "the wait for StopGpu's release");
		Check(s.Stream() == top && s.P().Direct(3), "stage 3");
	}
	{
		PlanScan s;
		const auto top = Cat({Draw(), Wait(kLabel, 3, 1), Draw()});
		s.Run(top);
		Check(s.Kinds() == std::vector<K> {K::Segment, K::GateWait, K::Segment} && s.P().items[1].dw == 7 && s.Stream() == top,
		      "a CPU wait: cut, a gate");
		Check(s.P().waits.size() == 1 && s.P().waits[0].kind == K::GateWait && !s.P().Direct(3) && s.P().Direct(4), "stage 4");
		s.Run(Cat({WriteData(kLabel, 0), Wait(kLabel, 3, 1)}));
		Check(s.Kinds() == std::vector<K> {K::Segment, K::GateWait}, "GPU here, value unproven: a gate");
		s.Run(Cat({WriteData(kLabel, 1), Wait(kLabel, 3, 1, 3)}));
		Check(s.Kinds() == std::vector<K> {K::Segment}, "a BYPASS wait the GPU releases here: as written");
		s.Run(Wait(kLabel, 3, 1, 2));
		Check(s.Kinds() == std::vector<K> {K::GateWait}, "a NOA wait nobody on the GPU writes: a gate");
		s.Run(Wait(0x2000, 3, 1, 0, 0));
		Check(s.P().refuse == SF::Refuse::Form && s.P().form == SF::kRegisterSource, "a wait on a register: refused");
	}
	{
		PlanScan s;
		s.Run(Cat({Draw(), {Pkt3(0x8E, 2), 0, 0}, Draw()}));
		Check(s.Kinds() == std::vector<K> {K::Segment, K::GateLod, K::Segment} && s.P().items[1].dw == 3 && s.P().Direct(4) && !s.P().Direct(3),
		      "0x8E: a gate");
	}
	{
		PlanScan s;
		const std::vector<uint32_t> multi = {Pkt3(0x2C, 9), 0, 0, 0, 0, 4, 0, 0, 16, 0};
		s.Run(Cat({Draw(), multi, Draw()}));
		Check(s.Kinds() == std::vector<K> {K::Segment, K::Packet, K::Segment} && s.P().items[1].dw == 10 && s.P().Direct(2),
		      "DRAW_INDIRECT_MULTI: the passthrough's packet");
	}
	{
		PlanScan a(SF::Ring::Acb);
		a.opt.acb_plan = true;
		const std::vector<uint32_t> dispatch = {Pkt3(0x15, 3), 1, 1, 1};
		a.Run(Cat({dispatch, {Pkt3(0x10, 1) | (0x1Bu << 2u), 0}, dispatch}));
		Check(a.Kinds() == std::vector<K> {K::Segment, K::Packet, K::Segment} && a.P().Direct(2), "a marker NOP on MEC: the passthrough's packet");
		a.Run(Cat({dispatch, ReleaseMem(kLabel, 1, 1, 2), dispatch}));
		Check(a.Kinds() == std::vector<K> {K::Segment, K::Interrupt, K::Segment} && SF::AcbDirect(a.res, 2) && !SF::AcbDirect(a.res, 1),
		      "an interrupt on MEC: cut");
		a.mem.blocks[kIb] = dispatch;
		a.Run(Cat({dispatch, Ib(kIb, 4), dispatch}));
		Check(a.P().refuse == SF::Refuse::None && a.P().Count(K::Call) == 1 && a.P().Count(K::Segment) == 3 && SF::AcbDirect(a.res, 2) &&
		          !SF::AcbDirect(a.res, 1),
		      "an IB on MEC: its target's segment between the caller's");
	}
}

void TestPlanRefusals() {
	PlanScan s;
	for (const auto& [packet, form]: {std::pair {std::vector<uint32_t> {Pkt3(0x39, 2), 0, 0}, SF::kMemSemaphore},
	                                  std::pair {std::vector<uint32_t> {Pkt3(0x3A, 2), 0, 0}, SF::kMultiInst},
	                                  std::pair {std::vector<uint32_t> {Pkt3(0x8B, 2), 0, 0}, SF::kOpDriverOwned},
	                                  std::pair {std::vector<uint32_t> {Pkt3(0x47, 2), 0, 0}, SF::kUnknownOpcode},
	                                  std::pair {std::vector<uint32_t> {Pkt3(0x68, 2), 0x0ad, 1}, SF::kSetConfig},
	                                  std::pair {std::vector<uint32_t> {Pkt3(0x37, 4), 0u, 0x20adu, 0u, 1u}, SF::kRegisterWrite},
	                                  std::pair {std::vector<uint32_t> {0x00002000u, 1}, SF::kNotType3},
	                                  std::pair {std::vector<uint32_t> {Pkt3(0x46, 1), 0x2fu | (6u << 8u)}, SF::kEventIndex6},
	                                  std::pair {ReleaseMem(kLabel, 3, 0, 0, 6), SF::kEventIndex6}}) {
		s.Run(Cat({Draw(), packet, Draw()}));
		Check(s.P().refuse == SF::Refuse::Form && s.P().form == form && s.P().refuse_va == kTop + 12 && !s.P().Direct(4), "a dangerous form: refused");
	}
}

// Forms the CP does not get as written but the passthrough has packets for: cut, not refused.
void TestPlanRewrites() {
	using K = SF::Item;
	PlanScan s;
	for (const auto& [packet, kind]: {std::pair {std::vector<uint32_t> {Pkt3(0x39, 3), Lo(kLabel), Hi(kLabel), 6u << 29u}, K::Packet},
	                                  std::pair {std::vector<uint32_t> {Pkt3(0x3A, 8), 2, Lo(kTable), Hi(kTable), 3, Lo(kIb), Hi(kIb), 3, 0xa0}, K::Packet},
	                                  std::pair {std::vector<uint32_t> {Pkt3(0x79, 2), 0x0a2, 1}, K::Packet},
	                                  std::pair {std::vector<uint32_t> {Pkt3(0x37, 4), 0u, 0xc0a2u, 0u, 1u}, K::Packet},
	                                  std::pair {ReleaseMem(kLabel, 0, 0, 0, 6), K::Packet},
	                                  std::pair {ReleaseMem(kLabel, 0, 0, 2, 6), K::Interrupt}}) {
		s.Run(Cat({Draw(), packet, Draw()}));
		Check(s.P().refuse == SF::Refuse::None && s.Kinds() == std::vector<K> {K::Segment, kind, K::Segment} && s.P().items[1].va == kTop + 12 &&
		          s.P().items[1].dw == packet.size() && s.P().Direct(4),
		      "a form the passthrough rewrites: cut");
	}
	s.mem.blocks[kTable] = {0x0a2, 0, 0x242, 4};
	s.Run({Pkt3(0x64, 4), Lo(kTable), Hi(kTable), 0x80000000u, 2u});
	Check(s.Kinds() == std::vector<K> {K::Table} && s.P().Direct(4), "a UCONFIG table with a register off the list: the passthrough expands it");

	const std::vector<uint32_t> dispatch = {Pkt3(0x15, 4), 1, 1, 1, 0x41u};
	const auto                  acb      = [&](const std::vector<uint32_t>& packet, bool cut, const char* what) {
        PlanScan a(SF::Ring::Acb);
        a.opt.acb_plan = true;
        a.Run(Cat({dispatch, packet, dispatch}));
        Check(cut ? a.Kinds() == std::vector<K> {K::Segment, K::Packet, K::Segment} && SF::AcbDirect(a.res, 2) && !SF::AcbDirect(a.res, 1)
		                           : a.P().refuse == SF::Refuse::Form,
		                       what);
	};
	acb({Pkt3(0x39, 3), Lo(kLabel), Hi(kLabel), 7u << 29u}, true, "a semaphore wait on MEC: cut");
	acb({Pkt3(0x79, 2), 0x342u, 0xc2000000u}, true, "a tag on MEC: cut");
	acb({Pkt3(0x15, 4), 1, 1, 1, 0x2041u}, true, "a dispatch with bit 13 on MEC: cut");
	acb({Pkt3(0x50, 6), 5u << 20u, 0x30174u, 0, Lo(kLabel), Hi(kLabel), (1u << 26u) | 8u}, false, "a DMA_DATA of no known form on MEC: refused");
	acb({Pkt3(0x50, 6), 3u << 20u, 0x30174u, 0, Lo(kLabel), Hi(kLabel), (1u << 26u) | 8u}, true, "the atomic's result on MEC: cut");
	acb({Pkt3(0x50, 6), 3u << 20u, 0x30148u, 0, Lo(kLabel), Hi(kLabel), (1u << 26u) | 8u}, false, "another pre-op register on MEC: refused");
	acb({Pkt3(0x79, 2), 0x242u, 4u}, false, "geometry state on MEC: refused");
}

void TestPlanState() {
	PlanScan s;
	s.mem.blocks[kTable] = {0x243, 1, 0x342, 5, 0xffffffffu, 0, 0x25b, 2};
	s.Run({Pkt3(0x79, 3), 0x242, 4, 0x480, Pkt3(0x79, 2) | 4u, 0x342, 0xc8000000u, Pkt3(0x7A, 2), 0x20000243u, 0x481,
	       Pkt3(0x64, 4), Lo(kTable), Hi(kTable), 0x80000000u, 4u, Pkt3(0x37, 4), 0, 0xc25f, 0, 7, Pkt3(0x2F, 1), 3,
	       Pkt3(0x26, 2), 0x1000, 0x2, Pkt3(0x13, 1), 99, Pkt3(0x11, 3), 1, 0x5000, 0x6, Pkt3(0x11, 3) | 2u, 1, 0x7000, 0x8});
	const std::vector<std::pair<uint32_t, uint32_t>> want = {{0x242, 4}, {0x243, 0x480}, {0x243, 0x481}, {0x243, 1}, {0x25b, 2}, {0x25f, 7}};
	bool same = s.P().uconfig.size() == want.size();
	for (size_t i = 0; same && i < want.size(); i++) {
		same = s.P().uconfig[i].reg == want[i].first && s.P().uconfig[i].value == want[i].second;
	}
	Check(same, "UCONFIG writes on the list in order: 0x79, 0x7A, the table, WRITE_DATA; no tag");
	const SF::PlanDrawState& d = s.P().draw;
	Check(d.set == 0x1fu && d.num_instances == 3 && d.index_base == 0x200001000ull && d.index_size == 99 && d.draw_base == 0x600005000ull &&
	          d.dispatch_base == 0x800007000ull,
	      "the CP draw state the shadow does not keep");
	Check(s.Kinds() == std::vector<K> {K::Segment, K::Table, K::Segment} && s.P().Direct(4),
	      "a table with the list's sentinel goes to the forwarder; the rest runs as written");
	s.mem.blocks[kTable] = {0x243, 1, 0x25b, 2};
	s.Run({Pkt3(0x64, 4), Lo(kTable), Hi(kTable), 0x80000000u, 2u});
	Check(s.Kinds() == std::vector<K> {K::Segment} && s.P().Direct(2), "a plain table runs as written");
	for (const uint32_t op: {0x9Fu, 0x63u}) {
		s.Run({Pkt3(op, 4), Lo(kTable), Hi(kTable), 0x80000000u, 2u});
		Check(s.Kinds() == std::vector<K> {K::Segment}, "a plain context or SH table runs as written");
		s.Run({Pkt3(op, 4), Lo(kTable), Hi(kTable), 0, 2u});
		Check(s.Kinds() == std::vector<K> {K::Table} && s.P().Direct(4), "a table in the other data format: the forwarder's");
	}
	s.mem.blocks[kTable] = {0x10000243u, 1, 0x280, 0};
	s.Run({Pkt3(0x63, 4), Lo(kTable), Hi(kTable), 0x80000000u, 2u});
	Check(s.Kinds() == std::vector<K> {K::Table}, "a table with a selector or a NOP offset: the forwarder's");
}

// The packets the walk takes a batch at a time give the plan they give one by one (a table that is not in place, or no
// sets to keep by, takes the long way): pseudo-random buffers of them, graphics and compute, with cuts between.
void TestPlanBatches() {
	std::bitset<1024> ctx, sh;
	ctx.set(0x318);
	ctx.set(0x31c);
	ctx.set(0x3a8);
	sh.set(0x216);
	uint32_t   seed = 0x1234567u;
	const auto rnd  = [&seed](uint32_t n) {
		seed = seed * 1664525u + 1013904223u;
		return (seed >> 8u) % n;
	};
	for (int round = 0; round < 400; round++) {
		const bool acb = round % 4 == 3;
		PlanScan   one(acb ? SF::Ring::Acb : SF::Ring::Dcb), batch(acb ? SF::Ring::Acb : SF::Ring::Dcb);
		std::vector<uint32_t> table;
		for (uint32_t i = 0; i < 64; i++) {
			const uint32_t odd = rnd(200);
			table.push_back(odd == 0 ? 0xffffffffu : odd == 1 ? 0x280u : odd == 2 ? 0x10000318u : odd == 3 ? 0x500u : 0x300u + rnd(0x40));
			table.push_back(rnd(1000));
		}
		std::vector<uint32_t> top;
		for (uint32_t i = 0; i < 120; i++) {
			const uint64_t t = kTable + 8ull * rnd(32);
			switch (rnd(acb ? 7 : 17)) {
				case 0: Append(top, {Pkt3(0x76, 4), 0x214u + rnd(4), rnd(9), rnd(9), rnd(9)}); break;
				case 1: Append(top, {Pkt3(0x76, 3), rnd(0x3ff), 1, 2}); break;
				case 2: Append(top, {Pkt3(0x15, 4), 1, 1, 1, rnd(20) == 0 ? 0xffffffffu : 0x41u}); break;
				case 3: Append(top, {Pkt3(0x58, 7), 0, 0xffffffffu, 0xffffffu, 0, 0, 0xa, 0x10}); break;
				case 4: {
					const auto w = WriteData(kLabel + 4ull * rnd(8), rnd(3));
					top.insert(top.end(), w.begin(), w.end());
					break;
				}
				case 5: Append(top, {0x80000000u}); break;
				case 6: Append(top, {0xffff1000u}); break;
				case 7: Append(top, {Pkt3(0x69, 3), 0x315u + rnd(8), rnd(9), rnd(9)}); break;
				case 8:
				case 9: Append(top, {Pkt3(rnd(2) != 0 ? 0x9F : 0x63, 4), Lo(t), Hi(t), rnd(40) == 0 ? 0u : 0x80000000u, rnd(32)}); break;
				case 10: Append(top, {Pkt3(0x2F, 1), rnd(5)}); break;
				case 11: Append(top, {Pkt3(0x11, 3) | (rnd(2) << 1u), rnd(3), rnd(64) * 8u, 1}); break;
				case 12: Append(top, {Pkt3(0x26, 2), rnd(64) * 8u, 1, Pkt3(0x13, 1), rnd(99)}); break;
				case 13: Append(top, {Pkt3(0x2D, 2), 3, 2, Pkt3(0x24, 4), 0, 0, 0, 2}); break;
				case 15: Append(top, {Pkt3(0x22, 4), Lo(kLabel), Hi(kLabel), 0, 7, Pkt3(0x76, 2), 0x216, 5, 0xffff1000u, Pkt3(0x2D, 2), 3, 2}); break;
				case 14: Append(top, {Pkt3(0x46, 1), 0x16u | (rnd(8) << 8u)}); break;
				default: {
					const auto w = rnd(8) == 0 ? ReleaseMem(kLabel, 1, rnd(3), 2) : Wait(kLabel + 4ull * rnd(8), 3, rnd(3));
					top.insert(top.end(), w.begin(), w.end());
					break;
				}
			}
		}
		for (PlanScan* s: {&one, &batch}) {
			s->opt.acb_plan      = true;
			s->opt.keep_ctx      = &ctx;
			s->opt.keep_sh       = &sh;
			s->mem.blocks[kTable] = table;
		}
		one.opt.view      = nullptr;
		one.opt.one_by_one = true;
		batch.opt.view    = [&batch](uint64_t va, uint64_t dwords) { return batch.mem.View(va, dwords); };
		one.Run(top);
		batch.Run(top);
		const SF::Plan& a = one.P();
		const SF::Plan& b = batch.P();
		bool same = one.res.dwords == batch.res.dwords && one.res.counts == batch.res.counts && a.refuse == b.refuse && a.refuse_va == b.refuse_va &&
		            a.items.size() == b.items.size() && a.regs.size() == b.regs.size() && a.segment_waits.size() == b.segment_waits.size() &&
		            a.waits.size() == b.waits.size() && a.segment_dw == b.segment_dw && a.draw.set == b.draw.set && a.draw.draw_base == b.draw.draw_base;
		for (size_t i = 0; same && i < a.items.size(); i++) {
			same = a.items[i].va == b.items[i].va && a.items[i].dw == b.items[i].dw && a.items[i].kind == b.items[i].kind;
		}
		for (size_t i = 0; same && i < a.regs.size(); i++) {
			same = a.regs[i].item == b.regs[i].item && a.regs[i].space == b.regs[i].space && a.regs[i].reg == b.regs[i].reg &&
			       a.regs[i].value == b.regs[i].value;
		}
		Check(same, "a batch of packets plans as the packets one by one");
	}
}

// A buffer scanned in parts plans what it plans whole: the same dwords in the same order, the same cuts, waits and kept
// writes, whatever the points it is taken at; nothing is taken behind a gate or inside a COND_EXEC's range.
void TestPlanParts() {
	std::bitset<1024> ctx, sh;
	sh.set(0x216);
	uint32_t   seed = 0x7654321u;
	const auto rnd  = [&seed](uint32_t n) {
		seed = seed * 1664525u + 1013904223u;
		return (seed >> 8u) % n;
	};
	uint32_t parts = 0;
	for (int round = 0; round < 300; round++) {
		PlanScan   whole;
		const auto body = [&](uint32_t count, bool calls) {
			std::vector<uint32_t> w;
			for (uint32_t i = 0; i < count; i++) {
				std::vector<uint32_t> p;
				switch (rnd(calls ? 12 : 8)) {
					case 0: p = {Pkt3(0x76, 2), 0x216, rnd(9)}; break;
					case 1: p = WriteData(kLabel + 4ull * rnd(4), 1); break;
					case 2: p = Wait(kLabel + 4ull * rnd(4), 3, 1); break;
					case 3: p = ReleaseMem(kLabel, 1, 1, 2); break;
					case 4: p = {Pkt3(0x12, 1), 1, Pkt3(0x2D, 2), 3, 2, Pkt3(0x12, 1), 2}; break;
					case 5: p = {Pkt3(0x79, 2), 0x242, rnd(9)}; break;
					case 6: p = {Pkt3(0x22, 4), Lo(kLabel), Hi(kLabel), 0, 3, Pkt3(0x76, 2), 0x216, 5}; break;
					case 7: p = {Pkt3(0x2D, 2), 3, 2}; break;
					default: {
						const uint64_t ib = kIb + 0x10000ull * rnd(8);
						p = {Pkt3(0x3F, 3), Lo(ib), Hi(ib), static_cast<uint32_t>(whole.mem.blocks[ib].size()) | (1u << 23u)};
						break;
					}
				}
				w.insert(w.end(), p.begin(), p.end());
			}
			return w;
		};
		for (uint64_t k = 0; k < 8; k++) {
			whole.mem.blocks[kIb + 0x10000ull * k] = body(1 + rnd(6), false);
		}
		const auto top = body(24, true);
		whole.opt.keep_ctx = &ctx;
		whole.opt.keep_sh  = &sh;
		whole.opt.view     = [&whole](uint64_t va, uint64_t dwords) { return whole.mem.View(va, dwords); };
		whole.Run(top);
		const SF::Plan& want = whole.P();

		SF::Options opt = whole.opt;
		opt.part        = [&] { return rnd(3) == 0; };
		SF::BufferScan scan;
		std::vector<std::pair<uint64_t, uint32_t>> got_items, want_items; // a segment by its dwords, a cut whole
		std::vector<std::array<uint32_t, 3>>       got_regs, want_regs;
		std::vector<std::pair<uint64_t, bool>>     got_waits, want_waits;
		uint32_t                                   got_forms = 0, want_forms = 0;
		const auto add = [](const SF::Plan& p, const SF::BufferResult& r, auto* items, auto* regs, auto* waits, uint32_t* forms) {
			for (const SF::PlanItem& i: p.items) {
				for (uint32_t k = 0; i.kind == K::Segment && k < i.dw; k++) {
					items->push_back({i.va + 4ull * k, 0});
				}
				if (i.kind != K::Segment) {
					items->push_back({i.va, static_cast<uint32_t>(i.kind)});
				}
			}
			for (const SF::PlanReg& x: p.regs) {
				Check(x.item < p.items.size() && p.items[x.item].kind == K::Segment, "parts: a kept write is a segment's");
				regs->push_back({static_cast<uint32_t>(x.space), x.reg, x.value});
			}
			for (const SF::PlanWait& x: p.segment_waits) {
				waits->push_back({x.va, x.kind == K::AfterWait});
			}
			for (const uint32_t c: r.counts) {
				*forms += c;
			}
		};
		add(want, whole.res, &want_items, &want_regs, &want_waits, &want_forms);
		bool more = scan.Begin(kTop, static_cast<uint32_t>(top.size()), opt);
		for (;;) {
			Check(scan.Result().plan.refuse == want.refuse, "parts: refused as the whole is");
			add(scan.Result().plan, scan.Result(), &got_items, &got_regs, &got_waits, &got_forms);
			for (const SF::PlanItem& i: scan.Result().plan.items) {
				Check(!more || (i.kind != K::GateWait && i.kind != K::GateLod), "parts: nothing taken behind a gate");
			}
			if (!more) {
				break;
			}
			parts++;
			more = scan.Next();
		}
		Check(got_items == want_items && got_regs == want_regs && got_waits == want_waits && got_forms == want_forms &&
		          scan.Result().plan.slot_pushed == want.slot_pushed,
		      "parts: what they plan is what the whole does");
	}
	Check(parts > 300, "parts: buffers were taken in parts");
}

// Options::keep_ctx: the plan keeps the writes the heads set from the copy, and the segments' memory waits, each with
// its segment.
void TestPlanKeep() {
	std::bitset<1024> ctx, sh;
	ctx.set(0x310);
	sh.set(0x216);
	auto writes = [](const SF::Plan& p) {
		std::vector<std::array<uint32_t, 4>> out;
		for (const SF::PlanReg& r: p.regs) {
			out.push_back({r.item, static_cast<uint32_t>(r.space), r.reg, r.value});
		}
		return out;
	};
	{
		PlanScan s;
		s.opt.keep_ctx      = &ctx;
		s.opt.keep_sh       = &sh;
		s.mem.blocks[kTable] = {0x310, 6, 0x11, 2};
		const auto top = Cat({{Pkt3(0x69, 2), 0x310, 5, Pkt3(0x69, 2), 0x10, 1, Pkt3(0x76, 3), 0x216, 0xff, 0x1},
		                      {Pkt3(0x9F, 4), Lo(kTable), Hi(kTable), 0x80000000u, 2, Pkt3(0x2F, 1), 3, Pkt3(0x69, 2), 0x400, 9},
		                      WriteData(kLabel, 1), Wait(kLabel, 3, 1), Draw(), ReleaseMem(kLabel, 0, 0, 4),
		                      {Pkt3(0x69, 2), 0x310, 7, Pkt3(0x79, 2), 0x242, 4}, Draw()});
		s.Run(top);
		Check(s.Kinds() == std::vector<K> {K::Segment, K::Interrupt, K::Segment}, "keep: two segments around the interrupt");
		using W = std::array<uint32_t, 4>;
		const std::vector<W> want = {W {0, SF::PlanReg::kContext, 0x310, 5}, W {0, SF::PlanReg::kSh, 0x216, 0xff},
		                             W {0, SF::PlanReg::kContext, 0x310, 6}, W {0, SF::PlanReg::kDraw, SF::PlanReg::kNumInstances, 3},
		                             W {0, SF::PlanReg::kContext, 0x400, 9}, W {2, SF::PlanReg::kContext, 0x310, 7},
		                             W {2, SF::PlanReg::kUconfig, 0x242, 4}};
		Check(writes(s.P()) == want, "keep: the kept registers of SETs and a 0x9F table, offsets from 0x400, draw state, UCONFIG, by segment");
		Check(s.P().segment_waits.size() == 1 && s.P().segment_waits[0].item == 0 && s.P().segment_waits[0].kind == K::Segment &&
		          s.P().segment_waits[0].packet_dw == 7 && s.P().segment_waits[0].addr == kLabel && s.P().waits.empty(),
		      "keep: the GPU-here wait in its segment");
	}
	{
		PlanScan s;
		s.opt.keep_ctx      = &ctx;
		s.opt.keep_sh       = &sh;
		s.opt.gpu_elsewhere = [](uint64_t a) { return a == kLabel; };
		s.Run(Cat({Draw(), Wait(kLabel, 3, 1), Draw()}));
		Check(s.P().segment_waits.size() == 1 && s.P().segment_waits[0].kind == K::AfterWait && s.P().segment_waits[0].item == 0 &&
		          s.P().segment_waits[0].va == kTop + 12u,
		      "keep: another ring's wait ends its segment");
	}
	{
		PlanScan s;
		s.Run(Cat({{Pkt3(0x69, 2), 0x310, 5}, WriteData(kLabel, 1), Wait(kLabel, 3, 1)}));
		Check(s.P().regs.empty() && s.P().segment_waits.empty(), "keep: nothing without keep_ctx");
	}
}

// PRIME_UTCL2 and INDEX_ATTRIBUTES_INDIRECT in the library's forms run as written in a segment of a graphics buffer.
// The copy keeps what 0x91 sets from its entry (address + INDEX * 16: index base, size, type) as INDEX_BASE and
// INDEX_BUFFER_SIZE do, the type as VGT_INDEX_TYPE; an entry the scan cannot read keeps nothing, as a 0x9F table.
// A compute buffer refuses both.
void TestPlanIndexTable() {
	std::bitset<1024> ctx, sh;
	using W = std::array<uint32_t, 4>;
	auto writes = [](const SF::Plan& p) {
		std::vector<W> out;
		for (const SF::PlanReg& r: p.regs) {
			out.push_back({r.item, static_cast<uint32_t>(r.space), r.reg, r.value});
		}
		return out;
	};
	const std::vector<uint32_t> prime = {Pkt3(0x5D, 4), 0x40000000u | (1u << 3u) | 3u, Lo(kIb2) & 0xffffc000u, Hi(kIb2), 1};
	const std::vector<uint32_t> index = {Pkt3(0x91, 3), Lo(kTable), Hi(kTable), 1};
	const auto                  top   = Cat({Draw(), prime, index, Draw()});
	PlanScan s;
	s.opt.keep_ctx       = &ctx;
	s.opt.keep_sh        = &sh;
	s.mem.blocks[kTable] = {0, 0, 0, 0, Lo(kIb) | 0x40u, Hi(kIb), 300, 1};
	s.Run(top);
	Check(s.P().refuse == SF::Refuse::None && s.Kinds() == std::vector<K> {K::Segment} && s.Stream() == top && s.P().Direct(2) &&
	          s.P().cut_dw == 0,
	      "0x5D and 0x91: one segment, as written");
	const SF::PlanDrawState& d = s.P().draw;
	Check(d.set == (SF::PlanDrawState::kIndexBase | SF::PlanDrawState::kIndexSize) && d.index_base == (kIb | 0x40u) && d.index_size == 300,
	      "0x91: the draw state from entry 1");
	const std::vector<W> want = {W {0, SF::PlanReg::kDraw, SF::PlanReg::kIndexBaseLo, Lo(kIb) | 0x40u},
	                             W {0, SF::PlanReg::kDraw, SF::PlanReg::kIndexBaseHi, Hi(kIb)}, W {0, SF::PlanReg::kDraw, SF::PlanReg::kIndexSize, 300},
	                             W {0, SF::PlanReg::kUconfig, 0x243, 1}};
	Check(writes(s.P()) == want, "0x91: the copy keeps the entry's index base, size and type");
	s.Run(Cat({index, {Pkt3(0x26, 2), Lo(kIb2), Hi(kIb2)}, Draw()}));
	Check(writes(s.P()) == std::vector<W> {W {0, SF::PlanReg::kDraw, SF::PlanReg::kIndexBaseLo, Lo(kIb2)},
	                                       W {0, SF::PlanReg::kDraw, SF::PlanReg::kIndexBaseHi, Hi(kIb2)},
	                                       W {0, SF::PlanReg::kDraw, SF::PlanReg::kIndexSize, 300}, W {0, SF::PlanReg::kUconfig, 0x243, 1}},
	      "0x91: a later INDEX_BASE in the segment wins");
	s.mem.blocks.erase(kTable);
	s.Run(top);
	Check(s.Kinds() == std::vector<K> {K::Segment} && s.P().Direct(2) && s.P().regs.empty() && s.P().draw.set == 0,
	      "0x91 with an unreadable entry: as written, nothing kept");

	const std::vector<uint32_t> dispatch = {Pkt3(0x15, 4), 1, 1, 1, 0x41u};
	for (const auto& packet: {prime, index}) {
		PlanScan a(SF::Ring::Acb);
		a.opt.acb_plan = true;
		a.Run(Cat({dispatch, packet, dispatch}));
		Check(a.P().refuse == SF::Refuse::Form && a.P().form == SF::kGraphicsOnAcb && a.P().refuse_va == kTop + 20, "0x5D, 0x91 in a compute buffer: refused");
	}
}

// The opcode table, every opcode, against verdicts written out here: a later edit of the table changes one only with
// this list. Per opcode: '.' no stock graphics handler (unknown opcode), 'k' known before the table and run in a compute
// buffer, 'g' known and graphics-only, 'a' as written / 't' tracked in the forms the table takes (gfx ring only), and
// the bans: 'D' driver-owned, 'U' effect not understood, 'P' not probed, 'T' effect not tracked yet, 'R' reads a
// register, 'S' stopped the ring when probed, 'H' the handler spins. Handlers: 1 the stock PFP or ME, 2 the stock MEC.
// clang-format off
constexpr const char* kVerdicts =
	".D.UPTU.UUUDPUU." // 0x00
	"kkggUkkUU.UUPTkT" // 0x10
	"gRkSggggg.t.gg.g" // 0x20
	"P..Tag.kgkg.k..k" // 0x30
	"k.g.Dkk..kD.DDDD" // 0x40
	"kRDD.U..kk.D.ggg" // 0x50
	"Dg.kk...kgtk...." // 0x60
	".HH.HDkT.kk..aT." // 0x70
	".....DD....DPPga" // 0x80
	"Dg.kDD..D.tt...g" // 0x90
	".......UPU......" // 0xA0
	"................" "................" "................" "................" "................";
constexpr const char* kHandlers =
	"0121331213333330" "3111133310111331" "1131111110101101" "1001110313103003"
	"3010133003101111" "3111010033012311" "1121100031100000" "0110113123100330"
	"0000013000013301" "1103132232330001" "2222222113200200" "0000000000000000"
	"0000000000000000" "0000000000000000" "0000000000000000" "0000000000000000";
// clang-format on

SF::Form VerdictForm(char v) {
	switch (v) {
		case 'D': return SF::kOpDriverOwned;
		case 'U': return SF::kOpNotUnderstood;
		case 'P': return SF::kOpNotProbed;
		case 'T': return SF::kOpNotTracked;
		case 'R': return SF::kOpReadsRegister;
		case 'S': return SF::kOpStoppedRing;
		case 'H': return SF::kOpHangs;
		default: return SF::kFormCount;
	}
}

// A form each table opcode the gfx ring runs is run in (the probed ones where there was a probe).
std::vector<uint32_t> RunningForm(uint32_t op) {
	switch (op) {
		case 0x2A: return {Pkt3(0x2A, 1), 1};                                            // INDEX_TYPE 32-bit
		case 0x34: return {Pkt3(0x34, 5), 6, 0, 0, 0, 0};                               // STRMOUT_BUFFER_UPDATE, source none
		case 0x6A: return {Pkt3(0x6A, 2), 0x11, 9};                                     // SET_CONTEXT_REG_INDEX, INDEX 0
		case 0x7D: return {Pkt3(0x7D, 2), 0x80, 5};                                     // SCRATCH_RAM_WRITE, slot 0x80
		case 0x8F: return {Pkt3(0x8F, 3), 0, 0, 0};                                     // DRAW_MULTI_PREAMBLE
		case 0x9A: return {Pkt3(0x9A, 6), 0x40000001u, 0x10, 2, Lo(kLabel), Hi(kLabel), 8}; // DMA_DATA_FILL_MULTI: zeros
		case 0x9B: return {Pkt3(0x9B, 2), 0x30000020u, 5};                              // SET_SH_REG_INDEX 3, SH 0x20
		default: return {Pkt3(op, 2), 0, 0};
	}
}

void TestOpcodeTable() {
	uint32_t gfx = 0, mec = 0;
	for (uint32_t op = 0; op < 256; op++) {
		const char       v = kVerdicts[op];
		const SF::Opcode& o = SF::OpcodeInfo(op);
		char             got = '?';
		switch (o.cls) {
			case SF::OpClass::NoHandler: got = '.'; break;
			case SF::OpClass::Known: got = o.acb ? 'k' : 'g'; break;
			case SF::OpClass::AsWritten: got = 'a'; break;
			case SF::OpClass::Tracked: got = 't'; break;
			case SF::OpClass::DriverOwned: got = 'D'; break;
			case SF::OpClass::NotUnderstood: got = 'U'; break;
			case SF::OpClass::NotProbed: got = 'P'; break;
			case SF::OpClass::NotTracked: got = 'T'; break;
			case SF::OpClass::ReadsRegister: got = 'R'; break;
			case SF::OpClass::StoppedRing: got = 'S'; break;
			case SF::OpClass::Hangs: got = 'H'; break;
		}
		if (got != v || (o.gfx ? 1 : 0) + (o.mec ? 2 : 0) != kHandlers[op] - '0') {
			std::fprintf(stderr, "opcode 0x%02x: table %c gfx %d mec %d, expected %c handlers %c\n", op, got, o.gfx, o.mec, v, kHandlers[op]);
			Check(false, "the opcode table holds the verdicts written out in the test");
		}
		gfx += o.gfx ? 1u : 0u;
		mec += o.mec ? 1u : 0u;
		Check((o.cls == SF::OpClass::NoHandler) == (!o.gfx && o.cls != SF::OpClass::Known), "a class for every opcode with a graphics handler");
		Check(!SF::Banned(o.cls) || (o.why != nullptr && o.why[0] != '\0'), "every ban has a reason");
		Check(!o.form || (o.why[0] != '\0' && SF::Banned(o.other)), "a form opcode names the forms it refuses");
		Check(!o.acb || o.cls == SF::OpClass::Known, "only the opcodes known before the table run in a compute buffer");
		Check(SF::GraphicsOnly(op) == (o.cls != SF::OpClass::NoHandler && !o.acb), "GraphicsOnly from the table");

		// The scan on each ring, the opcode alone in a buffer.
		if (v == 'k' || v == 'g') {
			continue; // their forms have checks of their own
		}
		const std::vector<uint32_t> packet = RunningForm(op);
		Scan g, a(SF::Ring::Acb);
		g.Run(packet);
		a.Run(packet);
		const SF::Form ban = VerdictForm(v);
		if (v == '.') {
			Check(g.Only(SF::kUnknownOpcode) && a.Only(SF::kUnknownOpcode), "no stock handler: unknown opcode, either ring");
		} else if (ban != SF::kFormCount) {
			Check(g.Only(ban) && a.Only(ban) && g.res.findings[0].op == op, "a banned opcode: named by its class, either ring");
			Check(SF::Describe(g.res.findings[0]).find(o.why) != std::string::npos, "the finding gives the table's reason");
		} else {
			Check(g.Clean() && g.res.findings.empty(), "a table opcode in its form: nothing on the gfx ring");
			Check(a.Only(SF::kGraphicsOnAcb), "... graphics-only in a compute buffer");
		}
	}
	Check(gfx == 107u && mec == 58u, "107 opcodes with a stock graphics handler, 58 with a MEC one");
	for (const SF::OpClass c: {SF::OpClass::DriverOwned, SF::OpClass::NotUnderstood, SF::OpClass::NotProbed, SF::OpClass::NotTracked,
	                           SF::OpClass::ReadsRegister, SF::OpClass::StoppedRing, SF::OpClass::Hangs}) {
		Check(SF::ClassForm(c) != SF::kFormCount && SF::Info(SF::ClassForm(c)).strict && SF::Info(SF::ClassForm(c)).any_gpu,
		      "a banned class: a form dangerous under every rule");
	}
	Check(SF::ClassForm(SF::OpClass::Tracked) == SF::kFormCount && SF::ClassForm(SF::OpClass::AsWritten) == SF::kFormCount, "running classes: no form");
}

// The table opcodes in forms other than the ones they run in: refused by the class of the forms refused.
void TestOpcodeForms() {
	struct Case {
		std::vector<uint32_t> packet;
		SF::Form              form;
		const char*           what;
	};
	const Case cases[] = {
	    {{Pkt3(0x2A, 2), 1, 0}, SF::kOpNotUnderstood, "INDEX_TYPE with two body dwords"},
	    {{Pkt3(0x8F, 2), 0, 0}, SF::kOpNotUnderstood, "DRAW_MULTI_PREAMBLE with two"},
	    {{Pkt3(0x6A, 2), 0x10000011u, 9}, SF::kOpHangs, "SET_CONTEXT_REG_INDEX INDEX 1: the PFP spins"},
	    {{Pkt3(0x6A, 2), 0x30000011u, 9}, SF::kOpHangs, "... INDEX 3"},
	    {{Pkt3(0x9B, 3), 0x30000006u, 0, 0}, SF::kOpNotTracked, "SET_SH_REG_INDEX 3 over a CU-mask register (0x7)"},
	    {{Pkt3(0x9B, 2), 0x30000216u, 0}, SF::kOpNotTracked, "... COMPUTE_STATIC_THREAD_MGMT_SE0"},
	    {{Pkt3(0x7D, 2), 0x10, 5}, SF::kOpDriverOwned, "SCRATCH_RAM_WRITE of a slot the microcode uses"},
	    {{Pkt3(0x7D, 2), 0x5B, 5}, SF::kOpDriverOwned, "... the slot below the free ones"},
	    {{Pkt3(0x7D, 2), 0x9A, 5}, SF::kOpDriverOwned, "... the slot above"},
	    {{Pkt3(0x34, 5), 0, 0, 0, 0x100, 0}, SF::kOpNotTracked, "STRMOUT_BUFFER_UPDATE from the packet"},
	    {{Pkt3(0x34, 5), 7, Lo(kLabel), Hi(kLabel), 0, 0}, SF::kOpNotTracked, "... the store of the filled size"},
	    {{Pkt3(0x34, 5), 4, 0, 0, 0, 0}, SF::kOpNotTracked, "... from the filled size (a register)"},
	    {{Pkt3(0x9A, 6), 0x40000001u, 0x10, 0, Lo(kLabel), Hi(kLabel), 8}, SF::kOpNotTracked, "DMA_DATA_FILL_MULTI COUNT 0"},
	    {{Pkt3(0x9A, 6), 0x00000001u, 0x10, 2, Lo(kLabel), Hi(kLabel), 8}, SF::kOpNotTracked, "... from memory"},
	    {{Pkt3(0x9A, 6), 0x40100001u, 0x10, 2, Lo(kLabel), Hi(kLabel), 8}, SF::kOpNotTracked, "... to GDS"},
	    {{Pkt3(0x9A, 6), 0x40000001u, 0x10, 2, Lo(kLabel), Hi(kLabel), 8u | (1u << 27u)}, SF::kOpNotTracked, "... to a register"},
	};
	for (const Case& c: cases) {
		Scan s;
		s.Run(c.packet);
		Check(s.Only(c.form), c.what);
		PlanScan p;
		p.Run(Cat({Draw(), c.packet, Draw()}));
		Check(p.P().refuse == SF::Refuse::Form && p.P().form == c.form && p.P().refuse_va == kTop + 12 && p.P().refuse_op == (c.packet[0] >> 8u & 0xffu),
		      "the plan refuses it, with the opcode");
	}
	{
		// The forms that run: SET_SH_REG_INDEX with another INDEX (the PFP drops it), and INDEX 3 next to the CU-mask registers.
		Scan s;
		for (const auto& packet: {std::vector<uint32_t> {Pkt3(0x9B, 2), 0x00000007u, 1}, std::vector<uint32_t> {Pkt3(0x9B, 2), 0x30000008u, 1},
		                          std::vector<uint32_t> {Pkt3(0x6A, 2), 0x20000011u, 9}, std::vector<uint32_t> {Pkt3(0x7D, 2), 0xC000005Cu, 1},
		                          std::vector<uint32_t> {Pkt3(0x7D, 2), 0x99u, 1}}) {
			s.Run(packet);
			Check(s.Clean() && s.res.findings.empty(), "a table opcode in a form it runs");
		}
	}
	{
		// The refusal names the class, the opcode and the reason.
		PlanScan p;
		p.Run(Cat({Draw(), {Pkt3(0x23, 1), 5}, Draw()}));
		const std::string why = SF::RefusedForm(p.P());
		Check(p.P().form == SF::kOpStoppedRing && why.find("opcode: stopped the ring") == 0 && why.find("0x23") != std::string::npos &&
		          why.find(SF::OpcodeInfo(0x23).why) != std::string::npos,
		      "PRED_EXEC: refused as stopping the ring, by opcode and reason");
		p.Run(Cat({Draw(), {Pkt3(0x47, 2), 0, 0}, Draw()}));
		Check(SF::RefusedForm(p.P()) == "unknown opcode", "an opcode without a stock handler: unknown opcode");
	}
}

// What the copy keeps of the table's tracked opcodes, in a segment as written: INDEX_TYPE as VGT_INDEX_TYPE (as 0x91
// keeps it), SET_CONTEXT_REG_INDEX and SET_SH_REG_INDEX 3 as their plain SETs, nothing of a SET_SH_REG_INDEX the PFP drops.
// DMA_DATA_FILL_MULTI's pieces are GPU writes: a wait on one of them later in the buffer is the GPU's.
void TestPlanTableTracked() {
	std::bitset<1024> ctx, sh;
	ctx.set(0x11);
	sh.set(0x20);
	sh.set(0x21);
	using W = std::array<uint32_t, 4>;
	auto writes = [](const SF::Plan& p) {
		std::vector<W> out;
		for (const SF::PlanReg& r: p.regs) {
			out.push_back({r.item, static_cast<uint32_t>(r.space), r.reg, r.value});
		}
		return out;
	};
	PlanScan s;
	s.opt.keep_ctx = &ctx;
	s.opt.keep_sh  = &sh;
	const auto top = Cat({Draw(), {Pkt3(0x2A, 1), 1}, {Pkt3(0x6A, 3), 0x20000010u, 7, 9}, {Pkt3(0x9B, 3), 0x30000020u, 5, 6},
	                      {Pkt3(0x9B, 2), 0x00000020u, 8}, {Pkt3(0x7D, 2), 0x80, 3}, {Pkt3(0x8F, 3), 1, 2, 3}, {Pkt3(0x34, 5), 6, 0, 0, 0, 0},
	                      Draw()});
	s.Run(top);
	Check(s.P().refuse == SF::Refuse::None && s.Kinds() == std::vector<K> {K::Segment} && s.Stream() == top && s.P().Direct(2),
	      "the table's opcodes: one segment, as written");
	Check(writes(s.P()) == std::vector<W> {W {0, SF::PlanReg::kUconfig, 0x243, 1}, W {0, SF::PlanReg::kContext, 0x11, 9},
	                                       W {0, SF::PlanReg::kSh, 0x20, 5}, W {0, SF::PlanReg::kSh, 0x21, 6}},
	      "the copy keeps VGT_INDEX_TYPE, the kept context and SH registers; nothing of the dropped one");

	const std::vector<uint32_t> fill = {Pkt3(0x9A, 6), 0x40000001u, 0x10, 2, Lo(kLabel), Hi(kLabel), 8};
	Scan w;
	w.Run(Cat({fill, Wait(kLabel + 16, 3, 0)}));
	Check(w.res.gpu_writes.size() == 2 && w.res.gpu_writes[0].lo == kLabel && w.res.gpu_writes[0].hi == kLabel + 8 &&
	          w.res.gpu_writes[1].lo == kLabel + 16 && w.res.gpu_writes[1].hi == kLabel + 24,
	      "DMA_DATA_FILL_MULTI: its two pieces are GPU writes");
	Check(w.Count(SF::kWaitGpuSame) == 1 && !w.res.Dangerous(SF::Rule::Relaxed), "a wait == 0 on the second piece: the GPU releases it");
	w.Run(Cat({fill, Wait(kLabel + 8, 3, 0)}));
	Check(w.Count(SF::kWaitCpu) == 1, "the gap between the pieces is not written");
	std::vector<uint32_t> many = fill;
	many[3]                     = 1000;
	w.Run(Cat({many, Wait(kLabel + 8, 3, 0)}));
	Check(w.res.gpu_writes.size() == 1 && w.res.gpu_writes[0].hi == kLabel + 16ull * 999 + 8 && w.Count(SF::kWaitGpuUnproven) == 1,
	      "many pieces: one write over all of them, its words unknown");

	for (const auto& packet: {std::vector<uint32_t> {Pkt3(0x2A, 1), 1}, fill}) {
		PlanScan a(SF::Ring::Acb);
		a.opt.acb_plan = true;
		const std::vector<uint32_t> dispatch = {Pkt3(0x15, 4), 1, 1, 1, 0x41u};
		a.Run(Cat({dispatch, packet, dispatch}));
		Check(a.P().refuse == SF::Refuse::Form && a.P().form == SF::kGraphicsOnAcb, "a table opcode in a compute buffer: refused");
	}
}

void TestPlanLimits() {
	{
		PlanScan s;
		std::vector<uint32_t> big(0x100000u + 8u, 0xffff1000u); // one-dword NOPs past an IB's size field
		s.Run(big);
		Check(s.Kinds() == std::vector<K> {K::Segment, K::Segment} && s.P().items[0].dw == 0xFFFFFu && s.P().items[1].dw == 9,
		      "a segment longer than an IB can say: two");
	}
	{
		// GPU work before wrote bytes of the buffer: refused, unless they are a NOP's body (a label).
		PlanScan s;
		const auto top = Cat({Draw(), {Pkt3(0x10, 3), 0, 0, 0}, Draw()});
		s.opt.gpu_wrote = [](uint64_t lo, uint64_t hi) { return lo < kTop + 24 && hi > kTop + 20; }; // the NOP's second body dword
		s.Run(top);
		Check(s.P().refuse == SF::Refuse::None, "a label in a NOP body: as written");
		s.opt.gpu_wrote = [](uint64_t lo, uint64_t hi) { return lo < kTop + 32 && hi > kTop + 28; }; // the draw after it
		s.Run(top);
		Check(s.P().refuse == SF::Refuse::GpuWrote && s.P().refuse_va == kTop + 28, "a packet on bytes the GPU wrote: refused");
		// Through GpuWrittenBytes: a write of a buffer the GPU has finished does not refuse; one of a buffer still on it
		// does, and so does a later write over the finished one; a neighbouring byte does not.
		SF::GpuWrittenBytes wb;
		wb.Note(kTop + 28, kTop + 32, 3, 30, 0x5000);
		uint64_t finished = 3;
		s.opt.gpu_wrote   = [&](uint64_t lo, uint64_t hi) { return wb.First(lo, hi, finished); };
		s.Run(top);
		Check(s.P().refuse == SF::Refuse::None, "a finished buffer's write under a packet: as written");
		finished = 2;
		s.Run(top);
		Check(s.P().refuse == SF::Refuse::GpuWrote && s.P().refuse_va == kTop + 28, "an unfinished buffer's write under a packet: refused");
		finished = 3;
		wb.Note(kTop + 30, kTop + 31, 4, 31, 0x6000);
		s.Run(top);
		Check(s.P().refuse == SF::Refuse::GpuWrote, "a later write of an unfinished buffer over a finished one: refused");
		wb.Clear();
		wb.Note(kTop + 24, kTop + 28, 4, 31, 0x6000); // the NOP's last body dword, right before the draw
		s.Run(top);
		Check(s.P().refuse == SF::Refuse::None, "an unfinished write next to a packet, not on it: as written");
	}
	{
		uint32_t t[] = {0xa2, 0, 0xa2, 0, 0x242, 4, 0x243, 1};
		Check(SF::ReplaceUnnamedUconfig(t, 4) == 2 && t[0] == 0x242 && t[1] == 4 && t[2] == 0x242 && t[3] == 4 && t[6] == 0x243,
		      "0xa2 pairs: the first other pair in their place");
		uint32_t only[] = {0xa2, 0};
		Check(SF::ReplaceUnnamedUconfig(only, 1) == 0 && only[0] == 0xa2, "nothing else: left");
	}
	Check(SF::ItemStage(K::Interrupt) == 2 && SF::ItemStage(K::Call) == 3 && SF::ItemStage(K::GateWait) == 4, "stages");
	for (size_t k = 0; k < static_cast<size_t>(K::Count); k++) {
		Check(std::strcmp(SF::ItemName(static_cast<K>(k)), "?") != 0, "every item has a name");
	}
	Check(!SF::Describe(SF::PlanItem {}).empty(), "Describe an item");
}


// GpuWrittenBytes: each byte with its latest write; ranges of one scan joined, never across scans.
void TestGpuWrittenBytes() {
	using W = SF::GpuWrittenBytes::Write;
	SF::GpuWrittenBytes b;
	W                   w;
	b.Note(0x100, 0x108, 1, 10, 0xa0);
	b.Note(0x108, 0x110, 1, 10, 0xa4);
	Check(b.Size() == 1 && b.First(0x10c, 0x10d, 0, &w) && w.lo == 0x100 && w.hi == 0x110, "touching writes of one scan: one range");
	b.Note(0x110, 0x118, 2, 11, 0xb0);
	Check(b.Size() == 2 && b.First(0x110, 0x111, 0, &w) && w.mark == 2 && w.lo == 0x110, "a later scan's touching write: a range of its own");
	b.Note(0x104, 0x10c, 3, 12, 0xc0);
	Check(b.Size() == 4 && b.First(0x100, 0x104, 0, &w) && w.mark == 1 && w.hi == 0x104 && b.First(0x104, 0x105, 0, &w) && w.mark == 3 &&
	          w.hi == 0x10c && b.First(0x10c, 0x10d, 0, &w) && w.mark == 1 && w.hi == 0x110,
	      "a write inside a range: its bytes the newer scan's, the head and the tail the older one's");
	Check(!b.First(0x100, 0x104, 1) && b.First(0x100, 0x118, 1, &w) && w.lo == 0x104 && w.mark == 3, "First skips finished scans");
	Check(!b.First(0x0f0, 0x100, 0) && !b.First(0x118, 0x200, 0), "nothing outside the bytes");
	b.Note(0x0f8, 0x120, 4, 13, 0xd0);
	Check(b.Size() == 1 && b.First(0x0f0, 0x200, 0, &w) && w.lo == 0x0f8 && w.hi == 0x120 && w.mark == 4 && w.frame == 13 && w.packet == 0xd0,
	      "a write over all of them: one range, its scan's");
	b.Note(0x200, 0x204, 5, 14, 0xe0);
	b.Note(0x300, 0x304, 6, 15, 0xe4);
	Check(b.DropFinished(5) == 2 && b.Size() == 1 && b.First(0x300, 0x304, 5), "DropFinished: the finished ones");
	Check(b.DropFinished(5) == 0 && b.DropFinished(6) == 1 && b.Size() == 0, "DropFinished: every finished one");
	b.Note(0x10, 0x10, 7, 0, 0);
	Check(b.Size() == 0, "an empty write: nothing");
}

} // namespace

int main() {
	TestInfo();
	TestUconfigList();
	TestOpcodes();
	TestWaits();
	TestWriteBlocks();
	TestBarrier();
	TestRewind();
	TestRegisters();
	TestUconfig();
	TestTables();
	TestIndirect();
	TestRest();
	TestTagStandIns();
	TestPacket();
	TestPlanBasics();
	TestPlanInterrupts();
	TestPlanWaitUntilSafe();
	TestPlanContext();
	TestPlanCondExec();
	TestPlanIndirect();
	TestPlanRewind();
	TestPlanWaits();
	TestPlanRefusals();
	TestPlanRewrites();
	TestPlanState();
	TestPlanKeep();
	TestPlanIndexTable();
	TestOpcodeTable();
	TestOpcodeForms();
	TestPlanTableTracked();
	TestPlanBatches();
	TestPlanParts();
	TestPlanLimits();
	TestGpuWrittenBytes();
	std::printf("NativeGpuSafeFormsTests: %d checks passed\n", g_checks);
	return 0;
}
