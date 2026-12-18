#include "graphics/native_gpu/nativePm4.h"
#include "graphics/native_gpu/nativeSafeForms.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bitset>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <thread>
#include <vector>

#include <sys/mman.h>
#include <unistd.h>

using Libs::Graphics::NativeGpu::GpuRef;
using Libs::Graphics::NativeGpu::LabelOracle;
using Libs::Graphics::NativeGpu::Pm4Segment;
using Libs::Graphics::NativeGpu::TrackerPoint;
using Libs::Graphics::NativeGpu::WaitCond;
using Libs::Graphics::NativeGpu::LodStatsHandoff;
using Libs::Graphics::NativeGpu::LodStatsMode;
using Libs::Graphics::NativeGpu::ParseLodStatsMode;
using Libs::Graphics::NativeGpu::Pm4ForwardResult;
using Libs::Graphics::NativeGpu::ComputeRingForQueue;
using Libs::Graphics::NativeGpu::NativeIbKind;
using Libs::Graphics::NativeGpu::PlanRingWait;
using Libs::Graphics::NativeGpu::Pm4Forwarder;
using Libs::Graphics::NativeGpu::RingWaitRelease;
using Libs::Graphics::NativeGpu::WriteLodUsageReport;
using Libs::Graphics::NativeGpu::kWaitSafeOp;
using Libs::Graphics::NativeGpu::kWaitSafeEopMark;
using Libs::Graphics::NativeGpu::kWaitSafeToken;
using Libs::Graphics::NativeGpu::WaitFlipGroupDw;
using Libs::Graphics::NativeGpu::SetWaitFlipMarks;

namespace {

void Check(bool value, const char* message) {
	if (!value) {
		std::fprintf(stderr, "NativeGpuPm4ForwarderTests: failed: %s\n", message);
		std::abort();
	}
}

// Type-3 opcodes used in the tests (pm4.h).
constexpr uint32_t IT_NOP                      = 0x10;
constexpr uint32_t IT_CLEAR_STATE              = 0x12;
constexpr uint32_t IT_DISPATCH_DIRECT          = 0x15;
constexpr uint32_t IT_DRAW_INDEX_2             = 0x27;
constexpr uint32_t IT_NUM_INSTANCES            = 0x2F;
constexpr uint32_t IT_CONTEXT_CONTROL          = 0x28;
constexpr uint32_t IT_EVENT_WRITE              = 0x46;
constexpr uint32_t IT_ACQUIRE_MEM              = 0x58;
constexpr uint32_t IT_SET_SH_REG_INDIRECT      = 0x63;
constexpr uint32_t IT_SET_UCONFIG_REG_INDIRECT = 0x64;
constexpr uint32_t IT_SET_CONTEXT_REG          = 0x69;
constexpr uint32_t IT_DRAW_INDEX_AUTO          = 0x2d;
constexpr uint32_t IT_SET_SH_REG               = 0x76;
constexpr uint32_t IT_SET_UCONFIG_REG          = 0x79;
constexpr uint32_t IT_WRITE_DATA               = 0x37;
constexpr uint32_t IT_SET_UCONFIG_REG_INDEX    = 0x7A;
constexpr uint32_t IT_SET_CONTEXT_REG_INDIRECT = 0x9F;

constexpr uint32_t R_FLIP = 0x17;

uint32_t Pkt3(uint32_t op, uint32_t body_dw, bool compute, uint32_t marker = 0) {
	return (3u << 30u) | (((body_dw - 1u) & 0x3fffu) << 16u) | ((op & 0xffu) << 8u) |
	       ((marker & 0x3fu) << 2u) | (compute ? (1u << 1u) : 0u);
}

// Mirrors the decode in nativePm4.cpp / pm4.h.
uint32_t PacketSizeDw(uint32_t header) {
	return (header & 0x3fffff00u) == 0x3fff1000u ? 1u : (((header >> 16u) & 0x3fffu) + 2u);
}

struct Packet {
	uint32_t              op;
	bool                  compute;
	std::vector<uint32_t> body;
};

std::vector<Packet> Decode(const std::vector<uint32_t>& ib) {
	std::vector<Packet> out;
	uint32_t            dw = 0;
	while (dw < ib.size()) {
		const uint32_t header = ib[dw];
		Check((header >> 30u) == 3u, "IB packet is type-3");
		const uint32_t size = PacketSizeDw(header);
		Check(size >= 1 && dw + size <= ib.size(), "IB packet fits");
		const uint32_t op = (header >> 8u) & 0xffu;
		if (op == IT_NOP) { // filler padding
			dw += size;
			continue;
		}
		Packet p;
		p.op      = op;
		p.compute = (header & 0x2u) != 0;
		for (uint32_t i = 1; i < size; i++) {
			p.body.push_back(ib[dw + i]);
		}
		out.push_back(p);
		dw += size;
	}
	return out;
}

// Appends a packet (header + non-empty body) to a DCB.
void Append(std::vector<uint32_t>& dcb, uint32_t op, const std::vector<uint32_t>& body, bool compute,
            uint32_t marker = 0) {
	Check(!body.empty(), "test packet has a body");
	dcb.push_back(Pkt3(op, static_cast<uint32_t>(body.size()), compute, marker));
	for (uint32_t v: body) {
		dcb.push_back(v);
	}
}

// An indirect register-load packet pointing at offset/value pairs (which the test owns).
// data_format: dword 3 of the packet; libSceAgc (agc.cpp) writes 0x80000000 (offset and data pairs).
void AppendIndirect(std::vector<uint32_t>& dcb, uint32_t op, const std::vector<uint32_t>& pairs,
                    uint32_t data_format = 0u) {
	const auto     addr = reinterpret_cast<uint64_t>(pairs.data());
	const uint32_t num  = static_cast<uint32_t>(pairs.size() / 2);
	std::vector<uint32_t> body = {static_cast<uint32_t>(addr), static_cast<uint32_t>(addr >> 32u), data_format,
	                              num};
	dcb.push_back(Pkt3(op, 4, false));
	for (uint32_t v: body) {
		dcb.push_back(v);
	}
}

bool IbAligned(const std::vector<uint32_t>& ib) { return (ib.size() & 7u) == 0; }

const Packet* FindFirst(const std::vector<Packet>& pkts, uint32_t op) {
	for (const auto& p: pkts) {
		if (p.op == op) {
			return &p;
		}
	}
	return nullptr;
}

uint32_t Count(const std::vector<Packet>& pkts, uint32_t op) {
	uint32_t n = 0;
	for (const auto& p: pkts) {
		n += (p.op == op) ? 1u : 0u;
	}
	return n;
}

// Every IB must open with CONTEXT_CONTROL then CLEAR_STATE.
void CheckPreambleHead(const std::vector<Packet>& pkts) {
	Check(pkts.size() >= 2, "IB has a preamble");
	Check(pkts[0].op == IT_CONTEXT_CONTROL, "IB starts with CONTEXT_CONTROL");
	Check(pkts[1].op == IT_CLEAR_STATE, "CLEAR_STATE follows CONTEXT_CONTROL");
}

void TestNopsOnly() {
	Pm4Forwarder        t;
	std::vector<uint32_t> dcb;
	Append(dcb, IT_NOP, {0x68750017u}, false, R_FLIP); // a marker NOP with a body
	dcb.push_back(0xffff1000u);                         // a filler NOP
	auto r = t.Forward(dcb);
	Check(r.ok, "nop-only DCB forwards");
	Check(r.stats.nops == 2, "both NOPs counted");
	Check(r.stats.marker_flip == 1, "flip marker counted");
	Check(IbAligned(r.ib), "IB padded to 8 dwords");
	auto pkts = Decode(r.ib);
	CheckPreambleHead(pkts);
	Check(pkts.size() == 2, "no body packets from NOPs");
}

void TestContextShadowAcrossDcbs() {
	Pm4Forwarder t;
	std::vector<uint32_t> dcb1;
	Append(dcb1, IT_SET_CONTEXT_REG, {0x5u, 0xaaaau}, false); // reg 0x5 = 0xaaaa
	Append(dcb1, IT_DRAW_INDEX_2, {1u, 2u, 3u, 0u}, false);
	auto r1 = t.Forward(dcb1);
	Check(r1.ok && r1.stats.set_context == 1 && r1.stats.draws == 1, "dcb1 counts");
	auto p1 = Decode(r1.ib);
	CheckPreambleHead(p1);
	Check(Count(p1, IT_DRAW_INDEX_2) == 1, "draw passed through");

	// Second DCB sets nothing new; its preamble must still replay reg 0x5 from the shadow.
	std::vector<uint32_t> dcb2;
	Append(dcb2, IT_DRAW_INDEX_2, {4u, 5u, 6u, 0u}, false);
	auto r2 = t.Forward(dcb2);
	Check(r2.ok, "dcb2 forwards");
	Check(r2.stats.preamble_cx == 1, "shadowed context reg replayed in preamble");
	auto p2  = Decode(r2.ib);
	bool seen = false;
	for (const auto& p: p2) {
		if (p.op == IT_SET_CONTEXT_REG && p.body.size() == 2 && p.body[0] == 0x5u &&
		    p.body[1] == 0xaaaau) {
			seen = true;
		}
	}
	Check(seen, "preamble carries reg 0x5 = 0xaaaa");
}

void TestShaderDetection() {
	Pm4Forwarder t;
	std::vector<uint32_t> dcb;
	// SPI_SHADER_PGM_LO_PS (0x8) and HI (0x9) set in one SET_SH_REG → base VA (lo<<8)|(hi<<40).
	Append(dcb, IT_SET_SH_REG, {0x8u, 0x00123400u, 0x00000012u}, false);
	auto r = t.Forward(dcb);
	Check(r.ok && r.stats.set_sh == 1, "sh set counted");
	Check(r.shader_addrs.size() == 1, "one shader address collected");
	const uint64_t want = (static_cast<uint64_t>(0x00123400u) << 8u) | (static_cast<uint64_t>(0x12u) << 40u);
	Check(r.shader_addrs[0] == want, "shader VA from PGM_LO/HI");
}

void TestIndirectContextExpansion() {
	Pm4Forwarder t;
	std::vector<uint32_t> pairs = {0x10u, 0x1111u, 0x20u, 0x2222u}; // two (offset,value) pairs
	std::vector<uint32_t> dcb;
	AppendIndirect(dcb, IT_SET_CONTEXT_REG_INDIRECT, pairs);
	auto r = t.Forward(dcb);
	Check(r.ok, "indirect cx forwards");
	Check(r.stats.load_context == 1 && r.stats.loaded_cx_regs == 2, "indirect cx expanded to 2");
	auto     pkts = Decode(r.ib);
	uint32_t sets = 0;
	for (const auto& p: pkts) {
		if (p.op == IT_SET_CONTEXT_REG && p.body.size() == 2) {
			if (p.body[0] == 0x10u) {
				Check(p.body[1] == 0x1111u, "pair 0 value");
				sets++;
			}
			if (p.body[0] == 0x20u) {
				Check(p.body[1] == 0x2222u, "pair 1 value");
				sets++;
			}
		}
	}
	// Each appears twice: once in the preamble (shadow) and once in the forwarded body.
	Check(sets == 4, "expanded context regs present in preamble and body");
}

// Register tables in libSceAgc's form reach the gfx CP as written when every pair would be emitted
// unchanged; the shadow copy still takes their values. VGT_PRIMITIVE_TYPE in a table runs as written
// too (AgcCreatePrimState's); a stub entry or a patched value keeps the expansion.
void TestIndirectTablesVerbatim() {
	Pm4Forwarder         t;
	std::vector<uint32_t> cx_pairs = {0x10u, 0x1111u, 0x20u, 0x2222u};
	std::vector<uint32_t> sh_pairs = {0x0Cu, 0x5555u}; // SPI_SHADER_USER_DATA_PS_0
	std::vector<uint32_t> uc_pairs = {0x25Bu, 0x8040u};
	std::vector<uint32_t> dcb;
	AppendIndirect(dcb, IT_SET_CONTEXT_REG_INDIRECT, cx_pairs, 0x80000000u);
	AppendIndirect(dcb, IT_SET_SH_REG_INDIRECT, sh_pairs, 0x80000000u);
	AppendIndirect(dcb, IT_SET_UCONFIG_REG_INDIRECT, uc_pairs, 0x80000000u);
	auto r = t.Forward(dcb);
	Check(r.ok && r.stats.loads_verbatim == 3, "three tables run as written");
	Check(std::search(r.ib.begin(), r.ib.end(), dcb.begin(), dcb.end()) != r.ib.end(), "the packets are in the IB unchanged");
	uint32_t bad = 0;
	Check(ValidateNativeIb(r.ib, &bad, NativeIbKind::Gfx), "a gfx IB with tables passes the check");
	// The shadow took the values: the next buffer's preamble replays them.
	std::vector<uint32_t> next;
	Append(next, IT_SET_CONTEXT_REG, {0x30u, 0x3u}, false);
	auto     r2   = t.Forward(next);
	uint32_t seen = 0;
	for (const auto& p: Decode(r2.ib)) {
		seen += p.op == IT_SET_CONTEXT_REG && p.body.size() == 2 && p.body[0] == 0x10u && p.body[1] == 0x1111u ? 1u : 0u;
	}
	Check(r2.ok && seen == 1, "table values replayed from the shadow");

	std::vector<uint32_t> stub_pairs = {0xffffffffu, 0u, 0x25Bu, 0x8040u};
	std::vector<uint32_t> prim_pairs = {0x242u, 0x4u};
	std::vector<uint32_t> held;
	AppendIndirect(held, IT_SET_UCONFIG_REG_INDIRECT, stub_pairs, 0x80000000u);
	AppendIndirect(held, IT_SET_UCONFIG_REG_INDIRECT, prim_pairs, 0x80000000u);
	AppendIndirect(held, IT_SET_CONTEXT_REG_INDIRECT, cx_pairs); // another data format
	auto r3 = t.Forward(held);
	Check(r3.ok && r3.stats.loads_verbatim == 1 && r3.stats.loaded_uc_regs == 2 && r3.stats.loaded_cx_regs == 2,
	      "stub entries and other data formats are expanded, a primitive-type table runs as written");

	// Compute registers under a graphics-type header (DCB dispatches), duplicates included.
	std::vector<uint32_t> cs_pairs = {0x215u, 0u, 0x20Cu, 0x905593cu, 0x20Du, 0u, 0x22Au, 0x28000100u, 0x22Au, 0x1157a6b7u};
	std::vector<uint32_t> cs;
	AppendIndirect(cs, IT_SET_SH_REG_INDIRECT, cs_pairs, 0x80000000u);
	auto r4 = t.Forward(cs);
	Check(r4.ok && r4.stats.loads_verbatim == 1 && r4.stats.changed_ops[IT_SET_SH_REG_INDIRECT] == 0 &&
	          std::search(r4.ib.begin(), r4.ib.end(), cs.begin(), cs.end()) != r4.ib.end(),
	      "a compute table under a graphics-type header runs as written on the gfx ring");
}

void TestIndirectShComputeBit() {
	Pm4Forwarder t;
	std::vector<uint32_t> pairs = {0x20Cu, 0xdeadu, 0x20Du, 0x0012u}; // COMPUTE_PGM_LO/HI
	std::vector<uint32_t> dcb;
	AppendIndirect(dcb, IT_SET_SH_REG_INDIRECT, pairs);
	auto r = t.Forward(dcb);
	Check(r.ok && r.stats.loaded_sh_regs == 2, "indirect sh expanded");
	Check(r.shader_addrs.size() == 1, "compute shader VA collected");
	auto pkts = Decode(r.ib);
	for (const auto& p: pkts) {
		if (p.op == IT_SET_SH_REG && !p.body.empty() && p.body[0] >= 0x200u) {
			Check(p.compute, "compute SH register uses the shader-type bit");
		}
	}
}

void TestComputeCuClamp() {
	Pm4Forwarder t;
	t.SetComputeCuClamp({0x003f003fu, 0x003f003fu, 0u, 0u});
	std::vector<uint32_t> dcb;
	// COMPUTE_STATIC_THREAD_MGMT_SE0, SE1 and the reserved word between SE1 and SE2, all ones.
	Append(dcb, IT_SET_SH_REG, {0x216u, 0xffffffffu, 0xffffffffu, 0xffffffffu}, true);
	auto r = t.Forward(dcb);
	Check(r.ok, "clamped DCB forwards");
	bool seen = false;
	for (const auto& p: Decode(r.ib)) {
		if (p.op == IT_SET_SH_REG && p.body.size() == 4 && p.body[0] == 0x216u) {
			seen = true;
			Check(p.body[1] == 0x003f003fu && p.body[2] == 0x003f003fu && p.body[3] == 0xffffffffu,
			      "CU masks ANDed with the clamp, other registers untouched");
		}
	}
	Check(seen, "the SET_SH_REG passes through");
}

void TestUconfigWhitelist() {
	Pm4Forwarder t;
	// 0x243 (VGT_INDEX_TYPE) is allowed; 0x300 is not.
	std::vector<uint32_t> pairs = {0x243u, 0x2u, 0x300u, 0x9u};
	std::vector<uint32_t> dcb;
	AppendIndirect(dcb, IT_SET_UCONFIG_REG_INDIRECT, pairs);
	auto r = t.Forward(dcb);
	Check(r.ok, "indirect uc forwards");
	Check(r.stats.loaded_uc_regs == 1, "only the whitelisted uc reg kept");
	Check(r.stats.uconfig_skipped == 1, "non-whitelisted uc reg skipped");
	auto pkts = Decode(r.ib);
	bool index_type = false;
	for (const auto& p: pkts) {
		Check(p.op != IT_SET_UCONFIG_REG || (!p.body.empty() && p.body[0] != 0x300u),
		      "non-whitelisted uc reg emitted");
		index_type = index_type || (p.op == IT_SET_UCONFIG_REG_INDEX && p.body[0] == 0x20000243u);
	}
	Check(index_type, "VGT_INDEX_TYPE emitted with SET_UCONFIG_REG_INDEX index 2");
	// A run of registers with one off the list: the others go one by one.
	Pm4Forwarder         run;
	std::vector<uint32_t> mixed;
	Append(mixed, IT_SET_UCONFIG_REG, {0x24Au, 5u, 6u, 7u}, false); // 0x24C is off the list
	const auto            m  = run.Forward(mixed);
	bool                  lo = false, hi = false, off = false;
	for (const auto& p: Decode(m.ib)) {
		if (p.op == IT_SET_UCONFIG_REG && p.body.size() == 2) {
			lo  = lo || (p.body[0] == 0x24Au && p.body[1] == 5u);
			hi  = hi || (p.body[0] == 0x24Bu && p.body[1] == 6u);
			off = off || p.body[0] == 0x24Cu;
		}
	}
	Check(m.ok && lo && hi && !off && m.stats.uconfig_skipped == 1 && ValidateNativeIb(m.ib, nullptr, NativeIbKind::Gfx),
	      "a UCONFIG run goes without the register off the list");
	Check(Pm4Forwarder::UconfigAllowed(0x24Au) && Pm4Forwarder::UconfigAllowed(0x24Bu) &&
	          Pm4Forwarder::UconfigAllowed(0x25Fu),
	      "per-draw GE registers (index offset, primitive restart, stereo) allowed");
	Check(!Pm4Forwarder::UconfigAllowed(0x342u), "unknown UCONFIG 0x342 stays dropped");
	Check(Pm4Forwarder::UconfigAllowed(0x248u) && Pm4Forwarder::UconfigAllowed(0x383u) &&
	          Pm4Forwarder::UconfigAllowed(0x384u),
	      "AgcCreatePrimState's VGT_OBJECT_ID and TEXTURE_GRADIENT_FACTORS/CONTROL allowed");
}

// libSceAgc's internal-data tags (SET_UCONFIG_REG of 0x342, header bit 2 set in DCBs) reach the gfx
// CP as written; the other trace registers stay dropped.
void TestAgcTagsVerbatim() {
	Pm4Forwarder         t;
	std::vector<uint32_t> dcb = {0xc0017904u, 0x342u, 0xc8010000u, 0xc0017904u, 0x342u, 0xc8000000u};
	Append(dcb, IT_SET_UCONFIG_REG, {0x343u, 0x22u}, false);
	auto r = t.Forward(dcb);
	Check(r.ok && r.stats.uconfig_skipped == 1 && r.skipped_uconfig.count(0x343u) == 1, "0x343 still dropped on gfx");
	Check(r.ib.size() >= 6 && std::search(r.ib.begin(), r.ib.end(), dcb.begin(), dcb.begin() + 6) != r.ib.end(),
	      "the two 0x342 tags are in the gfx IB as written");
	uint32_t bad = 0;
	Check(ValidateNativeIb(r.ib, &bad, NativeIbKind::Gfx), "a tagged IB passes the gfx-ring check");

	// A 64-bit wait's begin tag: 0x342 and 0x343 in one packet.
	Pm4Forwarder         t64;
	std::vector<uint32_t> wide = {0xc0027904u, 0x342u, 0xc8020010u, 0x00ee89e0u};
	auto                  r64  = t64.Forward(wide);
	Check(r64.ok && r64.stats.uconfig_skipped == 0 && r64.stats.changed_ops[IT_SET_UCONFIG_REG] == 0 &&
	          std::search(r64.ib.begin(), r64.ib.end(), wide.begin(), wide.end()) != r64.ib.end(),
	      "the two-register begin tag is in the gfx IB as written");

	// A push marker as libSceAgcDriver writes it: tag and first 4 characters to 0x342, the rest with
	// WRITE_DATA to the register 0xc343. As written on the gfx ring, dropped on a compute ring.
	std::vector<uint32_t> marker = {0xc0027904u, 0x342u, 0xc100c000u, 0x6c6c6568u,
	                                0xc0043704u, 0x06010000u, 0xc343u, 0u, 0x726f776fu, 0x0000646cu};
	Pm4Forwarder tm;
	auto          rm = tm.Forward(marker);
	Check(rm.ok && rm.stats.changed_ops[IT_SET_UCONFIG_REG] == 0 && rm.stats.changed_ops[IT_WRITE_DATA] == 0 &&
	          std::search(rm.ib.begin(), rm.ib.end(), marker.begin(), marker.end()) != rm.ib.end() &&
	          ValidateNativeIb(rm.ib, nullptr, NativeIbKind::Gfx),
	      "a push marker reaches the gfx CP as written");
	Pm4Forwarder tc;
	tc.SetComputeQueue(true);
	tc.SetComputeRing(true);
	auto rc = tc.Forward(marker);
	Check(rc.ok && std::find(rc.ib.begin(), rc.ib.end(), 0xc343u) == rc.ib.end() &&
	          ValidateNativeIb(rc.ib, nullptr, NativeIbKind::Compute),
	      "a compute ring drops it");
}

// The PFP only updates its copy of VGT_INDEX_TYPE through SET_UCONFIG_REG_INDEX (index 2): Kyty's own writes (an
// expanded table, the preamble of the next IB) use the index forms (1 / 2); the title's own SET_UCONFIG_REG goes as
// written, several registers in one packet included, as the PS5's PFP runs it.
void TestUconfigIndexedRegisters() {
	Pm4Forwarder         t;
	std::vector<uint32_t> pairs = {0x242u, 0x4u, 0x243u, 0x1u, 0x25Bu, 0x8040u};
	std::vector<uint32_t> dcb;
	AppendIndirect(dcb, IT_SET_UCONFIG_REG_INDIRECT, pairs);
	Append(dcb, IT_SET_UCONFIG_REG, {0x242u, 0x5u}, false);
	auto r = t.Forward(dcb);
	Check(r.ok && r.stats.loaded_uc_regs == 3, "indirect uc regs expanded");
	uint32_t prim_idx1 = 0, type_idx2 = 0, ge_plain = 0, prim_plain = 0;
	for (const auto& p: Decode(r.ib)) {
		if (p.op == IT_SET_UCONFIG_REG_INDEX && p.body[0] == 0x10000242u) {
			prim_idx1++;
		}
		if (p.op == IT_SET_UCONFIG_REG_INDEX && p.body[0] == 0x20000243u) {
			type_idx2++;
		}
		if (p.op == IT_SET_UCONFIG_REG && p.body[0] == 0x25Bu) {
			ge_plain++;
		}
		if (p.op == IT_SET_UCONFIG_REG && p.body[0] == 0x242u) {
			prim_plain++;
		}
	}
	// The preamble replays the committed shadow too, so each register shows up there and in the body.
	Check(prim_idx1 == 2 && prim_plain == 1, "VGT_PRIMITIVE_TYPE: index 1 where Kyty writes it, the title's plain write as written");
	Check(type_idx2 == 2, "VGT_INDEX_TYPE must use index 2 where Kyty writes it");
	Check(ge_plain == 2, "GE_CNTL stays a plain SET_UCONFIG_REG");

	// A title's multi-register SET_UCONFIG_REG over whitelisted registers, VGT_INDEX_TYPE among them: one packet, as written.
	{
		Pm4Forwarder         tm;
		std::vector<uint32_t> multi;
		Append(multi, IT_SET_UCONFIG_REG, {0x242u, 0x4u, 0x1u}, false); // VGT_PRIMITIVE_TYPE, VGT_INDEX_TYPE
		const auto rm = tm.Forward(multi);
		Check(rm.ok && std::search(rm.ib.begin(), rm.ib.end(), multi.begin(), multi.end()) != rm.ib.end() && rm.stats.set_uconfig == 1,
		      "a title's multi-register SET_UCONFIG_REG goes as written");
		Check(ValidateNativeIb(rm.ib, nullptr, NativeIbKind::Gfx), "and passes the gfx-ring check");
	}

	// The next IB's preamble replays the shadow with the same encodings.
	std::vector<uint32_t> next;
	Append(next, IT_NOP, {0u}, false);
	auto r2 = t.Forward(next);
	uint32_t pre_prim = 0, pre_type = 0;
	for (const auto& p: Decode(r2.ib)) {
		pre_prim += (p.op == IT_SET_UCONFIG_REG_INDEX && p.body[0] == 0x10000242u && p.body[1] == 0x5u) ? 1 : 0;
		pre_type += (p.op == IT_SET_UCONFIG_REG_INDEX && p.body[0] == 0x20000243u && p.body[1] == 0x1u) ? 1 : 0;
	}
	Check(pre_prim == 1 && pre_type == 1, "preamble replays indexed uc regs with their last values");
}

void TestPs5Defaults() {
	Pm4Forwarder t;
	t.SeedPs5Defaults();
	std::vector<uint32_t> dcb;
	// The guest's own value wins over a seeded default.
	Append(dcb, IT_SET_CONTEXT_REG, {0x202u, 0x00cc0000u}, false);
	auto r = t.Forward(dcb);
	Check(r.ok && r.stats.preamble_cx == 5, "five seeded defaults in the preamble");
	bool vte = false, cb_guest = false;
	for (const auto& p: Decode(r.ib)) {
		vte = vte || (p.op == IT_SET_CONTEXT_REG && p.body[0] == 0x206u && p.body[1] == 0x43fu);
		cb_guest = cb_guest || (p.op == IT_SET_CONTEXT_REG && p.body[0] == 0x202u && p.body[1] == 0x00cc0000u);
	}
	Check(vte, "PA_CL_VTE_CNTL seeded with the PS5 viewport-transform default");
	Check(cb_guest, "guest CB_COLOR_CONTROL overrides the seeded default");
}

void TestWaitRegMemDropped() {
	alignas(8) static volatile uint64_t label = 5;
	const auto addr = reinterpret_cast<uint64_t>(&label);
	Pm4Forwarder t;
	std::vector<uint32_t> dcb;
	// WAIT_REG_MEM_64, memory space, function ">=": met (5 >= 5) and unmet (5 >= 6).
	Append(dcb, 0x93u, {0x15u, static_cast<uint32_t>(addr), static_cast<uint32_t>(addr >> 32u), 5u, 0u,
	                    0xffffffffu, 0xffffffffu, 10u}, false);
	Append(dcb, 0x93u, {0x15u, static_cast<uint32_t>(addr), static_cast<uint32_t>(addr >> 32u), 6u, 0u,
	                    0xffffffffu, 0xffffffffu, 10u}, false);
	auto r = t.Forward(dcb);
	Check(r.ok && r.stats.waits_dropped == 2 && r.stats.waits_unmet == 1, "waits counted and dropped");
	for (const auto& p: Decode(r.ib)) {
		Check(p.op != 0x93u, "WAIT_REG_MEM_64 must not reach the shadow IB");
	}
	Check(r.stats.pfp_syncs_emitted == 0 && Count(Decode(r.ib), 0x42u) == 0, "ME waits leave no PFP_SYNC_ME");

	// A PFP wait (ENGINE_SEL bit 8, as titles do after each cache flush) becomes PFP_SYNC_ME.
	std::vector<uint32_t> pfp;
	Append(pfp, 0x93u, {0x113u, static_cast<uint32_t>(addr), static_cast<uint32_t>(addr >> 32u), 1u, 0u,
	                    0xffffffffu, 0xffffffffu, 10u}, false);
	auto rp = t.Forward(pfp);
	Check(rp.ok && rp.stats.pfp_syncs_emitted == 1 && Count(Decode(rp.ib), 0x42u) == 1,
	      "a dropped PFP wait becomes PFP_SYNC_ME");

	std::vector<uint32_t> reg_wait;
	Append(reg_wait, 0x93u, {0x05u, 0x1234u, 0u, 0u, 0u, 0u, 0u, 10u}, false);
	Check(!t.Forward(reg_wait).ok, "register wait refused");
}

void TestDmaData() {
	Pm4Forwarder t;
	std::vector<uint32_t> dcb;
	// memory -> memory (SRC_SEL 0, DST_SEL 0, SAS/DAS clear), 256 bytes.
	Append(dcb, 0x50u, {0x0u, 0x1000u, 0x2u, 0x2000u, 0x2u, 256u}, false);
	auto r = t.Forward(dcb);
	Check(r.ok && r.stats.dma_data == 1, "memory DMA_DATA passed through");
	std::vector<uint32_t> prefetch;
	Append(prefetch, 0x50u, {0xe6204000u, 0x1000u, 0x2u, 0x0u, 0x0u, 256u}, false);
	auto rp = t.Forward(prefetch);
	Check(rp.ok && rp.stats.dma_data == 1, "DMA_DATA prefetch (DST_SEL 2) passed through");
	std::vector<uint32_t> to_reg;
	Append(to_reg, 0x50u, {0x0u, 0x1000u, 0x2u, 0x2c00u, 0x0u, 4u | (1u << 27u)}, false);
	Check(!t.Forward(to_reg).ok, "DMA_DATA into the register space refused");
	std::vector<uint32_t> unknown;
	Append(unknown, 0xeeu, {0x1u, 0x2u}, false);
	Append(unknown, 0x50u, {0x0u, 0x1000u, 0x2u, 0x2000u, 0x2u, 256u}, false);
	auto ru = t.Forward(unknown);
	Check(!ru.ok && ru.unknown_op == 0xeeu && ru.unknown_dw == 0u, "an unknown opcode refuses the buffer and is named");
	std::vector<uint32_t> gds;
	Append(gds, 0x50u, {1u << 20u, 0x1000u, 0x2u, 0x0u, 0x0u, 4u}, false);
	Check(!t.Forward(gds).ok, "DMA_DATA into GDS refused without a GDS partition");
	t.SetGdsAvailable(true);
	auto rg = t.Forward(gds);
	Check(rg.ok && rg.stats.dma_data == 1, "DMA_DATA into GDS passed through with a GDS partition");
	t.SetGdsDmaSync(true);
	std::vector<uint32_t> from_gds;
	Append(from_gds, 0x50u, {1u << 29u, 0x0u, 0x0u, 0x1000u, 0x2u, 4u}, false);
	const auto ps = Decode(t.Forward(from_gds).ib);
	const Packet* ev  = FindFirst(ps, 0x46u);
	const Packet* dma = FindFirst(ps, 0x50u);
	Check(ev != nullptr && ev->body.size() == 1 && ev->body[0] == ((4u << 8u) | 7u) && dma != nullptr &&
	          (dma->body[0] >> 31u) == 1u,
	      "a copy out of GDS gets CS_PARTIAL_FLUSH and CP_SYNC");
	const auto pg = Decode(t.Forward(gds).ib);
	Check(FindFirst(pg, 0x46u) == nullptr && (FindFirst(pg, 0x50u)->body[0] >> 31u) == 1u,
	      "a copy into GDS gets CP_SYNC only");
	t.SetGdsDmaSync(false);
	for (const auto& ref: rg.refs) {
		Check(ref.addr != 0x0u, "a GDS destination is not a memory reference");
	}
}

void TestWriteData() {
	Pm4Forwarder         t;
	std::vector<uint32_t> dcb;
	Append(dcb, IT_WRITE_DATA, {(5u << 8u) | (1u << 20u), 0x1000u, 0x2u, 0xabcdu}, false);
	auto r = t.Forward(dcb);
	Check(r.ok && r.stats.write_data_dropped == 1, "WRITE_DATA to memory accepted");
	const auto pkts = Decode(r.ib);
	Check(FindFirst(pkts, IT_WRITE_DATA) == nullptr, "WRITE_DATA left to Kyty, not in the native IB");

	std::vector<uint32_t> data;
	Append(data, IT_WRITE_DATA, {(5u << 8u) | (1u << 20u), 0x1000u, 0x2u, 0x1u, 0x2u, 0x3u}, false);
	auto rd = t.Forward(data);
	Check(rd.ok && rd.data_writes.size() == 1 && rd.data_writes[0].second == 3, "a multi-dword WRITE_DATA reported");
	Check(FindFirst(Decode(rd.ib), IT_WRITE_DATA) == nullptr, "multi-dword WRITE_DATA left to Kyty by default");
	t.SetWriteDataNative(1);
	Check(FindFirst(Decode(t.Forward(data).ib), IT_WRITE_DATA) != nullptr, "mode 1 keeps a multi-dword WRITE_DATA");
	Check(FindFirst(Decode(t.Forward(dcb).ib), IT_WRITE_DATA) == nullptr, "mode 1 still leaves a label to Kyty");
	t.SetWriteDataNative(2);
	Check(FindFirst(Decode(t.Forward(dcb).ib), IT_WRITE_DATA) != nullptr, "mode 2 keeps every WRITE_DATA");
	t.SetWriteDataNative(0);

	std::vector<uint32_t> to_reg;
	Append(to_reg, IT_WRITE_DATA, {0u, 0x1234u, 0x0u, 0x1u}, false);
	auto r2 = t.Forward(to_reg);
	Check(!r2.ok && r2.unknown_op == IT_WRITE_DATA, "WRITE_DATA to a register outside SH, context and UCONFIG refused");
}

void TestUconfigIndexPassthrough() {
	Pm4Forwarder t;
	std::vector<uint32_t> dcb;
	// SET_UCONFIG_REG_INDEX VGT_INDEX_TYPE with index 2 in the high nibble.
	Append(dcb, IT_SET_UCONFIG_REG_INDEX, {0x20000243u, 0x0u}, false);
	auto r = t.Forward(dcb);
	Check(r.ok && r.stats.set_uconfig_index == 1, "uconfig index passed through");
	auto pkts = Decode(r.ib);
	const Packet* p = FindFirst(pkts, IT_SET_UCONFIG_REG_INDEX);
	Check(p != nullptr && p->body[0] == 0x20000243u, "index bits preserved on passthrough");
}

void TestPassthroughPackets() {
	Pm4Forwarder t;
	std::vector<uint32_t> dcb;
	Append(dcb, IT_ACQUIRE_MEM, {0, 0, 0, 0, 0, 0}, false);
	Append(dcb, IT_DISPATCH_DIRECT, {1, 1, 1, 0}, true);
	Append(dcb, IT_EVENT_WRITE, {0, 0}, false);
	Append(dcb, IT_CLEAR_STATE, {0}, false);
	Append(dcb, IT_NUM_INSTANCES, {4}, false);
	Append(dcb, 0x26u /* IT_INDEX_BASE */, {0x10000000u, 0x2u}, false);
	Append(dcb, 0x13u /* IT_INDEX_BUFFER_SIZE */, {600u}, false);
	Append(dcb, 0x11u /* IT_SET_BASE */, {1u, 0x20000000u, 0x2u}, false);
	Append(dcb, 0x16u /* IT_DISPATCH_INDIRECT */, {0x40u, 1u}, true);
	Append(dcb, 0x42u /* IT_PFP_SYNC_ME */, {0u}, false);
	Append(dcb, 0x35u /* IT_DRAW_INDEX_OFFSET_2 */, {600u, 0u, 300u, 0u}, false);
	auto r = t.Forward(dcb);
	Check(r.ok, "passthrough DCB forwards");
	Check(r.stats.acquire_mem == 1 && r.stats.dispatches == 2 && r.stats.event_write == 1 &&
	          r.stats.clear_state == 1 && r.stats.num_instances == 1 && r.stats.index_state == 2 &&
	          r.stats.set_base == 1 && r.stats.pfp_sync_me == 1 && r.stats.draws == 1,
	      "passthrough packets counted");
	auto pkts = Decode(r.ib);
	Check(Count(pkts, IT_ACQUIRE_MEM) == 1 && Count(pkts, IT_DISPATCH_DIRECT) == 1 &&
	          Count(pkts, IT_NUM_INSTANCES) == 1 && FindFirst(pkts, IT_NUM_INSTANCES)->body[0] == 4,
	      "present in IB");
	bool index_ref = false;
	for (const auto& ref: r.refs) {
		index_ref = index_ref || (ref.addr == 0x210000000ull && ref.size == 2400u);
	}
	Check(index_ref, "INDEX_BASE + INDEX_BUFFER_SIZE reported as a 2400-byte reference");
	bool base_ref = false;
	for (const auto& ref: r.refs) {
		base_ref = base_ref || ref.addr == 0x220000000ull;
	}
	Check(base_ref, "SET_BASE address reported as a reference");
}

void TestUnknownRefused() {
	Pm4Forwarder t;
	// Establish a shadow first.
	std::vector<uint32_t> dcb0;
	Append(dcb0, IT_SET_CONTEXT_REG, {0x7u, 0x1234u}, false);
	Check(t.Forward(dcb0).ok, "setup DCB ok");

	std::vector<uint32_t> dcb;
	Append(dcb, IT_SET_CONTEXT_REG, {0x9u, 0x5u}, false);
	Append(dcb, 0x50u /* IT_DMA_DATA, not handled */, {0, 0, 0, 0, 0}, false);
	auto r = t.Forward(dcb);
	Check(!r.ok, "unknown opcode refused");
	Check(r.unknown_op == 0x50u, "reports the offending opcode");
	Check(r.ib.empty(), "no IB on refusal");

	// The refusal must not corrupt the shadow: the next DCB's preamble still has only reg 0x7.
	std::vector<uint32_t> dcb2;
	Append(dcb2, IT_DRAW_INDEX_2, {0, 0, 0, 0}, false);
	auto r2 = t.Forward(dcb2);
	Check(r2.ok && r2.stats.preamble_cx == 1, "shadow intact after refusal");

	// Every unknown opcode of a refused DCB is reported, not just the first.
	std::vector<uint32_t> many;
	Append(many, 0xA1u, {0}, false);
	Append(many, IT_SET_CONTEXT_REG, {0x9u, 0x5u}, false);
	Append(many, 0xB2u, {0, 0}, false);
	Append(many, 0xA1u, {0}, false);
	auto r3 = t.Forward(many);
	Check(!r3.ok && r3.unknown_op == 0xA1u && r3.unknown_dw == 0, "first unknown opcode and offset reported");
	Check(r3.unknown_ops.size() == 2 && r3.unknown_ops.count(0xB2u) == 1, "all unknown opcodes collected");
	Check(t.Forward(dcb2).stats.preamble_cx == 1, "shadow intact after a multi-unknown refusal");
}

// KYTY_NATIVE_GPU_FORCE_REFUSE: a forced opcode refuses the buffer as an unknown one does (the safety net's test), the
// rest forwards as before.
void TestForcedRefusal() {
	Pm4Forwarder t;
	std::vector<uint32_t> dcb;
	Append(dcb, IT_SET_CONTEXT_REG, {0x9u, 0x5u}, false);
	Append(dcb, IT_EVENT_WRITE, {0x00000407u}, false);
	Append(dcb, IT_DRAW_INDEX_2, {0, 0, 0, 0}, false);
	Check(t.Forward(dcb).ok, "forced refusal: the buffer forwards without it");
	t.SetForcedRefusals({IT_EVENT_WRITE});
	auto r = t.Forward(dcb);
	Check(!r.ok && r.ib.empty(), "forced refusal: refused");
	Check(r.unknown_op == IT_EVENT_WRITE && r.unknown_dw == 3 && r.unknown_ops.count(IT_EVENT_WRITE) == 1,
	      "forced refusal: reported as the unknown opcode");
	t.SetForcedRefusals({});
	Check(t.Forward(dcb).ok, "forced refusal: cleared");
}

} // namespace

bool HasRef(const std::vector<GpuRef>& refs, uint64_t addr, uint64_t min_size, bool pointer) {
	for (const auto& r: refs) {
		if (r.addr == addr && r.size >= min_size && r.pointer == pointer) {
			return true;
		}
	}
	return false;
}

void TestDrawIndexOffset() {
	Pm4Forwarder         t;
	std::vector<uint32_t> dcb;
	Append(dcb, IT_SET_UCONFIG_REG, {0x243u, 1u}, false);                // VGT_INDEX_TYPE = 32-bit
	Append(dcb, 0x26u /* IT_INDEX_BASE */, {0x10000000u, 0x2u}, false); // 0x2_1000_0000
	Append(dcb, 0x35u /* IT_DRAW_INDEX_OFFSET_2 */, {0x33cu, 0x75cu, 0x33cu, 0u}, false);
	auto r = t.Forward(dcb);
	Check(r.ok && r.stats.draws == 1, "DRAW_INDEX_OFFSET_2 forwarded");
	const auto    pkts = Decode(r.ib);
	const Packet* d    = FindFirst(pkts, 0x35u);
	Check(Count(pkts, IT_DRAW_INDEX_2) == 0 && d != nullptr && d->body == std::vector<uint32_t>({0x33cu, 0x75cu, 0x33cu, 0u}),
	      "DRAW_INDEX_OFFSET_2 goes as written, as the PS5's CP runs it");
	Check(HasRef(r.refs, 0x210000000ull, 0, false), "and the index buffer it draws from is referenced");
}

void TestFmaskAsWritten() {
	Pm4Forwarder         t;
	std::vector<uint32_t> dcb;
	// MRT0 and MRT4 bound and writable; MRT4 has no FMASK (0), MRT0 points it at its base.
	Append(dcb, IT_SET_CONTEXT_REG, {0x08Eu, 0xf000fu}, false);
	Append(dcb, IT_SET_CONTEXT_REG, {0x318u, 0x50fc300u}, false);
	Append(dcb, IT_SET_CONTEXT_REG, {0x321u, 0x50fc300u}, false);
	Append(dcb, IT_SET_CONTEXT_REG, {0x318u + 4u * 0xFu, 0x5125700u}, false);
	Append(dcb, IT_SET_CONTEXT_REG, {0x321u + 4u * 0xFu, 0x0u}, false);
	Append(dcb, 0x2Du /* IT_DRAW_INDEX_AUTO */, {3u, 2u}, false);
	const auto r         = t.Forward(dcb);
	bool       set_fmask = false;
	for (const auto& p: Decode(r.ib)) {
		set_fmask |= p.op == IT_SET_CONTEXT_REG && p.body.size() >= 2 && p.body[0] == 0x321u + 4u * 0xFu && p.body[1] != 0u;
	}
	Check(r.ok && !set_fmask, "the title's FMASK 0 runs as written, as on the PS5");
}

void TestComputeQueueDispatchIndirect() {
	Pm4Forwarder t;
	t.SetComputeQueue(true);
	std::vector<uint32_t> acb;
	Append(acb, 0x16u /* IT_DISPATCH_INDIRECT */, {0x074063c0u, 0x5u, 0x41u}, false); // ADDR_LO, ADDR_HI, initiator
	auto r = t.Forward(acb);
	Check(r.ok && r.stats.dispatches == 1, "compute-queue DISPATCH_INDIRECT forwarded");
	const auto     pkts = Decode(r.ib);
	const Packet*  base = FindFirst(pkts, 0x11u);
	const Packet*  disp = FindFirst(pkts, 0x16u);
	Check(base != nullptr && base->body.size() == 3 && base->body[0] == 1u && base->body[1] == 0x074063c0u &&
	          base->body[2] == 0x5u,
	      "SET_BASE(1) points at the argument address");
	Check(disp != nullptr && disp->body.size() == 2 && disp->body[0] == 0u && disp->body[1] == 0x41u,
	      "DISPATCH_INDIRECT at offset 0 keeps the initiator");
	Check(r.stats.pfp_syncs_emitted == 1 && Count(pkts, 0x42u) == 1 && FindFirst(pkts, 0x42u) < base,
	      "PFP_SYNC_ME first: the PS5 runs the buffer on MEC, where no prefetch parser reads the arguments early");
	Pm4Forwarder         d;
	std::vector<uint32_t> dcb;
	Append(dcb, 0x11u /* IT_SET_BASE */, {1u, 0x10000000u, 0x2u}, false);
	Append(dcb, 0x16u, {0x40u, 0x41u}, false);
	auto rd = d.Forward(dcb);
	Check(rd.ok && rd.stats.pfp_syncs_emitted == 0, "a DCB's indirect dispatch runs as written");
}

void TestIndirectDraws() {
	Pm4Forwarder         t;
	std::vector<uint32_t> dcb;
	Append(dcb, 0x11u /* IT_SET_BASE */, {1u, 0x10000000u, 0x2u}, false);
	Append(dcb, 0x25u /* IT_DRAW_INDEX_INDIRECT */, {0x40u, 0u, 0u, 0u}, false);
	Append(dcb, 0x8Eu /* IT_GET_LOD_STATS */, {0u, 0x10000000u, 0x2u}, false);
	auto r = t.Forward(dcb);
	Check(r.ok && r.stats.draws == 1 && r.stats.lod_stats_dropped == 1, "DRAW_INDEX_INDIRECT and GET_LOD_STATS forwarded");
	const auto pkts = Decode(r.ib);
	Check(Count(pkts, 0x25u) == 1 && Count(pkts, 0x8Eu) == 0, "indirect draw kept, LOD statistics dropped");
}

// The CP keeps the indirect draw base and the gfx ring's dispatch base apart (SET_BASE's shader type): the title's
// SET_BASEs, indirect draws and dispatches run as written, nothing is added between them.
void TestTypedIndirectBases() {
	Pm4Forwarder         t;
	std::vector<uint32_t> dcb;
	Append(dcb, 0x11u /* IT_SET_BASE */, {1u, 0x10000000u, 0x2u}, false); // draw arguments at 0x2_1000_0000
	Append(dcb, 0x11u /* IT_SET_BASE */, {1u, 0x30000000u, 0x2u}, true);  // dispatch arguments at 0x2_3000_0000
	Append(dcb, 0x16u /* IT_DISPATCH_INDIRECT */, {0x40u, 0x41u}, false);
	Append(dcb, 0x25u /* IT_DRAW_INDEX_INDIRECT */, {0x80u, 0u, 0u, 0u}, false);
	Append(dcb, 0x24u /* IT_DRAW_INDIRECT */, {0xc0u, 0u, 0u, 2u}, false);
	auto r = t.Forward(dcb);
	Check(r.ok && r.stats.set_base == 2 && r.stats.draws == 2, "typed bases: no SET_BASE added");
	const auto pkts = Decode(r.ib);
	std::vector<const Packet*> seq;
	for (const auto& p: pkts) {
		if (p.op == 0x11u || p.op == 0x16u || p.op == 0x25u || p.op == 0x24u) {
			seq.push_back(&p);
		}
	}
	const auto base_of = [](const Packet* p) { return static_cast<uint64_t>(p->body[1]) | (static_cast<uint64_t>(p->body[2]) << 32u); };
	Check(seq.size() == 5 && seq[0]->op == 0x11u && !seq[0]->compute && base_of(seq[0]) == 0x210000000ull && seq[1]->op == 0x11u &&
	          seq[1]->compute && base_of(seq[1]) == 0x230000000ull,
	      "the title's two bases as written, each with its shader type");
	Check(seq.size() == 5 && seq[2]->op == 0x16u && seq[3]->op == 0x25u && seq[4]->op == 0x24u,
	      "the dispatch and the draws follow with nothing between them");
	// A multi draw runs after the title's bases as written too.
	Pm4Forwarder         u;
	std::vector<uint32_t> multi;
	Append(multi, 0x11u /* IT_SET_BASE */, {1u, 0x10000000u, 0x2u}, false);
	Append(multi, 0x11u /* IT_SET_BASE */, {1u, 0x30000000u, 0x2u}, true);
	Append(multi, 0x2cu /* IT_DRAW_INDIRECT_MULTI */, {0x40u, 0u, 0u, 0u, 1u, 0u, 0u, 16u, 2u}, false);
	auto ru = u.Forward(multi);
	const auto mp = Decode(ru.ib);
	const Packet* last_base = nullptr;
	for (const auto& p: mp) {
		if (p.op == 0x11u) {
			last_base = &p;
		} else if (p.op == 0x2cu) {
			break;
		}
	}
	Check(ru.ok && Count(mp, 0x11u) == 2 && last_base != nullptr && last_base->compute && base_of(last_base) == 0x230000000ull,
	      "a multi indirect draw gets no SET_BASE of its own");
}

void TestIndirectMultiDraws() {
	Pm4Forwarder         t;
	std::vector<uint32_t> dcb;
	Append(dcb, 0x11u /* IT_SET_BASE */, {1u, 0x10000000u, 0x2u}, false);
	// AgcDcbDrawIndexIndirectMulti: offset 0x40, at most 16 records 20 bytes apart, the count at 0x2_3000_0000.
	Append(dcb, 0x38u /* IT_DRAW_INDEX_INDIRECT_MULTI */,
	       {0x40u, 0x280u, 0x280u, 0x280u | (1u << 30u), 16u, 0x30000000u, 0x2u, 20u, 0u}, false);
	auto r = t.Forward(dcb);
	Check(r.ok && r.stats.draws == 1, "DRAW_INDEX_INDIRECT_MULTI forwarded");
	const auto    pkts = Decode(r.ib);
	const Packet* p    = FindFirst(pkts, 0x38u);
	Check(p != nullptr && p->body.size() == 9 && p->body[3] == (0x280u | (1u << 30u)) && p->body[4] == 16u && p->body[7] == 20u,
	      "multi indirect draw kept as written");
	bool args_ref  = false;
	bool count_ref = false;
	for (const auto& ref: r.refs) {
		args_ref  = args_ref || (ref.addr == 0x210000040ull && ref.size == 320u);
		count_ref = count_ref || (ref.addr == 0x230000000ull && ref.size == 4u);
	}
	Check(args_ref && count_ref, "argument records and the count reported as references");
	uint32_t bad = 0;
	Check(ValidateNativeIb(r.ib, &bad, NativeIbKind::Gfx), "a multi indirect draw passes the gfx-ring check");
	Check(!ValidateNativeIb(r.ib, &bad, NativeIbKind::Compute), "and is refused on a compute ring");
}

void TestContextStatePushPop() {
	Pm4Forwarder         t;
	std::vector<uint32_t> dcb;
	auto marker = [&](uint32_t operation) {
		// Kyty's R_CONTEXT_STATE NOP: type-3 NOP whose header bits 7:2 carry the marker.
		dcb.push_back((3u << 30u) | (1u << 16u) | (0x10u << 8u) | (0x1Au << 2u));
		dcb.push_back(operation);
		dcb.push_back(0u);
	};
	Append(dcb, IT_SET_CONTEXT_REG, {0x318u, 0x1111u}, false); // CB_COLOR0_BASE before the push
	marker(1);                                                // push
	Append(dcb, IT_SET_CONTEXT_REG, {0x318u, 0x2222u}, false); // an inner pass changes it
	marker(2);                                                // pop
	auto r = t.Forward(dcb);
	Check(r.ok && r.stats.context_ops == 2, "context push/pop markers applied");
	uint32_t last = 0;
	for (const auto& p: Decode(r.ib)) {
		if (p.op == IT_SET_CONTEXT_REG && p.body.size() >= 2 && p.body[0] == 0x318u) {
			last = p.body[1];
		}
	}
	Check(last == 0x1111u, "the pop restores the pushed CB_COLOR0_BASE");
}

// AgcDcbResetQueue op 0x400 (libSceAgc's form): COND_EXEC on the push flag over CLEAR_STATE 2 and the flag's swap back.
// The COND_EXEC is left out; the pop restores a pushed context and does nothing without one.
void TestResetQueuePop() {
	auto reset_pop = [](std::vector<uint32_t>& dcb) {
		dcb.insert(dcb.end(), {0xc0032200u, 0x0025e000u, 0x2u, 0u, 0x0000000bu, 0xc0001200u, 2u, 0xc0071e00u, 0x40000267u, 0x0025e000u, 0x2u, 0u, 1u,
		                       0u, 0u, 6u});
	};
	for (const bool pushed: {true, false}) {
		Pm4Forwarder         t;
		std::vector<uint32_t> dcb;
		Append(dcb, IT_SET_CONTEXT_REG, {0x318u, 0x1111u}, false);
		if (pushed) {
			Append(dcb, 0x12u /* IT_CLEAR_STATE */, {1u}, false); // push
		}
		Append(dcb, IT_SET_CONTEXT_REG, {0x318u, 0x2222u}, false);
		reset_pop(dcb);
		auto     r    = t.Forward(dcb);
		uint32_t last = 0;
		for (const auto& p: Decode(r.ib)) {
			if (p.op == IT_SET_CONTEXT_REG && p.body.size() >= 2 && p.body[0] == 0x318u) {
				last = p.body[1];
			}
		}
		Check(r.ok && r.stats.context_checks == 1 && Count(Decode(r.ib), 0x22u) == 0 && Count(Decode(r.ib), 0x1Eu) == 1,
		      "the reset's pop forwards: COND_EXEC left out, the flag swap kept");
		Check(last == (pushed ? 0x1111u : 0x2222u), pushed ? "after a push it restores the pushed context" : "without a push it changes nothing");
	}
}

void TestWaitBarrier() {
	Pm4Forwarder t;
	t.SetFenceAddress(0x2000001000ull);
	static uint32_t label = 0; // unmet: the guest waits for 1
	std::vector<uint32_t> dcb;
	const uint64_t        addr = reinterpret_cast<uint64_t>(&label);
	Append(dcb, 0x3Cu /* IT_WAIT_REG_MEM */,
	       {3u | (1u << 4u), static_cast<uint32_t>(addr), static_cast<uint32_t>(addr >> 32u), 1u, 0xffffffffu, 4u}, false);
	auto r = t.Forward(dcb);
	Check(r.ok && r.stats.wait_barriers == 1 && r.stats.waits_unmet == 1, "guest wait becomes a barrier");
	const auto    pkts = Decode(r.ib);
	const Packet* rel  = FindFirst(pkts, 0x49u);
	const Packet* wait = FindFirst(pkts, 0x3Cu);
	Check(rel != nullptr && rel->body.size() == 7 && rel->body[2] == 0x1000u && rel->body[3] == 0x20u && rel->body[4] == 1u,
	      "RELEASE_MEM writes fence 1 to the fence address");
	Check(wait != nullptr && wait->body.size() == 6 && wait->body[1] == 0x1000u && wait->body[3] == 1u,
	      "WAIT_REG_MEM waits for that fence");
}

void TestCompactRefs() {
	Pm4Forwarder t;
	t.SetCompactRefs(true);
	std::vector<uint32_t> dcb;
	// CB_COLOR0 at 0x2_0100_0000, 1920x1080: one 16 MiB bucket (0x201).
	Append(dcb, IT_SET_CONTEXT_REG, {0x318u, 0x02010000u}, false);
	Append(dcb, IT_SET_CONTEXT_REG, {0x3B0u, ((1920u - 1u) << 14u) | (1080u - 1u)}, false);
	Append(dcb, IT_SET_CONTEXT_REG, {0x08Eu, 0xfu}, false);
	Append(dcb, 0x2Du /* IT_DRAW_INDEX_AUTO */, {3u, 2u}, false);
	auto r = t.Forward(dcb);
	bool found = false;
	for (uint32_t b: r.ref_buckets) {
		found = found || b == 0x201u;
	}
	Check(r.ok && found && r.refs.empty(), "compact refs report the render target's bucket, no GpuRef list");
}

void TestGdsReleaseMem() {
	Pm4Forwarder t;
	t.SetGdsAvailable(true);
	std::vector<uint32_t> dcb;
	// Kyty's R_RELEASE_MEM marker: NOP header + hardware RELEASE_MEM body, DATA_SEL 5 (GDS), INT_SEL 2.
	dcb.push_back((3u << 30u) | (6u << 16u) | (0x10u << 8u) | (0x18u << 2u));
	dcb.push_back(0x2fu | (6u << 8u));
	dcb.push_back((5u << 29u) | (2u << 24u));
	dcb.push_back(0x00001000u);
	dcb.push_back(0x2u);
	dcb.push_back(0xc64u | (1u << 16u));
	dcb.push_back(0u);
	dcb.push_back(0x55u);
	auto r = t.Forward(dcb);
	Check(r.ok && r.stats.gds_releases == 1, "GDS release marker forwarded");
	const auto    pkts = Decode(r.ib);
	const Packet* rel  = FindFirst(pkts, 0x49u);
	Check(rel != nullptr && rel->body.size() == 7 && ((rel->body[1] >> 24u) & 0x7u) == 0u &&
	          ((rel->body[1] >> 29u) & 0x7u) == 5u && rel->body[4] == (0xc64u | (1u << 16u)) && rel->body[6] == 0u,
	      "native RELEASE_MEM sends the GDS dword, without the interrupt");
}

void TestContextDefaults() {
	Pm4Forwarder t;
	t.SeedPs5Defaults();
	const std::pair<uint32_t, uint32_t> defaults[] = {{0x206u, 0x0u}, {0x2DEu, 0x1E9u}, {0x2F9u, 0x2Du}};
	t.SeedContextDefaults(defaults);
	std::vector<uint32_t> dcb;
	Append(dcb, IT_SET_CONTEXT_REG, {0x2F9u, 0x1u}, false); // the guest's own value replaces a default
	auto r = t.Forward(dcb);
	bool vte = false, seeded = false, guest = false;
	for (const auto& p: Decode(r.ib)) {
		if (p.op == IT_SET_CONTEXT_REG && p.body.size() >= 2) {
			vte    = vte || (p.body[0] == 0x206u && p.body[1] == 0x43Fu);
			seeded = seeded || (p.body[0] == 0x2DEu && p.body[1] == 0x1E9u);
			guest  = guest || (p.body[0] == 0x2F9u && p.body[1] == 0x1u);
		}
	}
	Check(vte, "library defaults do not override SeedPs5Defaults");
	Check(seeded, "a seeded default reaches the preamble");
	Check(guest, "a guest write replaces the seeded default");
	Check(r.stats.preamble_cx == 7, "five SeedPs5Defaults plus two library defaults in the preamble");
}

void TestPs5RegOverrides() {
	auto shader_control = [](const std::vector<Packet>& pkts, uint32_t& value) {
		bool found = false;
		for (const auto& p: pkts) {
			if (p.op == IT_SET_CONTEXT_REG && p.body.size() >= 2 && p.body[0] == 0x310u) {
				value = p.body[1];
				found = true;
			}
		}
		return found;
	};
	Pm4Forwarder t;
	std::vector<uint32_t> dcb;
	Append(dcb, IT_SET_CONTEXT_REG, {0x310u, 0x1u}, false);
	uint32_t v = 0;
	Check(shader_control(Decode(t.Forward(dcb).ib), v) && v == 0x1u, "PA_SC_SHADER_CONTROL as written by default");
	t.SetPs5RegOverrides(true);
	Check(shader_control(Decode(t.Forward(dcb).ib), v) && v == 0x5u, "LOAD_COLLISION_WAVEID forced like the PS5 CAM");
	Pm4Forwarder fresh;
	fresh.SetPs5RegOverrides(true);
	std::vector<uint32_t> nops;
	Append(nops, IT_NOP, {0x0u}, false);
	Check(shader_control(Decode(fresh.Forward(nops).ib), v) && v == 0x4u,
	      "the preamble sets LOAD_COLLISION_WAVEID before the game writes the register");
}

void TestAcquireAsWritten() {
	Pm4Forwarder         t;
	std::vector<uint32_t> dcb;
	Append(dcb, 0x58u, {0x0u, 0x1000u, 0x0u, 0x40000u, 0x0u, 0xau, 0x4000u}, false);
	const auto    p0 = Decode(t.Forward(dcb).ib);
	const Packet* a  = FindFirst(p0, 0x58u);
	Check(a != nullptr && a->body == std::vector<uint32_t>({0x0u, 0x1000u, 0x0u, 0x40000u, 0x0u, 0xau, 0x4000u}) &&
	          Count(p0, 0x46u) == 0,
	      "ACQUIRE_MEM goes as written, with no metadata flush before it");
}

void TestGpuRefs() {
	Pm4Forwarder         t;
	std::vector<uint32_t> dcb;
	// CB_COLOR0 at 0x2_0000_0000 (BASE = addr >> 8, BASE_EXT = 0), 1920x1080 via ATTRIB2.
	Append(dcb, IT_SET_CONTEXT_REG, {0x318u, 0x02000000u}, false);
	Append(dcb, IT_SET_CONTEXT_REG, {0x3B0u, ((1920u - 1u) << 14u) | (1080u - 1u)}, false);
	// A user-data pair holding the 48-bit pointer 0x2_1234_5600 (SPI_SHADER_USER_DATA_PS_0/1).
	Append(dcb, IT_SET_SH_REG, {0x0Cu, 0x12345600u, 0x00000002u}, false);
	// DRAW_INDEX_2: MAX_SIZE 300 indices at 0x2_4000_0000.
	Append(dcb, IT_DRAW_INDEX_2, {300u, 0x40000000u, 0x2u, 300u, 0u}, false);
	auto r = t.Forward(dcb);
	Check(r.ok, "refs DCB forwarded");
	Check(HasRef(r.refs, 0x200000000ull, 1920ull * 1080ull * 16ull, false), "render target ref sized from ATTRIB2");
	Check(HasRef(r.refs, 0x212345600ull, 0, true), "user-data pair reported as a pointer candidate");
	Check(HasRef(r.refs, 0x240000000ull, 1200, false), "index buffer ref from DRAW_INDEX_2");
	Check(std::is_sorted(r.refs.begin(), r.refs.end()), "refs sorted");
	Check(r.render_targets.empty(), "a target with INFO.FORMAT 0 is not reported as bound");

	// With a format, the target is reported with its size and the draws that used it.
	std::vector<uint32_t> bound;
	Append(bound, IT_SET_CONTEXT_REG, {0x31Cu, 0xAu << 2u}, false); // CB_COLOR0_INFO.FORMAT = 10
	Append(bound, IT_DRAW_INDEX_2, {3u, 0x40000000u, 0x2u, 3u, 0u}, false);
	Append(bound, IT_DRAW_INDEX_2, {3u, 0x40000000u, 0x2u, 3u, 0u}, false);
	auto rb = t.Forward(bound);
	Check(rb.render_targets.size() == 1 && rb.render_targets[0].addr == 0x200000000ull &&
	          rb.render_targets[0].width == 1920 && rb.render_targets[0].height == 1080 &&
	          rb.render_targets[0].draws == 2,
	      "bound render target reported with dimensions and draw count");

	// A second DCB with no register change still reports the live render target (state carries over),
	// and only once per DCB.
	std::vector<uint32_t> again;
	Append(again, IT_DRAW_INDEX_2, {3u, 0x40000000u, 0x2u, 3u, 0u}, false);
	Append(again, IT_DRAW_INDEX_2, {3u, 0x40000000u, 0x2u, 3u, 0u}, false);
	auto r2 = t.Forward(again);
	size_t rt = 0;
	for (const auto& ref: r2.refs) {
		rt += ref.addr == 0x200000000ull && !ref.pointer ? 1u : 0u;
	}
	Check(rt == 1, "carried-over render target reported once");
}


// Native labels: a backend stand-in that answers every wait the same way.
class TestOracle: public LabelOracle {
public:
	bool GpuWritable(uint64_t addr) override { return writable && addr != unwritable; }
	Plan PlanWait(const WaitCond& wait) override {
		asked++;
		last = wait;
		return plan;
	}
	bool     writable   = true;
	uint64_t unwritable = 0;
	Plan     plan       = Plan::Split;
	uint32_t asked      = 0;
	WaitCond last;
};

constexpr uint64_t kTrackerVa = 0x400000fff410ull;
constexpr uint64_t kFenceVa   = 0x400000fff400ull;

// The barrier's RELEASE_MEM event (CACHE_FLUSH_AND_INV_TS, end of pipe, full GCR): the only form
// native labels use.
constexpr uint32_t kFlushEvent = 0x14u | (5u << 8u) | (1u << 12u) | (1u << 13u) | (1u << 14u) | (1u << 15u) | (1u << 20u) | (1u << 21u);
// The tracker's stores: bottom of pipe, GLM and GL2 written back, nothing invalidated.
constexpr uint32_t kTrackerEvent = 0x28u | (5u << 8u) | (1u << 12u) | (1u << 21u);
// A label release: the guest's event and cache actions plus GLM and GL2 write-back (LabelEventCntl),
// or the barrier's form.
bool IsLabelEvent(uint32_t event) {
	constexpr uint32_t wb = (1u << 12u) | (1u << 21u);
	return event == kFlushEvent || (event & wb) == wb;
}

// The tracker RELEASE_MEM a point's sequence value sits in.
bool IsTrackerPacket(const std::vector<uint32_t>& ib, uint32_t dw) {
	return dw >= 5 && dw + 2 < ib.size() && ib[dw - 5] == 0xc0064900u && ib[dw - 4] == kTrackerEvent && ib[dw - 3] == (1u << 29u) &&
	       ib[dw - 2] == static_cast<uint32_t>(kTrackerVa) && ib[dw - 1] == static_cast<uint32_t>(kTrackerVa >> 32u);
}

// A DMA_DATA without CP_SYNC gets a zero-byte DMA_DATA with CP_SYNC before the job ends (the IB's end, or with native
// labels before the segment's tracker release); one with CP_SYNC, none, and KYTY_NATIVE_GPU_CP_DMA_IDLE=0 none.
// SetDisplayCopies: a video-out buffer's plain copy is filled right before the buffer's flip.
void TestDisplayCopy() {
	constexpr uint64_t kCode   = 0x400003fed000ull;
	constexpr uint64_t kTable  = 0x400003fed100ull;
	constexpr uint64_t kLabel  = 0x7000001000ull;
	constexpr uint64_t kSource = 0x2100800000ull;
	constexpr uint64_t kPlain  = 0x2200000000ull;
	constexpr uint64_t kDcc    = 0x2107c01000ull;
	constexpr uint32_t kCtx    = 0x08000005u; // a flip's interrupt context: bit 27, the request's low byte
	static uint64_t    noted[2] = {};
	static uint32_t    words[2] = {};
	const auto copies = [](Pm4Forwarder::DisplayCopy* out, size_t max) -> size_t {
		Check(max >= 1, "room for the copies");
		Pm4Forwarder::DisplayCopy c;
		c.label     = kLabel;
		c.source    = kSource;
		c.size      = 32ull << 20u;
		c.meta_size = 160ull << 10u;
		c.plain     = kPlain;
		c.table     = kTable;
		c.width     = 3840;
		c.height    = 2160;
		out[0]      = c;
		return 1;
	};
	const auto dcc = [](uint64_t source, uint64_t at, uint32_t dcc6, uint32_t dcc7) {
		noted[0] = source;
		noted[1] = at;
		words[0] = dcc6;
		words[1] = dcc7;
	};
	const auto flip_source = [](uint32_t ctx) -> uint64_t { return ctx == kCtx ? kLabel : 0; };
	// libSceAgc's flip: a RELEASE_MEM into the buffer's label that raises the flip's interrupt context.
	auto flip = [&](std::vector<uint32_t>& buffer, uint64_t label, bool compute) {
		Append(buffer, 0x49u, {compute ? 0x0620062fu : 0x06200504u, 0x02010000u | (1u << 30u), static_cast<uint32_t>(label),
		                       static_cast<uint32_t>(label >> 32u), 1u, 0u, kCtx},
		       false);
	};
	auto user_data = [](const std::vector<Packet>& pkts) -> const Packet* {
		for (const auto& p: pkts) {
			if (p.op == IT_SET_SH_REG && p.body.size() == 5 && p.body[0] == 0x240u) {
				return &p;
			}
		}
		return nullptr;
	};
	{
		Pm4Forwarder t;
		TestOracle    o;
		t.SetNativeLabels(&o, kTrackerVa);
		t.SetFenceAddress(0x2000001000ull);
		t.SetDisplayCopies(kCode, copies, dcc, flip_source);
		std::vector<uint32_t> dcb;
		flip(dcb, kLabel, false);
		auto          r    = t.Forward(dcb);
		const auto    pkts = Decode(r.ib);
		const Packet* d    = FindFirst(pkts, IT_DISPATCH_DIRECT);
		const Packet* ud   = user_data(pkts);
		Check(r.ok && r.stats.display_copies == 1 && r.display_copies == std::vector<uint32_t>({kCtx}), "a flip of a copied buffer carries the pass");
		Check(d != nullptr && d->compute && d->body == std::vector<uint32_t>({480u, 270u, 1u, 0x45u}), "one group for every 8 x 8 texels");
		Check(ud != nullptr && ud->body == std::vector<uint32_t>({0x240u, static_cast<uint32_t>(kTable), static_cast<uint32_t>(kTable >> 32u), 0u, 0u}),
		      "the descriptors, and no DCC for a buffer the title has not drawn with it");
		Check(HasRef(r.refs, kPlain, 32ull << 20u, false) && HasRef(r.refs, kSource, 32ull << 20u, false), "both buffers are referenced");
		Check(ValidateNativeIb(r.ib, nullptr, NativeIbKind::Gfx), "it passes the gfx packet check");
	}
	{
		// The title draws the buffer with DCC: the pass reads it through that metadata.
		Pm4Forwarder t;
		TestOracle    o;
		t.SetNativeLabels(&o, kTrackerVa);
		t.SetFenceAddress(0x2000001000ull);
		t.SetDisplayCopies(kCode, copies, dcc, flip_source);
		std::vector<uint32_t> dcb;
		Append(dcb, IT_SET_CONTEXT_REG, {0x318u, static_cast<uint32_t>(kSource >> 8u)}, false);
		Append(dcb, IT_SET_CONTEXT_REG, {0x31Cu, 0x10008824u}, false); // 2_10_10_10, DCC_ENABLE
		Append(dcb, IT_SET_CONTEXT_REG, {0x31Eu, 0x00080208u}, false); // blocks of 256 and 64 bytes
		Append(dcb, IT_SET_CONTEXT_REG, {0x325u, static_cast<uint32_t>(kDcc >> 8u)}, false);
		Append(dcb, IT_SET_CONTEXT_REG, {0x3B8u, 0x4dc6c000u}, false); // DCC_PIPE_ALIGNED
		Append(dcb, IT_DRAW_INDEX_AUTO, {3u, 2u}, false);
		flip(dcb, 0x7000002000ull, false); // a label of the title's own: the context tells the buffer
		auto          r    = t.Forward(dcb);
		const auto    pkts = Decode(r.ib);
		const Packet* ud   = user_data(pkts);
		// MAX_UNCOMPRESSED 256, MAX_COMPRESSED 64, META_PIPE_ALIGNED, COMPRESSION_EN, ALPHA_IS_ON_MSB; the address.
		constexpr uint32_t kDcc6 = (2u << 15u) | (1u << 19u) | (1u << 21u) | (1u << 22u) | (0x10u << 24u);
		constexpr uint32_t kDcc7 = static_cast<uint32_t>(kDcc >> 16u);
		Check(r.ok && r.stats.display_copies == 1 && ud != nullptr, "a flip into a label of the title's own carries the pass too");
		Check(ud->body[3] == kDcc6 && ud->body[4] == kDcc7, "the source's DCC dwords follow the title's color target");
		Check(noted[0] == kSource && noted[1] == kDcc && words[0] == kDcc6 && words[1] == kDcc7, "and are told to the other forwarders");
		Check(HasRef(r.refs, kDcc, 160ull << 10u, false), "the metadata is referenced");
	}
	{
		Pm4Forwarder t;
		t.SetComputeRing(true);
		t.SetDisplayCopies(kCode, copies, dcc, flip_source);
		std::vector<uint32_t> acb;
		flip(acb, kLabel, true);
		auto       r    = t.Forward(acb);
		const auto pkts = Decode(r.ib);
		Check(r.ok && r.stats.display_copies == 1 && FindFirst(pkts, IT_DISPATCH_DIRECT) != nullptr, "a flip from a compute queue too");
		Check(Count(pkts, IT_EVENT_WRITE) == 0, "without the graphics flushes");
	}
	{
		Pm4Forwarder t;
		TestOracle    o;
		t.SetNativeLabels(&o, kTrackerVa);
		t.SetFenceAddress(0x2000001000ull);
		std::vector<uint32_t> dcb;
		flip(dcb, kLabel, false);
		auto r = t.Forward(dcb);
		Check(r.ok && r.stats.display_copies == 0 && FindFirst(Decode(r.ib), IT_DISPATCH_DIRECT) == nullptr, "no copies set: the flip as it was");
	}
}

void TestCpDmaIdle() {
	constexpr uint32_t kIdleControl = (1u << 31u) | (3u << 20u) | (3u << 29u);
	auto is_idle = [&](const Packet& p) { return p.op == 0x50u && p.body == std::vector<uint32_t>({kIdleControl, 0u, 0u, 0u, 0u, 0u}); };
	auto idles   = [&](const std::vector<Packet>& pkts) { return static_cast<uint32_t>(std::count_if(pkts.begin(), pkts.end(), is_idle)); };
	std::vector<uint32_t> plain;
	Append(plain, 0x50u, {0x0u, 0x1000u, 0x2u, 0x2000u, 0x2u, 256u}, false);
	Append(plain, IT_DISPATCH_DIRECT, {1u, 1u, 1u, 1u}, false);
	std::vector<uint32_t> synced;
	Append(synced, 0x50u, {1u << 31u, 0x1000u, 0x2u, 0x2000u, 0x2u, 256u}, false);
	{
		Pm4Forwarder t;
		auto          r    = t.Forward(plain);
		const auto    pkts = Decode(r.ib);
		Check(r.ok && r.stats.cp_dma_idle == 1 && idles(pkts) == 1,
		      "a DMA without CP_SYNC: the IB ends with the CP DMA idle wait");
		size_t at = 0;
		for (size_t i = 0; i < pkts.size(); i++) {
			at = is_idle(pkts[i]) ? i : at;
		}
		Check(FindFirst(pkts, IT_DISPATCH_DIRECT) < &pkts[at], "after the rest of the job");
		Check(ValidateNativeIb(r.ib, nullptr, NativeIbKind::Gfx), "it passes the gfx packet check");
		auto rs = t.Forward(synced);
		Check(rs.ok && rs.stats.cp_dma_idle == 0 && idles(Decode(rs.ib)) == 0, "a DMA with CP_SYNC needs none");
	}
	{
		Pm4Forwarder t;
		t.SetCpDmaIdle(false);
		auto r = t.Forward(plain);
		Check(r.ok && r.stats.cp_dma_idle == 0 && idles(Decode(r.ib)) == 0, "off: none");
	}
	{
		Pm4Forwarder t;
		t.SetComputeRing(true);
		std::vector<uint32_t> acb;
		Append(acb, 0x50u, {0x0u, 0x1000u, 0x2u, 0x2000u, 0x2u, 256u}, true);
		auto r = t.Forward(acb);
		Check(r.ok && r.stats.cp_dma_idle == 1 && ValidateNativeIb(r.ib, nullptr, NativeIbKind::Compute), "on a compute ring with the shader-type bit");
	}
	{
		Pm4Forwarder t;
		TestOracle    o;
		t.SetNativeLabels(&o, kTrackerVa);
		auto r = t.Forward(plain);
		Check(r.ok && r.segments.size() == 1 && r.stats.cp_dma_idle == 1, "native labels: one idle wait");
		const auto& s       = r.segments[0];
		uint32_t    idle_dw = 0;
		for (uint32_t dw = 0; dw + 7 <= r.ib.size(); dw++) {
			if (r.ib[dw] == Pkt3(0x50u, 6, false) && r.ib[dw + 1] == kIdleControl) {
				idle_dw = dw;
			}
		}
		Check(!s.points.empty() && idle_dw != 0 && idle_dw < s.points.back().dw && IsTrackerPacket(r.ib, s.points.back().dw),
		      "before the segment's tracker release");
	}
}

// A label release writing `value` at `addr`.
bool HasLabelRelease(const std::vector<Packet>& pkts, uint64_t addr, uint32_t value) {
	for (const auto& p: pkts) {
		if (p.op == 0x49u && IsLabelEvent(p.body[0]) && p.body[1] == (1u << 29u) && p.body[2] == static_cast<uint32_t>(addr) &&
		    p.body[3] == static_cast<uint32_t>(addr >> 32u) && p.body[4] == value) {
			return true;
		}
	}
	return false;
}

// RELEASE_MEM DATA_SEL 3: the GPU clock, data dwords zero.
bool HasGpuTimestamp(const std::vector<Packet>& pkts, uint64_t addr) {
	for (const auto& p: pkts) {
		if (p.op == 0x49u && p.body.size() >= 7 && p.body[0] == kFlushEvent && p.body[1] == (3u << 29u) &&
		    p.body[2] == static_cast<uint32_t>(addr) && p.body[3] == static_cast<uint32_t>(addr >> 32u) && p.body[4] == 0u &&
		    p.body[5] == 0u && p.body[6] == 0u) {
			return true;
		}
	}
	return false;
}

// Kyty's R_RELEASE_MEM marker around a hardware RELEASE_MEM body.
void AppendReleaseMarker(std::vector<uint32_t>& dcb, uint32_t data_sel, uint32_t int_sel, uint64_t dst, uint64_t value,
                         uint32_t ctx) {
	dcb.push_back((3u << 30u) | (6u << 16u) | (IT_NOP << 8u) | (0x18u << 2u));
	dcb.push_back(0x28u | (5u << 8u));
	dcb.push_back((data_sel << 29u) | (int_sel << 24u));
	dcb.push_back(static_cast<uint32_t>(dst));
	dcb.push_back(static_cast<uint32_t>(dst >> 32u));
	dcb.push_back(static_cast<uint32_t>(value));
	dcb.push_back(static_cast<uint32_t>(value >> 32u));
	dcb.push_back(ctx);
}

void AppendWait(std::vector<uint32_t>& dcb, uint64_t addr, uint32_t ref) {
	Append(dcb, 0x3Cu, {3u | (1u << 4u), static_cast<uint32_t>(addr), static_cast<uint32_t>(addr >> 32u), ref, 0xffffffffu, 4u},
	       false);
}

// A WRITE_DATA of a block of data is one write: a wait on a dword inside it that the block meets runs
// on the GPU (the write is ahead of it in the ring); one it does not meet is not; the segment keeps the
// block as touched, without the buffer's memory.
void TestLabelsWriteDataBlock() {
	alignas(8) static uint32_t mem[8] = {};
	const uint64_t             addr   = reinterpret_cast<uint64_t>(&mem[0]);
	for (uint32_t ref: {7u, 9u}) {
		std::vector<uint32_t> dcb;
		Append(dcb, IT_DISPATCH_DIRECT, {1u, 1u, 1u, 1u}, false);
		Append(dcb, IT_WRITE_DATA,
		       {5u << 8u, static_cast<uint32_t>(addr), static_cast<uint32_t>(addr >> 32u), 1u, 2u, 7u, 4u}, false);
		AppendWait(dcb, addr + 8u, ref);
		Append(dcb, IT_DISPATCH_DIRECT, {2u, 1u, 1u, 1u}, false);
		Pm4Forwarder t;
		TestOracle    o;
		o.plan = LabelOracle::Plan::Native;
		t.SetNativeLabels(&o, kTrackerVa);
		auto r = t.Forward(dcb);
		Check(r.ok && o.asked == 0, "the block decides the wait inside it, the backend is not asked");
		if (ref == 7u) {
			Check(r.stats.waits_native == 1, "a wait the block meets runs on the GPU");
		} else {
			Check(r.stats.waits_native == 0, "a wait the block does not meet stays off the GPU");
		}
		Check(r.stats.write_data_dw == 4, "four data dwords counted");
		const auto& w = r.segments[0].writes;
		Check(w.size() == 1 && w[0].addr == addr && w[0].span_dw == 4 && w[0].data == nullptr,
		      "one block write, kept without the buffer's memory");
		uint64_t v = 0;
		Check(w[0].Covers(addr + 8u, false, &v) == 2 && w[0].Covers(addr + 16u, false, &v) == 0,
		      "afterwards the block is touched but unknown, and ends where it ends");
	}
}

void TestDisplayDccRestore() {
	// A draw into a video-out buffer loses DCC; a later target with the same format that has no DCC
	// of its own keeps its INFO as the guest wrote it.
	Pm4Forwarder t;
	t.AddDisplayRange(0x200000000ull, 0x2000000ull);
	constexpr uint32_t kInfoDcc = 0x10008024u;
	constexpr uint32_t kInfo    = 0x00008024u;
	std::vector<uint32_t> dcb;
	Append(dcb, IT_SET_CONTEXT_REG, {0x318u, 0x02000000u}, false); // CB_COLOR0_BASE: the display buffer
	Append(dcb, IT_SET_CONTEXT_REG, {0x31cu, kInfoDcc}, false);
	Append(dcb, IT_SET_CONTEXT_REG, {0x08eu, 0xfu}, false);
	Append(dcb, IT_DRAW_INDEX_AUTO, {3u, 2u}, false);
	Append(dcb, IT_SET_CONTEXT_REG, {0x318u, 0x122f7a00u}, false); // another target, no DCC
	Append(dcb, IT_SET_CONTEXT_REG, {0x31cu, kInfo}, false);
	Append(dcb, IT_DRAW_INDEX_AUTO, {3u, 2u}, false);
	const auto r = t.Forward(dcb);
	// The INFO values sent after the display draw (the guest's own DCC write for the display target
	// passes through before it).
	std::vector<uint32_t> infos;
	bool                  drawn = false;
	for (const auto& p: Decode(r.ib)) {
		drawn = drawn || p.op == IT_DRAW_INDEX_AUTO;
		if (drawn && p.op == IT_SET_CONTEXT_REG && p.body.size() >= 2 && (p.body[0] & 0xffffu) == 0x31cu) {
			infos.push_back(p.body[1]);
		}
	}
	Check(r.ok && !infos.empty() && infos.back() == kInfo, "the second target's own INFO is kept without DCC");
	Check(std::find(infos.begin(), infos.end(), kInfoDcc) == infos.end(), "DCC is never turned on for it");
}

void TestSetPredication() {
	using Libs::Graphics::NativeGpu::ValidateNativeIb;
	Pm4Forwarder t;
	// The gfx10 form passes as it is; the older one (address low, flags with address bits 39:32) is
	// rewritten into it.
	std::vector<uint32_t> dcb;
	Append(dcb, 0x20u, {(2u << 16u) | (1u << 8u), 0x00345670u, 0x12u}, false);
	Append(dcb, 0x20u, {0x00345680u, (3u << 16u) | 0x12u}, false);
	const auto r = t.Forward(dcb);
	std::vector<const Packet*> preds;
	const auto                 pkts = Decode(r.ib);
	for (const auto& p: pkts) {
		if (p.op == 0x20u) {
			preds.push_back(&p);
		}
	}
	Check(r.ok && preds.size() == 2, "SET_PREDICATION forwarded");
	Check(preds[0]->body == std::vector<uint32_t>({(2u << 16u) | (1u << 8u), 0x00345670u, 0x12u}), "gfx10 form kept");
	Check(preds[1]->body == std::vector<uint32_t>({3u << 16u, 0x00345680u, 0x12u}), "older form rewritten");
	Check(ValidateNativeIb(r.ib), "it passes the gfx packet check");
	Pm4Forwarder c;
	c.SetComputeRing(true);
	std::vector<uint32_t> acb;
	Append(acb, 0x20u, {2u << 16u, 0x1000u, 0u}, true);
	Check(!c.Forward(acb).ok, "not on a compute ring");
}

void TestLabelsWriteData() {
	Pm4Forwarder t;
	TestOracle    o;
	t.SetNativeLabels(&o, kTrackerVa);
	std::vector<uint32_t> dcb;
	Append(dcb, IT_DISPATCH_DIRECT, {1u, 1u, 1u, 1u}, false);
	Append(dcb, IT_WRITE_DATA, {5u << 8u, 0x02000100u, 0x2u, 7u}, false);
	auto r = t.Forward(dcb);
	Check(r.ok && r.segments.size() == 1 && !r.segments[0].held, "one segment, not held");
	const auto  pkts = Decode(r.ib);
	const auto* wd   = FindFirst(pkts, IT_WRITE_DATA);
	Check(wd != nullptr && wd->body.size() == 4 && wd->body[1] == 0x02000100u && wd->body[3] == 7u &&
	          (wd->body[0] & (1u << 20u)) != 0,
	      "the label WRITE_DATA runs on the GPU as the guest's WRITE_DATA, in order, write confirmed");
	const auto& s = r.segments[0];
	Check(s.points.size() == 2 && s.points[0].kind == TrackerPoint::Kind::Wake && s.points[0].addr == 0x202000100ull &&
	          s.points[0].data.empty() && s.points[1].kind == TrackerPoint::Kind::End && s.points[0].dw == s.points[1].dw &&
	          IsTrackerPacket(r.ib, s.points[0].dw),
	      "the GPU label only wakes its sleepers at the segment's tracker point; the CPU stores nothing");
	Check(s.writes.size() == 1 && s.writes[0].addr == 0x202000100ull && s.writes[0].value == 7u && s.writes[0].gpu,
	      "the write is reported as a GPU label write");
	Check(s.begin == 0 && s.end == r.ib.size() && IbAligned(r.ib), "the segment spans the aligned IB");
	Check(r.stats.labels_native == 1 && r.stats.labels_cpu == 0 && r.cpu_tail.empty(),
	      "native label counted, nothing left for Kyty or the tracker");

	// A long WRITE_DATA (a dispatch's constants) stays one in-order GPU write, and on a compute ring
	// it is a compute packet on the micro engine.
	{
		Pm4Forwarder tc;
		TestOracle    oc;
		tc.SetNativeLabels(&oc, kTrackerVa);
		tc.SetComputeRing(true);
		std::vector<uint32_t> body = {(5u << 8u) | (1u << 30u), 0x02000400u, 0x2u};
		for (uint32_t i = 0; i < 40; i++) {
			body.push_back(i);
		}
		std::vector<uint32_t> acb;
		Append(acb, IT_WRITE_DATA, body, true);
		Append(acb, IT_DISPATCH_DIRECT, {1u, 1u, 1u, 1u}, true);
		const auto rl    = tc.Forward(acb);
		const auto pl    = Decode(rl.ib);
		const auto* lw   = FindFirst(pl, IT_WRITE_DATA);
		const auto* disp = FindFirst(pl, IT_DISPATCH_DIRECT);
		Check(rl.ok && lw != nullptr && lw->compute && lw->body.size() == 43 && lw->body[42] == 39u && lw->body[0] == body[0] &&
		          disp != nullptr && lw < disp,
		      "a 40-dword WRITE_DATA on a compute ring is one WRITE_DATA ahead of the dispatch, ENGINE_SEL and WR_CONFIRM as written");
		uint32_t bad = 0;
		Check(ValidateNativeIb(rl.ib, &bad, NativeIbKind::Compute), "and passes the compute-ring check");
		// DST_SEL 1 has no MEC handler (stock or the PS5's): refused on a compute ring, as written on the gfx ring.
		std::vector<uint32_t> sel1;
		Append(sel1, IT_WRITE_DATA, {(1u << 8u) | (1u << 20u), 0x02000400u, 0x2u, 5u}, true);
		tc.SetAudit(true);
		const auto rs = tc.Forward(sel1);
		tc.SetAudit(false);
		Check(!rs.ok && rs.refusals.size() == 1 && rs.refusals[0].why == Libs::Graphics::NativeGpu::RefuseWhy::WriteDataOnMec,
		      "a WRITE_DATA with DST_SEL 1 on a compute ring is refused");
		const std::vector<uint32_t> sel1_ib = {Pkt3(IT_WRITE_DATA, 4, true), (1u << 8u) | (1u << 20u), 0x02000400u, 0x2u, 5u};
		Check(!ValidateNativeIb(sel1_ib, &bad, NativeIbKind::Compute), "and the compute-ring check refuses it");
		Pm4Forwarder tg;
		TestOracle    og;
		tg.SetNativeLabels(&og, kTrackerVa);
		std::vector<uint32_t> sel1_gfx;
		Append(sel1_gfx, IT_WRITE_DATA, {(1u << 8u) | (1u << 20u), 0x02000400u, 0x2u, 5u}, false);
		Check(tg.Forward(sel1_gfx).ok, "the gfx ring takes DST_SEL 1");
	}

	// Memory the GPU cannot write: the tracker writes it.
	o.unwritable = 0x202000200ull;
	std::vector<uint32_t> cpu;
	Append(cpu, IT_WRITE_DATA, {5u << 8u, 0x02000200u, 0x2u, 9u}, false);
	auto rc = t.Forward(cpu);
	Check(FindFirst(Decode(rc.ib), IT_WRITE_DATA) == nullptr, "an unwritable label is not written by the GPU");
	const auto& sc = rc.segments[0];
	Check(sc.points.size() == 2 && sc.points[0].kind == TrackerPoint::Kind::CpuWrite && sc.points[0].addr == 0x202000200ull &&
	          sc.points[0].data.size() == 1 && sc.points[0].data[0] == 9u && IsTrackerPacket(rc.ib, sc.points[0].dw) &&
	          sc.points[1].dw == sc.points[0].dw,
	      "the tracker writes it at its point, which the end shares");
	Check(sc.writes.size() == 1 && !sc.writes[0].gpu, "reported as a CPU write");
}

// libSceAgc's own RELEASE_MEM (agc.cpp writes the hardware packet), as titles send it: CACHE_FLUSH_AND_INV_TS
// at end of pipe, cache policy 3, data to memory (DST_SEL 0; `dst_sel` 1 is the PS5 library's L2).
void AppendGuestRelease(std::vector<uint32_t>& dcb, uint32_t data_sel, uint32_t int_sel, uint64_t dst, uint64_t value,
                        uint32_t dst_sel = 0, uint32_t event = 0x06000514u, uint32_t ctx = 0) {
	Append(dcb, 0x49u,
	       {event, (dst_sel << 16u) | (int_sel << 24u) | (data_sel << 29u), static_cast<uint32_t>(dst), static_cast<uint32_t>(dst >> 32u),
	        static_cast<uint32_t>(value), static_cast<uint32_t>(value >> 32u), ctx},
	       false);
}

// KYTY_NATIVE_GPU_EOS_NODATA (default `data`): a CS_DONE or PS_DONE release (EVENT_INDEX 6) that writes no data, which
// timed out on the BC-250's gfx ring by itself, keeps its event and cache actions and gets a 32-bit store into the
// scratch dword; with data, on MEC, and other events no-data releases stay as written.
void TestEndOfShaderNoData() {
	namespace ng = Libs::Graphics::NativeGpu;
	Pm4Forwarder t;
	TestOracle    o;
	t.SetNativeLabels(&o, kTrackerVa);
	const uint32_t cs_done = 0x2fu | (6u << 8u) | (1u << 12u) | (1u << 25u); // GLM_WB, CACHE_POLICY 1
	std::vector<uint32_t> dcb;
	AppendGuestRelease(dcb, 0, 0, 0, 0, 1, cs_done);
	AppendGuestRelease(dcb, 0, 0, 0, 0, 0, 0x30u | (6u << 8u)); // PS_DONE
	auto r = t.Forward(dcb);
	Check(r.ok && r.stats.eos_nodata_fixed == 2, "data-less CS_DONE/PS_DONE on gfx fixed");
	const auto pkts = Decode(r.ib);
	uint32_t   fixed = 0;
	for (const auto& p: pkts) {
		if (p.op == 0x49u && (p.body[0] == cs_done || p.body[0] == (0x30u | (6u << 8u)))) {
			const uint64_t dst = p.body[2] | (static_cast<uint64_t>(p.body[3]) << 32u);
			Check(((p.body[1] >> 29u) & 7u) == 1u && ((p.body[1] >> 16u) & 3u) == 0u && dst == kTrackerVa + 8 && p.body[4] == 0u,
			      "the title's event with a 32-bit store of 0 into the scratch dword");
			fixed++;
		}
	}
	Check(fixed == 2, "both events kept as the title wrote them");
	ng::SetNativeIbValidation(false);
	const bool blacklist = ng::ValidateNativeIb(r.ib, nullptr, NativeIbKind::Gfx);
	ng::SetNativeIbValidation(true);
	Check(blacklist && ng::ValidateNativeIb(r.ib, nullptr, NativeIbKind::Gfx), "both packet checks take the fixed form");

	// With data, the release goes as written (no fix); other events without data too.
	std::vector<uint32_t> with_data;
	AppendGuestRelease(with_data, 1, 0, 0x202000300ull, 5, 0, 0x2fu | (6u << 8u));
	AppendGuestRelease(with_data, 0, 0, 0, 0, 0, 0x28u | (5u << 8u));
	auto rd = t.Forward(with_data);
	Check(rd.ok && rd.stats.eos_nodata_fixed == 0, "CS_DONE with data and BOTTOM_OF_PIPE_TS without are not touched");

	// MEC completes them without data (titles' ACBs): as written there.
	Pm4Forwarder c;
	TestOracle    oc;
	c.SetNativeLabels(&oc, kTrackerVa);
	c.SetComputeQueue(true);
	c.SetComputeRing(true);
	std::vector<uint32_t> acb;
	AppendGuestRelease(acb, 0, 0, 0, 0, 0, 0x2fu | (6u << 8u));
	auto rc = c.Forward(acb);
	Check(rc.ok && rc.stats.eos_nodata_fixed == 0, "data-less CS_DONE on MEC as written");
}

void TestLabelsAsWritten() {
	Pm4Forwarder t;
	TestOracle    o;
	t.SetNativeLabels(&o, kTrackerVa);
	std::vector<uint32_t> dcb;
	AppendGuestRelease(dcb, 1, 0, 0x202000300ull, 5);
	AppendGuestRelease(dcb, 2, 0, 0x202000308ull, 0x0000000900000008ull);
	AppendGuestRelease(dcb, 3, 0, 0x202000310ull, 0);
	AppendGuestRelease(dcb, 0, 0, 0, 0);
	auto r = t.Forward(dcb);
	Check(r.ok && r.stats.changed_ops[0x49] == 2 && r.stats.ops[0x49] == 4,
	      "labels without an interrupt go as the title wrote them (32-bit, 64-bit, clock, cache only), the data labels with "
	      "GLM and GL2 write-back added");
	const auto pkts = Decode(r.ib);
	Check(!HasLabelRelease(pkts, 0x20200030cull, 9u), "the 64-bit label is not split into halves");
	{
		namespace ng = Libs::Graphics::NativeGpu;
		ng::SetNativeIbValidation(false);
		const bool blacklist = ng::ValidateNativeIb(r.ib, nullptr, NativeIbKind::Gfx);
		ng::SetNativeIbValidation(true);
		Check(blacklist && ng::ValidateNativeIb(r.ib, nullptr, NativeIbKind::Gfx), "both packet checks take the title's forms");
	}

	// Data to L2 (libSceAgc's labels): the CPU sees them as long as the release's cache policy is not LRU, as on
	// the PS5, so they go as written too.
	std::vector<uint32_t> l2;
	AppendGuestRelease(l2, 1, 0, 0x202000300ull, 5, 1);
	auto rl = t.Forward(l2);
	const auto  pls = Decode(rl.ib);
	const auto* pl = FindFirst(pls, 0x49u);
	Check(pl != nullptr && ((pl->body[1] >> 16u) & 3u) == 1u && pl->body[0] == (0x06000514u | (1u << 12u) | (1u << 21u)),
	      "a label sent to L2 goes as written, write-backs added (the PS5's shared memory is coherent, NC here is not)");

	// GL2_WB without GLM_WB: as written too, as on the PS5.
	std::vector<uint32_t> wb;
	AppendGuestRelease(wb, 0, 0, 0, 0, 0, 0x00200528u);
	auto        rw = t.Forward(wb);
	const auto  pws = Decode(rw.ib);
	const auto* pw = FindFirst(pws, 0x49u);
	Check(rw.stats.changed_ops[0x49] == 0 && pw != nullptr && pw->body[0] == 0x00200528u, "a GL2 write-back without GLM_WB as written");

	// An interrupt stays the tracker's; the label goes as written without it.
	std::vector<uint32_t> irq;
	AppendGuestRelease(irq, 1, 2, 0x202000300ull, 5, 1);
	auto        ri = t.Forward(irq);
	const auto  pis = Decode(ri.ib);
	const auto* pi = FindFirst(pis, 0x49u);
	Check(ri.stats.changed_ops[0x49] == 1 && ri.stats.interrupts == 1 && pi != nullptr && ((pi->body[1] >> 24u) & 7u) == 0u &&
	          ((pi->body[1] >> 16u) & 3u) == 1u && pi->body[4] == 5u,
	      "a release with an interrupt: the label as written, the interrupt the tracker's");

	// INT_SEL 1 ("interrupt only"): the CP writes no data with it, so the title's CACHE_FLUSH_AND_INV_TS goes as written
	// without data or interrupt, and the tracker raises the interrupt.
	std::vector<uint32_t> only;
	AppendGuestRelease(only, 1, 1, 0x202000300ull, 5, 1, 0x06000514u, 0x77u);
	auto        ro  = t.Forward(only);
	const auto  pos = Decode(ro.ib);
	const auto* po  = FindFirst(pos, 0x49u);
	Check(ro.ok && ro.stats.interrupts == 1 && po != nullptr && po->body[0] == 0x06000514u && po->body[1] == (1u << 16u) &&
	          po->body[6] == 0u,
	      "an interrupt-only release: its event as written, no data, the interrupt the tracker's");
}

// With the EOP log, the GPU raises a title's interrupts that carry a context id where they run.
void TestGuestInterruptsOnGpu() {
	Pm4Forwarder t;
	TestOracle    o;
	t.SetNativeLabels(&o, kTrackerVa);
	t.SetGuestInterruptsOnGpu(true);
	std::vector<uint32_t> dcb;
	AppendGuestRelease(dcb, 0, 1, 0, 0, 1, 0x06000514u, 0xabcdu);         // the interrupt alone, ctx 0xabcd
	AppendGuestRelease(dcb, 1, 2, 0x202000300ull, 5, 1, 0x06000514u, 0xa); // a label, then the interrupt
	AppendGuestRelease(dcb, 2, 2, 0x202000308ull, 7, 1);                   // ctx 0: the tracker's
	auto r = t.Forward(dcb);
	Check(r.ok && r.stats.interrupts_gpu == 2 && r.stats.interrupts == 1, "context ids 0xabcd and 0xa on the GPU, ctx 0 on the tracker");
	const auto pkts  = Decode(r.ib);
	size_t     alone = pkts.size(), after = pkts.size(), label = pkts.size();
	for (size_t i = 0; i < pkts.size(); i++) {
		const auto& b = pkts[i].body;
		if (pkts[i].op != 0x49u) {
			continue;
		}
		alone = b[6] == 0xabcdu ? i : alone;
		after = b[6] == 0xau ? i : after;
		label = b[2] == 0x02000300u && b[4] == 5u ? i : label;
	}
	Check(alone < pkts.size() && ((pkts[alone].body[1] >> 24u) & 7u) == 1u && (pkts[alone].body[1] >> 29u) == 0u,
	      "the interrupt alone goes as the title wrote it");
	Check(after < pkts.size() && ((pkts[after].body[1] >> 24u) & 7u) == 2u &&
	          pkts[after].body[2] == static_cast<uint32_t>(kTrackerVa + 8) && label < after,
	      "after a label the interrupt follows it, into the scratch dword");
	Check(ValidateNativeIb(r.ib, nullptr, NativeIbKind::Gfx), "and the packet check takes both");
	const auto& pts = r.segments[0].points;
	Check(std::count_if(pts.begin(), pts.end(), [](const TrackerPoint& p) { return p.kind == TrackerPoint::Kind::Interrupt; }) == 1,
	      "one tracker interrupt point");

	// SetGuestInterruptsCtx0 (bc250_gfx_eop_events=2): context id 0 is raised by the GPU too.
	Pm4Forwarder t0;
	t0.SetNativeLabels(&o, kTrackerVa);
	t0.SetGuestInterruptsOnGpu(true);
	t0.SetGuestInterruptsCtx0(true);
	auto r0 = t0.Forward(dcb);
	Check(r0.ok && r0.stats.interrupts_gpu == 3 && r0.stats.interrupts == 0, "context id 0 on the GPU as well");
	Check(ValidateNativeIb(r0.ib, nullptr, NativeIbKind::Gfx), "the packet check takes it");

	// A compute queue with a KFD queue of its own: the interrupt alone goes in our form, with the title's plain header
	// (MEC runs a plain RELEASE_MEM, as amdgpu's compute fences).
	Pm4Forwarder acb;
	acb.SetNativeLabels(&o, kTrackerVa);
	acb.SetComputeQueue(true);
	acb.SetComputeRing(true);
	acb.SetGuestInterruptsOnGpu(true);
	std::vector<uint32_t> acb_buf;
	AppendGuestRelease(acb_buf, 0, 1, 0, 0, 1, 0x06000514u, 0xau);
	auto       ra   = acb.Forward(acb_buf);
	const auto apkt = Decode(ra.ib);
	const auto air  = std::find_if(apkt.begin(), apkt.end(), [](const Packet& p) { return p.op == 0x49u && p.body[6] == 0xau; });
	Check(ra.ok && ra.stats.interrupts_gpu == 1 && ra.stats.interrupts == 0 && air != apkt.end() && !air->compute &&
	          ((air->body[1] >> 24u) & 7u) == 2u,
	      "an ACB's interrupt is raised by the GPU in our form");
	Check(ValidateNativeIb(ra.ib, nullptr, NativeIbKind::Compute), "which the compute packet check takes");

	// Off by default.
	Pm4Forwarder plain;
	plain.SetNativeLabels(&o, kTrackerVa);
	auto rp = plain.Forward(dcb);
	Check(rp.stats.interrupts_gpu == 0 && rp.stats.interrupts == 3, "without it every interrupt is the tracker's");
}

void TestLabelsReleaseMem() {
	Pm4Forwarder t;
	TestOracle    o;
	t.SetNativeLabels(&o, kTrackerVa);
	std::vector<uint32_t> dcb;
	AppendReleaseMarker(dcb, 1, 2, 0x202000300ull, 5, 0x1234);
	AppendReleaseMarker(dcb, 2, 1, 0x202000308ull, 6, 0x55); // gfx INT_SEL 1: Kyty writes no data
	auto r = t.Forward(dcb);
	Check(r.ok && r.segments.size() == 1, "release markers forwarded");
	std::vector<const Packet*> rels;
	const auto pkts = Decode(r.ib);
	for (const auto& p: pkts) {
		if (p.op == 0x49u && p.body[2] != static_cast<uint32_t>(kTrackerVa)) {
			rels.push_back(&p);
		}
	}
	Check(rels.size() == 1 && HasLabelRelease(pkts, 0x202000300ull, 5u),
	      "the first writes its 32-bit label in the barrier's form; INT_SEL 1 on the graphics queue writes nothing");
	const auto& pts = r.segments[0].points;
	Check(pts.size() == 4 && pts[0].kind == TrackerPoint::Kind::Wake && pts[0].addr == 0x202000300ull && pts[0].data.empty() &&
	          pts[1].kind == TrackerPoint::Kind::Interrupt && pts[1].ctx == 0x1234 &&
	          pts[2].kind == TrackerPoint::Kind::Interrupt && pts[2].ctx == 0x55 && pts[3].kind == TrackerPoint::Kind::End,
	      "the 32-bit label's sleepers are woken (no CPU store), then each interrupt, then the end");
	Check(pts[1].dw == pts[0].dw && pts[2].dw == pts[0].dw && pts[3].dw == pts[0].dw,
	      "points with nothing between them share one packet");

	// A 64-bit label: two 32-bit releases, the high dword first.
	std::vector<uint32_t> wide;
	AppendReleaseMarker(wide, 2, 0, 0x202000320ull, 0x0000000900000008ull, 0);
	auto       rw    = t.Forward(wide);
	const auto wpkts = Decode(rw.ib);
	Check(HasLabelRelease(wpkts, 0x202000324ull, 9u) && HasLabelRelease(wpkts, 0x202000320ull, 8u), "64-bit label as two halves");
	const auto& wpts = rw.segments[0].points;
	Check(wpts.size() == 2 && wpts[0].kind == TrackerPoint::Kind::Wake && wpts[0].addr == 0x202000320ull &&
	          wpts[1].kind == TrackerPoint::Kind::End,
	      "the 64-bit label is the GPU's alone; the tracker only wakes it");
	Check(r.stats.interrupts == 2 && r.stats.labels_native == 1 && r.stats.labels_cpu == 0 && rw.stats.labels_cpu == 0, "stats");

	// A timestamp the GPU can reach is a DATA_SEL 3 release, not a tracker write. The interrupt
	// after it still shares the segment's one tracker packet with the end.
	std::vector<uint32_t> ts;
	AppendReleaseMarker(ts, 3, 0, 0x202000310ull, 0, 0);
	Append(ts, IT_DISPATCH_DIRECT, {1u, 1u, 1u, 1u}, false);
	AppendReleaseMarker(ts, 1, 2, 0x202000318ull, 1, 7);
	auto        rt  = t.Forward(ts);
	const auto& tsp = rt.segments[0].points;
	const auto  tpk = Decode(rt.ib);
	Check(rt.ok && rt.stats.timestamps_native == 1 && rt.stats.timestamps == 0 && HasGpuTimestamp(tpk, 0x202000310ull),
	      "a reachable timestamp is a GPU clock release");
	Check(tsp.size() == 3 && tsp[0].kind == TrackerPoint::Kind::Wake && tsp[0].addr == 0x202000318ull &&
	          tsp[1].kind == TrackerPoint::Kind::Interrupt && tsp[1].ctx == 7 && tsp[2].kind == TrackerPoint::Kind::End &&
	          tsp[0].dw == tsp[2].dw,
	      "the label's wake and the interrupt share the segment's one tracker packet with the end");
	Check(HasRef(rt.refs, 0x202000310ull, 8, false), "the timestamp address is made resident");
}

void TestLabelsLocalWait() {
	Pm4Forwarder t;
	TestOracle    o;
	t.SetNativeLabels(&o, kTrackerVa);
	t.SetFenceAddress(kFenceVa);
	static uint32_t label = 3; // stale, the guest waits for 1
	const uint64_t  addr  = reinterpret_cast<uint64_t>(&label);
	std::vector<uint32_t> dcb;
	Append(dcb, IT_DISPATCH_DIRECT, {1u, 1u, 1u, 1u}, false);
	AppendReleaseMarker(dcb, 1, 0, addr, 1, 0);
	AppendWait(dcb, addr, 1);
	Append(dcb, IT_DISPATCH_DIRECT, {1u, 1u, 1u, 1u}, false);
	auto r = t.Forward(dcb);
	Check(r.ok && r.segments.size() == 1 && o.asked == 0, "a wait on a label written earlier in the buffer is decided locally");
	const auto    pkts = Decode(r.ib);
	const Packet* wait = FindFirst(pkts, 0x3Cu);
	Check(wait != nullptr && wait->body[1] == static_cast<uint32_t>(addr) && r.stats.waits_native == 1 && r.stats.wait_barriers == 0,
	      "and passes through natively");
	Check(HasRef(r.refs, addr, 4, false), "the GPU label is a residency reference, so its block is promoted");

	// The same wait with the label reset to 0 after the release: nobody satisfies it, so the IB is cut.
	std::vector<uint32_t> reset;
	Append(reset, IT_DISPATCH_DIRECT, {1u, 1u, 1u, 1u}, false);
	AppendReleaseMarker(reset, 1, 0, addr, 1, 0);
	Append(reset, IT_WRITE_DATA, {5u << 8u, static_cast<uint32_t>(addr), static_cast<uint32_t>(addr >> 32u), 0u}, false);
	AppendWait(reset, addr, 1);
	auto rr = t.Forward(reset);
	Check(rr.segments.size() == 2 && rr.segments[1].held && o.asked == 0, "a write that does not satisfy the wait cuts the IB");
}

void TestLabelsSplit() {
	Pm4Forwarder t;
	TestOracle    o;
	t.SetNativeLabels(&o, kTrackerVa);
	t.SetFenceAddress(kFenceVa);
	static uint32_t label = 0;
	const uint64_t  addr  = reinterpret_cast<uint64_t>(&label);
	std::vector<uint32_t> dcb;
	Append(dcb, IT_SET_SH_REG, {0x240u, 0x11u}, true);
	Append(dcb, IT_DISPATCH_DIRECT, {1u, 1u, 1u, 1u}, false);
	Append(dcb, IT_SET_SH_REG, {0x240u, 0x22u}, true);
	AppendWait(dcb, addr, 1);
	Append(dcb, IT_DISPATCH_DIRECT, {2u, 1u, 1u, 1u}, false);
	auto r = t.Forward(dcb);
	Check(r.ok && r.segments.size() == 2 && o.asked == 1 && o.last.addr == addr && o.last.ref == 1u, "the oracle cuts the IB");
	const Pm4Segment& a = r.segments[0];
	const Pm4Segment& b = r.segments[1];
	Check(!a.held && b.held && a.end == b.begin && b.end == r.ib.size() && (b.begin & 7u) == 0, "two aligned segments");
	Check(a.points.size() == 1 && a.points[0].kind == TrackerPoint::Kind::End && b.points.size() == 1 &&
	          b.points[0].kind == TrackerPoint::Kind::End && IsTrackerPacket(r.ib, a.points[0].dw) &&
	          IsTrackerPacket(r.ib, b.points[0].dw) && a.points[0].dw < a.end && b.points[0].dw >= b.begin,
	      "each segment ends with its own tracker point");
	std::vector<uint32_t> second(r.ib.begin() + b.begin, r.ib.begin() + b.end);
	const auto            pkts = Decode(second);
	CheckPreambleHead(pkts);
	bool user_data = false;
	for (const auto& p: pkts) {
		user_data = user_data || (p.op == IT_SET_SH_REG && p.body[0] == 0x240u && p.body[1] == 0x22u);
	}
	Check(user_data, "the second segment's preamble holds the state at the cut");
	Check(b.barrier_len == 15 && ((r.ib[b.barrier_dw] >> 8u) & 0xffu) == 0x49u, "the barrier block comes first");
	Check(b.wait_len == 7 && b.wait_dw == b.barrier_dw + b.barrier_len && ((r.ib[b.wait_dw] >> 8u) & 0xffu) == 0x3Cu &&
	          r.ib[b.wait_dw + 2] == static_cast<uint32_t>(addr),
	      "then the guest wait");
	Check(Count(Decode(std::vector<uint32_t>(r.ib.begin() + b.wait_dw + b.wait_len, r.ib.begin() + b.end)), IT_DISPATCH_DIRECT) == 1,
	      "and the rest of the buffer");

	// NopOut turns either one into filler NOPs.
	Libs::Graphics::NativeGpu::NopOut(r.ib, b.barrier_dw, b.barrier_len);
	bool filler = true;
	for (uint32_t i = 0; i < b.barrier_len; i++) {
		filler = filler && r.ib[b.barrier_dw + i] == 0xffff1000u;
	}
	Check(filler, "fillers in place of the barrier");

	// A wait before any work: the empty first segment is left out.
	std::vector<uint32_t> first;
	Append(first, IT_SET_SH_REG, {0x240u, 0x33u}, true);
	AppendWait(first, addr, 1);
	Append(first, IT_DISPATCH_DIRECT, {1u, 1u, 1u, 1u}, false);
	auto rf = t.Forward(first);
	Check(rf.segments.size() == 1 && rf.segments[0].held && rf.segments[0].begin == 0, "a buffer that starts with the wait is held whole");

	// Met: a barrier, as without native labels.
	o.plan = LabelOracle::Plan::Met;
	auto rm = t.Forward(first);
	Check(rm.segments.size() == 1 && !rm.segments[0].held && rm.stats.wait_barriers == 1, "a met wait is a barrier");
	// Native: passed through.
	o.plan  = LabelOracle::Plan::Native;
	auto rn = t.Forward(first);
	Check(rn.segments.size() == 1 && rn.stats.waits_native == 1 && rn.stats.wait_barriers == 0, "a native wait passes through");
	t.SetNativeWaits(false);
	auto rb = t.Forward(first);
	Check(rb.stats.waits_native == 0 && rb.stats.wait_barriers == 1, "KYTY_NATIVE_GPU_NATIVE_WAITS=0: a barrier instead");
}

void TestLabelsCpuTail() {
	Pm4Forwarder t;
	TestOracle    o;
	t.SetNativeLabels(&o, kTrackerVa);
	std::vector<uint32_t> dcb;
	Append(dcb, IT_NOP, {0u, 1u, 2u, 3u, 4u}, false, R_FLIP);
	Append(dcb, IT_NOP, {0x68750778u, 0x02000400u, 0x2u, 1u}, false);
	Append(dcb, IT_NOP, {0x68750004u}, false); // a user-data marker: Kyty's own state, not needed
	auto r = t.Forward(dcb);
	Check(r.ok && r.cpu_tail.size() == 6 + 5 && r.cpu_tail[0] == dcb[0] && r.cpu_tail[6] == dcb[6],
	      "flips are copied for Kyty's command processor");
	Check(r.segments.size() == 1 && r.segments[0].writes.size() == 1 && !r.segments[0].writes[0].gpu &&
	          r.segments[0].writes[0].addr == 0x202000400ull,
	      "the flip's label is a CPU write");

	// SetFlipsAtEop: AgcDcbSetFlip's flip is a tracker point; the flip with a label stays Kyty's.
	Pm4Forwarder e;
	e.SetNativeLabels(&o, kTrackerVa);
	e.SetFlipsAtEop(true);
	auto re = e.Forward(dcb);
	Check(re.ok && re.cpu_tail.size() == 5 && re.cpu_tail[0] == dcb[6], "the plain flip leaves the continuation");
	const auto& pts  = re.segments[0].points;
	const auto  flip = std::find_if(pts.begin(), pts.end(), [](const TrackerPoint& p) { return p.kind == TrackerPoint::Kind::Flip; });
	Check(flip != pts.end() && flip->data == std::vector<uint32_t>({0u, 1u, 2u, 3u, 4u}), "and is a flip point with its five dwords");
}

// The bodies of the padding NOPs of libSceAgc's SetFlip and WaitUntilSafeForRendering are not written: whatever the
// title's memory held there before.
constexpr uint32_t kStale = 0xdeadbeefu;

// libSceAgc's marker (agc.cpp): SET_UCONFIG 0x342 with the value, a payload's first dword in 0x343 and the rest in a
// WRITE_DATA to SQ_THREAD_TRACE_USERDATA_3 (0xc343). Header bit 2 is set in a DCB, clear in an ACB. In an ACB the
// builders now write each of these packets as a NOP of its size and body (SafeForms::StandInForTag); with
// g_acb_tags_as_written the ACB form is the packets themselves, as a title's own copy may have them.
bool g_acb_tags_as_written = false;

void AppendAgcMarker(std::vector<uint32_t>& cb, bool acb, uint32_t value, const std::vector<uint32_t>& payload) {
	const uint32_t r        = acb ? 0u : 4u;
	const bool     stand_in = acb && !g_acb_tags_as_written;
	auto           header   = [&](uint32_t h) { return stand_in ? (0xc0001000u | (h & 0x3fff0000u)) : h | r; };
	if (payload.empty()) {
		cb.insert(cb.end(), {header(0xc0017900u), 0x342u, value});
		return;
	}
	cb.insert(cb.end(), {header(0xc0027900u), 0x342u, value, payload[0]});
	if (payload.size() > 1) {
		const auto rem = static_cast<uint32_t>(payload.size() - 1);
		cb.insert(cb.end(), {header(0xc0003700u | ((rem + 2u) << 16u)), 0x06010000u, 0x0000c343u, 0u});
		cb.insert(cb.end(), payload.begin() + 1, payload.end());
	}
}

// AgcDcbSetFlip / AgcAcbSetFlip in libSceAgc's form, 64 dwords: the marker with its 12-byte payload, the RELEASE_MEM
// that writes 1 into the display buffer's label (none for a negative index) and raises the interrupt with the context id
// sceVideoOutSubmitEopFlip gave, and the padding NOP, its body unwritten.
void AppendLibFlip(std::vector<uint32_t>& cb, bool acb, uint32_t /*handle*/, int idx, uint32_t mode, uint64_t arg, uint64_t label,
                    uint32_t ctx) {
	const size_t   start = cb.size();
	const auto     index = static_cast<uint32_t>(idx);
	const bool     has   = idx >= 0;
	const uint64_t l     = has ? label : 0u;
	// The context's bits 8..13 are 0 (Kyty's VideoOut), so libSceAgc's p and t are 0.
	AppendAgcMarker(cb, acb, 0xc7010000u | ((mode & 0xfu) << 8u) | ((index & 0x1fu) << 3u),
	                {0u, static_cast<uint32_t>(arg), static_cast<uint32_t>(arg >> 32u)});
	cb.insert(cb.end(), {0xc0064900u, acb ? 0x0620062fu : 0x06200504u, 0x02010000u | (has ? 1u << 30u : 0u), static_cast<uint32_t>(l) & ~3u,
	                     static_cast<uint32_t>(l >> 32u), has ? 1u : 0u, 0u, ctx & 0x0fffffffu});
	cb.push_back(0xc02c1000u);
	cb.resize(cb.size() + 45u, kStale);
	Check(cb.size() - start == 64, "test SetFlip is 64 dwords");
}

// AgcDcbWaitUntilSafeForRendering / AgcAcbWaitUntilSafeForRendering in libSceAgc's form, 32 dwords: the begin marker, the
// WAIT_REG_MEM_64 until the label is 0 (a 9-dword NOP for a negative index), the end marker and the padding NOP; neither
// NOP's body is written.
void AppendLibWaitUntilSafe(std::vector<uint32_t>& cb, bool acb, uint32_t /*handle*/, int idx, uint64_t label, uint64_t /*watermark*/) {
	const size_t start = cb.size();
	const auto   index = static_cast<uint32_t>(idx);
	AppendAgcMarker(cb, acb, 0xcb000000u | (index & 0x1fu), {});
	if (idx >= 0) {
		cb.insert(cb.end(), {0xc0079300u, 0x06000113u, static_cast<uint32_t>(label) & ~7u, static_cast<uint32_t>(label >> 32u) & 0x3ffffu, 0u, 0u,
		                     0xffffffffu, 0xffffffffu, 0x40u});
	} else {
		cb.push_back(0xc0071000u);
		cb.resize(cb.size() + 8u, kStale);
	}
	AppendAgcMarker(cb, acb, 0xcb000020u | (index & 0x1fu), {});
	cb.push_back(0xc00f1000u);
	cb.resize(cb.size() + 16u, kStale);
	Check(cb.size() - start == 32, "test WaitUntilSafeForRendering is 32 dwords");
}

// SetWorkloadsActive (18 dwords) and SetWorkloadComplete (12 dwords) in libSceAgc's form: the marker, then the ATOMIC_MEM
// on the stream's 64-bit word (a swap with the mask, an AND with all but the workload's bit; engine PFP in a DCB).
void AppendLibWorkloads(std::vector<uint32_t>& cb, bool acb, uint32_t stream, uint64_t mask, uint32_t id, uint64_t word) {
	const uint32_t engine = acb ? 0u : 1u << 30u;
	AppendAgcMarker(cb, acb, 0xcc000000u | stream, {static_cast<uint32_t>(mask), static_cast<uint32_t>(mask >> 32u)});
	cb.insert(cb.end(), {0xc0071e00u, engine | 0x267u, static_cast<uint32_t>(word), static_cast<uint32_t>(word >> 32u), static_cast<uint32_t>(mask),
	                     static_cast<uint32_t>(mask >> 32u), 0u, 0u, 0u});
	const uint64_t keep = ~(1ull << id);
	AppendAgcMarker(cb, acb, 0xcd000000u | (id << 5u) | stream, {});
	cb.insert(cb.end(), {0xc0071e00u, engine | 0x275u, static_cast<uint32_t>(word), static_cast<uint32_t>(word >> 32u), static_cast<uint32_t>(keep),
	                     static_cast<uint32_t>(keep >> 32u), 0u, 0u, 0u});
}

bool PassesBothChecks(const std::vector<uint32_t>& ib, NativeIbKind kind) {
	using Libs::Graphics::NativeGpu::SetNativeIbValidation;
	using Libs::Graphics::NativeGpu::ValidateNativeIb;
	SetNativeIbValidation(false);
	const bool blacklist = ValidateNativeIb(ib, nullptr, kind);
	SetNativeIbValidation(true);
	const bool strict = ValidateNativeIb(ib, nullptr, kind);
	return blacklist && strict;
}

// SetFlip in libSceAgc's form on either ring: its markers pass, the label the GPU cannot write is the tracker's write
// of 1, and the interrupt that follows it keeps the kernel context id (bit 27) for the host's dispatch.
void TestLibFlip() {
	static uint64_t labels[16] = {};
	const uint64_t  label      = reinterpret_cast<uint64_t>(&labels[5]);
	constexpr uint32_t kCtx    = 0x08000005u;
	auto label_then_irq = [&](const Pm4ForwardResult& r) {
		Check(r.segments.size() == 1, "one segment");
		const auto& pts   = r.segments[0].points;
		const auto  write = std::find_if(pts.begin(), pts.end(), [&](const TrackerPoint& p) {
			return p.kind == TrackerPoint::Kind::CpuWrite && p.addr == label && p.data == std::vector<uint32_t>({1u, 0u});
		});
		const auto  irq   = std::find_if(pts.begin(), pts.end(), [](const TrackerPoint& p) { return p.kind == TrackerPoint::Kind::Interrupt; });
		return write != pts.end() && irq != pts.end() && write < irq && irq->ctx == kCtx &&
		       std::none_of(pts.begin(), pts.end(), [](const TrackerPoint& p) { return p.kind == TrackerPoint::Kind::Flip; });
	};
	for (const bool eop_flips: {false, true}) {
		Pm4Forwarder t;
		TestOracle    o;
		o.unwritable = label;
		t.SetNativeLabels(&o, kTrackerVa);
		t.SetFlipsAtEop(eop_flips);
		std::vector<uint32_t> dcb;
		AppendLibFlip(dcb, false, 1u, 5, 1u, 0x1122334455667788ull, label, kCtx);
		auto r = t.Forward(dcb);
		Check(r.ok && r.unknown_ops.empty() && r.stats.interrupts == 1 && r.stats.labels_cpu == 1 && r.cpu_tail.empty(),
		      "a DCB's SetFlip forwards: the label on the tracker, the interrupt on the tracker, nothing for Kyty's CP");
		Check(label_then_irq(r), "the label's write of 1, then the interrupt with all 28 bits of the context id");
		const auto pkts = Decode(r.ib);
		bool       tag = false, user_data = false;
		for (const auto& p: pkts) {
			tag       = tag || (p.op == IT_SET_UCONFIG_REG && p.body.size() == 3 && p.body[0] == 0x342u && (p.body[1] >> 24u) == 0xc7u);
			user_data = user_data || (p.op == IT_WRITE_DATA && p.body.size() == 5 && p.body[0] == 0x06010000u && p.body[1] == 0xc343u &&
			                          p.body[3] == 0x55667788u && p.body[4] == 0x11223344u);
		}
		Check(tag && user_data, "the marker and its payload go to the gfx CP as written");
		Check(!HasLabelRelease(pkts, label, 1u), "no GPU release on a label the GPU cannot write");
		Check(PassesBothChecks(r.ib, NativeIbKind::Gfx), "the IB passes both packet checks");
	}
	// A label the GPU may write: libSceAgc's release as written (64-bit 1 to L2), the interrupt taken off it and
	// raised by the tracker.
	{
		Pm4Forwarder t;
		TestOracle    o;
		t.SetNativeLabels(&o, kTrackerVa);
		std::vector<uint32_t> dcb;
		AppendLibFlip(dcb, false, 1u, 5, 1u, 0, label, kCtx);
		auto       r    = t.Forward(dcb);
		const auto pkts = Decode(r.ib);
		bool       written = false;
		for (const auto& p: pkts) {
			written = written || (p.op == 0x49u && p.body[0] == (0x06200504u | (1u << 12u)) && p.body[1] == ((2u << 29u) | (1u << 16u)) &&
			                      p.body[2] == static_cast<uint32_t>(label) && p.body[4] == 1u && p.body[5] == 0u);
		}
		Check(r.ok && written, "the GPU writes a label it can reach, as libSceAgc wrote it");
		const auto& pts = r.segments[0].points;
		Check(std::count_if(pts.begin(), pts.end(), [&](const TrackerPoint& p) { return p.kind == TrackerPoint::Kind::Interrupt && p.ctx == kCtx; }) == 1,
		      "and the interrupt keeps bit 27");
		Check(PassesBothChecks(r.ib, NativeIbKind::Gfx), "the IB passes both packet checks");
	}
	// A negative index: no label, the interrupt alone.
	{
		Pm4Forwarder t;
		TestOracle    o;
		t.SetNativeLabels(&o, kTrackerVa);
		std::vector<uint32_t> dcb;
		AppendLibFlip(dcb, false, 1u, -1, 0u, 0, 0, 0x08000007u);
		auto r = t.Forward(dcb);
		Check(r.ok && r.stats.interrupts == 1 && r.stats.labels_cpu == 0 && r.stats.labels_native == 0, "SetFlip of index -1: the interrupt alone");
		const auto& pts = r.segments[0].points;
		Check(std::any_of(pts.begin(), pts.end(), [](const TrackerPoint& p) { return p.kind == TrackerPoint::Kind::Interrupt && p.ctx == 0x08000007u; }),
		      "with its kernel context id");
	}
	// An ACB's SetFlip (CS_DONE, end of shader) on a compute ring: the markers are dropped, label and interrupt as on gfx.
	{
		Pm4Forwarder t;
		TestOracle    o;
		o.unwritable = label;
		t.SetComputeQueue(true);
		t.SetComputeRing(true);
		t.SetNativeLabels(&o, kTrackerVa);
		t.SetFenceAddress(kFenceVa);
		std::vector<uint32_t> acb;
		AppendLibFlip(acb, true, 1u, 5, 1u, 0x1122334455667788ull, label, kCtx);
		auto       r    = t.Forward(acb);
		const auto pkts = Decode(r.ib);
		Check(r.ok && r.unknown_ops.empty() && label_then_irq(r), "an ACB's SetFlip on a compute ring: label, then interrupt");
		Check(FindFirst(pkts, IT_SET_UCONFIG_REG) == nullptr && FindFirst(pkts, IT_WRITE_DATA) == nullptr, "its markers stay off MEC");
		Check(PassesBothChecks(r.ib, NativeIbKind::Compute), "the IB passes both compute packet checks");
	}
}

// WaitUntilSafeForRendering in libSceAgc's form: the GPU does not wait on the label (the flip is a Vulkan copy on the
// same gfx pipe); Kyty's command processor waits at the kWaitSafeOp the CPU tail gets in its place.
void TestLibWaitUntilSafe() {
	static uint64_t labels[16] = {};
	const uint64_t  label      = reinterpret_cast<uint64_t>(&labels[3]);
	labels[3]                  = 1; // on screen: a GPU wait here would block
	for (const bool acb: {false, true}) {
		Pm4Forwarder t;
		TestOracle    o;
		if (acb) {
			t.SetComputeQueue(true);
			t.SetComputeRing(true);
		}
		t.SetNativeLabels(&o, kTrackerVa);
		t.SetFenceAddress(kFenceVa);
		std::vector<uint32_t> cb;
		AppendLibWaitUntilSafe(cb, acb, 1u, 3, label, 0x0000000700000042ull);
		Append(cb, IT_DISPATCH_DIRECT, {1u, 1u, 1u, 1u}, acb);
		auto       r    = t.Forward(cb);
		const auto pkts = Decode(r.ib);
		Check(r.ok && r.unknown_ops.empty() && r.segments.size() == 1 && o.asked == 0 && r.stats.waits_flip == 1 && r.stats.marker_wait_flip == 1,
		      acb ? "an ACB's WaitUntilSafeForRendering: no held segment, the oracle not asked"
		          : "a DCB's WaitUntilSafeForRendering: no held segment, the oracle not asked");
		Check(Count(pkts, 0x93u) == 0 && Count(pkts, 0x3Cu) == 0, "no GPU wait on the label");
		Check(r.cpu_tail.size() == 6 && r.cpu_tail[0] == (0xc0041000u | (kWaitSafeOp << 2u)) && r.cpu_tail[1] == (static_cast<uint32_t>(label) & ~7u) &&
		          r.cpu_tail[2] == static_cast<uint32_t>(label >> 32u),
		      "Kyty's CP gets the wait's stand-in with the label, not the padding");
		Check(std::find(r.cpu_tail.begin(), r.cpu_tail.end(), kStale) == r.cpu_tail.end(), "nothing of the unwritten padding body");
		Check(PassesBothChecks(r.ib, acb ? NativeIbKind::Compute : NativeIbKind::Gfx), "the IB passes both packet checks");
		// Where the GPU reaches the wait, a FlipMark point notes which EOP flips have released; its token in the
		// stand-in lets the tracker put that order into it before Kyty's CP runs it.
		const uint32_t token = r.cpu_tail[1u + kWaitSafeToken];
		const auto&    pts   = r.segments[0].points;
		Check(token != 0 && std::count_if(pts.begin(), pts.end(), [&](const TrackerPoint& p) {
			      return p.kind == TrackerPoint::Kind::FlipMark && p.ctx == token;
		      }) == 1,
		      "one FlipMark point, its token in the stand-in");
		Check(r.cpu_tail[1u + kWaitSafeEopMark] == 0xffffffffu && r.cpu_tail[2u + kWaitSafeEopMark] == 0xffffffffu,
		      "the order is not set by the forwarder");
		uint32_t asked = 0;
		Check(SetWaitFlipMarks(r.cpu_tail, [&](uint32_t t) {
			      asked = t;
			      return 0x0000000900000011ull;
		      }) == 1 &&
		          asked == token && r.cpu_tail[1u + kWaitSafeEopMark] == 0x11u && r.cpu_tail[2u + kWaitSafeEopMark] == 9u,
		      "SetWaitFlipMarks puts the order for the stand-in's token into it");
		Check(SetWaitFlipMarks(r.cpu_tail, [](uint32_t) { return 0ull; }) == 0 && r.cpu_tail[1u + kWaitSafeEopMark] == 0x11u,
		      "and leaves a stand-in whose order is set");
	}
	// A negative index has no wait: nothing for Kyty's CP.
	{
		Pm4Forwarder t;
		TestOracle    o;
		t.SetNativeLabels(&o, kTrackerVa);
		std::vector<uint32_t> dcb;
		AppendLibWaitUntilSafe(dcb, false, 1u, -1, 0, 0x42u);
		auto r = t.Forward(dcb);
		Check(r.ok && r.stats.waits_flip == 0 && r.stats.marker_wait_flip == 0 && r.cpu_tail.empty(), "index -1: no wait, nothing in the tail");
	}
	// The markers alone do not make a wait WaitUntilSafeForRendering's: a title's 64-bit wait for something other
	// than 0 between them is a guest wait.
	{
		Pm4Forwarder t;
		TestOracle    o;
		t.SetNativeLabels(&o, kTrackerVa);
		t.SetFenceAddress(kFenceVa);
		std::vector<uint32_t> dcb;
		AppendLibWaitUntilSafe(dcb, false, 1u, 3, label, 0x42u);
		dcb[3 + 4] = 1u; // the reference
		auto r = t.Forward(dcb);
		Check(r.ok && r.stats.waits_flip == 0 && o.asked == 1 && r.cpu_tail.empty(), "a wait for 1 is the title's");
	}
	// A WAIT_REG_MEM_64 on its own is a guest wait as before.
	{
		Pm4Forwarder t;
		TestOracle    o;
		t.SetNativeLabels(&o, kTrackerVa);
		t.SetFenceAddress(kFenceVa);
		std::vector<uint32_t> dcb;
		Append(dcb, IT_DISPATCH_DIRECT, {1u, 1u, 1u, 1u}, false);
		dcb.insert(dcb.end(), {0xc0079300u, 0x06000113u, static_cast<uint32_t>(label) & ~7u, static_cast<uint32_t>(label >> 32u) & 0x3ffffu, 0u, 0u,
		                       0xffffffffu, 0xffffffffu, 0x40u});
		Append(dcb, IT_DISPATCH_DIRECT, {1u, 1u, 1u, 1u}, false);
		auto r = t.Forward(dcb);
		Check(r.ok && r.stats.waits_flip == 0 && o.asked == 1 && r.segments.size() == 2 && r.segments[1].held, "a plain 64-bit wait is held");
	}
	// Without native labels (shadow mode, Kyty's CP runs the whole buffer) the wait is still left out.
	{
		Pm4Forwarder         t;
		std::vector<uint32_t> dcb;
		AppendLibWaitUntilSafe(dcb, false, 1u, 3, label, 0x42u);
		auto r = t.Forward(dcb);
		Check(r.ok && r.stats.waits_flip == 1 && r.cpu_tail.empty() && Count(Decode(r.ib), 0x93u) == 0, "shadow mode: no wait, no tail");
	}
}

// A WaitUntilSafeForRendering's wait, end marker and padding are one group (WaitFlipGroupDw).
void TestWaitFlipGroup() {
	static uint64_t labels[16] = {};
	const uint64_t  label      = reinterpret_cast<uint64_t>(&labels[2]);
	{
		std::vector<uint32_t> dcb;
		Append(dcb, IT_DISPATCH_DIRECT, {1u, 1u, 1u, 1u}, false);
		const size_t start = dcb.size();
		AppendLibWaitUntilSafe(dcb, false, 1u, 2, label, 0x42u);
		Append(dcb, IT_DISPATCH_DIRECT, {1u, 1u, 1u, 1u}, false);
		const size_t wait = start + 3u;
		Check(WaitFlipGroupDw(dcb, wait) == 9u + 3u + 17u, "the wait, the end marker and the padding are one group");
		Check(WaitFlipGroupDw(dcb, 0) == 0 && WaitFlipGroupDw(dcb, start) == 0 && WaitFlipGroupDw(dcb, wait + 9u) == 0,
		      "other packets start none");
		Check(WaitFlipGroupDw(std::span<const uint32_t>(dcb).first(wait + 12u), wait) == 0, "nor a wait whose padding is cut off");
		std::vector<uint32_t> neg;
		AppendLibWaitUntilSafe(neg, false, 1u, -1, 0, 0x42u);
		Check(WaitFlipGroupDw(neg, 3u) == 0, "index -1 has no wait");
		std::vector<uint32_t> acb;
		AppendLibWaitUntilSafe(acb, true, 1u, 2, label, 0x42u);
		Check(WaitFlipGroupDw(acb, 3u) == 29u, "nor does an ACB's form differ");
		std::vector<uint32_t> nop = acb;
		nop[12]                   = 0xc0011004u; // a NOP with a type in bits 7:2 is not the end marker
		Check(WaitFlipGroupDw(nop, 3u) == 0, "a typed NOP in the end marker's place ends no group");
		nop     = acb;
		nop[13] = 0x343u;
		Check(WaitFlipGroupDw(nop, 3u) == 0, "nor a NOP without the tag's register");
	}

}

// SetWorkloadsActive and SetWorkloadComplete in libSceAgc's form: on the gfx ring the ATOMIC_MEMs run as written where the
// GPU may write the word; otherwise, and on a compute ring, the tracker performs them.
void TestLibWorkloads() {
	static uint64_t words[32] = {};
	const uint64_t  word      = reinterpret_cast<uint64_t>(&words[4]);
	const uint64_t  mask      = (1ull << 3u) | (1ull << 40u);
	auto atomics = [&](const Pm4ForwardResult& r) {
		std::vector<std::vector<uint32_t>> out;
		for (const auto& s: r.segments) {
			for (const auto& p: s.points) {
				if (p.kind == TrackerPoint::Kind::Atomic && p.addr == word) {
					out.push_back(p.data);
				}
			}
		}
		return out;
	};
	// The tracker's data: control, source low and high, compare low and high.
	const std::vector<uint32_t> swap  = {(1u << 30u) | 0x267u, static_cast<uint32_t>(mask), static_cast<uint32_t>(mask >> 32u), 0u, 0u};
	const std::vector<uint32_t> clear = {(1u << 30u) | 0x275u, ~(1u << 3u), 0xffffffffu, 0u, 0u};
	{
		Pm4Forwarder t;
		TestOracle    o;
		t.SetNativeLabels(&o, kTrackerVa);
		std::vector<uint32_t> dcb;
		AppendLibWorkloads(dcb, false, 4u, mask, 3u, word);
		auto       r    = t.Forward(dcb);
		const auto pkts = Decode(r.ib);
		Check(r.ok && r.unknown_ops.empty() && Count(pkts, 0x1Eu) == 2 && r.stats.atomics_cpu == 0 && atomics(r).empty(),
		      "a DCB's workload swap and AND run on the gfx ring as written");
		Check(HasRef(r.refs, word, 8, false), "the workload word is made resident");
		Check(PassesBothChecks(r.ib, NativeIbKind::Gfx), "the IB passes both packet checks");
	}
	{
		Pm4Forwarder t;
		TestOracle    o;
		o.unwritable = word;
		t.SetNativeLabels(&o, kTrackerVa);
		std::vector<uint32_t> dcb;
		AppendLibWorkloads(dcb, false, 4u, mask, 3u, word);
		auto r = t.Forward(dcb);
		Check(r.ok && Count(Decode(r.ib), 0x1Eu) == 0 && r.stats.atomics_cpu == 2 && atomics(r) == std::vector<std::vector<uint32_t>>({swap, clear}),
		      "on a word the GPU cannot write the tracker performs both, in order");
	}
	{
		Pm4Forwarder t;
		TestOracle    o;
		t.SetComputeQueue(true);
		t.SetComputeRing(true);
		t.SetNativeLabels(&o, kTrackerVa);
		t.SetFenceAddress(kFenceVa);
		std::vector<uint32_t> acb;
		AppendLibWorkloads(acb, true, 4u, mask, 3u, word);
		Append(acb, IT_DISPATCH_DIRECT, {1u, 1u, 1u, 1u}, true);
		auto r          = t.Forward(acb);
		const auto pkts = Decode(r.ib);
		// MEC runs them as written, the title's plain header kept (probe atomicops and mecplain on compute ring 1, 2.11).
		std::vector<size_t> at;
		for (size_t i = 0; i + 9 <= r.ib.size(); i++) {
			if (r.ib[i] == 0xc0071e00u && (r.ib[i + 1] == 0x267u || r.ib[i + 1] == 0x275u)) {
				at.push_back(i);
			}
		}
		Check(r.ok && r.unknown_ops.empty() && Count(pkts, 0x1Eu) == 2 && r.stats.atomics_cpu == 0 && r.stats.atomics_mec == 2 &&
		          atomics(r).empty() && at.size() == 2 && r.ib[at[0] + 1] == 0x267u && r.ib[at[1] + 1] == 0x275u,
		      "an ACB's on a compute ring: MEC runs them as written, plain headers, in order");
		Check(HasRef(r.refs, word, 8, false), "the workload word is made resident for MEC");
		Check(FindFirst(pkts, IT_SET_UCONFIG_REG) == nullptr && FindFirst(pkts, IT_WRITE_DATA) == nullptr, "its markers stay off MEC");
		Check(PassesBothChecks(r.ib, NativeIbKind::Compute), "the IB passes both compute packet checks");
		Check(!PassesBothChecks(r.ib, NativeIbKind::Gfx), "and not the gfx ones (a compute header elsewhere)");
	}
	{
		// On MEC too a word the GPU cannot write gets the tracker's CPU atomics.
		Pm4Forwarder t;
		TestOracle    o;
		o.unwritable = word;
		t.SetComputeQueue(true);
		t.SetComputeRing(true);
		t.SetNativeLabels(&o, kTrackerVa);
		t.SetFenceAddress(kFenceVa);
		std::vector<uint32_t> acb;
		AppendLibWorkloads(acb, true, 4u, mask, 3u, word);
		Append(acb, IT_DISPATCH_DIRECT, {1u, 1u, 1u, 1u}, true);
		auto r          = t.Forward(acb);
		const std::vector<uint32_t> acb_swap  = {0x267u, swap[1], swap[2], 0u, 0u};
		const std::vector<uint32_t> acb_clear = {0x275u, clear[1], clear[2], 0u, 0u};
		Check(r.ok && Count(Decode(r.ib), 0x1Eu) == 0 && r.stats.atomics_mec == 0 && atomics(r) == std::vector<std::vector<uint32_t>>({acb_swap, acb_clear}),
		      "an ACB's on a word the GPU cannot write: the tracker performs them, in order");
		Check(PassesBothChecks(r.ib, NativeIbKind::Compute), "the IB passes both compute packet checks");
	}
	{
		Pm4Forwarder         t;
		std::vector<uint32_t> dcb;
		AppendLibWorkloads(dcb, false, 4u, mask, 3u, word);
		auto r = t.Forward(dcb);
		Check(r.ok && Count(Decode(r.ib), 0x1Eu) == 2, "without native labels as written on the gfx ring, as before");
	}
}

// The ACB tests of libSceAgc's flip, wait and workload blocks once more with the tags as SET_UCONFIG_REG and WRITE_DATA:
// the forwarder handles either form the same.
void TestAgcAcbTagsAsWritten() {
	g_acb_tags_as_written = true;
	TestLibFlip();
	TestLibWaitUntilSafe();
	TestWaitFlipGroup();
	TestLibWorkloads();
	g_acb_tags_as_written = false;
}

// DISPATCH_INITIATOR bit 13 (TUNNEL_ENABLE to the stock MEC): never on a compute ring; on the gfx ring as written.
void TestDispatchTunnelBit() {
	static uint32_t args[3] = {1u, 1u, 1u};
	const uint64_t  a       = reinterpret_cast<uint64_t>(args);
	std::vector<uint32_t> acb;
	Append(acb, IT_DISPATCH_DIRECT, {1u, 2u, 3u, 0x2041u}, true);
	Append(acb, 0x16u /* IT_DISPATCH_INDIRECT */, {static_cast<uint32_t>(a), static_cast<uint32_t>(a >> 32u), 0xa041u}, true);
	{
		Pm4Forwarder t;
		t.SetComputeQueue(true);
		t.SetComputeRing(true);
		t.SetFenceAddress(kFenceVa);
		auto          r    = t.Forward(acb);
		const auto    pkts = Decode(r.ib);
		const Packet* d    = FindFirst(pkts, IT_DISPATCH_DIRECT);
		const Packet* i    = FindFirst(pkts, 0x16u);
		Check(r.ok && d != nullptr && d->compute && d->body.size() == 4 && d->body[3] == 0x41u, "a compute ring's DISPATCH_DIRECT without bit 13");
		Check(i != nullptr && i->compute && i->body.size() == 3 && i->body[2] == 0x8041u && i->body[0] == static_cast<uint32_t>(a),
		      "a compute ring's DISPATCH_INDIRECT without bit 13, bit 15 kept");
		Check(PassesBothChecks(r.ib, NativeIbKind::Compute), "the IB passes both compute packet checks");
	}
	{
		Pm4Forwarder t;
		t.SetComputeQueue(true);
		auto          r    = t.Forward(acb);
		const auto    pkts = Decode(r.ib);
		const Packet* d    = FindFirst(pkts, IT_DISPATCH_DIRECT);
		const Packet* i    = FindFirst(pkts, 0x16u);
		Check(r.ok && d != nullptr && d->body[3] == 0x2041u && i != nullptr && i->body.size() == 2 && i->body[1] == 0xa041u,
		      "an ACB on the gfx ring: the initiators as written");
	}
}

void TestLabelWriteCovers() {
	using Libs::Graphics::NativeGpu::LabelWrite;
	uint64_t   v = 0;
	LabelWrite w32 {0x1000, 5, true, true, false};
	LabelWrite w64 {0x2000, 0x0000000700000006ull, true, true, true};
	Check(w32.Covers(0x1000, false, &v) == 1 && v == 5, "32-bit write, 32-bit wait");
	Check(w32.Covers(0x1000, true, &v) == 2, "32-bit write, 64-bit wait: unknown");
	Check(w64.Covers(0x2000, false, &v) == 1 && v == 6, "64-bit write, low half");
	Check(w64.Covers(0x2004, false, &v) == 1 && v == 7, "64-bit write, high half");
	Check(w64.Covers(0x2000, true, &v) == 1 && v == 0x0000000700000006ull, "64-bit write, 64-bit wait");
	Check(w32.Covers(0x1008, false, &v) == 0, "unrelated");
	// A 64-bit wait that masks off the high half reads only the low one.
	Check(w32.Covers(0x1000, true, &v, 0xffffffffull) == 1 && v == 5, "32-bit write, 64-bit wait on the low half");
	const LabelWrite high {0x1004, 9, true, true, false};
	Check(high.Covers(0x1000, true, &v, 0xffffffffull) == 0, "a write to the masked-off high half does not decide it");
	Check(high.Covers(0x1000, true, &v) == 2, "a write to the high half of a full 64-bit wait: unknown");
}

void TestLabelsWait64() {
	Pm4Forwarder t;
	TestOracle    o;
	t.SetNativeLabels(&o, kTrackerVa);
	t.SetWaitsVerbatim(true);
	t.SetFenceAddress(kFenceVa);
	static uint64_t label = 0;
	const uint64_t  addr  = reinterpret_cast<uint64_t>(&label);
	auto wait64 = [&](std::vector<uint32_t>& dcb, uint32_t mask_hi) {
		Append(dcb, 0x93u, {3u | (1u << 4u), static_cast<uint32_t>(addr), static_cast<uint32_t>(addr >> 32u), 1u, 0u, 0xffffffffu, mask_hi, 4u},
		       false);
	};
	std::vector<uint32_t> dcb;
	Append(dcb, IT_DISPATCH_DIRECT, {1u, 1u, 1u, 1u}, false);
	wait64(dcb, 0);
	o.plan = LabelOracle::Plan::Native;
	auto r = t.Forward(dcb);
	const auto    pkts = Decode(r.ib);
	const Packet* w64  = FindFirst(pkts, 0x93u);
	Check(r.segments.size() == 1 && w64 != nullptr && w64->body.size() == 8 && w64->body[1] == static_cast<uint32_t>(addr) &&
	          w64->body[3] == 1u && w64->body[5] == 0xffffffffu && w64->body[7] == 4u && FindFirst(pkts, 0x3Cu) == nullptr,
	      "a native 64-bit wait reaches the gfx ring as written (the CP compares all 64 bits, probe waitforms)");
	uint32_t bad = 0;
	Check(ValidateNativeIb(r.ib, &bad, NativeIbKind::Gfx), "a guest WAIT_REG_MEM_64 passes the gfx-ring check");

	// A PFP wait (ENGINE_SEL 1) as written too, without our PFP_SYNC_ME.
	std::vector<uint32_t> pfp;
	Append(pfp, IT_DISPATCH_DIRECT, {1u, 1u, 1u, 1u}, false);
	Append(pfp, 0x3Cu, {3u | (1u << 4u) | (1u << 8u), static_cast<uint32_t>(addr), static_cast<uint32_t>(addr >> 32u), 1u, 0xffffffffu, 10u},
	       false);
	auto       rp    = t.Forward(pfp);
	const auto pkts3 = Decode(rp.ib);
	const Packet* wp = FindFirst(pkts3, 0x3Cu);
	Check(wp != nullptr && wp->body[0] == (3u | (1u << 4u) | (1u << 8u)) && wp->body[5] == 10u && FindFirst(pkts3, 0x42u) == nullptr,
	      "a PFP wait reaches the gfx ring as written, no PFP_SYNC_ME");

	o.plan  = LabelOracle::Plan::Split;
	auto rs = t.Forward(dcb);
	Check(rs.segments.size() == 2 && rs.segments[1].wait_len == 9 &&
	          rs.ib[rs.segments[1].wait_dw] == Pkt3(0x93u, 8, false) &&
	          std::vector<uint32_t>(rs.ib.begin() + rs.segments[1].wait_dw + 1, rs.ib.begin() + rs.segments[1].wait_dw + 9) ==
	              std::vector<uint32_t>({3u | (1u << 4u), static_cast<uint32_t>(addr), static_cast<uint32_t>(addr >> 32u), 1u, 0u,
	                                     0xffffffffu, 0u, 4u}),
	      "a held 64-bit wait carries the title's WAIT_REG_MEM_64");

	// Kyty's own form of a held wait (EmitNativeWait): the title's function, width and engine for every compare function
	// 1..6 (probe waitforms, 2.11), no PFP_SYNC_ME after a PFP one; ALWAYS has none (barrier only). The same with the
	// guest's waits as written off.
	for (const bool verbatim: {true, false}) {
		t.SetWaitsVerbatim(verbatim);
		for (const uint32_t function: {0u, 1u, 2u, 3u, 4u, 5u, 6u}) {
			for (const bool wide: {false, true}) {
				for (const bool pfp_wait: {false, true}) {
					const uint32_t        control = function | (1u << 4u) | (pfp_wait ? 1u << 8u : 0u);
					std::vector<uint32_t> d;
					Append(d, IT_DISPATCH_DIRECT, {1u, 1u, 1u, 1u}, false);
					if (wide) {
						Append(d, 0x93u, {control, static_cast<uint32_t>(addr), static_cast<uint32_t>(addr >> 32u), 7u, 0u, 0xffu, 0u, 4u}, false);
					} else {
						Append(d, 0x3Cu, {control, static_cast<uint32_t>(addr), static_cast<uint32_t>(addr >> 32u), 7u, 0xffu, 4u}, false);
					}
					auto r2 = t.Forward(d);
					const bool proven = function >= 1u && function <= 6u;
					bool       ok     = r2.ok && r2.segments.size() == 2;
					if (ok && proven) {
						const auto&           seg  = r2.segments[1];
						const uint32_t* const w    = r2.ib.data() + seg.wait_dw;
						const auto            tail = Decode(std::vector<uint32_t>(r2.ib.begin() + seg.wait_dw + seg.wait_len, r2.ib.begin() + seg.end));
						ok = seg.wait_len == (wide ? 9u : 7u) && w[0] == Pkt3(wide ? 0x93u : 0x3Cu, wide ? 8u : 6u, false) && w[1] == control &&
						     w[4] == 7u && w[wide ? 6u : 5u] == 0xffu && w[wide ? 8u : 6u] == 4u &&
						     (!pfp_wait || tail.empty() || tail[0].op != 0x42u);
					} else if (ok) {
						ok = r2.segments[1].wait_len == 0u;
					}
					uint32_t bad2 = 0;
					Check(ok && ValidateNativeIb(r2.ib, &bad2, NativeIbKind::Gfx),
					      proven ? "a held wait: the title's function, width and engine, no PFP_SYNC_ME after a PFP one"
					             : "a held ALWAYS wait: no GPU form, the barrier alone");
				}
			}
		}
	}
	t.SetWaitsVerbatim(true);
}

void TestValidateNativeIb() {
	using Libs::Graphics::NativeGpu::ValidateNativeIb;
	// Everything the native-labels forwarder emits passes.
	Pm4Forwarder t;
	TestOracle    o;
	t.SetNativeLabels(&o, kTrackerVa);
	t.SetFenceAddress(kFenceVa);
	static uint64_t label = 0; // read as 64 bits by the WAIT_REG_MEM_64 too
	const uint64_t  addr  = reinterpret_cast<uint64_t>(&label);
	std::vector<uint32_t> dcb;
	Append(dcb, IT_SET_SH_REG, {0x240u, 0x11u}, true);
	Append(dcb, IT_DISPATCH_DIRECT, {1u, 1u, 1u, 1u}, false);
	Append(dcb, IT_WRITE_DATA, {(2u << 8u) | (1u << 20u), 0x02000100u, 0x2u, 7u}, false);
	AppendReleaseMarker(dcb, 1, 2, 0x202000300ull, 5, 0x1234);
	AppendReleaseMarker(dcb, 2, 0, 0x202000308ull, 6, 0);
	dcb.push_back((3u << 30u) | (6u << 16u) | (IT_NOP << 8u) | (0x18u << 2u)); // a cache flush alone
	dcb.push_back(0x30e62fu);
	dcb.push_back(1u << 16u);
	for (int i = 0; i < 5; i++) {
		dcb.push_back(0u);
	}
	AppendWait(dcb, addr, 1);
	Append(dcb, 0x93u, {3u | (1u << 4u) | (1u << 8u), static_cast<uint32_t>(addr), static_cast<uint32_t>(addr >> 32u), 1u, 0u, 0xffffffffu, 0u, 0x19u},
	       false);
	Append(dcb, IT_DISPATCH_DIRECT, {1u, 1u, 1u, 1u}, false);
	for (auto plan: {LabelOracle::Plan::Split, LabelOracle::Plan::Native, LabelOracle::Plan::Met}) {
		o.plan = plan;
		auto r = t.Forward(dcb);
		Check(r.ok && ValidateNativeIb(r.ib), "the native-labels IB passes the packet check");
		const auto pkts = Decode(r.ib);
		const auto* wd   = FindFirst(pkts, IT_WRITE_DATA);
		Check(wd == nullptr || (wd->body[0] & (1u << 20u)) != 0, "a WRITE_DATA in it is write-confirmed");
		const auto* w64 = FindFirst(pkts, 0x93u);
		Check(plan == LabelOracle::Plan::Met ? w64 == nullptr : w64 != nullptr && w64->body[7] == 4u,
		      "a 64-bit guest wait in Kyty's form where the GPU runs it or holds it (waits as written off), none at a barrier");
	}

	auto rejects = [&](std::vector<uint32_t> ib, const char* what) {
		while ((ib.size() & 7u) != 0) {
			ib.push_back(0xffff1000u);
		}
		uint32_t bad = ~0u;
		Check(!ValidateNativeIb(ib, &bad) && bad == 0u, what);
	};
	rejects({0xc0079300u, 0x03u, 0u, 0u, 1u, 0u, ~0u, 0u, 4u}, "WAIT_REG_MEM_64 on a register rejected");
	rejects({0xc0079300u, 0x53u, 0u, 0u, 1u, 0u, ~0u, 0u, 4u}, "WAIT_REG_MEM_64 with an operation rejected");
	{
		std::vector<uint32_t> ib = {0xc0079300u, 0x113u, 0u, 0u, 1u, 0u, ~0u, 0u, 4u};
		while ((ib.size() & 7u) != 0) {
			ib.push_back(0xffff1000u);
		}
		Check(ValidateNativeIb(ib, nullptr, NativeIbKind::Gfx), "a guest PFP WAIT_REG_MEM_64 on memory passes on gfx");
		Check(ValidateNativeIb(ib, nullptr, NativeIbKind::Compute),
		      "and on a compute ring (MEC's WAIT_REG_MEM_64 never reads ENGINE_SEL, stock or the PS5's)");
	}
	rejects({0xc0033700u, 0x200u, 0x1000u, 0u, 1u}, "WRITE_DATA without write confirm rejected");
	rejects({0xc0033700u, 0x100000u, 0x1000u, 0u, 1u}, "WRITE_DATA to a register rejected");
	rejects({0xc0064902u, kFlushEvent, 1u << 29u, 0x1000u, 0u, 1u, 0u, 0u}, "RELEASE_MEM with the compute bit rejected");
	rejects({0xc0064900u, 0x52au, 2u << 29u, 0x1000u, 0u, 1u, 0u, 0u}, "a RELEASE_MEM in an event not known to run rejected");
	rejects({0xc0064900u, 0x528u, 4u << 29u, 0x1000u, 0u, 1u, 0u, 0u}, "a RELEASE_MEM with an unknown DATA_SEL rejected");
	{
		std::vector<uint32_t> ib = {0xc0064900u, 0x06000528u, (2u << 29u) | (1u << 16u), 0x1000u, 0u, 1u, 0u, 0u};
		Check(ValidateNativeIb(ib, nullptr, NativeIbKind::Gfx), "the title's 64-bit L2 label passes on gfx");
	}
	rejects({0xc0064900u, kFlushEvent, (1u << 29u) | (1u << 24u), 0x1000u, 0u, 1u, 0u, 0u}, "a RELEASE_MEM interrupt alone rejected");
	rejects({0xc0064900u, kFlushEvent, 1u << 29u, 0x1000u, 0u, 1u, 0u, 5u}, "a context id without an interrupt rejected");
	{
		// The tracker's release with its EOP interrupt: INT_SEL 2, the KFD event's id as context id.
		std::vector<uint32_t> ib = {0xc0064900u, kFlushEvent, (1u << 29u) | (2u << 24u), 0x1000u, 0u, 1u, 0u, 5u};
		Check(ValidateNativeIb(ib, nullptr, NativeIbKind::Gfx), "a tracker release raising the EOP interrupt passes");
	}
	rejects({0xc0053c00u, 0x4000003u, 0x1000u, 0u, 1u, ~0u, 0x19u}, "a WAIT_REG_MEM on a register rejected");
	{
		std::vector<uint32_t> ib = {0xc0053c00u, 0x4000013u, 0x1000u, 0u, 1u, ~0u, 0x19u, 0xffff1000u};
		Check(ValidateNativeIb(ib, nullptr, NativeIbKind::Gfx), "a guest-form WAIT_REG_MEM (cache policy, poll 0x19) passes on gfx");
	}
	rejects({0xc0053c02u, 0x13u, 0x1000u, 0u, 1u, ~0u, 4u}, "WAIT_REG_MEM with the compute bit rejected");
	{
		// A title's NOP: skipped by the gfx CP, not taken on a compute ring.
		std::vector<uint32_t> ib = {0xc0011000u, 0u, 0u, 0xffff1000u, 0xffff1000u, 0xffff1000u, 0xffff1000u, 0xffff1000u};
		uint32_t              bad = ~0u;
		Check(ValidateNativeIb(ib, nullptr, NativeIbKind::Gfx) && !ValidateNativeIb(ib, &bad, NativeIbKind::Compute) &&
		          bad == 0u,
		      "a NOP that is not a filler passes on gfx only");
	}
	rejects({0xc0028e00u, 64u, 0x1000u, 0u}, "GET_LOD_STATS rejected");
	rejects({0x12345678u}, "not a type-3 packet");
	std::vector<uint32_t> gds = {0xc0064900u, 0x2fu | (6u << 8u), 5u << 29u, 0x1000u, 2u, 0xc64u, 0u, 0u};
	Check(ValidateNativeIb(gds), "a GDS release as always run passes");
	std::vector<uint32_t> wd = {0xc0033700u, 0x100500u, 0x1000u, 0u, 1u, 0xffff1000u, 0xffff1000u, 0xffff1000u};
	Check(ValidateNativeIb(wd), "a write-confirmed WRITE_DATA to memory passes");
	uint32_t bad = ~0u;
	Check(ValidateNativeIb(wd, &bad, NativeIbKind::Compute), "on a compute ring with the title's plain header (probe mecplain)");
	wd[0] = 0xc0033702u;
	Check(ValidateNativeIb(wd, &bad, NativeIbKind::Compute), "and with the compute bit");
}

// AgcDcbContextStateOp as libSceAgc writes it: a push and a pop around a register write. The shadow does
// the push and pop (CLEAR_STATE CMD 1 and 2), the COND_EXEC + RELEASE_MEM checks are left out, the
// ATOMIC_MEM flag swaps go as written, and the pop puts the register back.
void TestContextStateOpPackets() {
	static uint32_t flags[2] = {0, 1};
	const uint64_t  fa       = reinterpret_cast<uint64_t>(flags);
	auto            piece    = [&](std::vector<uint32_t>& d, uint32_t op) {
        const uint64_t f = fa + (op == 1 ? 0u : 4u);
        d.insert(d.end(), {0xc0032200u, static_cast<uint32_t>(f), static_cast<uint32_t>(f >> 32u), 0u, 8u});
        d.insert(d.end(), {0xc0064900u, 0x28u | (5u << 8u) | (3u << 25u), (1u << 16u) | (4u << 24u), 0u, 0u, 0u, 0u, 0x08100000u | op});
        d.insert(d.end(), {0xc0071e00u, (1u << 30u) | (2u << 8u) | 0x67u, static_cast<uint32_t>(fa), static_cast<uint32_t>(fa >> 32u),
                           op == 1 ? 1u : 0u, op == 1 ? 0u : 1u, 0u, 0u, 6u});
	};
	std::vector<uint32_t> dcb;
	Append(dcb, IT_SET_CONTEXT_REG, {0x10u, 0x1111u}, false);
	piece(dcb, 1);
	dcb.insert(dcb.end(), {0xc0012800u, 0u, 0x80018001u, 0xc0001200u, 1u});
	Append(dcb, IT_SET_CONTEXT_REG, {0x10u, 0x2222u}, false);
	dcb.insert(dcb.end(), {0xc0012800u, 0u, 0x80018003u});
	piece(dcb, 2);
	dcb.insert(dcb.end(), {0xc0001200u, 2u});
	Pm4Forwarder t;
	auto          r = t.Forward(dcb);
	Check(r.ok && r.stats.context_ops == 2 && r.stats.context_checks == 2, "push and pop done by the shadow, checks left out");
	uint32_t atomics = 0, last_10 = 0, clear_states = 0;
	for (const auto& p: Decode(r.ib)) {
		atomics += p.op == 0x1Eu ? 1u : 0u;
		clear_states += p.op == IT_CLEAR_STATE && !p.body.empty() && p.body[0] != 0u ? 1u : 0u; // the preamble's has CMD 0
		if (p.op == IT_SET_CONTEXT_REG && p.body.size() == 2 && p.body[0] == 0x10u) {
			last_10 = p.body[1];
		}
	}
	Check(atomics == 2 && clear_states == 0, "the flag swaps go as written, no PUSH_STATE / POP_STATE reaches the GPU");
	Check(last_10 == 0x1111u, "the pop puts the register back");
	Check(ValidateNativeIb(r.ib, nullptr, NativeIbKind::Gfx), "the packet check takes it");
}

// libSceAgc's ACB packets without the shader-type bit go to MEC as written (SET_SH_REG, DISPATCH_DIRECT,
// ACQUIRE_MEM, DMA_DATA); the compute-ring check takes them.
void TestComputeRingPlainHeaders() {
	Pm4Forwarder t;
	t.SetComputeQueue(true);
	t.SetComputeRing(true);
	std::vector<uint32_t> acb;
	Append(acb, IT_SET_SH_REG, {0x240u, 0x11u}, false);
	Append(acb, IT_DISPATCH_DIRECT, {1u, 1u, 1u, 0x41u}, false);
	auto r = t.Forward(acb);
	Check(r.ok && r.stats.changed_ops[IT_SET_SH_REG] == 0 && r.stats.changed_ops[IT_DISPATCH_DIRECT] == 0 &&
	          std::search(r.ib.begin(), r.ib.end(), acb.begin(), acb.end()) != r.ib.end(),
	      "an ACB's SET_SH_REG and DISPATCH_DIRECT reach MEC as written");
	uint32_t bad = 0;
	Check(ValidateNativeIb(r.ib, &bad, NativeIbKind::Compute), "the compute-ring check takes them");
}

void TestComputeRingPackets() {
	Pm4Forwarder t;
	TestOracle    o;
	t.SetComputeQueue(true);
	t.SetComputeRing(true);
	t.SetNativeLabels(&o, kTrackerVa);
	t.SetFenceAddress(kFenceVa);
	o.plan = LabelOracle::Plan::Native;
	static uint32_t label = 0;
	const uint64_t  addr  = reinterpret_cast<uint64_t>(&label);
	std::vector<uint32_t> acb;
	Append(acb, IT_SET_SH_REG, {0x240u, 0x11u}, true);
	Append(acb, 0x16u /* IT_DISPATCH_INDIRECT */, {0x074063c0u, 0x5u, 0x41u}, true);
	Append(acb, IT_WRITE_DATA, {5u << 8u, static_cast<uint32_t>(addr), static_cast<uint32_t>(addr >> 32u), 1u}, true);
	AppendWait(acb, addr, 1);
	auto r = t.Forward(acb);
	Check(r.ok && r.stats.dispatches == 1, "compute-ring ACB forwarded");
	const auto pkts = Decode(r.ib);
	Check(FindFirst(pkts, IT_CONTEXT_CONTROL) == nullptr && FindFirst(pkts, IT_CLEAR_STATE) == nullptr,
	      "a compute ring gets no graphics preamble");
	Check(FindFirst(pkts, 0x42u) == nullptr, "no PFP_SYNC_ME on a compute ring");
	Check(FindFirst(pkts, 0x11u) == nullptr, "DISPATCH_INDIRECT is not rewritten through SET_BASE");
	const Packet* disp = FindFirst(pkts, 0x16u);
	Check(disp != nullptr && disp->compute && disp->body.size() == 3 && disp->body[0] == 0x074063c0u && disp->body[1] == 0x5u &&
	          disp->body[2] == 0x41u,
	      "the guest DISPATCH_INDIRECT is kept, with the compute shader bit");
	const Packet* sh = nullptr;
	for (const auto& p: pkts) {
		if (p.op == IT_SET_SH_REG && p.body.size() >= 2 && p.body[0] == 0x240u) {
			sh = &p;
		}
	}
	Check(sh != nullptr && sh->compute && sh->body[1] == 0x11u, "compute SH state is replayed with the shader bit");
	bool release_cs = false;
	bool wait_plain = false;
	for (const auto& p: pkts) {
		release_cs = release_cs || (p.op == 0x49u && p.compute && IsLabelEvent(p.body[0]));
		wait_plain = wait_plain || (p.op == 0x3Cu && !p.compute && p.body[1] == static_cast<uint32_t>(addr));
	}
	Check(release_cs && wait_plain && r.stats.waits_native == 1,
	      "the label release uses the compute shader bit, the guest wait goes to MEC as written");
	uint32_t bad = 0;
	Check(ValidateNativeIb(r.ib, &bad, NativeIbKind::Compute), "the IB passes the compute-ring check");
	Check(!ValidateNativeIb(r.ib, &bad, NativeIbKind::Gfx), "a compute-bit release is not a gfx-ring packet");

	// A PFP-engine wait goes to MEC as written too, any compare function the gfx CP takes: MEC's WAIT_REG_MEM and
	// WAIT_REG_MEM_64 never read ENGINE_SEL (microcode, stock and the PS5's). No PFP_SYNC_ME on MEC.
	static uint64_t label64 = 0;
	for (const bool wide: {false, true}) {
		const uint64_t        at = wide ? reinterpret_cast<uint64_t>(&label64) : addr;
		std::vector<uint32_t> pfp;
		Append(pfp, IT_WRITE_DATA, {5u << 8u, static_cast<uint32_t>(at), static_cast<uint32_t>(at >> 32u), 1u}, true);
		const uint32_t control = 5u | (1u << 4u) | (1u << 8u) | (2u << 25u); // >=, PFP, CACHE_POLICY 2
		std::vector<uint32_t> pk;
		if (wide) {
			Append(pk, 0x93u, {control, static_cast<uint32_t>(at), static_cast<uint32_t>(at >> 32u), 1u, 0u, 0xffu, 0u, 0x10u}, false);
		} else {
			Append(pk, 0x3Cu, {control, static_cast<uint32_t>(at), static_cast<uint32_t>(at >> 32u), 1u, 0xffu, 0x10u}, false);
		}
		pfp.insert(pfp.end(), pk.begin(), pk.end());
		auto rp = t.Forward(pfp);
		Check(rp.ok && rp.stats.waits_native == 1 && std::search(rp.ib.begin(), rp.ib.end(), pk.begin(), pk.end()) != rp.ib.end() &&
		          FindFirst(Decode(rp.ib), 0x42u) == nullptr,
		      wide ? "an ACB's PFP WAIT_REG_MEM_64 goes to MEC as written" : "an ACB's PFP WAIT_REG_MEM goes to MEC as written");
		Check(ValidateNativeIb(rp.ib, &bad, NativeIbKind::Compute), "and passes the compute-ring check");
	}

	std::vector<uint32_t> draw;
	Append(draw, IT_DRAW_INDEX_2, {3u, 0x40000000u, 0x2u, 3u, 0u}, false);
	Check(!t.Forward(draw).ok, "a draw in a compute-ring buffer is refused");

	// SQ_THREAD_TRACE_USERDATA_2/3 (dwords 0xc342/0xc343, offsets 0x342/0x343) and the rest of
	// USERDATA_0..7. Titles' ACBs write only these; refusing the opcode refused every ACB.
	std::vector<uint32_t> trace;
	Append(trace, IT_SET_UCONFIG_REG, {0x342u, 0x11u}, true);
	Append(trace, IT_SET_UCONFIG_REG, {0x343u, 0x22u}, true);
	Append(trace, IT_SET_UCONFIG_REG_INDEX, {0x340u, 0x1u}, true);
	Append(trace, IT_SET_UCONFIG_REG, {0x347u, 0x3u}, true);
	Append(trace, IT_DISPATCH_DIRECT, {1u, 1u, 1u, 1u}, true);
	auto rt = t.Forward(trace);
	Check(rt.ok && rt.stats.dispatches == 1 && rt.stats.uconfig_skipped == 4 && rt.skipped_uconfig.count(0x342u) == 1 &&
	          rt.skipped_uconfig.count(0x343u) == 1 && rt.skipped_uconfig.count(0x340u) == 1,
	      "profiler UCONFIG is dropped and the ACB still forwards");
	const auto trace_pkts = Decode(rt.ib);
	Check(FindFirst(trace_pkts, IT_SET_UCONFIG_REG) == nullptr && FindFirst(trace_pkts, IT_SET_UCONFIG_REG_INDEX) == nullptr,
	      "dropped UCONFIG is not in the compute IB");
	Check(ValidateNativeIb(rt.ib, &bad, NativeIbKind::Compute), "an ACB that only marked the profiler passes the check");

	std::vector<uint32_t> ge;
	Append(ge, IT_SET_UCONFIG_REG, {0x242u, 0x5u}, true); // VGT_PRIMITIVE_TYPE
	Append(ge, IT_DISPATCH_DIRECT, {1u, 1u, 1u, 1u}, true);
	auto rg = t.Forward(ge);
	Check(!rg.ok && rg.unknown_op == IT_SET_UCONFIG_REG, "geometry-engine UCONFIG still refuses a compute-ring buffer");
	std::vector<uint32_t> ge_index;
	Append(ge_index, IT_SET_UCONFIG_REG_INDEX, {0x20000243u, 0u}, true); // VGT_INDEX_TYPE, index 2
	Check(!t.Forward(ge_index).ok, "indexed geometry-engine UCONFIG still refuses a compute-ring buffer");
}

// A label the GPU cannot reach must not become a WAIT_REG_MEM or a RELEASE_MEM. The oracle saying
// "native" is not enough: that packet would read or write the dummy page.
bool WaitsOn(const std::vector<Packet>& pkts, uint64_t addr) {
	for (const auto& p: pkts) {
		if (p.op == 0x3Cu && p.body.size() >= 3 && p.body[1] == static_cast<uint32_t>(addr) &&
		    p.body[2] == static_cast<uint32_t>(addr >> 32u)) {
			return true;
		}
	}
	return false;
}

void TestUnreachableLabel() {
	Pm4Forwarder t;
	TestOracle    o;
	t.SetNativeLabels(&o, kTrackerVa);
	t.SetFenceAddress(kFenceVa);
	static uint32_t label = 0;
	const uint64_t  addr  = reinterpret_cast<uint64_t>(&label);
	o.unwritable          = addr;
	o.plan                = LabelOracle::Plan::Native;

	std::vector<uint32_t> dcb;
	Append(dcb, IT_DISPATCH_DIRECT, {1u, 1u, 1u, 1u}, false);
	Append(dcb, IT_WRITE_DATA, {5u << 8u, static_cast<uint32_t>(addr), static_cast<uint32_t>(addr >> 32u), 1u}, false);
	AppendWait(dcb, addr, 1);
	auto r = t.Forward(dcb);
	Check(r.ok && r.segments.size() == 2 && r.segments[1].held && r.segments[1].wait_len == 0 && o.asked == 0,
	      "a wait on a label this buffer writes on the CPU is held, with no native wait");
	const auto pkts = Decode(r.ib);
	Check(!HasLabelRelease(pkts, addr, 1u) && !WaitsOn(pkts, addr), "no GPU release and no GPU wait on an unreachable label");
	Check(!HasRef(r.refs, addr, 1, false), "an unreachable label is not added for residency");
	bool cpu = false;
	for (const auto& p: r.segments[0].points) {
		cpu = cpu || (p.kind == TrackerPoint::Kind::CpuWrite && p.addr == addr && p.data.size() == 1 && p.data[0] == 1u);
	}
	Check(cpu && r.segments[0].writes.size() == 1 && !r.segments[0].writes[0].gpu, "the tracker writes it");

	std::vector<uint32_t> bare;
	Append(bare, IT_DISPATCH_DIRECT, {1u, 1u, 1u, 1u}, false);
	AppendWait(bare, addr, 1);
	auto rb = t.Forward(bare);
	Check(rb.ok && o.asked == 1 && rb.segments.size() == 2 && rb.segments[1].held && rb.segments[1].wait_len == 0 &&
	          !WaitsOn(Decode(rb.ib), addr),
	      "an oracle native wait on an unreachable label stays on the CPU");
}

void TestGpuTimestamp() {
	using Libs::Graphics::NativeGpu::ValidateNativeIb;
	Pm4Forwarder t;
	TestOracle    o;
	t.SetNativeLabels(&o, kTrackerVa);
	t.SetFenceAddress(kFenceVa);

	std::vector<uint32_t> dcb;
	AppendReleaseMarker(dcb, 3, 2, 0x202000400ull, 0, 0x42); // clock + an interrupt
	Append(dcb, IT_DISPATCH_DIRECT, {1u, 1u, 1u, 1u}, false);
	AppendReleaseMarker(dcb, 3, 2, 0x202000408ull, 0, 0x43);
	auto r = t.Forward(dcb);
	Check(r.ok && r.stats.timestamps_native == 2 && r.stats.timestamps == 0 && r.stats.interrupts == 2, "two GPU timestamps");
	const auto pkts = Decode(r.ib);
	Check(HasGpuTimestamp(pkts, 0x202000400ull) && HasGpuTimestamp(pkts, 0x202000408ull), "both clocks are DATA_SEL 3");
	bool gfx_bit = true;
	uint32_t tracker = 0;
	for (const auto& p: pkts) {
		if (p.op == 0x49u && p.body[1] == (3u << 29u)) {
			gfx_bit = gfx_bit && !p.compute;
		}
		tracker += (p.op == 0x49u && p.body[2] == static_cast<uint32_t>(kTrackerVa)) ? 1u : 0u;
	}
	Check(gfx_bit && tracker == 2, "gfx timestamp has no shader bit; the first interrupt's tracker packet, then the end's");
	{
		const auto& ip = r.segments[0].points;
		uint32_t    dispatch_dw = 0;
		for (uint32_t dw = 0; dw < r.ib.size(); dw++) {
			if ((r.ib[dw] >> 30u) == 3u && ((r.ib[dw] >> 8u) & 0xffu) == IT_DISPATCH_DIRECT) {
				dispatch_dw = dw;
			}
		}
		Check(ip.size() == 3 && ip[0].kind == TrackerPoint::Kind::Interrupt && ip[1].kind == TrackerPoint::Kind::Interrupt &&
		          ip[0].dw < dispatch_dw && ip[1].dw == ip[2].dw && ip[1].dw > dispatch_dw,
		      "an interrupt fires before the GPU work after its release; the last shares the end packet");
	}
	{
		Pm4Forwarder late;
		TestOracle    lo;
		late.SetNativeLabels(&lo, kTrackerVa);
		late.SetFenceAddress(kFenceVa);
		late.SetInterruptsAtRelease(false);
		const auto  rl = late.Forward(dcb);
		const auto& lp = rl.segments[0].points;
		Check(rl.ok && lp.size() == 3 && lp[0].dw == lp[2].dw, "off: interrupts with a dispatch between them share the end packet");
	}
	uint32_t bad = 0;
	Check(ValidateNativeIb(r.ib, &bad, NativeIbKind::Gfx), "a GPU timestamp passes the gfx check");

	t.SetComputeRing(true);
	std::vector<uint32_t> acb;
	AppendReleaseMarker(acb, 3, 0, 0x202000410ull, 0, 0);
	Append(acb, IT_DISPATCH_DIRECT, {1u, 1u, 1u, 1u}, true);
	auto rc = t.Forward(acb);
	Check(rc.ok && rc.stats.timestamps_native == 1, "compute-ring timestamp forwarded");
	bool cs_bit = false;
	for (const auto& p: Decode(rc.ib)) {
		cs_bit = cs_bit || (p.op == 0x49u && p.body[1] == (3u << 29u) && p.compute);
	}
	Check(cs_bit && ValidateNativeIb(rc.ib, &bad, NativeIbKind::Compute), "compute timestamp carries the shader bit");
	Check(!ValidateNativeIb(rc.ib, &bad, NativeIbKind::Gfx), "that shader bit is not a gfx packet");

	// Not 8-byte aligned, or the GPU cannot reach it, or the CPU clock is requested: the tracker writes it.
	t.SetComputeRing(false);
	o.unwritable = 0x202000420ull;
	std::vector<uint32_t> cpu;
	AppendReleaseMarker(cpu, 3, 0, 0x202000420ull, 0, 0);
	AppendReleaseMarker(cpu, 3, 0, 0x202000424ull, 0, 0); // not qword aligned
	auto ru = t.Forward(cpu);
	Check(ru.stats.timestamps == 2 && ru.stats.timestamps_native == 0 && !HasGpuTimestamp(Decode(ru.ib), 0x202000420ull),
	      "an unreachable or unaligned timestamp stays on the tracker");
	bool saw_ts = false;
	for (const auto& p: ru.segments[0].points) {
		saw_ts = saw_ts || p.kind == TrackerPoint::Kind::Timestamp;
	}
	Check(saw_ts, "the tracker point is still there");

	o.unwritable = 0;
	t.SetCpuTimestamps(true);
	std::vector<uint32_t> host;
	AppendReleaseMarker(host, 3, 0, 0x202000430ull, 0, 0);
	auto rh = t.Forward(host);
	Check(rh.stats.timestamps == 1 && rh.stats.timestamps_native == 0 && !HasGpuTimestamp(Decode(rh.ib), 0x202000430ull),
	      "KYTY_NATIVE_GPU_CPU_TIMESTAMPS keeps the host clock on the tracker");

	std::vector<uint32_t> bad_data = {0xc0064900u, kFlushEvent, 3u << 29u, 0x1000u, 0u, 1u, 0u, 0u,
	                                  0xffff1000u, 0xffff1000u, 0xffff1000u, 0xffff1000u, 0xffff1000u, 0xffff1000u,
	                                  0xffff1000u, 0xffff1000u};
	Check(!ValidateNativeIb(bad_data, &bad, NativeIbKind::Gfx), "a timestamp with a data dword is rejected");
	std::vector<uint32_t> bad_align = {0xc0064900u, kFlushEvent, 3u << 29u, 0x1004u, 0u, 0u, 0u, 0u,
	                                   0xffff1000u, 0xffff1000u, 0xffff1000u, 0xffff1000u, 0xffff1000u, 0xffff1000u,
	                                   0xffff1000u, 0xffff1000u};
	Check(!ValidateNativeIb(bad_align, &bad, NativeIbKind::Gfx), "an unaligned GPU timestamp is rejected");
}

// Index of the first decoded packet that satisfies `pred`, or the packet count.
template <typename Pred>
size_t IndexOf(const std::vector<Packet>& pkts, Pred pred) {
	for (size_t i = 0; i < pkts.size(); i++) {
		if (pred(pkts[i])) {
			return i;
		}
	}
	return pkts.size();
}

void TestLabelWriteBackOnlyForCpu() {
	// A label the same buffer waits on is a GPU sync: its release keeps only the guest's cache actions.
	// One nobody in the buffer waits on keeps the added GLM and GL2 write-backs, so the CPU sees the
	// GPU's results by the time it sees the label. KYTY_NATIVE_GPU_LABEL_WB set picks another mode.
	if (const char* v = std::getenv("KYTY_NATIVE_GPU_LABEL_WB"); v != nullptr && v[0] != '\0') {
		return;
	}
	static uint32_t sync  = 0;
	static uint32_t done  = 0;
	const uint64_t  a     = reinterpret_cast<uint64_t>(&sync);
	const uint64_t  b     = reinterpret_cast<uint64_t>(&done);
	std::vector<uint32_t> dcb;
	Append(dcb, IT_DISPATCH_DIRECT, {1u, 1u, 1u, 1u}, false);
	AppendReleaseMarker(dcb, 1, 0, a, 1, 0);
	AppendWait(dcb, a, 1);
	Append(dcb, IT_DISPATCH_DIRECT, {2u, 1u, 1u, 1u}, false);
	AppendReleaseMarker(dcb, 1, 0, b, 1, 0);

	Pm4Forwarder t;
	TestOracle    o;
	t.SetNativeLabels(&o, kTrackerVa);
	t.SetFenceAddress(kFenceVa);
	auto r = t.Forward(dcb);
	Check(r.ok && r.stats.waits_native == 1 && r.stats.label_wb_stripped == 1, "the waited label's write-back is taken off");
	const auto pkts = Decode(r.ib);
	constexpr uint32_t wb      = (1u << 12u) | (1u << 21u);
	const auto         release = [&](uint64_t addr) {
		return IndexOf(pkts, [&](const Packet& p) {
			return p.op == 0x49u && p.body[1] == (1u << 29u) && p.body[2] == static_cast<uint32_t>(addr) && p.body[4] == 1u;
		});
	};
	const auto ra = release(a);
	const auto rb = release(b);
	Check(ra < pkts.size() && (pkts[ra].body[0] & wb) == 0u && (pkts[ra].body[0] & 0x3fu) == 0x28u,
	      "the GPU-waited label keeps the guest's event without write-backs");
	Check(rb < pkts.size() && (pkts[rb].body[0] & wb) == wb, "the label nobody here waits on keeps the write-backs");
}

// The title's own release whose label the same buffer waits on stays as the title wrote it from the start: the wait
// that takes the added write-backs off again is found ahead, so the packet is never a copy that differs.
void TestWaitedLabelAsWritten() {
	if (const char* v = std::getenv("KYTY_NATIVE_GPU_LABEL_WB"); v != nullptr && v[0] != '\0') {
		return;
	}
	static uint32_t sync  = 0;
	static uint32_t done  = 0;
	static uint32_t unmet = 0;
	const uint64_t  a     = reinterpret_cast<uint64_t>(&sync);
	const uint64_t  b     = reinterpret_cast<uint64_t>(&done);
	const uint64_t  c     = reinterpret_cast<uint64_t>(&unmet);
	constexpr uint32_t wb = (1u << 12u) | (1u << 21u);
	const auto event_of   = [&](const std::vector<Packet>& pkts, uint64_t addr, uint32_t nth = 0) {
		for (const auto& p: pkts) {
			if (p.op == 0x49u && p.body[2] == static_cast<uint32_t>(addr) && p.body[3] == static_cast<uint32_t>(addr >> 32u) && nth-- == 0) {
				return p.body[0];
			}
		}
		return 0xffffffffu;
	};

	std::vector<uint32_t> dcb;
	AppendGuestRelease(dcb, 1, 0, a, 1);
	Append(dcb, IT_DISPATCH_DIRECT, {1u, 1u, 1u, 1u}, false);
	AppendWait(dcb, a, 1);
	AppendGuestRelease(dcb, 1, 0, b, 1);
	Pm4Forwarder t;
	TestOracle    o;
	t.SetNativeLabels(&o, kTrackerVa);
	t.SetFenceAddress(kFenceVa);
	auto r = t.Forward(dcb);
	Check(r.ok && r.stats.waits_native == 1 && r.stats.label_wb_stripped == 1 && r.stats.label_wb_late == 0 && r.stats.changed_ops[0x49] == 1,
	      "the waited label's release is not a changed packet");
	const auto pkts = Decode(r.ib);
	Check(event_of(pkts, a) == 0x06000514u, "the waited label keeps the title's event");
	Check(event_of(pkts, b) == (0x06000514u | wb), "the label nobody here waits on gets the write-backs");

	// A wait the label's value does not meet is not the GPU's to run: the release keeps the write-backs.
	std::vector<uint32_t> other;
	AppendGuestRelease(other, 1, 0, c, 2);
	AppendWait(other, c, 1);
	Pm4Forwarder t2;
	TestOracle    o2;
	t2.SetNativeLabels(&o2, kTrackerVa);
	t2.SetFenceAddress(kFenceVa);
	auto r2 = t2.Forward(other);
	Check(r2.ok && r2.stats.label_wb_stripped == 0 && r2.stats.label_wb_late == 0 && event_of(Decode(r2.ib), c) == (0x06000514u | wb),
	      "a label whose wait its value does not meet keeps the write-backs");

	// Written twice before the wait: the second write decides the wait, the first keeps the write-backs.
	std::vector<uint32_t> twice;
	AppendGuestRelease(twice, 1, 0, a, 1);
	AppendGuestRelease(twice, 1, 0, a, 1);
	AppendWait(twice, a, 1);
	Pm4Forwarder t3;
	TestOracle    o3;
	t3.SetNativeLabels(&o3, kTrackerVa);
	t3.SetFenceAddress(kFenceVa);
	auto       r3 = t3.Forward(twice);
	const auto p3 = Decode(r3.ib);
	Check(r3.ok && r3.stats.label_wb_stripped == 1 && r3.stats.label_wb_late == 0 && event_of(p3, a, 0) == (0x06000514u | wb) &&
	          event_of(p3, a, 1) == 0x06000514u,
	      "of two writes of a label the one the wait reads goes as written");
}

void TestLabelsGpuOnly() {
	using Libs::Graphics::NativeGpu::ValidateNativeIb;
	// A label the GPU can reach is written by the GPU alone, in stream order, as on PS5. A CPU store at
	// the segment's tracker point would land after later writes to the same label (the next use's reset,
	// another ring) and could put the old value back.
	static uint32_t label = 0;
	const uint64_t  addr  = reinterpret_cast<uint64_t>(&label);
	const uint32_t  lo    = static_cast<uint32_t>(addr);
	const uint32_t  hi    = static_cast<uint32_t>(addr >> 32u);
	std::vector<uint32_t> dcb;
	Append(dcb, IT_DISPATCH_DIRECT, {1u, 1u, 1u, 1u}, false);
	AppendReleaseMarker(dcb, 1, 2, addr, 1, 0x21);                       // the label, with an interrupt
	Append(dcb, IT_WRITE_DATA, {(5u << 8u) | (2u << 30u), lo, hi, 0u}, false); // reset by the constant engine
	AppendWait(dcb, addr, 0);
	Append(dcb, IT_DISPATCH_DIRECT, {2u, 1u, 1u, 1u}, false);
	AppendReleaseMarker(dcb, 1, 0, addr, 2, 0);

	Pm4Forwarder t;
	TestOracle    o;
	t.SetNativeLabels(&o, kTrackerVa);
	t.SetFenceAddress(kFenceVa);
	auto r = t.Forward(dcb);
	Check(r.ok && r.segments.size() == 1 && o.asked == 0 && r.stats.waits_native == 1,
	      "the wait on the constant engine's reset passes through: the GPU writes it ahead of the wait");
	Check(r.stats.labels_native == 3 && r.stats.labels_cpu == 0 && r.stats.interrupts == 1,
	      "three GPU label writes, none by the tracker");
	const auto pkts = Decode(r.ib);
	const auto first = IndexOf(pkts, [&](const Packet& p) {
		return p.op == 0x49u && IsLabelEvent(p.body[0]) && p.body[1] == (1u << 29u) && p.body[2] == lo && p.body[4] == 1u;
	});
	const auto reset = IndexOf(pkts, [&](const Packet& p) { return p.op == IT_WRITE_DATA && p.body[1] == lo; });
	const auto wait  = IndexOf(pkts, [&](const Packet& p) { return p.op == 0x3Cu && p.body[1] == lo; });
	const auto last  = IndexOf(pkts, [&](const Packet& p) {
		return p.op == 0x49u && IsLabelEvent(p.body[0]) && p.body[1] == (1u << 29u) && p.body[2] == lo && p.body[4] == 2u;
	});
	Check(first < reset && reset < wait && wait < last && last < pkts.size(), "the GPU writes the label in stream order");
	Check((pkts[reset].body[0] >> 30u) == 0u && (pkts[reset].body[0] & (1u << 20u)) != 0 && pkts[reset].body[3] == 0u,
	      "the constant-engine WRITE_DATA runs on the micro engine, write confirmed");
	const auto& pts   = r.segments[0].points;
	uint32_t    wakes = 0;
	uint32_t    irqs  = 0;
	bool        cpu   = false;
	for (const auto& p: pts) {
		wakes += p.kind == TrackerPoint::Kind::Wake && p.addr == addr ? 1u : 0u;
		irqs += p.kind == TrackerPoint::Kind::Interrupt && p.ctx == 0x21 ? 1u : 0u;
		cpu = cpu || p.kind == TrackerPoint::Kind::CpuWrite || !p.data.empty();
		// Points ahead of a GPU wait are flushed by a tracker store before it, the rest at the end.
		Check(IsTrackerPacket(r.ib, p.dw), "every point sits at a tracker store");
	}
	Check(!cpu && wakes == 3 && irqs == 1 && pts.back().kind == TrackerPoint::Kind::End,
	      "the tracker wakes the label and raises the interrupt, and stores nothing");
	bool all_gpu = !r.segments[0].writes.empty();
	for (const auto& w: r.segments[0].writes) {
		all_gpu = all_gpu && w.gpu;
	}
	Check(all_gpu, "every write is reported as the GPU's");
	uint32_t bad = 0;
	Check(ValidateNativeIb(r.ib, &bad, NativeIbKind::Gfx), "the IB passes the gfx packet check");

	// On a compute ring the constant-engine write goes as written, with the compute bit: MEC never reads ENGINE_SEL.
	{
		Pm4Forwarder tc;
		TestOracle    oc;
		tc.SetComputeQueue(true);
		tc.SetComputeRing(true);
		tc.SetNativeLabels(&oc, kTrackerVa);
		tc.SetFenceAddress(kFenceVa);
		std::vector<uint32_t> acb;
		Append(acb, IT_DISPATCH_DIRECT, {1u, 1u, 1u, 1u}, true);
		Append(acb, IT_WRITE_DATA, {(5u << 8u) | (2u << 30u), lo, hi, 4u}, true);
		const auto rc = tc.Forward(acb);
		const auto pc = Decode(rc.ib);
		const auto* wd = FindFirst(pc, IT_WRITE_DATA);
		Check(rc.ok && wd != nullptr && wd->compute && wd->body[0] == ((5u << 8u) | (2u << 30u)) && rc.stats.labels_cpu == 0 &&
		          ValidateNativeIb(rc.ib, &bad, NativeIbKind::Compute),
		      "a compute-ring constant-engine write is the GPU's and passes the compute check");
	}

	// KYTY_NATIVE_GPU_TRACKER_WRITES=1: the old split. The tracker mirrors the GPU's label stores and
	// writes the constant engine's on its own, so the wait on that write is cut.
	Pm4Forwarder tm;
	TestOracle    om;
	tm.SetNativeLabels(&om, kTrackerVa);
	tm.SetFenceAddress(kFenceVa);
	tm.SetTrackerWrites(true);
	auto rm = tm.Forward(dcb);
	Check(rm.ok && rm.segments.size() == 2 && rm.segments[1].held && FindFirst(Decode(rm.ib), IT_WRITE_DATA) == nullptr,
	      "with tracker writes the constant-engine write is the tracker's and the wait is held");
	bool mirror = false;
	bool ce     = false;
	for (const auto& p: rm.segments[0].points) {
		mirror = mirror || (p.kind == TrackerPoint::Kind::CpuWrite && p.mirror && p.data.size() == 1 && p.data[0] == 1u);
		ce     = ce || (p.kind == TrackerPoint::Kind::CpuWrite && !p.mirror && p.data.size() == 1 && p.data[0] == 0u);
	}
	Check(mirror && ce && rm.stats.labels_cpu == 3, "the GPU label is mirrored and the reset written on the CPU");
}

void TestPlanRingWait() {
	// No pending write, label already in memory: a barrier. The GPU is not left waiting for a writer
	// that no submitted buffer will produce.
	Check(PlanRingWait(0, false, false, false, false, true, true) == RingWaitRelease::Barrier,
	      "a label already in memory is a barrier");
	Check(PlanRingWait(0, false, false, false, false, false, true) == RingWaitRelease::Hold,
	      "nothing known about the label: hold the segment on the CPU");
	// Same ring: the writer is already ahead in the batch, so the wait may go to the GPU before the CS.
	Check(PlanRingWait(1, true, true, true, false, false, true) == RingWaitRelease::GpuWait,
	      "same ring, writer ahead: real GPU wait");
	// Other ring: only after that writer's ioctl has returned.
	Check(PlanRingWait(1, true, true, false, false, false, true) == RingWaitRelease::Hold,
	      "other ring, writer not submitted yet: hold");
	Check(PlanRingWait(1, true, true, false, true, false, true) == RingWaitRelease::GpuWait,
	      "other ring, writer submitted: real GPU wait");
	// A pending write owns the address. Memory matching now is not enough: that write lands later.
	Check(PlanRingWait(1, false, true, false, true, true, true) == RingWaitRelease::Hold,
	      "a pending write that does not satisfy keeps the segment held");
	Check(PlanRingWait(2, false, true, true, true, true, true) == RingWaitRelease::Hold,
	      "a pending write of unknown value keeps the segment held");
	Check(PlanRingWait(1, true, true, false, true, false, false) == RingWaitRelease::Hold,
	      "no native wait form: do not tell the GPU to wait");
	// Other ring, writer submitted, but memory already holds a satisfying value: possibly stale from
	// the label's previous use, which the GPU wait would pass before the writer's ring runs.
	Check(PlanRingWait(1, true, true, false, true, true, true) == RingWaitRelease::Hold,
	      "other ring, memory already satisfies: hold until the writer lands");
	Check(PlanRingWait(1, true, true, true, false, true, true) == RingWaitRelease::GpuWait,
	      "same ring, memory already satisfies: the ring order still holds, real GPU wait");
	// A compute waiter whose pending writer is the gfx ring waits on the GPU before that CS.
	Check(PlanRingWait(0, false, false, false, false, false, true, true) == RingWaitRelease::Hold,
	      "no write emitted yet: hold, whoever wrote the label before");
	Check(PlanRingWait(1, true, true, false, false, false, true, true) == RingWaitRelease::GpuWait,
	      "gfx writer still in its batch: compute waits on the GPU");
	Check(PlanRingWait(1, true, true, false, false, true, true, true) == RingWaitRelease::Hold,
	      "gfx writer pending, memory already satisfies (stale): hold until it lands");
	Check(PlanRingWait(1, false, true, false, false, false, true, true) == RingWaitRelease::Hold,
	      "a gfx write that does not satisfy keeps the segment held");
	// A ring two guest queues share (the AGR queue in queue 0's gfx ring): another ring's writer may itself
	// wait for the other guest queue's work behind this waiter, so the wait stays held until it lands.
	Check(PlanRingWait(1, true, true, false, true, false, true, false, true) == RingWaitRelease::Hold,
	      "shared ring, other ring's writer submitted: hold until it lands");
	Check(PlanRingWait(1, true, true, true, false, false, true, false, true) == RingWaitRelease::GpuWait,
	      "shared ring, writer ahead in the same ring: real GPU wait");
	Check(PlanRingWait(0, false, false, false, false, true, true, false, true) == RingWaitRelease::Barrier,
	      "shared ring, the other ring's write landed and memory holds it: a barrier");
}

void TestSplitIbAtPackets() {
	using Libs::Graphics::NativeGpu::SplitIbAtPackets;
	std::vector<uint32_t> ib;
	Append(ib, IT_SET_CONTEXT_REG, {0x318u, 1u, 2u, 3u}, false); // 5 dwords
	ib.push_back(0xffff1000u);                                   // 1-dword filler
	Append(ib, IT_DRAW_INDEX_AUTO, {3u, 2u}, false);              // 3 dwords
	Append(ib, IT_SET_CONTEXT_REG, {0x31cu, 4u}, false);          // 3 dwords
	const auto pieces = SplitIbAtPackets(ib, 5);
	Check(pieces.size() == 3 && pieces[0] == std::make_pair<size_t, size_t>(0, 5) &&
	          pieces[1] == std::make_pair<size_t, size_t>(5, 4) && pieces[2] == std::make_pair<size_t, size_t>(9, 3),
	      "an IB is cut only between packets, fillers count as one dword");
	Check(SplitIbAtPackets(ib, 64).size() == 1, "a short IB stays whole");
	Check(SplitIbAtPackets(ib, 4).empty(), "a packet longer than a piece cannot be cut");
}

// SetExitGuard: a stop leaves the title's GPU work where it stands. On the gfx ring every segment starts
// with COND_EXEC on the abort word over a chain to the empty IB, and every guest wait the GPU gets is
// followed by one (an ME wait by PFP_SYNC_ME first: the PFP decides a COND_EXEC ahead of the ME). On a
// compute ring each guard skips to the next one or the segment's end on the run word.
void TestExitGuards() {
	constexpr uint64_t kAbort = 0x400000fff808ull, kRun = 0x400000fff80cull, kStub = 0x400000ffffe0ull;
	static uint32_t    label = 0;
	const uint64_t     addr  = reinterpret_cast<uint64_t>(&label);
	auto guards_at = [&](const std::vector<uint32_t>& ib) {
		std::vector<uint32_t> at;
		for (uint32_t dw = 0; dw + 9 <= ib.size(); dw++) {
			if (ib[dw] == Pkt3(0x22u, 4, false) && ib[dw + 1] == static_cast<uint32_t>(kAbort) && ib[dw + 4] == 4u &&
			    ib[dw + 5] == Pkt3(0x3Fu, 3, false) && ib[dw + 6] == static_cast<uint32_t>(kStub) &&
			    ib[dw + 8] == (8u | (1u << 20u) | (1u << 23u))) {
				at.push_back(dw);
			}
		}
		return at;
	};
	{
		Pm4Forwarder t;
		TestOracle    o;
		t.SetNativeLabels(&o, kTrackerVa);
		t.SetWaitsVerbatim(true);
		t.SetFenceAddress(kFenceVa);
		t.SetExitGuard(kAbort, kRun, kStub);
		o.plan = LabelOracle::Plan::Native;
		std::vector<uint32_t> dcb;
		Append(dcb, IT_DISPATCH_DIRECT, {1u, 1u, 1u, 1u}, false);
		AppendWait(dcb, addr, 1);
		Append(dcb, IT_DISPATCH_DIRECT, {2u, 1u, 1u, 1u}, false);
		Append(dcb, 0x3Cu, {3u | (1u << 4u) | (1u << 8u), static_cast<uint32_t>(addr), static_cast<uint32_t>(addr >> 32u), 2u, 0xffffffffu, 4u},
		       false);
		Append(dcb, IT_DISPATCH_DIRECT, {3u, 1u, 1u, 1u}, false);
		auto r = t.Forward(dcb);
		Check(r.ok && r.segments.size() == 1, "guarded buffer forwarded");
		const auto at = guards_at(r.ib);
		Check(at.size() == 3 && at[0] == r.segments[0].begin, "a guard opens the segment and one follows each GPU wait");
		Check(r.ib[at[1] - 2] == ((3u << 30u) | (0x42u << 8u)) && r.ib[at[1] - 9] == Pkt3(0x3Cu, 6, false),
		      "an ME wait, then PFP_SYNC_ME, then its guard");
		Check(r.ib[at[2] - 7] == Pkt3(0x3Cu, 6, false) && r.ib[at[2] - 6] == (3u | (1u << 4u) | (1u << 8u)), "a PFP wait's guard follows it at once");
		Check(r.segments[0].gpu_waits.size() == 2 && r.segments[0].gpu_waits[0].ref == 1u && r.segments[0].gpu_waits[1].ref == 2u,
		      "the segment names the waits it gives the GPU, in order");
		uint32_t bad = 0;
		Check(ValidateNativeIb(r.ib, &bad, NativeIbKind::Gfx), "guarded IB passes the gfx-ring check");

		// A held wait's segment opens with a guard too, and its native wait is followed by one.
		o.plan  = LabelOracle::Plan::Split;
		auto rs = t.Forward(dcb);
		Check(rs.segments.size() >= 2, "held segments");
		const auto ats = guards_at(rs.ib);
		for (const auto& seg: rs.segments) {
			Check(std::find(ats.begin(), ats.end(), seg.begin) != ats.end(), "every segment starts with a guard");
		}
		Check(rs.segments[1].held && std::find(ats.begin(), ats.end(), rs.segments[1].wait_dw + rs.segments[1].wait_len + 2u) != ats.end(),
		      "the held wait is followed by PFP_SYNC_ME and a guard");
		Check(ValidateNativeIb(rs.ib, &bad, NativeIbKind::Gfx), "held guarded IB passes the gfx-ring check");

		// Without SetExitGuard nothing changes.
		Pm4Forwarder plain;
		plain.SetNativeLabels(&o, kTrackerVa);
		o.plan = LabelOracle::Plan::Native;
		Check(guards_at(plain.Forward(dcb).ib).empty(), "no guards unless asked for");
	}
	{
		Pm4Forwarder t;
		TestOracle    o;
		t.SetComputeQueue(true);
		t.SetComputeRing(true);
		t.SetNativeLabels(&o, kTrackerVa);
		t.SetFenceAddress(kFenceVa);
		t.SetExitGuard(kAbort, kRun, kStub);
		o.plan = LabelOracle::Plan::Native;
		std::vector<uint32_t> acb;
		Append(acb, IT_SET_SH_REG, {0x240u, 0x11u}, true);
		AppendWait(acb, addr, 1);
		for (uint32_t i = 0; i < 2000; i++) { // 8000 dwords: a spacer guard every few thousand
			Append(acb, IT_SET_SH_REG, {0x241u, i, i}, true);
		}
		Append(acb, IT_DISPATCH_DIRECT, {1u, 1u, 1u, 1u}, true);
		auto r = t.Forward(acb);
		Check(r.ok && r.segments.size() == 1, "guarded compute buffer forwarded");
		const auto& g = r.segments[0].guards;
		Check(g.size() >= 4 && g[0] == r.segments[0].begin + 4u, "a compute segment opens with a guard, spacers follow");
		for (size_t i = 0; i < g.size(); i++) {
			Check(r.ib[g[i] - 4u] == Pkt3(0x22u, 4, true) && r.ib[g[i] - 3u] == static_cast<uint32_t>(kRun), "a compute guard is COND_EXEC on the run word");
			const uint32_t until = i + 1 < g.size() ? g[i + 1] - 4u : r.segments[0].end;
			Check(r.ib[g[i]] == until - g[i] - 1u && r.ib[g[i]] <= Libs::Graphics::NativeGpu::kExitGuardMaxSkip,
			      "each compute guard skips exactly to the next guard or the segment's end");
		}
		Check(FindFirst(Decode(r.ib), 0x42u) == nullptr && FindFirst(Decode(r.ib), 0x3Fu) == nullptr, "no PFP_SYNC_ME and no chain on MEC");
		uint32_t bad = 0;
		Check(ValidateNativeIb(r.ib, &bad, NativeIbKind::Compute), "guarded compute IB passes the compute-ring check");

		// The splitter keeps a COND_EXEC with what it skips.
		using Libs::Graphics::NativeGpu::SplitIbAtPackets;
		const auto parts = SplitIbAtPackets(r.ib, 6000);
		for (const auto& [from, len]: parts) {
			for (uint32_t gi: g) {
				Check(!(gi - 4u >= from && gi - 4u < from + len && gi + 1u + r.ib[gi] > from + len), "no part ends inside a guard's skip");
			}
		}
	}
}

void TestComputeRingForQueue() {
	Check(ComputeRingForQueue(0x20, 0x5u) == 0u && ComputeRingForQueue(0x21, 0x5u) == 2u &&
	          ComputeRingForQueue(0x22, 0x5u) == 0u,
	      "guest queues spread across the rings the kernel exposes");
	Check(ComputeRingForQueue(0x27, 0x1u) == 0u, "one compute ring: every queue shares it");
	Check(ComputeRingForQueue(0x20, 0u) == 0u, "no compute ring reported: ring 0");
}

// Gfx10 T# that counts into `bank` (word5 bit 25, word6[7:0]). The other words only have to pass
// the forwarder's plausibility checks.
std::array<uint32_t, 8> CountingT(uint32_t bank) {
	return {0x01234567u, 0x00a00000u, 0u, 0x90000000u, 0u, 0x02000000u, bank, 0u};
}

void AppendImage(std::vector<uint32_t>& dcb, uint32_t sh_offset, uint32_t bank) {
	const auto img = CountingT(bank);
	Append(dcb, IT_SET_SH_REG,
	       {sh_offset, img[0], img[1], img[2], img[3], img[4], img[5], img[6], img[7]}, false);
}

void TestLodUsageReport() {
	Check(ParseLodStatsMode(nullptr) == LodStatsMode::Usage && ParseLodStatsMode("") == LodStatsMode::Usage &&
	          ParseLodStatsMode("usage") == LodStatsMode::Usage,
	      "usage is the default LOD stats mode");
	Check(ParseLodStatsMode("all") == LodStatsMode::All && ParseLodStatsMode("fill") == LodStatsMode::All,
	      "all and fill keep the old fill");
	Check(ParseLodStatsMode("banks") == LodStatsMode::Banks && ParseLodStatsMode("even") == LodStatsMode::Even &&
	          ParseLodStatsMode("lo") == LodStatsMode::Lo && ParseLodStatsMode("hi") == LodStatsMode::Hi,
	      "the diagnostic modes stay selectable");

	std::bitset<256> banks;
	banks.set(0);
	banks.set(7);
	banks.set(255);
	alignas(8) uint8_t buf[0x840];
	std::memset(buf, 0xa5, sizeof(buf));
	const uint32_t used = WriteLodUsageReport(buf, sizeof(buf), banks);
	Check(used == 3, "three used records");
	Check(*reinterpret_cast<uint32_t*>(buf) == 1u, "header dword 0 is the report-present label");
	bool header_rest = true;
	for (uint32_t i = 1; i < 16; i++) {
		header_rest = header_rest && reinterpret_cast<uint32_t*>(buf)[i] == 0u;
	}
	Check(header_rest, "the rest of the 64-byte header is zero");
	auto record = [&](uint32_t bank) {
		uint64_t v = 0;
		std::memcpy(&v, buf + 64 + bank * 8, 8);
		return v;
	};
	Check(record(0) == 1ull && record(7) == 1ull && record(255) == 1ull, "a used bank is count 1, min mip 0");
	const uint8_t* used_bytes = buf + 64 + 7 * 8;
	Check(used_bytes[0] == 1 && used_bytes[1] == 0 && used_bytes[2] == 0 && used_bytes[3] == 0 && used_bytes[4] == 0 &&
	          used_bytes[5] == 0 && used_bytes[6] == 0 && used_bytes[7] == 0,
	      "a used record is the integer 1 (id byte and min-mip nibble clear)");
	Check(record(1) == 0x0F00000000000000ull && record(254) == 0x0F00000000000000ull,
	      "an unused bank is no-data with a zero sample count");
	const uint8_t* none = buf + 64 + 8;
	Check(none[0] == 0 && none[1] == 0 && none[2] == 0 && none[3] == 0 && none[4] == 0 && none[5] == 0 && none[6] == 0 &&
	          none[7] == 0x0F,
	      "no-data is nibble 59:56 = 0xF and nothing else");

	// A short buffer still gets a label and must not be written past.
	alignas(8) uint8_t tiny[64 + 16 + 4];
	std::memset(tiny, 0xa5, sizeof(tiny));
	std::bitset<256> one;
	one.set(1);
	Check(WriteLodUsageReport(tiny, 64 + 16, one) == 1, "one record fits in a two-record buffer");
	Check(tiny[64 + 16] == 0xa5 && tiny[64 + 17] == 0xa5, "the report stops at the caller's size");
	uint64_t first = 0;
	uint64_t second = 0;
	std::memcpy(&first, tiny + 64, 8);
	std::memcpy(&second, tiny + 72, 8);
	Check(first == 0x0F00000000000000ull && second == 1ull, "bank 1 is the second record");
}

void TestLodStatsHandoff() {
	LodStatsHandoff  handoff;
	std::bitset<256> banks;
	banks.set(4);
	handoff.Push(0x210000040ull, banks);
	std::bitset<256> got;
	Check(handoff.Take(0x210000040ull, got) && got.count() == 1 && got.test(4), "take returns the published banks");
	Check(!handoff.Take(0x210000040ull, got), "a report is delivered once");
	Check(!handoff.Take(0x210000080ull, got), "an unknown buffer has no report");

	banks.set(5);
	handoff.Push(0x1000, banks);
	std::bitset<256> later;
	later.set(9);
	handoff.Push(0x1000, later);
	Check(handoff.Take(0x1000, got) && got.test(4) && got.test(5) && !got.test(9), "the older report for an address is first");
	Check(handoff.Take(0x1000, got) && got.test(9) && !got.test(4), "then the newer one");

	// The forwarder publishes on the pipeline thread; the command processor takes on its own thread.
	LodStatsHandoff        shared;
	std::atomic<uint32_t>  matches {0};
	std::thread            producer([&] {
		for (uint32_t i = 0; i < 200; i++) {
			std::bitset<256> b;
			b.set(i % 256);
			shared.Push(static_cast<uint64_t>(i + 1), b);
		}
	});
	std::thread            consumer([&] {
		for (uint32_t i = 0; i < 200; i++) {
			std::bitset<256> b;
			bool             got_one = false;
			for (uint32_t spin = 0; spin < 10000000u && !got_one; spin++) {
				got_one = shared.Take(static_cast<uint64_t>(i + 1), b);
			}
			matches += got_one && b.test(i % 256) ? 1u : 0u;
		}
	});
	producer.join();
	consumer.join();
	Check(matches.load() == 200, "concurrent publish and take do not drop or tear a report");
}

void TestLodBankScan() {
	Pm4Forwarder t;
	t.SetLodBankScan(true);
	// A 2D T# at 0x123456700 counting into bank 7 (word5 bit 25, MIN_LOD_WARN 0x100) in PS user data
	// 0-7, and the same image without MIP_STATS_CNT_EN (bank 9) in GS user data 0-7.
	const uint32_t counting[8] = {0x01234567u, 0x00a00000u, 0u, 0x90000000u, 0u, 0x02010000u, 0x7u, 0u};
	const uint32_t silent[8]   = {0x01234567u, 0x00a00000u, 0u, 0x90000000u, 0u, 0x00010000u, 0x9u, 0u};
	std::vector<uint32_t> dcb;
	Append(dcb, IT_SET_SH_REG, {0x00Cu, counting[0], counting[1], counting[2], counting[3], counting[4], counting[5], counting[6], counting[7]}, false);
	Append(dcb, IT_SET_SH_REG, {0x08Cu, silent[0], silent[1], silent[2], silent[3], silent[4], silent[5], silent[6], silent[7]}, false);
	Append(dcb, 0x2Du /* IT_DRAW_INDEX_AUTO */, {3u, 2u}, false);
	Append(dcb, 0x8Eu /* IT_GET_LOD_STATS */, {0x840u, 0x10000040u, 0x2u, 0x80000u}, false);
	auto r = t.Forward(dcb);
	Check(r.ok && r.lod_scans.size() == 1, "one LOD bank scan per GET_LOD_STATS");
	const auto& s = r.lod_scans[0];
	Check(s.addr == 0x210000040ull, "scan names the packet's buffer");
	Check(s.banks.count() == 1 && s.banks.test(7) && s.counting == 1 && s.inline_ud == 1, "only the counting T#'s bank");
	Check(s.min_lod_warn.size() == 1 && s.min_lod_warn.count(0x100u) == 1, "MIN_LOD_WARN from word5[19:8]");
	// Banks start over after the packet.
	std::vector<uint32_t> next;
	Append(next, 0x8Eu /* IT_GET_LOD_STATS */, {0x840u, 0x10000040u, 0x2u, 0x80000u}, false);
	auto r2 = t.Forward(next);
	Check(r2.lod_scans.size() == 1 && r2.lod_scans[0].banks.none(), "no draws, no banks");
}

void TestLodBankSources() {
	Pm4Forwarder t;
	t.SetLodBankScan(true);
	// A zero-size GET_LOD_STATS is the per-frame disable. It is not a report the game reads, so the
	// banks sampled before it stay in the window until the next real report.
	std::vector<uint32_t> first;
	AppendImage(first, 0x00Cu, 3);
	Append(first, 0x2Du /* IT_DRAW_INDEX_AUTO */, {3u, 2u}, false);
	Append(first, 0x8Eu /* IT_GET_LOD_STATS */, {0u, 0u, 0u, 0u}, false);
	auto r0 = t.Forward(first);
	Check(r0.ok && r0.lod_scans.empty(), "a zero-size GET_LOD_STATS does not close the window");

	// VS user data loaded indirectly, plus ES/HS/LS inline, plus a T# in a descriptor table and one
	// in the table that table points at, plus the PS USER_DATA_ADDR spill table.
	const auto vs = CountingT(21);
	std::vector<uint32_t> pairs;
	for (uint32_t i = 0; i < 8; i++) {
		pairs.push_back(0x04Cu + i);
		pairs.push_back(vs[i]);
	}
	const auto     nested = CountingT(28);
	const uint32_t nested_words[8] = {nested[0], nested[1], nested[2], nested[3], nested[4], nested[5], nested[6], nested[7]};
	const uint32_t table_words[8]  = {0x00000400u, 0x2u, 0u, 0u, 0u, 0u, 0u, 0u}; // -> 0x200000400
	const auto     spill_img = CountingT(27);
	const uint32_t spill_words[8] = {spill_img[0], spill_img[1], spill_img[2], spill_img[3],
	                                 spill_img[4], spill_img[5], spill_img[6], spill_img[7]};
	const uint32_t silent[8] = {0x01234567u, 0x00a00000u, 0u, 0x90000000u, 0u, 0x00010000u, 0x9u, 0u};

	std::vector<uint32_t> dcb;
	AppendIndirect(dcb, IT_SET_SH_REG_INDIRECT, pairs);
	AppendImage(dcb, 0x0CCu, 22); // ES
	AppendImage(dcb, 0x10Cu, 23); // HS
	AppendImage(dcb, 0x14Cu, 24); // LS
	// PS user data 0-1 is the descriptor table; user data 8-15 is an inline T#.
	const auto inline_ps = CountingT(30);
	Append(dcb, IT_SET_SH_REG,
	       {0x00Cu, 0x00000100u, 0x2u, 0u, 0u, 0u, 0u, 0u, 0u, inline_ps[0], inline_ps[1], inline_ps[2], inline_ps[3],
	        inline_ps[4], inline_ps[5], inline_ps[6], inline_ps[7]},
	       false);
	Append(dcb, IT_SET_SH_REG, {0x002u, 0x00010000u, 0x2u}, false); // USER_DATA_ADDR -> 0x200010000
	Append(dcb, IT_SET_SH_REG, {0x08Cu, silent[0], silent[1], silent[2], silent[3], silent[4], silent[5], silent[6], silent[7]}, false);
	Append(dcb, 0x2Du /* IT_DRAW_INDEX_AUTO */, {3u, 2u}, false);
	// Compute user data, sampled by the dispatch in the same window.
	AppendImage(dcb, 0x240u, 25);
	Append(dcb, IT_DISPATCH_DIRECT, {1u, 1u, 1u, 0u}, true);
	Append(dcb, 0x8Eu /* IT_GET_LOD_STATS */, {0x840u, 0x10000040u, 0x2u, 0x80000u}, false);

	struct Tables {
		uint64_t        addr[3];
		const uint32_t* words[3];
		size_t          count[3];
	};
	Tables tables {{0x200000100ull, 0x200000400ull, 0x200010000ull},
	                     {table_words, nested_words, spill_words},
	                     {8, 8, 8}};
	t.SetLodGuestRead(
	    [](uint64_t addr, uint32_t* dst, size_t dwords, void* user) -> size_t {
		    const auto* tabs = static_cast<const Tables*>(user);
		    for (int i = 0; i < 3; i++) {
			    if (addr == tabs->addr[i]) {
				    const size_t n = std::min(dwords, tabs->count[i]);
				    std::memcpy(dst, tabs->words[i], n * sizeof(uint32_t));
				    return n;
			    }
		    }
		    return 0;
	    },
	    &tables);
	auto r = t.Forward(dcb);
	Check(r.ok && r.lod_scans.size() == 1, "the real report closes the window");
	const auto& s = r.lod_scans[0];
	Check(s.banks.test(3), "banks from the previous DCB are still in the window");
	Check(s.banks.test(21), "a T# loaded into VS user data by SET_SH_REG_INDIRECT counts");
	Check(s.banks.test(22) && s.banks.test(23) && s.banks.test(24), "ES, HS and LS user data count");
	Check(s.banks.test(30), "an inline T# beside a table pointer counts");
	Check(s.banks.test(28), "a T# in a table reached through another table counts");
	Check(s.banks.test(27), "a T# in the USER_DATA_ADDR spill table counts");
	Check(s.banks.test(25), "a dispatch's COMPUTE_USER_DATA T# counts");
	Check(s.banks.count() == 9, "exactly the sampled banks");
	Check(!s.banks.test(9), "a T# without MIP_STATS_CNT_EN is not a sampled bank");
}

// CP register shadowing (Pm4Forwarder::SetCpShadow).
using Libs::Graphics::NativeGpu::CpShadowBatch;
using Libs::Graphics::NativeGpu::CpShadowMode;
using Libs::Graphics::NativeGpu::CpShadowPiece;
using Libs::Graphics::NativeGpu::CpShadowTailOk;
using Libs::Graphics::NativeGpu::EmitCpShadowOff;
using Libs::Graphics::NativeGpu::kCpShadowBytes;
using Libs::Graphics::NativeGpu::kCpShadowContextDw;
using Libs::Graphics::NativeGpu::kCpShadowDwords;
using Libs::Graphics::NativeGpu::kCpShadowOff;
using Libs::Graphics::NativeGpu::kCpShadowShDw;
using Libs::Graphics::NativeGpu::kCpShadowUconfigDw;
using Libs::Graphics::NativeGpu::SetCpShadowValidation;

constexpr uint64_t kTestShadowVa = 0x400003F80000ull; // where the backend puts S (NativeSubmitter::CpShadowVa)
constexpr uint32_t IT_PFP_SYNC_ME = 0x42;
constexpr uint32_t IT_LOAD_UC     = 0x5E;
constexpr uint32_t IT_LOAD_SH     = 0x5F;
constexpr uint32_t IT_LOAD_CX     = 0x61;

using Regs = std::vector<std::pair<uint32_t, uint32_t>>;
// libSceAgc's start state (Pm4Forwarder::LoadStartState) of a test.
void Start(Pm4Forwarder& t, const Regs& cx, const Regs& sh, const Regs& uc) {
	t.LoadStartState(cx, sh, uc);
}

// A toy gfx CP for CP shadowing: the registers of the three classes, S at kTestShadowVa in Mesa's layout,
// CONTEXT_CONTROL's load and shadow enables, and a shadow base per class (context, UCONFIG, gfx SH, CS SH) that a
// LOAD with that class's loading on sets. Every job starts without bases, which is stricter than the board, and
// a shadowed write of a class without a base fails the test (on the board it goes near VA 0: a VM fault).
// CLEAR_STATE CMD 0 resets the context to a fake clear state; any other command fails (it never reaches the GPU).
// A COND_EXEC is false (no stop armed): the exit guards' chains are skipped.
struct ToyCp {
	enum Cls { kCtx = 0, kUc = 1, kGsh = 2, kCsh = 3 };
	std::array<uint32_t, 0x400> cx {};
	std::array<uint32_t, 0x400> sh {};
	std::array<uint32_t, 0x400> uc {};
	std::vector<uint32_t>       s = std::vector<uint32_t>(Libs::Graphics::NativeGpu::kCpShadowReserveBytes / 4u, 0u); // S, then P
	uint32_t                    load   = 0;
	uint32_t                    shadow = 0;
	std::array<bool, 4>         base {};
	uint32_t                    loads = 0; // LOADs that loaded
	uint32_t                    dmas  = 0; // DMA_DATA copies
	// SetCpShadowWaitOff: every WAIT_REG_MEM runs with shadowing off (a hang there must leave the CP outside a shadow
	// region when amdgpu resets the queue); `waits` counts them.
	bool                        waits_unshadowed = false;
	uint32_t                    waits            = 0;
	// A title's COND_EXEC flag in host memory (flag_va, *flag): read by its COND_EXEC, cleared by its DMA_DATA of data.
	uint64_t                    flag_va = 0;
	uint32_t*                   flag    = nullptr;

	bool InS(uint64_t va) const { return va >= kTestShadowVa && va < kTestShadowVa + 4ull * s.size(); }
	static uint32_t Bit(int c) { return c == kCtx ? 1u << 1u : c == kUc ? 1u << 15u : c == kGsh ? 1u << 16u : 1u << 24u; }
	static uint32_t Region(int c) { return c == kCtx ? kCpShadowContextDw : c == kUc ? kCpShadowUconfigDw : kCpShadowShDw; }
	static uint32_t Csb(uint32_t off) { return 0xc5b00000u | off; }
	std::array<uint32_t, 0x400>& Regs(int c) { return c == kCtx ? cx : c == kUc ? uc : sh; }
	void Write(int c, uint32_t off, uint32_t v) {
		Check(off < 0x400u, "toy CP: a register below 0x400");
		Regs(c)[off] = v;
		if ((shadow & Bit(c)) != 0) {
			Check(base[c], "a shadowed write has its class's base in this job (else a VM fault near VA 0)");
			s[Region(c) + off] = v;
		}
	}
	void Run(std::span<const uint32_t> ib) {
		for (size_t dw = 0; dw < ib.size();) {
			const uint32_t h = ib[dw];
			Check((h >> 30u) == 3u, "toy CP: a type-3 packet");
			const uint32_t size = PacketSizeDw(h);
			Check(dw + size <= ib.size(), "toy CP: the packet fits");
			const uint32_t  op = (h >> 8u) & 0xffu;
			const uint32_t* b  = ib.data() + dw + 1;
			const uint32_t  n  = size - 1u;
			const bool      cs = (h & 2u) != 0;
			switch (op) {
				case IT_CONTEXT_CONTROL:
					load   = (b[0] >> 31u) != 0 ? b[0] & 0x7fffffffu : load;
					shadow = (b[1] >> 31u) != 0 ? b[1] & 0x7fffffffu : shadow;
					break;
				case IT_CLEAR_STATE:
					Check(n >= 1 && b[0] == 0u, "toy CP: only CLEAR_STATE 0 reaches the GPU");
					for (uint32_t i = 0; i < 0x400u; i++) {
						cx[i] = Csb(i); // S untouched (probe shadow-pushpop)
					}
					break;
				case IT_SET_CONTEXT_REG:
					for (uint32_t i = 1; i < n; i++) {
						Write(kCtx, (b[0] & 0xffffu) + i - 1u, b[i]);
					}
					break;
				case IT_SET_SH_REG:
					for (uint32_t i = 1; i < n; i++) {
						Write(cs ? kCsh : kGsh, (b[0] & 0xffffu) + i - 1u, b[i]); // the class follows the header (probe shadow)
					}
					break;
				case IT_SET_UCONFIG_REG:
				case IT_SET_UCONFIG_REG_INDEX:
					for (uint32_t i = 1; i < n; i++) {
						Write(kUc, (b[0] & 0xffffu) + i - 1u, b[i]);
					}
					break;
				case IT_SET_CONTEXT_REG_INDIRECT:
				case IT_SET_SH_REG_INDIRECT:
				case IT_SET_UCONFIG_REG_INDIRECT: {
					const uint64_t at    = (static_cast<uint64_t>(b[1]) << 32u) | (b[0] & ~3u);
					const auto*    pairs = InS(at) ? s.data() + (at - kTestShadowVa) / 4u : reinterpret_cast<const uint32_t*>(at); // a table of ours in S's area
					const int   c     = op == IT_SET_CONTEXT_REG_INDIRECT ? kCtx : op == IT_SET_UCONFIG_REG_INDIRECT ? kUc : (cs ? kCsh : kGsh);
					for (uint32_t k = 0; k < (b[3] & 0x3fffu); k++) {
						Write(c, pairs[2 * k] & 0xffffu, pairs[2 * k + 1]); // read when the CP gets here
					}
					break;
				}
				case IT_LOAD_UC:
				case IT_LOAD_SH:
				case IT_LOAD_CX: {
					const int c = op == IT_LOAD_CX ? kCtx : op == IT_LOAD_UC ? kUc : (cs ? kCsh : kGsh);
					if ((load & Bit(c)) == 0) {
						break; // loading off: neither loads nor moves the base (probe shadow, SHADOW_LOAD=0)
					}
					const uint64_t va = b[0] | (static_cast<uint64_t>(b[1]) << 32u);
					Check(va == kTestShadowVa + 4ull * Region(c), "toy CP: a LOAD from its class's region of S");
					base[c] = true;
					loads++;
					for (uint32_t i = 2; i + 1 < n; i += 2) {
						for (uint32_t j = 0; j < b[i + 1]; j++) {
							Check(b[i] + j < 0x400u, "toy CP: a LOAD range below 0x400");
							Regs(c)[b[i] + j] = s[Region(c) + b[i] + j];
						}
					}
					break;
				}
				case 0x3Fu: // INDIRECT_BUFFER: an IB2 call runs and comes back, a chain ends this IB
					if ((b[2] & (1u << 20u)) != 0) {
						return;
					}
					Run(std::span<const uint32_t>(reinterpret_cast<const uint32_t*>((static_cast<uint64_t>(b[1]) << 32u) | b[0]),
					                              b[2] & 0xfffffu));
					break;
				case 0x50u: { // DMA_DATA: memory to memory, only inside S and P here
					const uint64_t src = b[1] | (static_cast<uint64_t>(b[2]) << 32u);
					const uint64_t dst = b[3] | (static_cast<uint64_t>(b[4]) << 32u);
					if (flag != nullptr && dst == flag_va && ((b[0] >> 29u) & 3u) == 2u) { // the title's flag, from data
						*flag = b[1];
						break;
					}
					const uint32_t len = b[5] & 0x3ffffffu;
					Check(src >= kTestShadowVa && dst >= kTestShadowVa && src + len <= kTestShadowVa + 4ull * s.size() &&
					          dst + len <= kTestShadowVa + 4ull * s.size(),
					      "toy CP: a DMA_DATA inside S and P");
					std::copy_n(s.begin() + static_cast<std::ptrdiff_t>((src - kTestShadowVa) / 4u), len / 4u,
					            s.begin() + static_cast<std::ptrdiff_t>((dst - kTestShadowVa) / 4u));
					dmas++;
					break;
				}
				case 0x1Eu: { // ATOMIC_MEM: the display-DCC fix's AND on a word in S's area
					const uint64_t at = b[1] | (static_cast<uint64_t>(b[2]) << 32u);
					if (!InS(at) && (b[0] & 0x7fu) == 0x67u) {
						break; // libSceAgc's swap of its push and pop flags, in the title's memory
					}
					Check((b[0] & 0x7fu) == 0x55u && InS(at), "toy CP: an ATOMIC_MEM AND in S's area");
					s[(at - kTestShadowVa) / 4u] &= b[3];
					break;
				}
				case 0x3Cu: // WAIT_REG_MEM and WAIT_REG_MEM_64: met at once here
				case 0x93u:
					waits++;
					if (waits_unshadowed) {
						Check(shadow == 0u, "a GPU wait runs with shadowing off");
					}
					break;
				case 0x22u: { // COND_EXEC: on a word in S's area as the CP does; an exit guard's abort word is 0 (no stop
				             // armed), so the dwords it guards are skipped
					const uint64_t at = b[0] | (static_cast<uint64_t>(b[1]) << 32u);
					const bool     on = flag != nullptr && at == flag_va ? *flag != 0u : InS(at) && s[(at - kTestShadowVa) / 4u] != 0u;
					if (!on) {
						dw += b[3];
					}
					break;
				}
				default: break;
			}
			dw += size;
		}
	}
	// One job of ours: no bases at its start, shadowing off at its end.
	void Job(std::span<const uint32_t> ib) {
		base = {};
		Run(ib);
		Check(shadow == 0u, "a job ends with shadowing off (else another process's SETs land at our VA)");
	}
	// gamescope between our jobs: RADV's preamble, then its own state.
	void Foreign() {
		std::vector<uint32_t> ib = {0xc0012800u, 0x80000000u, 0x80000000u, 0xc0001200u, 0u};
		Append(ib, IT_SET_CONTEXT_REG, {0x10Fu, 0xdead0001u}, false);
		Append(ib, IT_SET_SH_REG, {0x00Cu, 0xdead0002u}, false);
		Append(ib, IT_SET_SH_REG, {0x240u, 0xdead0003u}, true);
		Append(ib, IT_SET_UCONFIG_REG, {0x24Au, 0xdead0004u}, false);
		Job(ib);
	}
	// S as the backend seeds it when CP shadowing comes on.
	void Seed(Pm4Forwarder& t) {
		std::fill(s.begin(), s.end(), 0u);
		t.WriteCpShadowImage(std::span<uint32_t>(s.data(), kCpShadowDwords),
		                     std::span<uint32_t>(s.data() + Libs::Graphics::NativeGpu::kCpShadowSaveOffset / 4u,
		                                         Libs::Graphics::NativeGpu::kCpShadowSaveBytes / 4u));
		const auto fix = Libs::Graphics::NativeGpu::CpShadowFixTables();
		std::copy(fix.begin(), fix.end(), s.begin() + Libs::Graphics::NativeGpu::kCpShadowDccFixOffset / 4u);
	}
};

// A job from a piece of ours: the piece and the end every gfx job gets.
std::vector<uint32_t> AsJob(std::span<const uint32_t> piece) {
	std::vector<uint32_t> job(piece.begin(), piece.end());
	EmitCpShadowOff(job);
	return job;
}

std::vector<uint32_t> Segment(const Pm4ForwardResult& r, size_t k) {
	return std::vector<uint32_t>(r.ib.begin() + r.segments[k].begin, r.ib.begin() + r.segments[k].end);
}

// The LOAD ranges of the first LOAD of `op` (with the compute header when `cs`) in `pkts`, as (offset, count).
std::vector<std::pair<uint32_t, uint32_t>> LoadRanges(const std::vector<Packet>& pkts, uint32_t op, bool cs) {
	std::vector<std::pair<uint32_t, uint32_t>> out;
	for (const auto& p: pkts) {
		if (p.op == op && p.compute == cs) {
			for (size_t i = 2; i + 1 < p.body.size(); i += 2) {
				out.emplace_back(p.body[i], p.body[i + 1]);
			}
			break;
		}
	}
	return out;
}

bool SetsReg(const std::vector<Packet>& pkts, uint32_t op, uint32_t off) {
	for (const auto& p: pkts) {
		if (p.op == op && !p.body.empty() && (p.body[0] & 0xffffu) <= off && off < (p.body[0] & 0xffffu) + p.body.size() - 1u) {
			return true;
		}
	}
	return false;
}

// The end of every gfx job, and the tail check the submitter runs on each one.
void TestCpShadowExits() {
	Check(kCpShadowOff[0] == Pkt3(IT_CONTEXT_CONTROL, 2, false) && kCpShadowOff[1] == 0x80000000u && kCpShadowOff[2] == 0x80000000u &&
	          std::all_of(kCpShadowOff.begin() + 3, kCpShadowOff.end(), [](uint32_t v) { return v == 0xffff1000u; }),
	      "the postamble, empty trampoline and exit stub: CONTEXT_CONTROL off/off and five fillers");
	std::vector<uint32_t> ib;
	Append(ib, IT_SET_CONTEXT_REG, {0x10u, 1u}, false);
	Check(!CpShadowTailOk(ib) && !CpShadowTailOk({}), "an IB without the postamble is refused");
	EmitCpShadowOff(ib);
	Check(ib.size() == 11 && CpShadowTailOk(ib), "with it, it passes");
	ib.push_back(0xffff1000u);
	Check(CpShadowTailOk(ib), "padding after it too");
	std::vector<uint32_t> chain = {0xc0053c00u, 0x115u, 0x1000u, 0u, 1u, ~0u, 4u, Pkt3(0x3Fu, 3, false), 0x2000u, 0x4000u, 8u | (1u << 20u) | (1u << 23u)};
	Check(CpShadowTailOk(chain), "a stream head's wait and chain passes: its job ends where the stream does");
	std::vector<uint32_t> guard = {Pkt3(0x22u, 4, false), 0x808u, 0x4000u, 0u, 4u, Pkt3(0x3Fu, 3, false), 0x1000u, 0x4000u,
	                               8u | (1u << 20u) | (1u << 23u)};
	Check(!CpShadowTailOk(guard), "an exit guard's chain does not: without a stop the IB goes on behind it");
	std::vector<uint32_t> call = {Pkt3(0x3Fu, 3, false), 0x2000u, 0x4000u, 8u | (1u << 23u)};
	Check(!CpShadowTailOk(call), "nor does an IB2 call");
}

// The shadow preamble: its packets in order, the LOAD runs from the copy's keys, what is SET instead, the anchors,
// and the packet check.
// Gated load mode: no CLEAR_STATE, the load control left as amdgpu set it for the job (bit 31 clear) and shadowing on,
// then the LOADs, the context's taking every register a CLEAR_STATE resets; a forced preamble (after an AGR buffer) is
// the full one once.
// The default packet check, a blacklist: the board's known killers refused, anything else as the title wrote it.
void TestValidateBlacklist() {
	using Libs::Graphics::NativeGpu::SetNativeIbValidation;
	SetNativeIbValidation(false);
	auto ok = [](std::vector<uint32_t> ib, NativeIbKind kind) { return ValidateNativeIb(ib, nullptr, kind); };
	Check(ok({Pkt3(0x35u, 4, false), 1u, 0u, 3u, 0u}, NativeIbKind::Gfx) && ok({0xc0032200u, 0x1000u, 0x2u, 0u, 4u}, NativeIbKind::Gfx) &&
	          ok({Pkt3(0x2Au, 1, false), 0u}, NativeIbKind::Gfx),
	      "a draw, a title's COND_EXEC and a packet the strict check never saw pass");
	Check(!ok({Pkt3(0x2Du, 2, false), 3u, 0u}, NativeIbKind::Compute) && !ok({Pkt3(0x3Fu, 3, true), 0x1000u, 0x2u, 8u | (1u << 20u) | (1u << 23u)}, NativeIbKind::Compute),
	      "a draw or an IB on MEC");
	Check(!ok({Pkt3(0x98u, 1, false), 0u}, NativeIbKind::Gfx) && !ok({Pkt3(0xA2u, 1, false), 0u}, NativeIbKind::Gfx) &&
	          !ok({Pkt3(0x68u, 2, false), 0x10u, 0u}, NativeIbKind::Gfx),
	      "kernel and queue-management packets");
	Check(!ok({Pkt3(0x37u, 4, false), 0u, 0x2c00u, 0u, 1u}, NativeIbKind::Gfx) && !ok({Pkt3(0x40u, 5, false), 0u | (5u << 8u), 0x2c00u, 0u, 0x1000u, 0x2u}, NativeIbKind::Gfx) &&
	          !ok({Pkt3(0x3Cu, 6, false), 3u, 0x2c00u, 0u, 1u, ~0u, 4u}, NativeIbKind::Gfx),
	      "register writes, register reads and register waits");
	Check(!ok({Pkt3(0x45u, 8, false), 0x10u, 0x1000u, 0x2u, 1u, ~0u, 0x2c00u, 0u, 1u}, NativeIbKind::Gfx) &&
	          !ok({Pkt3(0x45u, 8, false), 0x100u, 0x2c00u, 0u, 1u, ~0u, 0x1000u, 0x2u, 1u}, NativeIbKind::Gfx) &&
	          ok({Pkt3(0x45u, 8, false), 0x110u, 0x1000u, 0x2u, 1u, ~0u, 0x2000u, 0x2u, 1u}, NativeIbKind::Gfx),
	      "COND_WRITE: a register write or poll refused, memory to memory (libSceAgc's form) passes");
	Check(!ok({Pkt3(0x3Fu, 3, false), 0u, 0u, 8u | (1u << 23u)}, NativeIbKind::Gfx), "an IB at VA 0");
	Check(!ok({Pkt3(0x28u, 2, false), 0x81018002u, 0x81018002u}, NativeIbKind::Gfx), "shadowing enables with no shadow buffer");
	Check(ok({Pkt3(0x3Cu, 6, false), 3u | (1u << 4u), 0x1000u, 0x2u, 1u, ~0u, 4u}, NativeIbKind::Compute), "a title's wait on MEC as written");
	SetNativeIbValidation(true);
}

void TestCpShadowGatedPreamble() {
	Pm4Forwarder t;
	t.SetCpShadow(kTestShadowVa, CpShadowMode::Load);
	t.SetCpShadowGatedLoads(true);
	std::vector<uint32_t> draw;
	Append(draw, IT_DRAW_INDEX_AUTO, {3u, 0u}, false);
	auto       r    = t.Forward(draw);
	const auto pkts = Decode(r.ib);
	Check(r.ok && r.stats.cp_shadow_gated == 1 && pkts.size() >= 6 && pkts[0].op == IT_PFP_SYNC_ME && pkts[1].op == IT_CONTEXT_CONTROL &&
	          pkts[1].body == std::vector<uint32_t>({0u, 0x81018002u}) && Count(pkts, IT_CLEAR_STATE) == 0 && pkts[2].op == IT_LOAD_UC &&
	          pkts[3].op == IT_LOAD_CX,
	      "gated: PFP_SYNC_ME, shadowing on with amdgpu's load control, no CLEAR_STATE, then the LOADs");
	SetCpShadowValidation(kTestShadowVa);
	Check(ValidateNativeIb(r.ib, nullptr, NativeIbKind::Gfx), "the gated preamble passes the gfx packet check");
	SetCpShadowValidation(0);
	using Ranges = std::vector<std::pair<uint32_t, uint32_t>>;
	const Ranges cx = LoadRanges(pkts, IT_LOAD_CX, false);
	uint32_t     n  = 0;
	for (const auto& [first, count]: cx) {
		n += count;
	}
	Check(!cx.empty() && cx.front() == std::make_pair(0u, 0xd7u) && n > 0x300u, "the context LOAD takes amdgpu's clear-state registers");
	std::vector<uint32_t> s(kCpShadowDwords, 0xdeadbeefu), save(Libs::Graphics::NativeGpu::kCpShadowSaveBytes / 4u, 0u);
	t.WriteCpShadowImage(s, save);
	Check(s[kCpShadowContextDw + 0x08eu] == 0xffffffffu && s[kCpShadowContextDw + 0x000u] == 0u && s[kCpShadowContextDw + 0x0b5u] == 0x3f800000u,
	      "S starts from amdgpu's clear state (CB_TARGET_MASK, DB_RENDER_CONTROL, a viewport's ZMAX)");
	t.ForceCpShadowLoad();
	const auto pf = Decode(t.Forward(draw).ib);
	Check(Count(pf, IT_CLEAR_STATE) == 1 && pf[0].op == IT_CONTEXT_CONTROL && pf[0].body == std::vector<uint32_t>({0x80000000u, 0x80000000u}),
	      "forced: the full preamble once");
	const auto pn = Decode(t.Forward(draw).ib);
	Check(Count(pn, IT_CLEAR_STATE) == 0, "then gated again");
}

void TestCpShadowPreamble() {
	using Libs::Graphics::NativeGpu::ValidateNativeIb;
	Pm4Forwarder t;
	t.SetCpShadow(kTestShadowVa, CpShadowMode::Load);
	// A buffer from an empty copy: every class LOADs its anchor.
	std::vector<uint32_t> draw;
	Append(draw, IT_DRAW_INDEX_AUTO, {3u, 0u}, false);
	auto r0 = t.Forward(draw);
	auto p0 = Decode(r0.ib);
	Check(r0.ok && r0.cp_shadow && r0.stats.cp_shadow_anchors == 4 && LoadRanges(p0, IT_LOAD_UC, false) == decltype(LoadRanges(p0, 0, false)) {{0x24Au, 1u}} &&
	          LoadRanges(p0, IT_LOAD_CX, false) == decltype(LoadRanges(p0, 0, false)) {{0x080u, 1u}} &&
	          LoadRanges(p0, IT_LOAD_SH, false) == decltype(LoadRanges(p0, 0, false)) {{0x00Cu, 1u}} &&
	          LoadRanges(p0, IT_LOAD_SH, true) == decltype(LoadRanges(p0, 0, false)) {{0x240u, 1u}},
	      "a class without a key LOADs an anchor, so it has a base");
	Start(t, {{0x10u, 1u}, {0x11u, 2u}, {0x12u, 3u}, {0x20u, 4u}, {0x310u, 0x5u}},
	                 {{0x00Cu, 5u}, {0x00Du, 6u}, {0x00Eu, 7u}, {0x00Fu, 8u}, {0x007u, 9u}, {0x240u, 10u}, {0x216u, 0xffffu}, {0x280u, 1u}},
	                 {{0x242u, 4u}, {0x24Au, 0u}, {0x24Bu, 1u}, {0x25Bu, 2u}});
	auto r = t.Forward(draw);
	Check(r.ok && r.cp_shadow && r.stats.cp_shadow_preambles == 1 && r.stats.cp_shadow_anchors == 0, "a shadow preamble");
	const auto pkts = Decode(r.ib);
	Check(pkts.size() >= 9 && pkts[0].op == IT_CONTEXT_CONTROL && pkts[0].body == std::vector<uint32_t>({0x80000000u, 0x80000000u}) &&
	          pkts[1].op == IT_CLEAR_STATE && pkts[1].body[0] == 0u && pkts[2].op == IT_PFP_SYNC_ME && pkts[3].op == IT_CONTEXT_CONTROL &&
	          pkts[3].body == std::vector<uint32_t>({0x81018002u, 0x81018002u}) && pkts[4].op == IT_LOAD_UC && !pkts[4].compute &&
	          pkts[5].op == IT_LOAD_CX && pkts[6].op == IT_LOAD_SH && !pkts[6].compute && pkts[7].op == IT_LOAD_SH && pkts[7].compute,
	      "shadowing off, CLEAR_STATE, PFP_SYNC_ME, the enables, then the four LOADs back to back");
	Check(pkts[4].body[0] == static_cast<uint32_t>(kTestShadowVa + 0x9000u) && pkts[4].body[1] == 0x4000u &&
	          pkts[5].body[0] == static_cast<uint32_t>(kTestShadowVa + 0x1000u) && pkts[6].body[0] == static_cast<uint32_t>(kTestShadowVa) &&
	          pkts[7].body[0] == static_cast<uint32_t>(kTestShadowVa),
	      "each LOAD names its class's region of S");
	using Ranges = std::vector<std::pair<uint32_t, uint32_t>>;
	Check(LoadRanges(pkts, IT_LOAD_UC, false) == Ranges({{0x24Au, 2u}, {0x25Bu, 1u}}) && LoadRanges(pkts, IT_LOAD_CX, false) == Ranges({{0x10u, 3u}, {0x20u, 1u}}) &&
	          LoadRanges(pkts, IT_LOAD_SH, false) == Ranges({{0x007u, 1u}, {0x00Cu, 4u}}) && LoadRanges(pkts, IT_LOAD_SH, true) == Ranges({{0x240u, 1u}}),
	      "the keys in runs, SH split at 0x200, RSRC3_PS among them (probe shadow-restore w14), the registers S does not "
	      "restore left out");
	Check(r.stats.cp_shadow_load_regs == 3 + 4 + 5 + 1 && r.stats.cp_shadow_load_dw == 7 + 7 + 7 + 5, "LOAD counts");
	Check(!SetsReg(pkts, IT_SET_CONTEXT_REG, 0x10u) && !SetsReg(pkts, IT_SET_SH_REG, 0x00Cu) && !SetsReg(pkts, IT_SET_SH_REG, 0x240u) &&
	          !SetsReg(pkts, IT_SET_UCONFIG_REG, 0x24Au),
	      "no SET of a register it LOADs");
	bool rsrc3 = false, mgmt = false, nop = false, prim = false, sc = false;
	size_t first_set = pkts.size();
	for (size_t i = 0; i < pkts.size(); i++) {
		const auto& p = pkts[i];
		if (p.op == IT_SET_CONTEXT_REG || p.op == IT_SET_SH_REG || p.op == IT_SET_UCONFIG_REG || p.op == IT_SET_UCONFIG_REG_INDEX) {
			first_set = std::min(first_set, i);
		}
		rsrc3 = rsrc3 || (p.op == IT_SET_SH_REG && !p.compute && p.body.size() >= 1 && p.body[0] == 0x007u);
		mgmt  = mgmt || (p.op == IT_SET_SH_REG && p.compute && p.body == std::vector<uint32_t>({0x216u, 0xffffu}));
		nop   = nop || (p.op == IT_SET_SH_REG && p.compute && p.body == std::vector<uint32_t>({0x280u, 1u}));
		prim  = prim || (p.op == IT_SET_UCONFIG_REG_INDEX && p.body == std::vector<uint32_t>({0x10000242u, 4u}));
		sc    = sc || (p.op == IT_SET_CONTEXT_REG && p.body == std::vector<uint32_t>({0x310u, 5u}));
	}
	Check(!rsrc3 && mgmt && nop && prim && sc && first_set > 7, "STATIC_THREAD_MGMT, SH 0x280, the INDEX form and "
	                                                          "PA_SC_SHADER_CONTROL are SET, after the LOADs; RSRC3 is not");
	Check(r.stats.preamble_cx == 1 && r.stats.preamble_sh == 2 && r.stats.preamble_uc == 1, "only those are counted as SETs");
	// The packet check: LOADs and the enables only from the registered S, on the gfx ring.
	uint32_t bad = 0;
	Check(!ValidateNativeIb(r.ib, &bad, NativeIbKind::Gfx) && ((r.ib[bad] >> 8u) & 0xffu) == IT_CONTEXT_CONTROL,
	      "no shadow buffer registered: the shadowing CONTEXT_CONTROL is refused");
	SetCpShadowValidation(kTestShadowVa);
	Check(ValidateNativeIb(r.ib, &bad, NativeIbKind::Gfx), "registered: the shadow preamble passes on the gfx ring");
	Check(!ValidateNativeIb(r.ib, &bad, NativeIbKind::Compute), "and not on a compute ring");
	SetCpShadowValidation(kTestShadowVa + 0x100000u);
	Check(!ValidateNativeIb(r.ib, &bad, NativeIbKind::Gfx) && ((r.ib[bad] >> 8u) & 0xffu) == IT_LOAD_UC, "nor from another S");
	SetCpShadowValidation(kTestShadowVa);
	auto rejects = [&](std::vector<uint32_t> ib, const char* what) {
		uint32_t at = ~0u;
		Check(!ValidateNativeIb(ib, &at, NativeIbKind::Gfx) && at == 0u, what);
	};
	const uint32_t sh_lo = static_cast<uint32_t>(kTestShadowVa), cx_lo = sh_lo + 0x1000u;
	rejects({Pkt3(IT_LOAD_CX, 4, false), cx_lo, 0x4000u, 0x3F0u, 0x20u}, "a LOAD range past 0x400 is refused");
	rejects({Pkt3(IT_LOAD_CX, 4, false), cx_lo, 0x4000u, 0x10u, 0u}, "an empty range is refused");
	rejects({Pkt3(IT_LOAD_CX, 2, false), cx_lo, 0x4000u}, "a LOAD without ranges is refused");
	rejects({Pkt3(IT_LOAD_SH, 4, true), sh_lo, 0x4000u, 0x00Cu, 1u}, "LOAD_SH with the compute header below 0x200 is refused");
	rejects({Pkt3(IT_LOAD_SH, 4, false), sh_lo, 0x4000u, 0x1F0u, 0x20u}, "LOAD_SH with the graphics header past 0x200 is refused");
	rejects({Pkt3(IT_LOAD_CX, 4, true), cx_lo, 0x4000u, 0x10u, 1u}, "LOAD_CONTEXT_REG with the compute header is refused");
	rejects({Pkt3(IT_CONTEXT_CONTROL, 2, false), 0x80018003u, 0x80018003u}, "any other CONTEXT_CONTROL is refused");
	// A run over a register whose write is a command or that the kernel owns (CpShadowNeverLoaded): refused wherever
	// it lies in the run, in a LOAD whose other ranges are fine; the registers around them pass.
	{
		using Libs::Graphics::NativeGpu::CpShadowNeverLoaded;
		auto accepts = [&](std::vector<uint32_t> ib, const char* what) {
			uint32_t at = ~0u;
			Check(ValidateNativeIb(ib, &at, NativeIbKind::Gfx), what);
		};
		const uint32_t cx = sh_lo + 4u * kCpShadowContextDw;
		accepts({Pkt3(IT_LOAD_CX, 6, false), cx, 0x4000u, 0x1f0u, 9u, 0x1ffu, 0x9eu}, "LOAD_CONTEXT_REG around the draw initiators passes");
		rejects({Pkt3(IT_LOAD_CX, 4, false), cx, 0x4000u, 0x1fcu, 1u}, "LOAD_CONTEXT_REG of VGT_DRAW_INITIATOR is refused");
		rejects({Pkt3(IT_LOAD_CX, 6, false), cx, 0x4000u, 0x10u, 1u, 0x200u, 0xa5u}, "a later range over VGT_EVENT_INITIATOR is refused");
		accepts({Pkt3(IT_LOAD_SH, 4, true), sh_lo, 0x4000u, 0x204u, 6u}, "LOAD_SH of the compute program passes");
		rejects({Pkt3(IT_LOAD_SH, 4, true), sh_lo, 0x4000u, 0x200u, 8u}, "LOAD_SH over COMPUTE_DISPATCH_INITIATOR is refused");
		rejects({Pkt3(IT_LOAD_SH, 4, true), sh_lo, 0x4000u, 0x210u, 1u}, "LOAD_SH of COMPUTE_VMID is refused");
		rejects({Pkt3(IT_LOAD_SH, 4, true), sh_lo, 0x4000u, 0x27fu, 1u}, "LOAD_SH of the last command register is refused");
		// Every register of the list, alone, in its class.
		bool all = true;
		for (uint32_t off = 0; off < 0x400u; off++) {
			for (const bool context: {true, false}) {
				if (!CpShadowNeverLoaded(context, off)) {
					continue;
				}
				const bool                  cs = !context && off >= 0x200u;
				const std::vector<uint32_t> ib = {Pkt3(context ? IT_LOAD_CX : IT_LOAD_SH, 4, cs), context ? cx : sh_lo, 0x4000u, off, 1u};
				uint32_t                    at = ~0u;
				all                            = all && !ValidateNativeIb(ib, &at, NativeIbKind::Gfx);
			}
		}
		Check(all, "every register a head never LOADs is refused alone");
	}
	SetCpShadowValidation(0);
}

// S's seed: every key below 0x400 at its place, with the values the IB writes.
void TestCpShadowImage() {
	Pm4Forwarder t;
	Start(t, {{0x358u, (1u << 28u) | 0x40u}, {0x10u, 3u}}, {{0x00Cu, 5u}, {0x241u, 6u}}, {{0x24Au, 7u}});
	std::vector<uint32_t> dcb;
	Append(dcb, IT_SET_CONTEXT_REG, {0x410u, 9u}, false); // above the dense range
	Check(t.Forward(dcb).ok, "a buffer with a context register above 0x400");
	std::vector<uint32_t> s(kCpShadowDwords, 0u);
	t.WriteCpShadowImage(s);
	Check(s[kCpShadowContextDw + 0x358u] == ((1u << 28u) | 0x40u) && s[kCpShadowContextDw + 0x10u] == 3u, "context at S + 0x1000");
	Check(s[kCpShadowShDw + 0x00Cu] == 5u && s[kCpShadowShDw + 0x241u] == 6u && s[kCpShadowUconfigDw + 0x24Au] == 7u,
	      "SH at S + 0, compute SH in the same region, UCONFIG at S + 0x9000");
	// Besides the keys, the context region holds amdgpu's clear state: 85 registers it sets to other than 0, none of
	// them a key here.
	uint32_t nonzero = 0, context = 0;
	for (uint32_t i = 0; i < s.size(); i++) {
		const bool cx = i >= kCpShadowContextDw && i < kCpShadowContextDw + 0x400u;
		nonzero += s[i] != 0 && !cx ? 1u : 0u;
		context += s[i] != 0 && cx ? 1u : 0u;
	}
	Check(nonzero == 3 && context == 2 + 85, "nothing else, offsets of 0x400 and up included");
}

// A verbatim table the title fills after the buffer was forwarded. The CP runs
// what the table holds by then; the next buffer's restore takes it from S in load mode, and today's replay of
// the copy (record and off) puts the forward-time value back.
void TestCpShadowLateTable() {
	for (const CpShadowMode mode: {CpShadowMode::Load, CpShadowMode::Record, CpShadowMode::Off}) {
		Pm4Forwarder t;
		t.SetCpShadow(mode == CpShadowMode::Off ? 0u : kTestShadowVa, mode);
		Start(t, {{0x10Fu, 0x11u}}, {}, {});
		ToyCp cp;
		cp.Seed(t);
		std::vector<uint32_t> pairs = {0x10Fu, 0xAu}; // PA_CL_VPORT_XSCALE = A when forwarded
		std::vector<uint32_t> dcb1;
		AppendIndirect(dcb1, IT_SET_CONTEXT_REG_INDIRECT, pairs, 0x80000000u);
		Append(dcb1, IT_DRAW_INDEX_AUTO, {3u, 0u}, false);
		auto r1 = t.Forward(dcb1);
		Check(r1.ok && r1.stats.loads_verbatim == 1, "the table runs as written");
		pairs[1] = 0xBu; // filled behind a GPU gate, after the forwarding
		cp.Job(AsJob(r1.ib));
		Check(cp.cx[0x10F] == 0xBu, "the CP draws with what the table holds when it runs");
		Check(mode == CpShadowMode::Off || cp.s[kCpShadowContextDw + 0x10Fu] == 0xBu, "and shadows it");
		cp.Foreign();
		std::vector<uint32_t> dcb2;
		Append(dcb2, IT_DRAW_INDEX_AUTO, {3u, 0u}, false);
		auto r2 = t.Forward(dcb2);
		cp.Job(AsJob(r2.ib));
		Check(cp.cx[0x10F] == (mode == CpShadowMode::Load ? 0xBu : 0xAu),
		      mode == CpShadowMode::Load ? "load mode: the next buffer restores the GPU's value from S"
		                                 : "record and off: the copy's replay restores the stale value, as today");
	}
}

// The AGR queue in queue 0's gfx ring, as Shadow sets it up (CreateAgrForwarderLocked): a copy of the DCB
// forwarder made before CP shadowing comes on, which stays queue 0's. Between queue 0's jobs the AGR queue's
// run with shadowing off; each queue draws with its own registers, S keeps queue 0's.
void TestAgrQueueSharesRing0() {
	Pm4Forwarder main;
	auto          agr = main.Clone();
	main.SetCpShadow(kTestShadowVa, CpShadowMode::Load);
	agr->SetCpShadow(0, CpShadowMode::Off);
	agr->SetPreambleFromStart(true);
	for (Pm4Forwarder* t: {&main, agr.get()}) {
		Start(*t, {{0x10Fu, 0x11u}}, {{0x00Cu, 0x21u}}, {{0x24Au, 0x31u}});
	}
	ToyCp cp;
	cp.Seed(main);
	std::vector<uint32_t> set_main;
	Append(set_main, IT_SET_CONTEXT_REG, {0x10Fu, 0xAu}, false);
	Append(set_main, IT_DRAW_INDEX_AUTO, {3u, 0u}, false);
	std::vector<uint32_t> set_agr;
	Append(set_agr, IT_SET_CONTEXT_REG, {0x10Fu, 0x7u}, false);
	Append(set_agr, IT_DRAW_INDEX_AUTO, {3u, 0u}, false);
	std::vector<uint32_t> draw;
	Append(draw, IT_DRAW_INDEX_AUTO, {3u, 0u}, false);
	const auto r1 = main.Forward(set_main);
	const auto a1 = agr->Forward(set_agr);
	Check(r1.ok && r1.cp_shadow && a1.ok && !a1.cp_shadow, "queue 0 forwards with shadow preambles, the AGR queue without");
	cp.Job(AsJob(r1.ib));
	Check(cp.cx[0x10F] == 0xAu && cp.s[kCpShadowContextDw + 0x10Fu] == 0xAu, "queue 0 draws with its register, and S holds it");
	cp.Job(AsJob(a1.ib));
	Check(cp.cx[0x10F] == 0x7u && cp.s[kCpShadowContextDw + 0x10Fu] == 0xAu, "the AGR queue draws with its own, S keeps queue 0's");
	cp.Job(AsJob(main.Forward(draw).ib));
	Check(cp.cx[0x10F] == 0xAu, "queue 0's next buffer restores its register from S");
	cp.Job(AsJob(agr->Forward(draw).ib));
	Check(cp.cx[0x10F] == 0x7u && cp.s[kCpShadowContextDw + 0x10Fu] == 0xAu, "the AGR queue's next buffer restores its own");
	// With native labels, as the backend runs it, its preamble holds the registers where the buffer starts: a SET
	// after the first draw is not that draw's.
	TestOracle o;
	agr->SetNativeLabels(&o, kTrackerVa);
	std::vector<uint32_t> late_set;
	Append(late_set, IT_DRAW_INDEX_AUTO, {3u, 0u}, false);
	Append(late_set, IT_SET_CONTEXT_REG, {0x10Fu, 0x9u}, false);
	Append(late_set, IT_DRAW_INDEX_AUTO, {3u, 0u}, false);
	const auto a3          = agr->Forward(late_set);
	uint32_t   first_draws = 0;
	for (const auto& p: Decode(a3.ib)) {
		if (p.op == IT_DRAW_INDEX_AUTO) {
			break;
		}
		const uint32_t start = p.body.empty() ? 0u : p.body[0] & 0xffffu;
		if (p.op == IT_SET_CONTEXT_REG && start <= 0x10Fu && 0x10Fu < start + p.body.size() - 1u) {
			first_draws = p.body[1u + 0x10Fu - start];
		}
	}
	Check(a3.ok && !a3.segments.empty() && first_draws == 0x7u,
	      "the AGR queue's first draw of a buffer has the value it starts with, not the one SET after it");
}

// Record mode: the CP keeps S, the copy still restores every register as before.
void TestCpShadowRecord() {
	Pm4Forwarder t;
	t.SetCpShadow(kTestShadowVa, CpShadowMode::Record);
	Start(t, {{0x10u, 1u}, {0x11u, 2u}}, {{0x00Cu, 5u}, {0x240u, 6u}}, {{0x24Au, 7u}});
	std::vector<uint32_t> dcb;
	Append(dcb, IT_SET_CONTEXT_REG, {0x12u, 3u}, false);
	Append(dcb, IT_DRAW_INDEX_AUTO, {3u, 0u}, false);
	auto       r    = t.Forward(dcb);
	const auto pkts = Decode(r.ib);
	Check(r.ok && FindFirst(pkts, IT_LOAD_CX) != nullptr && SetsReg(pkts, IT_SET_CONTEXT_REG, 0x10u) && SetsReg(pkts, IT_SET_SH_REG, 0x00Cu) &&
	          SetsReg(pkts, IT_SET_SH_REG, 0x240u) && SetsReg(pkts, IT_SET_UCONFIG_REG, 0x24Au),
	      "the LOADs, then today's replay of every key");
	// Today's state choice: a whole buffer's head replays the state where it ends.
	Check(r.stats.preamble_cx == 3 && LoadRanges(pkts, IT_LOAD_CX, false) == decltype(LoadRanges(pkts, 0, false)) {{0x10u, 3u}},
	      "a whole buffer: the end state, as today");
	ToyCp cp;
	cp.Seed(t);
	cp.Job(AsJob(r.ib));
	Check(cp.cx[0x10] == 1u && cp.cx[0x12] == 3u && cp.sh[0x240] == 6u && cp.uc[0x24A] == 7u && cp.s[kCpShadowContextDw + 0x12u] == 3u,
	      "the registers end where they do today, and S follows");
}

// Held segments restore the keys at the cut from S.
void TestCpShadowHeldSegment() {
	Pm4Forwarder t;
	TestOracle    o;
	t.SetNativeLabels(&o, kTrackerVa);
	t.SetFenceAddress(kFenceVa);
	t.SetCpShadow(kTestShadowVa, CpShadowMode::Load);
	static uint32_t       label = 0;
	std::vector<uint32_t> pairs = {0x00Cu, 0xAu};
	std::vector<uint32_t> dcb;
	AppendIndirect(dcb, IT_SET_SH_REG_INDIRECT, pairs, 0x80000000u);
	Append(dcb, IT_DISPATCH_DIRECT, {1u, 1u, 1u, 1u}, false);
	AppendWait(dcb, reinterpret_cast<uint64_t>(&label), 1);
	Append(dcb, IT_DISPATCH_DIRECT, {2u, 1u, 1u, 1u}, false);
	ToyCp cp;
	cp.Seed(t);
	auto r = t.Forward(dcb);
	Check(r.ok && r.segments.size() == 2 && r.segments[0].cp_shadow_head && r.segments[1].held && r.segments[1].cp_shadow_head,
	      "both segments start with a shadow preamble");
	const auto held = Decode(Segment(r, 1));
	Check(LoadRanges(held, IT_LOAD_SH, false) == decltype(LoadRanges(held, 0, false)) {{0x00Cu, 1u}}, "the held one LOADs the keys at the cut");
	pairs[1] = 0xBu;
	cp.Job(AsJob(Segment(r, 0)));
	cp.Foreign();
	cp.Job(AsJob(Segment(r, 1)));
	Check(cp.sh[0x00C] == 0xBu, "after another process ran, the held segment restores the GPU's value");
}

// A first segment that only writes registers stays: a LOAD from S would not see its writes otherwise.
void TestCpShadowKeepsFirstSegment() {
	Pm4Forwarder t;
	TestOracle    o;
	t.SetNativeLabels(&o, kTrackerVa);
	t.SetFenceAddress(kFenceVa);
	t.SetCpShadow(kTestShadowVa, CpShadowMode::Load);
	static uint32_t       label = 0;
	std::vector<uint32_t> first;
	Append(first, IT_SET_SH_REG, {0x240u, 0x33u}, true);
	AppendWait(first, reinterpret_cast<uint64_t>(&label), 1);
	Append(first, IT_DISPATCH_DIRECT, {1u, 1u, 1u, 1u}, false);
	ToyCp cp;
	cp.Seed(t);
	auto r = t.Forward(first);
	Check(r.ok && r.segments.size() == 2 && !r.segments[0].held && r.segments[1].held, "the register-only first segment is kept");
	cp.Job(AsJob(Segment(r, 0)));
	cp.Foreign();
	cp.Job(AsJob(Segment(r, 1)));
	Check(cp.sh[0x240] == 0x33u, "and its write reaches the GPU and S");
}

// A streamed chunk has no preamble; its resume is the one it would have had, and the batch puts it in front only
// where the chunk does not carry on from a job of ours with shadowing on.
void TestCpShadowResume() {
	Pm4Forwarder t;
	TestOracle    o;
	t.SetNativeLabels(&o, kTrackerVa);
	t.SetFenceAddress(kFenceVa);
	t.SetCpShadow(kTestShadowVa, CpShadowMode::Load);
	Start(t, {{0x10u, 1u}}, {{0x00Cu, 2u}}, {{0x24Au, 3u}});
	static uint32_t       label = 0;
	std::vector<uint32_t> chunk;
	Append(chunk, IT_SET_CONTEXT_REG, {0x11u, 4u}, false);
	Append(chunk, IT_DRAW_INDEX_AUTO, {3u, 0u}, false);
	AppendWait(chunk, reinterpret_cast<uint64_t>(&label), 1);
	Append(chunk, IT_DRAW_INDEX_AUTO, {3u, 0u}, false);
	t.SetPreambleFromStart(true);
	t.SetNoPreamble(true);
	auto r = t.Forward(chunk);
	t.SetNoPreamble(false);
	t.SetPreambleFromStart(false);
	const auto seg0 = Decode(Segment(r, 0));
	Check(r.ok && r.segments.size() == 2 && !r.segments[0].cp_shadow_head && FindFirst(seg0, IT_CONTEXT_CONTROL) == nullptr &&
	          r.segments[1].cp_shadow_head,
	      "no preamble in the first segment, the held one keeps its own");
	const auto res = Decode(r.cp_shadow_resume);
	Check(res.size() == 8 && res[3].op == IT_CONTEXT_CONTROL && LoadRanges(res, IT_LOAD_CX, false) == decltype(LoadRanges(res, 0, false)) {{0x10u, 1u}},
	      "the resume restores the state where the chunk starts");
	Check((r.cp_shadow_resume.size() & 7u) == 0, "in whole 8-dword units, as the pieces it goes in front of");
	Check(r.stats.cp_shadow_preambles == 1, "only the held segment's preamble is in the IB");

	// The batch rules.
	const std::vector<uint32_t> head = AsJob(std::span<const uint32_t>(r.cp_shadow_resume)); // an own piece with a head
	const std::vector<uint32_t> foreign = {0xc0012800u, 0x80000000u, 0x80000000u, 0xc0001200u, 0u, Pkt3(IT_SET_SH_REG, 2, true), 0x241u, 0xdeadu};
	const std::vector<uint32_t> piece   = Segment(r, 0);
	const CpShadowPiece         own_head {true, true, {}};
	const CpShadowPiece         own_cont {true, false, r.cp_shadow_resume};
	const CpShadowPiece         other {false, false, {}};
	{
		CpShadowBatch         b;
		std::vector<uint32_t> batch;
		b.Append(batch, head, own_head);
		b.Append(batch, foreign, other);
		Check(batch.size() == head.size() + 8 + foreign.size() && std::equal(kCpShadowOff.begin(), kCpShadowOff.end(), batch.begin() + head.size()) &&
		          b.guards == 1,
		      "shadowing off in front of another forwarder's piece");
		const size_t at = batch.size();
		b.Append(batch, piece, own_cont);
		Check(batch.size() == at + r.cp_shadow_resume.size() + piece.size() && b.resumes == 1 && b.EndOn(false) &&
		          std::equal(r.cp_shadow_resume.begin(), r.cp_shadow_resume.end(), batch.begin() + at),
		      "and the resume in front of a chunk of ours after it");
		Check(b.Front(false, false).empty(), "nothing kept for the flush");
		ToyCp cp;
		cp.Seed(t);
		cp.Job(AsJob(batch));
		Check(cp.sh[0x241] == 0xdeadu && cp.s[kCpShadowShDw + 0x241u] == 0u && cp.cx[0x11] == 4u && cp.cx[0x10] == 1u,
		      "on the CP: the foreign piece's SET is not shadowed, the chunk runs with its state restored");
	}
	{
		CpShadowBatch         b;
		std::vector<uint32_t> batch;
		b.Append(batch, piece, own_cont);
		Check(batch.size() == piece.size() && b.Extra(own_head) == r.cp_shadow_resume.size(), "at the front the resume is kept");
		Check(b.Front(true, true).empty(), "a stream part that carries on with shadowing on needs none");
		Check(b.Front(true, false).size() == r.cp_shadow_resume.size() && b.Front(false, false).size() == r.cp_shadow_resume.size(),
		      "after a stream break, or as a CS of its own, the resume goes first");
		std::vector<uint32_t> job(b.Front(false, false).begin(), b.Front(false, false).end());
		job.insert(job.end(), batch.begin(), batch.end());
		ToyCp cp;
		cp.Seed(t);
		cp.Job(AsJob(job));
		Check(cp.cx[0x11] == 4u, "a CS that starts with a chunk of ours runs it with every base set");
		b.Reset();
		Check(b.Empty() && b.Front(false, false).empty(), "a flushed batch keeps nothing");
	}
	{
		CpShadowBatch         b;
		std::vector<uint32_t> batch;
		b.Append(batch, foreign, other);
		Check(batch.size() == 8 + foreign.size() && !b.EndOn(true), "a foreign piece at the front gets shadowing off first");
		b.HoldsForeign();
		b.Append(batch, foreign, other);
		Check(batch.size() == 8 + 2 * foreign.size(), "but not again while it is off");
	}
}

// After a title's CLEAR_STATE 0 the keys are the defaults: a register outside them keeps the clear state.
void TestCpShadowClearState() {
	Pm4Forwarder t;
	t.SetCpShadow(kTestShadowVa, CpShadowMode::Load, Libs::Graphics::NativeGpu::kCpShadowClasses, true);
	Start(t, {{0x10u, 1u}}, {}, {});
	ToyCp cp;
	cp.Seed(t);
	std::vector<uint32_t> dcb1;
	Append(dcb1, IT_SET_CONTEXT_REG, {0x30u, 5u}, false);
	dcb1.insert(dcb1.end(), {0xc0001200u, 0u});
	Append(dcb1, IT_DRAW_INDEX_AUTO, {3u, 0u}, false);
	auto r1 = t.Forward(dcb1);
	const auto p1 = Decode(r1.ib);
	size_t clear = 0, rearm = 0;
	for (size_t i = 0; i < p1.size(); i++) {
		if (p1[i].op == IT_CLEAR_STATE) {
			clear = i; // the title's is the last one
		}
	}
	rearm = clear + 1;
	Check(r1.ok && rearm < p1.size() && p1[rearm].op == IT_CONTEXT_CONTROL && p1[rearm].body == std::vector<uint32_t>({0x81018002u, 0x81018002u}),
	      "KYTY_NATIVE_GPU_CP_SHADOW_REARM: the enables again right after the title's CLEAR_STATE");
	cp.Job(AsJob(r1.ib));
	Check(cp.s[kCpShadowContextDw + 0x30u] == 5u && cp.cx[0x30] == ToyCp::Csb(0x30u), "the clear resets the register, S keeps the SET");
	cp.Foreign();
	std::vector<uint32_t> dcb2;
	Append(dcb2, IT_DRAW_INDEX_AUTO, {3u, 0u}, false);
	auto r2 = t.Forward(dcb2);
	Check(LoadRanges(Decode(r2.ib), IT_LOAD_CX, false) == decltype(LoadRanges(p1, 0, false)) {{0x10u, 1u}}, "the next restore LOADs the defaults only");
	cp.Job(AsJob(r2.ib));
	Check(cp.cx[0x30] == ToyCp::Csb(0x30u) && cp.cx[0x10] == 1u, "so the cleared register stays at the clear state, as today");
}

// A compute ring never shadows: MEC has no CONTEXT_CONTROL.
void TestCpShadowComputeRing() {
	Pm4Forwarder t;
	t.SetComputeQueue(true);
	t.SetComputeRing(true);
	t.SetCpShadow(kTestShadowVa, CpShadowMode::Load);
	std::vector<uint32_t> acb;
	Append(acb, IT_SET_SH_REG, {0x240u, 0x11u}, true);
	Append(acb, IT_DISPATCH_DIRECT, {1u, 1u, 1u, 1u}, true);
	t.Forward(acb);
	auto       r    = t.Forward(acb);
	const auto pkts = Decode(r.ib);
	Check(r.ok && !r.cp_shadow && t.CpShadow() == CpShadowMode::Off && FindFirst(pkts, IT_CONTEXT_CONTROL) == nullptr &&
	          FindFirst(pkts, IT_LOAD_SH) == nullptr && r.stats.preamble_sh == 1,
	      "the compute-ring forwarder keeps its SH replay");
}

// KYTY_NATIVE_GPU_CP_SHADOW_CLASSES: a class left out is replayed from the copy after the LOADs (which it still gets).
void TestCpShadowClasses() {
	using namespace Libs::Graphics::NativeGpu;
	Pm4Forwarder t;
	t.SetCpShadow(kTestShadowVa, CpShadowMode::Load, kCpShadowGfxSh | kCpShadowCsSh | kCpShadowUconfig);
	Start(t, {{0x10u, 1u}, {0x11u, 2u}}, {{0x00Cu, 5u}}, {{0x24Au, 7u}});
	std::vector<uint32_t> dcb;
	Append(dcb, IT_DRAW_INDEX_AUTO, {3u, 0u}, false);
	auto       r    = t.Forward(dcb);
	const auto pkts = Decode(r.ib);
	Check(r.ok && FindFirst(pkts, IT_LOAD_CX) != nullptr && SetsReg(pkts, IT_SET_CONTEXT_REG, 0x10u) && SetsReg(pkts, IT_SET_CONTEXT_REG, 0x11u) &&
	          !SetsReg(pkts, IT_SET_SH_REG, 0x00Cu) && !SetsReg(pkts, IT_SET_UCONFIG_REG, 0x24Au),
	      "context from the replay, the rest from S");
}

// The checker: S against the copy, by who last wrote each register.
void TestCpShadowCompare() {
	Pm4Forwarder t;
	t.SetCpShadow(kTestShadowVa, CpShadowMode::Record);
	Start(t, {{0x20u, 2u}}, {{0x007u, 3u}}, {});
	std::vector<uint32_t> pairs = {0x10Fu, 0xAu};
	std::vector<uint32_t> dcb;
	AppendIndirect(dcb, IT_SET_CONTEXT_REG_INDIRECT, pairs, 0x80000000u);
	Append(dcb, IT_SET_SH_REG, {0x007u, 4u}, false);
	Append(dcb, IT_DRAW_INDEX_AUTO, {3u, 0u}, false);
	ToyCp cp;
	cp.Seed(t);
	auto r = t.Forward(dcb);
	pairs[1] = 0xBu; // late
	cp.Job(AsJob(r.ib));
	std::vector<uint32_t> s(cp.s.begin(), cp.s.begin() + kCpShadowDwords);
	s[kCpShadowShDw + 0x007u]      = 3u;          // as if the CP did not shadow the SET of RSRC3
	s[kCpShadowContextDw + 0x20u]  = 0x99u;       // a register the forwarder saw no write of since the seed
	s[kCpShadowContextDw + 0x150u] = 0x77u;       // one only a late table wrote
	s[kCpShadowUconfigDw + 0x24Eu] = 0x1234u;     // the tess ring the preamble writes
	const auto c = t.CompareCpShadow(s, nullptr);
	Check(c.late == 1 && c.unshadowed == 1 && c.unseen == 1 && c.outside == 1 && c.keys == 3 && c.equal == 0,
	      "a late table, a write not shadowed, an unseen write and a register outside the keys");
	std::vector<uint32_t> same(cp.s.begin(), cp.s.begin() + kCpShadowDwords);
	same[kCpShadowContextDw + 0x10Fu] = 0xAu;
	const auto c2 = t.CompareCpShadow(same, nullptr);
	Check(c2.keys == 3 && c2.equal == 3 && c2.outside == 0, "S that matches the copy");
}

// Load mode: a whole buffer's head restores the state where the buffer starts, as on the PS5, not the
// registers the same buffer sets later (today's replay of the end state).
void TestCpShadowStartKeys() {
	Pm4Forwarder t;
	t.SetCpShadow(kTestShadowVa, CpShadowMode::Load);
	Start(t, {{0x20u, 2u}}, {}, {});
	ToyCp cp;
	cp.Seed(t);
	std::vector<uint32_t> dcb1;
	Append(dcb1, IT_SET_CONTEXT_REG, {0x10u, 0x11u}, false);
	Append(dcb1, IT_DRAW_INDEX_AUTO, {3u, 0u}, false);
	auto r1 = t.Forward(dcb1);
	using Ranges = std::vector<std::pair<uint32_t, uint32_t>>;
	Check(r1.ok && LoadRanges(Decode(r1.ib), IT_LOAD_CX, false) == Ranges({{0x20u, 1u}}), "the first buffer LOADs the start keys only");
	cp.Job(AsJob(r1.ib));
	cp.Foreign();
	std::vector<uint32_t> dcb2;
	Append(dcb2, IT_DRAW_INDEX_AUTO, {3u, 0u}, false);
	Append(dcb2, IT_SET_CONTEXT_REG, {0x30u, 0x33u}, false);
	Append(dcb2, IT_DRAW_INDEX_AUTO, {3u, 0u}, false);
	auto r2 = t.Forward(dcb2);
	Check(r2.ok && LoadRanges(Decode(r2.ib), IT_LOAD_CX, false) == Ranges({{0x10u, 1u}, {0x20u, 1u}}),
	      "the next one LOADs the keys the previous buffer left, not 0x30 it sets itself");
	cp.Job(AsJob(r2.ib));
	Check(cp.cx[0x10] == 0x11u && cp.cx[0x20] == 2u && cp.cx[0x30] == 0x33u && cp.s[kCpShadowContextDw + 0x30u] == 0x33u,
	      "after another process ran: the earlier registers from S, the new one from its SET");
}

// libSceAgc's push/pop stays on the CPU with CP shadowing: no PUSH_STATE / POP_STATE reaches the GPU, the only
// CONTEXT_CONTROLs are the preamble's, and the pop's SET is shadowed like any other.
void TestCpShadowPushPopCpu() {
	using Libs::Graphics::NativeGpu::ValidateNativeIb;
	static uint32_t flags[2] = {0, 1};
	const uint64_t  fa       = reinterpret_cast<uint64_t>(flags);
	auto            piece    = [&](std::vector<uint32_t>& d, uint32_t op) {
        const uint64_t f = fa + (op == 1 ? 0u : 4u);
        d.insert(d.end(), {0xc0032200u, static_cast<uint32_t>(f), static_cast<uint32_t>(f >> 32u), 0u, 8u});
        d.insert(d.end(), {0xc0064900u, 0x28u | (5u << 8u) | (3u << 25u), (1u << 16u) | (4u << 24u), 0u, 0u, 0u, 0u, 0x08100000u | op});
	};
	std::vector<uint32_t> dcb;
	Append(dcb, IT_SET_CONTEXT_REG, {0x10u, 0x1111u}, false);
	piece(dcb, 1);
	dcb.insert(dcb.end(), {0xc0012800u, 0u, 0x80018001u, 0xc0001200u, 1u});
	Append(dcb, IT_SET_CONTEXT_REG, {0x10u, 0x2222u}, false);
	dcb.insert(dcb.end(), {0xc0012800u, 0u, 0x80018003u});
	piece(dcb, 2);
	dcb.insert(dcb.end(), {0xc0001200u, 2u});
	Append(dcb, IT_DRAW_INDEX_AUTO, {3u, 0u}, false);
	Pm4Forwarder t;
	t.SetCpShadow(kTestShadowVa, CpShadowMode::Load);
	Start(t, {{0x10u, 0u}}, {}, {});
	ToyCp cp;
	cp.Seed(t);
	auto r = t.Forward(dcb);
	Check(r.ok && r.stats.context_ops == 2, "push and pop done on the CPU");
	uint32_t controls = 0;
	for (const auto& p: Decode(r.ib)) {
		if (p.op == IT_CONTEXT_CONTROL) {
			controls++;
			Check(p.body == std::vector<uint32_t>({0x80000000u, 0x80000000u}) || p.body == std::vector<uint32_t>({0x81018002u, 0x81018002u}),
			      "only the preamble's two CONTEXT_CONTROLs, never the title's");
		}
	}
	Check(controls == 2, "one shadow preamble");
	SetCpShadowValidation(kTestShadowVa);
	Check(ValidateNativeIb(r.ib, nullptr, NativeIbKind::Gfx), "the packet check takes it");
	SetCpShadowValidation(0);
	cp.Job(AsJob(r.ib)); // the toy CP fails on a CLEAR_STATE other than 0
	Check(cp.cx[0x10] == 0x1111u && cp.s[kCpShadowContextDw + 0x10u] == 0x1111u, "the pop's SET reaches the register and S");
}

// libSceAgc's push and pop on the GPU through S (SetCpShadowPushPop): the packets, the case of a table filled late (a late
// table inside the window that the CPU pop cannot see), a window across buffers and another process, a register
// first written inside the window, a pop whose push came before shadowing, and the packet check of the DMA_DATAs.
void TestCpShadowPushPopGpu() {
	using Libs::Graphics::NativeGpu::kCpShadowDmaCommand;
	using Libs::Graphics::NativeGpu::kCpShadowDmaControl;
	using Libs::Graphics::NativeGpu::kCpShadowSaveOffset;
	using Libs::Graphics::NativeGpu::ValidateNativeIb;
	constexpr uint32_t IT_DMA_DATA = 0x50;
	const uint64_t     cx_va       = kTestShadowVa + 0x1000u;
	const uint64_t     p_va        = kTestShadowVa + kCpShadowSaveOffset;
	auto push = [](std::vector<uint32_t>& d) { d.insert(d.end(), {0xc0001200u, 1u}); };
	auto pop  = [](std::vector<uint32_t>& d) { d.insert(d.end(), {0xc0001200u, 2u}); };
	auto draw = [](std::vector<uint32_t>& d) { Append(d, IT_DRAW_INDEX_AUTO, {3u, 0u}, false); };
	auto dma  = [](const Packet& p, uint64_t from, uint64_t to) {
		return p.op == IT_DMA_DATA && !p.compute &&
		       p.body == std::vector<uint32_t>({kCpShadowDmaControl, static_cast<uint32_t>(from), static_cast<uint32_t>(from >> 32u),
		                                        static_cast<uint32_t>(to), static_cast<uint32_t>(to >> 32u), kCpShadowDmaCommand});
	};
	auto make = [&](bool gpu) {
		auto t = std::make_unique<Pm4Forwarder>();
		t->SetCpShadow(kTestShadowVa, CpShadowMode::Load);
		t->SetCpShadowPushPop(gpu);
		Start(*t, {{0x10Fu, 0xAu}, {0x20u, 2u}}, {}, {});
		return t;
	};

	// One buffer: push, a table that sets the viewport to what the copy already holds (A when forwarded, B when
	// it runs), a draw, pop, a draw. The CPU pop sees no difference and leaves B; the GPU pop restores A.
	for (const bool gpu: {true, false}) {
		auto                  t = make(gpu);
		ToyCp                 cp;
		cp.Seed(*t);
		std::vector<uint32_t> pairs = {0x10Fu, 0xAu};
		std::vector<uint32_t> dcb;
		push(dcb);
		AppendIndirect(dcb, IT_SET_CONTEXT_REG_INDIRECT, pairs, 0x80000000u);
		draw(dcb);
		pop(dcb);
		draw(dcb);
		auto r = t->Forward(dcb);
		Check(r.ok && r.stats.loads_verbatim == 1, "the table runs as written");
		pairs[1] = 0xBu;
		const auto pkts = Decode(r.ib);
		if (gpu) {
			Check(r.stats.cp_shadow_pushes == 1 && r.stats.cp_shadow_pops == 1, "one GPU push and one GPU pop");
			size_t i = 0;
			while (i < pkts.size() && pkts[i].op != IT_DMA_DATA) {
				i++;
			}
			Check(i >= 1 && i + 1 < pkts.size() && pkts[i - 1].op == IT_PFP_SYNC_ME && dma(pkts[i], cx_va, p_va),
			      "push: PFP_SYNC_ME, DMA_DATA of S's context region to P");
			size_t j = i + 1;
			while (j < pkts.size() && pkts[j].op != IT_DMA_DATA) {
				j++;
			}
			Check(j + 4 < pkts.size() && pkts[j - 1].op == IT_PFP_SYNC_ME && dma(pkts[j], p_va, cx_va) && pkts[j + 1].op == IT_PFP_SYNC_ME &&
			          pkts[j + 2].op == IT_CONTEXT_CONTROL && pkts[j + 2].body == std::vector<uint32_t>({0x81018002u, 0x81018002u}) &&
			          pkts[j + 3].op == IT_LOAD_CX && pkts[j + 3].body[0] == static_cast<uint32_t>(cx_va),
			      "pop: PFP_SYNC_ME, DMA_DATA of P back, PFP_SYNC_ME, the enables, LOAD_CONTEXT_REG from S");
			const std::vector<std::pair<uint32_t, uint32_t>> ranges(LoadRanges({pkts[j + 3]}, IT_LOAD_CX, false));
			Check(ranges == std::vector<std::pair<uint32_t, uint32_t>>({{0x20u, 1u}, {0x10Fu, 1u}}), "over the registers S has a value for");
			bool set_after = false;
			for (size_t k = j + 4; k < pkts.size(); k++) {
				set_after = set_after || pkts[k].op == IT_SET_CONTEXT_REG;
			}
			Check(!set_after, "and no CPU diff SET");
			SetCpShadowValidation(kTestShadowVa);
			Check(ValidateNativeIb(r.ib, nullptr, NativeIbKind::Gfx), "the packet check takes it");
			SetCpShadowValidation(0);
		}
		cp.Job(AsJob(r.ib));
		// The CPU pop in load mode SETs a register a verbatim table wrote even when the copy sees no change.
		Check(cp.cx[0x10F] == 0xAu, gpu ? "GPU pop: the pushed viewport comes back" : "load mode's CPU pop: SET again, as the copy has it");
		Check(!gpu || (cp.dmas == 2 && cp.s[kCpShadowContextDw + 0x10Fu] == 0xAu && cp.s[kCpShadowSaveOffset / 4u + 0x10Fu] == 0xAu),
		      "two copies: P holds the pushed value, and S holds it again after the pop");
	}

	// A second push inside a window does nothing; a pop without a push does nothing.
	{
		auto                  t = make(true);
		std::vector<uint32_t> dcb;
		pop(dcb);
		push(dcb);
		Append(dcb, IT_SET_CONTEXT_REG, {0x10Fu, 0xCu}, false);
		push(dcb);
		pop(dcb);
		draw(dcb);
		auto     r    = t->Forward(dcb);
		uint32_t dmas = 0;
		for (const auto& p: Decode(r.ib)) {
			dmas += p.op == IT_DMA_DATA ? 1u : 0u;
		}
		Check(r.ok && dmas == 2 && r.stats.cp_shadow_pushes == 1 && r.stats.cp_shadow_pops == 1,
		      "a pop with nothing pushed and a second push emit nothing");
		ToyCp cp;
		auto  t2 = make(true);
		cp.Seed(*t2);
		auto r2 = t2->Forward(dcb);
		cp.Job(AsJob(r2.ib));
		Check(cp.cx[0x10F] == 0xAu, "the first pushed state comes back");
	}

	// A window across two buffers with another process between them: the second buffer's preamble LOADs the inner
	// state from S, its pop the pushed one from P.
	{
		auto                  t = make(true);
		ToyCp                 cp;
		cp.Seed(*t);
		std::vector<uint32_t> pairs = {0x10Fu, 0xAu};
		std::vector<uint32_t> dcb1, dcb2;
		push(dcb1);
		AppendIndirect(dcb1, IT_SET_CONTEXT_REG_INDIRECT, pairs, 0x80000000u);
		draw(dcb1);
		draw(dcb2);
		pop(dcb2);
		draw(dcb2);
		auto r1 = t->Forward(dcb1);
		pairs[1] = 0xBu;
		cp.Job(AsJob(r1.ib));
		cp.Foreign();
		auto r2 = t->Forward(dcb2);
		Check(cp.s[kCpShadowContextDw + 0x10Fu] == 0xBu && cp.s[kCpShadowSaveOffset / 4u + 0x10Fu] == 0xAu,
		      "between the buffers S holds the inner value, P the pushed one");
		// Up to the pop's first packet (its PFP_SYNC_ME): the preamble and the draw see the inner value.
		size_t until = 0;
		for (size_t dw = 0; dw < r2.ib.size(); dw += PacketSizeDw(r2.ib[dw])) {
			if (r2.ib[dw] == Pkt3(IT_DMA_DATA, 6, false)) {
				break;
			}
			until = dw;
		}
		ToyCp mid = cp;
		mid.Job(AsJob(std::span<const uint32_t>(r2.ib.data(), until)));
		Check(mid.cx[0x10F] == 0xBu, "the next buffer's preamble LOADs the inner value inside the window");
		cp.Job(AsJob(r2.ib));
		Check(cp.cx[0x10F] == 0xAu && r2.stats.cp_shadow_pops == 1, "the pop in the next buffer restores the pushed value");
	}

	// A register first written inside the window: no pushed value in P, the CPU pop's 0.
	{
		auto                  t = make(true);
		ToyCp                 cp;
		cp.Seed(*t);
		std::vector<uint32_t> dcb;
		push(dcb);
		Append(dcb, IT_SET_CONTEXT_REG, {0x30u, 5u}, false);
		draw(dcb);
		pop(dcb);
		draw(dcb);
		auto r = t->Forward(dcb);
		cp.Job(AsJob(r.ib));
		Check(cp.cx[0x30] == 0u && cp.s[kCpShadowContextDw + 0x30u] == 0u && cp.cx[0x10F] == 0xAu, "it is set to 0 after the LOAD");
	}

	// A push forwarded before shadowing came on: P is seeded with the pushed state, and the pop restores it.
	{
		Pm4Forwarder t;
		Start(t, {{0x10Fu, 0xAu}}, {}, {});
		std::vector<uint32_t> dcb1;
		push(dcb1);
		Append(dcb1, IT_SET_CONTEXT_REG, {0x10Fu, 0xDu}, false);
		draw(dcb1);
		Check(t.Forward(dcb1).ok, "a CPU push");
		t.SetCpShadow(kTestShadowVa, CpShadowMode::Load);
		t.SetCpShadowPushPop(true);
		ToyCp cp;
		cp.Seed(t);
		Check(cp.s[kCpShadowContextDw + 0x10Fu] == 0xDu && cp.s[kCpShadowSaveOffset / 4u + 0x10Fu] == 0xAu, "S holds the inner state, P the pushed");
		std::vector<uint32_t> dcb2;
		pop(dcb2);
		draw(dcb2);
		auto r = t.Forward(dcb2);
		cp.Job(AsJob(r.ib));
		Check(r.stats.cp_shadow_pops == 1 && cp.cx[0x10F] == 0xAu, "the GPU pop restores it");
	}

	// The packet check: a DMA_DATA at S or P only in the push's and the pop's form, and only on the gfx ring.
	{
		SetCpShadowValidation(kTestShadowVa);
		auto ib_of = [](uint32_t control, uint64_t from, uint64_t to, uint32_t command) {
			return std::vector<uint32_t> {Pkt3(IT_DMA_DATA, 6, false), control, static_cast<uint32_t>(from), static_cast<uint32_t>(from >> 32u),
			                              static_cast<uint32_t>(to), static_cast<uint32_t>(to >> 32u), command};
		};
		Check(ValidateNativeIb(ib_of(kCpShadowDmaControl, cx_va, p_va, kCpShadowDmaCommand), nullptr, NativeIbKind::Gfx) &&
		          ValidateNativeIb(ib_of(kCpShadowDmaControl, p_va, cx_va, kCpShadowDmaCommand), nullptr, NativeIbKind::Gfx),
		      "the push's and the pop's copies pass");
		Check(!ValidateNativeIb(ib_of(kCpShadowDmaControl, cx_va, p_va, kCpShadowDmaCommand | 0x10u), nullptr, NativeIbKind::Gfx) &&
		          !ValidateNativeIb(ib_of(kCpShadowDmaControl, 0x1000000u, kTestShadowVa + 0x9000u, kCpShadowDmaCommand), nullptr,
		                            NativeIbKind::Gfx) &&
		          !ValidateNativeIb(ib_of(0u, 0x1000000u, p_va + 0xff0u, 0x40u), nullptr, NativeIbKind::Gfx),
		      "another size, or another copy into S or P, is refused");
		std::vector<uint32_t> cs = ib_of(kCpShadowDmaControl, cx_va, p_va, kCpShadowDmaCommand);
		cs[0] |= 2u;
		Check(!ValidateNativeIb(cs, nullptr, NativeIbKind::Compute), "and on a compute ring");
		Check(ValidateNativeIb(ib_of(0u, 0x1000000u, 0x2000000u, 0x40u), nullptr, NativeIbKind::Gfx),
		      "a title's DMA_DATA elsewhere still passes");
		SetCpShadowValidation(0);
	}
}

// Load mode: the CPU's inserts on CB registers the copy took from a verbatim table (the CP reads the table when it
// runs: here the pairs change after the forwarding, as a GPU write would change them). A target without FMASK runs as
// the title wrote it: no FMASK insert, on the CPU or the GPU, in any mode. The packet check of the display-DCC fix's
// DMA_DATA, and of a COND_EXEC on S or its tables (none of the forwarder's). The display-DCC insert is left out on a
// late INFO only.
void TestCpShadowCbInserts() {
	using Libs::Graphics::NativeGpu::kCpShadowDmaControl;
	using Libs::Graphics::NativeGpu::kCpShadowDmaWordCommand;
	using Libs::Graphics::NativeGpu::kCpShadowDccAnd;
	using Libs::Graphics::NativeGpu::kCpShadowDccFixOffset;
	using Libs::Graphics::NativeGpu::ValidateNativeIb;
	constexpr uint32_t IT_DMA_DATA = 0x50, IT_COND_EXEC = 0x22, IT_ATOMIC_MEM = 0x1E;
	constexpr uint32_t kBase0 = 0x318, kFmask0 = 0x321, kInfo0 = 0x31C, kMask = 0x08E, kBaseExt0 = 0x390, kFmaskExt0 = 0x3A0;
	const uint64_t     cx_va   = kTestShadowVa + 0x1000u;
	const uint64_t     fix_va  = kTestShadowVa + kCpShadowDccFixOffset;
	auto draw  = [](std::vector<uint32_t>& d) { Append(d, IT_DRAW_INDEX_AUTO, {3u, 0u}, false); };
	auto op    = [](std::vector<uint32_t>& d, uint32_t o) { d.insert(d.end(), {0xc0001200u, o}); }; // 1 push, 2 pop, 3 push + clear
	auto count = [](const std::vector<Packet>& pkts, uint32_t code) {
		return static_cast<uint32_t>(std::count_if(pkts.begin(), pkts.end(), [&](const Packet& p) { return p.op == code; }));
	};
	auto dmas_from = [](const std::vector<Packet>& pkts, uint64_t from) {
		std::vector<uint64_t> to;
		for (const auto& p: pkts) {
			if (p.op == 0x50u && p.body.size() == 6 && (p.body[1] | (static_cast<uint64_t>(p.body[2]) << 32u)) == from) {
				to.push_back(p.body[3] | (static_cast<uint64_t>(p.body[4]) << 32u));
			}
		}
		return to;
	};
	auto valid = [](const std::vector<uint32_t>& ib) {
		SetCpShadowValidation(kTestShadowVa);
		const bool ok = ValidateNativeIb(ib, nullptr, NativeIbKind::Gfx);
		SetCpShadowValidation(0);
		return ok;
	};
	const Regs start = {{kMask, 0xFu}, {kBase0, 0x1000u}, {kFmask0, 0u}, {kBaseExt0, 0u}, {kFmaskExt0, 0u}};

	// A late BASE (0x100 when forwarded, 0x2000 when run) on a target without FMASK: the CP draws it as the title wrote it.
	for (const CpShadowMode mode: {CpShadowMode::Load, CpShadowMode::Record, CpShadowMode::Off}) {
		Pm4Forwarder t;
		if (mode != CpShadowMode::Off) {
			t.SetCpShadow(kTestShadowVa, mode);
		}
		Start(t, start, {}, {});
		ToyCp cp;
		cp.Seed(t);
		std::vector<uint32_t> pairs = {kBase0, 0x100u};
		std::vector<uint32_t> dcb;
		AppendIndirect(dcb, IT_SET_CONTEXT_REG_INDIRECT, pairs, 0x80000000u);
		draw(dcb);
		draw(dcb);
		auto r = t.Forward(dcb);
		pairs[1] = 0x2000u;
		const auto pkts      = Decode(r.ib);
		bool       set_fmask = false; // a SET of FMASK to anything but the title's 0 (the preamble replays that)
		for (const auto& p: pkts) {
			set_fmask |= p.op == IT_SET_CONTEXT_REG && p.body.size() == 2 && (p.body[0] & 0xffffu) == kFmask0 && p.body[1] != 0u;
		}
		Check(r.ok && count(pkts, IT_DMA_DATA) == 0 && count(pkts, IT_COND_EXEC) == 0 && !set_fmask && dmas_from(pkts, cx_va + 4u * kBase0).empty(),
		      "a target without FMASK: no FMASK insert on the CPU or the GPU");
		if (mode == CpShadowMode::Load) {
			Check(valid(r.ib), "the packet check takes it");
			cp.Job(AsJob(r.ib));
			Check(cp.cx[kBase0] == 0x2000u && cp.cx[kFmask0] == 0u, "the CP holds the late BASE and the title's FMASK 0");
		}
	}

	// The packet check: no COND_EXEC on S or its fix tables (none of the forwarder's reads them), the display-DCC fix's
	// DMA_DATA only from a context register of S into a value dword of its tables.
	{
		auto cond = [&](uint64_t on) {
			std::vector<uint32_t> ib = {Pkt3(IT_COND_EXEC, 4, false), static_cast<uint32_t>(on), static_cast<uint32_t>(on >> 32u), 0u, 5u,
			                            Pkt3(IT_SET_CONTEXT_REG_INDIRECT, 4, false), static_cast<uint32_t>(fix_va), static_cast<uint32_t>(fix_va >> 32u),
			                            0x80000000u, 1u};
			return valid(ib);
		};
		auto word = [&](uint64_t from, uint64_t to) {
			std::vector<uint32_t> ib = {Pkt3(IT_DMA_DATA, 6, false), kCpShadowDmaControl, static_cast<uint32_t>(from), static_cast<uint32_t>(from >> 32u),
			                            static_cast<uint32_t>(to), static_cast<uint32_t>(to >> 32u), kCpShadowDmaWordCommand};
			return valid(ib);
		};
		Check(!cond(fix_va + 4u) && !cond(fix_va + 16u * 7u + 12u) && !cond(cx_va + 4u * kFmask0), "a COND_EXEC on S or the fix tables is refused");
		Check(word(cx_va + 4u * kInfo0, fix_va + 4u) && word(cx_va + 4u * kInfo0, fix_va + 12u) && word(cx_va + 4u * 0x3FFu, fix_va + 0x7Cu),
		      "the display-DCC fix's DMA_DATA passes");
		Check(!word(cx_va + 4u * kInfo0, fix_va) && !word(cx_va + 4u * kInfo0, fix_va + 8u) && !word(cx_va + 4u * kInfo0, fix_va + 0x84u) &&
		          !word(cx_va + 0x1000u, fix_va + 4u) && !word(cx_va + 4u * kInfo0, cx_va + 4u * kFmask0),
		      "into an offset dword, past the tables, from outside S's context region or into S: refused");
	}

	// Display DCC: a target in a video-out buffer is drawn without DCC. Off, and in load mode with INFO the title's SET,
	// the CPU clears DCC in the copy's INFO. In load mode with INFO from a table the CP may hold another INFO: the GPU
	// clears DCC in its own (DMA_DATA of S's INFO into the slot's tables, ATOMIC_MEM AND, the table SETs it), which the
	// packet check takes; a slot that leaves the video-out buffer gets the CP's INFO back from the second table.
	for (const CpShadowMode mode: {CpShadowMode::Load, CpShadowMode::Off}) {
		for (const bool info_table: {true, false}) {
			Pm4Forwarder t;
			if (mode != CpShadowMode::Off) {
				t.SetCpShadow(kTestShadowVa, mode);
			}
			t.AddDisplayRange(0x200000000ull, 0x2000000ull);
			Start(t, {{kMask, 0xFu}, {kFmask0, 0x1u}}, {}, {});
			std::vector<uint32_t> pairs = {kBase0, 0x2000000u};
			std::vector<uint32_t> dcb;
			if (info_table) {
				pairs.insert(pairs.end(), {kInfo0, (1u << 28u) | 0x40u});
			} else {
				Append(dcb, IT_SET_CONTEXT_REG, {kInfo0, (1u << 28u) | 0x40u}, false);
			}
			AppendIndirect(dcb, IT_SET_CONTEXT_REG_INDIRECT, pairs, 0x80000000u);
			draw(dcb);
			const auto r    = t.Forward(dcb);
			const bool gpu  = mode == CpShadowMode::Load && info_table;
			const auto pkts = Decode(r.ib);
			// SETs of INFO without DCC: the CPU's insert (and, off, the preamble's replay of the copy, which has it).
			uint32_t sets = 0;
			for (const auto& p: pkts) {
				sets += p.op == IT_SET_CONTEXT_REG && !p.body.empty() && (p.body[0] & 0xffffu) == kInfo0 && p.body.size() == 2 &&
				                p.body[1] == 0x40u
				            ? 1u
				            : 0u;
			}
			const uint64_t dcc_va = kTestShadowVa + kCpShadowDccFixOffset; // slot 0's tables
			const auto     to     = dmas_from(pkts, cx_va + 4u * kInfo0);
			Check(r.ok && r.stats.cp_shadow_dcc_gpu == (gpu ? 1u : 0u) && (sets != 0) == !gpu && count(pkts, IT_ATOMIC_MEM) == (gpu ? 1u : 0u) &&
			          (!gpu || (to.size() == 2 && to[0] == dcc_va + 4u && to[1] == dcc_va + 12u)),
			      gpu ? "load mode, INFO from a table: the GPU clears DCC in the CP's INFO" : "the CPU clears DCC in the copy's INFO");
			if (!gpu) {
				continue;
			}
			Check(valid(r.ib), "the packet check takes the display-DCC fix");
			ToyCp cp;
			cp.Seed(t);
			cp.Job(AsJob(r.ib));
			Check(cp.cx[kInfo0] == 0x40u && cp.s[kCpShadowContextDw + kInfo0] == 0x40u, "the CP draws without DCC, and S holds that INFO");
			// The slot leaves the video-out buffer (BASE the title's SET, INFO untouched): the CP's INFO comes back.
			std::vector<uint32_t> away;
			Append(away, IT_SET_CONTEXT_REG, {kBase0, 0x1000u}, false);
			draw(away);
			const auto r2 = t.Forward(away);
			cp.Job(AsJob(r2.ib));
			Check(r2.ok && valid(r2.ib) && cp.cx[kInfo0] == ((1u << 28u) | 0x40u), "off the video-out buffer the CP's INFO comes back, DCC and all");
			// An AND anywhere else, or of another mask, fails the packet check.
			std::vector<uint32_t> bad = {Pkt3(IT_ATOMIC_MEM, 8, false), kCpShadowDccAnd, static_cast<uint32_t>(dcc_va + 12u),
			                             static_cast<uint32_t>((dcc_va + 12u) >> 32u), ~(1u << 28u), 0u, 0u, 0u, 6u};
			std::vector<uint32_t> mask = {Pkt3(IT_ATOMIC_MEM, 8, false), kCpShadowDccAnd, static_cast<uint32_t>(dcc_va + 4u),
			                              static_cast<uint32_t>((dcc_va + 4u) >> 32u), 0u, 0u, 0u, 0u, 6u};
			Check(!valid(bad) && !valid(mask), "the packet check refuses another AND");
		}
	}

	// A GPU push, the display target bound by a table inside the window (the GPU clears its DCC), the pop: the CP holds
	// the pushed target's INFO again, with its own format, and nothing is given back on it.
	{
		Pm4Forwarder t;
		t.SetCpShadow(kTestShadowVa, CpShadowMode::Load);
		t.SetCpShadowPushPop(true);
		t.AddDisplayRange(0x200000000ull, 0x2000000ull);
		Start(t, {{kMask, 0xFu}, {kFmask0, 0x1u}}, {}, {});
		ToyCp cp;
		cp.Seed(t);
		const std::vector<uint32_t> pushed  = {kBase0, 0x1000u, kInfo0, (1u << 28u) | 0x44u};
		const std::vector<uint32_t> display = {kBase0, 0x2000000u, kInfo0, (1u << 28u) | 0x40u};
		std::vector<uint32_t>       dcb;
		AppendIndirect(dcb, IT_SET_CONTEXT_REG_INDIRECT, pushed, 0x80000000u);
		draw(dcb);
		op(dcb, 1u);
		AppendIndirect(dcb, IT_SET_CONTEXT_REG_INDIRECT, display, 0x80000000u);
		draw(dcb);
		op(dcb, 2u);
		draw(dcb);
		const auto r = t.Forward(dcb);
		Check(r.ok && r.stats.cp_shadow_pops == 1 && r.stats.cp_shadow_dcc_gpu == 1 && r.stats.cp_shadow_dcc_back == 0,
		      "the GPU clears DCC inside the window and gives nothing back after the pop");
		Check(valid(r.ib), "the packet check takes it");
		cp.Job(AsJob(r.ib));
		Check(cp.cx[kBase0] == 0x1000u && cp.cx[kInfo0] == ((1u << 28u) | 0x44u), "after the pop: the pushed target and its own INFO");
	}
}

// SetCpShadowWaitOff: the wraps of an IB in order. Every WAIT_REG_MEM sits between kCpShadowWaitOff and
// kCpShadowWaitOn, nothing but waits, barriers, PFP_SYNC_ME, exit guards, clock copies and fillers in between, and an
// ME wait is followed by PFP_SYNC_ME before the "on". `waits_out`: waits outside any wrap.
struct WaitWrapScan {
	bool     ok        = true;
	uint32_t wraps     = 0;
	uint32_t waits     = 0;
	uint32_t waits_out = 0;
};
WaitWrapScan ScanWaitWraps(std::span<const uint32_t> ib) {
	using Libs::Graphics::NativeGpu::kCpShadowWaitOff;
	using Libs::Graphics::NativeGpu::kCpShadowWaitOn;
	WaitWrapScan out;
	bool         in         = false;
	bool         me_pending = false;
	for (size_t dw = 0; dw < ib.size();) {
		const uint32_t size = PacketSizeDw(ib[dw]);
		const uint32_t op   = (ib[dw] >> 8u) & 0xffu;
		if (dw + size > ib.size()) {
			out.ok = false;
			break;
		}
		const bool off = size == 3 && std::equal(kCpShadowWaitOff.begin(), kCpShadowWaitOff.end(), ib.begin() + static_cast<std::ptrdiff_t>(dw));
		const bool on  = size == 3 && std::equal(kCpShadowWaitOn.begin(), kCpShadowWaitOn.end(), ib.begin() + static_cast<std::ptrdiff_t>(dw));
		if (off) {
			out.ok &= !in;
			in         = true;
			me_pending = false;
			out.wraps++;
		} else if (on && in) {
			out.ok &= !me_pending;
			in = false;
		} else if (op == IT_CONTEXT_CONTROL) {
			out.ok &= !in; // a gated preamble's {0, enables} outside a wrap, kCpShadowOff, the full preamble's
		} else if (op == 0x3Cu) {
			out.waits++;
			out.waits_out += in ? 0u : 1u;
			me_pending |= in && (ib[dw + 1] & (1u << 8u)) == 0;
		} else if (op == IT_PFP_SYNC_ME) {
			me_pending = false;
		} else if (in && op != 0x49u && op != 0x22u && op != 0x3Fu && op != 0x40u && op != IT_NOP) {
			out.ok = false; // a SET, a LOAD, a draw inside the wrap
		}
		dw += size;
	}
	out.ok &= !in;
	return out;
}

// Part A of hang survival: load mode wraps every GPU wait (a guest wait the GPU runs, a barrier on our fence, a held
// segment's barrier and wait), so the CP sits at a hang with shadowing off; neither LabelPipeline patch touches the
// pair; record and off mode, and KYTY_NATIVE_GPU_SHADOW_WAIT_OFF=0, keep the old bytes; the packet check takes the new
// CONTEXT_CONTROL only while S is registered.
void TestCpShadowWaitWrap() {
	using Libs::Graphics::NativeGpu::kCpShadowWaitOff;
	using Libs::Graphics::NativeGpu::NopOut;
	constexpr uint64_t kAbort = 0x400000fff808ull, kRun = 0x400000fff80cull, kStub = 0x400000ffffe0ull;
	static uint32_t    label = 0;
	const uint64_t     addr  = reinterpret_cast<uint64_t>(&label);
	std::vector<uint32_t> dcb;
	Append(dcb, IT_SET_SH_REG, {0x00Cu, 0x11u}, false);
	Append(dcb, IT_DISPATCH_DIRECT, {1u, 1u, 1u, 1u}, false);
	AppendWait(dcb, addr, 1); // an ME wait
	Append(dcb, IT_SET_SH_REG, {0x00Cu, 0x12u}, false);
	Append(dcb, IT_DISPATCH_DIRECT, {2u, 1u, 1u, 1u}, false);
	Append(dcb, 0x3Cu, {3u | (1u << 4u) | (1u << 8u), static_cast<uint32_t>(addr), static_cast<uint32_t>(addr >> 32u), 2u, 0xffffffffu, 4u},
	       false); // a PFP wait
	Append(dcb, IT_DISPATCH_DIRECT, {3u, 1u, 1u, 1u}, false);
	auto setup = [&](Pm4Forwarder& t, TestOracle& o, CpShadowMode mode, bool guards) {
		t.SetNativeLabels(&o, kTrackerVa);
		t.SetWaitsVerbatim(true);
		t.SetFenceAddress(kFenceVa);
		if (guards) {
			t.SetExitGuard(kAbort, kRun, kStub);
		}
		t.SetCpShadow(mode == CpShadowMode::Off ? 0u : kTestShadowVa, mode);
	};
	SetCpShadowValidation(kTestShadowVa);
	for (const bool guards: {true, false}) {
		for (const auto plan: {LabelOracle::Plan::Native, LabelOracle::Plan::Met, LabelOracle::Plan::Split}) {
			Pm4Forwarder t;
			TestOracle    o;
			setup(t, o, CpShadowMode::Load, guards);
			o.plan = plan;
			ToyCp cp;
			cp.Seed(t);
			cp.waits_unshadowed = true;
			const auto r = t.Forward(dcb);
			Check(r.ok && r.cp_shadow, "load mode: forwarded");
			const WaitWrapScan scan = ScanWaitWraps(r.ib);
			Check(scan.ok && scan.waits >= 2 && scan.waits_out == 0 && scan.wraps == r.stats.cp_shadow_wait_wraps && scan.wraps >= 2,
			      "(a) every GPU wait between the wrap's two packets, nothing that SETs or LOADs between them, PFP_SYNC_ME after an ME wait");
			Check(ValidateNativeIb(r.ib, nullptr, NativeIbKind::Gfx), "(a) the packet check takes the wrapped IB");
			cp.Job(AsJob(r.ib));
			Check(cp.waits == scan.waits && cp.sh[0x00C] == 0x12u, "(a) the toy CP runs every wait unshadowed, and the state ends as written");
			if (plan != LabelOracle::Plan::Split) {
				continue;
			}
			// (b) LabelPipeline NOPs either the held segment's barrier or its wait: the pair is outside both.
			Check(r.segments.size() == 3, "(b) two held segments");
			for (size_t k = 1; k < r.segments.size(); k++) {
				const auto& s = r.segments[k];
				Check(s.held && s.barrier_len != 0 && s.wait_len != 0, "(b) a held segment with a barrier and a native wait");
				for (const auto& [from, len]: {std::pair {s.barrier_dw, s.barrier_len}, std::pair {s.wait_dw, s.wait_len}}) {
					Check(from >= 3 && std::equal(kCpShadowWaitOff.begin(), kCpShadowWaitOff.end(), r.ib.begin() + s.barrier_dw - 3),
					      "(b) the off packet right before the barrier");
					for (uint32_t i = from; i < from + len; i++) {
						Check(r.ib[i] != Pkt3(IT_CONTEXT_CONTROL, 2, false), "(b) no CONTEXT_CONTROL inside a patch range");
					}
					std::vector<uint32_t> patched = r.ib;
					NopOut(patched, from, len);
					const WaitWrapScan p = ScanWaitWraps(patched);
					Check(p.ok && p.wraps == scan.wraps && p.waits_out == 0, "(b) the patched IB keeps every wrap");
					Check(ValidateNativeIb(patched, nullptr, NativeIbKind::Gfx), "(b) and passes the packet check");
					ToyCp pc;
					pc.Seed(t);
					pc.waits_unshadowed = true;
					pc.Job(AsJob(patched));
				}
			}
		}
	}
	// (c) Off and record mode, and the switch at 0 in load mode: no wrap, the waits as before.
	for (const auto plan: {LabelOracle::Plan::Native, LabelOracle::Plan::Met, LabelOracle::Plan::Split}) {
		std::vector<std::vector<Packet>> stripped;
		for (int variant = 0; variant < 4; variant++) {
			Pm4Forwarder t;
			TestOracle    o;
			const CpShadowMode mode = variant == 0 ? CpShadowMode::Off : variant == 1 ? CpShadowMode::Record : CpShadowMode::Load;
			setup(t, o, mode, true);
			if (variant == 2) {
				t.SetCpShadowWaitOff(false);
			}
			o.plan       = plan;
			const auto r = t.Forward(dcb);
			const auto scan = ScanWaitWraps(r.ib);
			if (variant < 3) {
				Check(r.ok && scan.ok && scan.wraps == 0 && r.stats.cp_shadow_wait_wraps == 0 && scan.waits >= 2 && scan.waits_out == scan.waits,
				      "(c) off, record, and load with the switch at 0: no wrap");
			} else {
				Check(r.ok && scan.ok && scan.wraps >= 2 && scan.waits_out == 0, "(c) load: wrapped");
			}
			if (variant >= 2) {
				// The same packets but the wrap's: its CONTEXT_CONTROLs and the PFP_SYNC_ME it adds.
				std::vector<Packet> pkts;
				for (const auto& p: Decode(r.ib)) {
					const bool wrap_cc = p.op == IT_CONTEXT_CONTROL && p.body.size() == 2 && p.body[0] == 0u;
					if (!wrap_cc && p.op != IT_PFP_SYNC_ME) {
						pkts.push_back(p);
					}
				}
				stripped.push_back(std::move(pkts));
			}
		}
		Check(stripped.size() == 2 && stripped[0].size() == stripped[1].size(), "(c) wrapped and unwrapped differ only by the wrap");
		for (size_t i = 0; i < stripped[0].size(); i++) {
			Check(stripped[0][i].op == stripped[1][i].op && stripped[0][i].body == stripped[1][i].body, "(c) packet for packet");
		}
	}
	// Record mode with the wrap asked for there too.
	{
		Pm4Forwarder t;
		TestOracle    o;
		setup(t, o, CpShadowMode::Record, true);
		t.SetCpShadowWaitOff(true, true);
		o.plan       = LabelOracle::Plan::Native;
		const auto r = t.Forward(dcb);
		const auto scan = ScanWaitWraps(r.ib);
		Check(r.ok && scan.ok && scan.wraps == 2 && scan.waits_out == 0, "record mode wraps when asked to");
	}
	// The compute ring has no CONTEXT_CONTROL: never wrapped.
	{
		Pm4Forwarder t;
		TestOracle    o;
		t.SetComputeQueue(true);
		t.SetComputeRing(true);
		t.SetNativeLabels(&o, kTrackerVa);
		t.SetFenceAddress(kFenceVa);
		t.SetCpShadow(kTestShadowVa, CpShadowMode::Load);
		o.plan = LabelOracle::Plan::Met;
		std::vector<uint32_t> acb;
		Append(acb, IT_DISPATCH_DIRECT, {1u, 1u, 1u, 1u}, true);
		AppendWait(acb, addr, 1);
		acb[acb.size() - 7] |= 2u; // the compute header
		Append(acb, IT_DISPATCH_DIRECT, {2u, 1u, 1u, 1u}, true);
		const auto r = t.Forward(acb);
		Check(r.ok && ScanWaitWraps(r.ib).wraps == 0 && FindFirst(Decode(r.ib), IT_CONTEXT_CONTROL) == nullptr, "no wrap on a compute ring");
	}
	// (d) The packet check: the "off, load untouched" form only on the gfx ring and only while S is registered.
	{
		std::vector<uint32_t> ib(kCpShadowWaitOff.begin(), kCpShadowWaitOff.end());
		ib.insert(ib.end(), {0xffff1000u, 0xffff1000u, 0xffff1000u, 0xffff1000u, 0xffff1000u});
		SetCpShadowValidation(kTestShadowVa);
		Check(ValidateNativeIb(ib, nullptr, NativeIbKind::Gfx), "(d) the wait's off form passes with S registered");
		Check(!ValidateNativeIb(ib, nullptr, NativeIbKind::Compute), "(d) not on a compute ring");
		Libs::Graphics::NativeGpu::SetNativeIbValidation(false);
		Check(ValidateNativeIb(ib, nullptr, NativeIbKind::Gfx), "(d) the default check takes it as well");
		Libs::Graphics::NativeGpu::SetNativeIbValidation(true);
		SetCpShadowValidation(0);
		Check(!ValidateNativeIb(ib, nullptr, NativeIbKind::Gfx), "(d) refused without a shadow buffer");
		Libs::Graphics::NativeGpu::SetNativeIbValidation(false);
		Check(!ValidateNativeIb(ib, nullptr, NativeIbKind::Gfx), "(d) by the default check too");
		Libs::Graphics::NativeGpu::SetNativeIbValidation(true);
		std::vector<uint32_t> other = {Pkt3(IT_CONTEXT_CONTROL, 2, false), 0x80000000u, 0x00000000u};
		SetCpShadowValidation(kTestShadowVa);
		Check(!ValidateNativeIb(other, nullptr, NativeIbKind::Gfx), "(d) another CONTEXT_CONTROL stays refused");
	}
	SetCpShadowValidation(0);
}

// KYTY_NATIVE_GPU_INJECT_HANG (SetInjectWait): the hang tests' wait appears exactly once, at the body's start, wrapped
// in load mode, guarded and registered for the stop; the bare one is refused with shadowing on and goes unwrapped and
// unregistered without it.
void TestInjectWait() {
	constexpr uint64_t kAbort = 0x400000fff808ull, kRun = 0x400000fff80cull, kStub = 0x400000ffffe0ull;
	constexpr uint64_t kInject = 0x400000fff810ull;
	std::vector<uint32_t> dcb;
	Append(dcb, IT_SET_SH_REG, {0x00Cu, 0x11u}, false);
	Append(dcb, IT_DISPATCH_DIRECT, {1u, 1u, 1u, 1u}, false);
	auto waits_on = [&](const std::vector<uint32_t>& ib) {
		uint32_t n = 0;
		for (const auto& p: Decode(ib)) {
			n += p.op == 0x3Cu && p.body.size() >= 3 && p.body[1] == static_cast<uint32_t>(kInject) && p.body[3] == 1u ? 1u : 0u;
		}
		return n;
	};
	for (const CpShadowMode mode: {CpShadowMode::Load, CpShadowMode::Off}) {
		Pm4Forwarder t;
		TestOracle    o;
		t.SetNativeLabels(&o, kTrackerVa);
		t.SetFenceAddress(kFenceVa);
		t.SetExitGuard(kAbort, kRun, kStub);
		t.SetCpShadow(mode == CpShadowMode::Off ? 0u : kTestShadowVa, mode);
		t.SetInjectWait(kInject);
		Check(t.InjectWaitArmed(), "armed");
		const auto r = t.Forward(dcb);
		const auto scan = ScanWaitWraps(r.ib);
		Check(r.ok && r.injected && waits_on(r.ib) == 1 && !t.InjectWaitArmed(), "the injected wait once, then disarmed");
		Check(r.segments.size() == 1 && r.segments[0].gpu_waits.size() == 1 && r.segments[0].gpu_waits[0].addr == kInject &&
		          r.segments[0].gpu_waits[0].ref == 1u,
		      "registered as a GPU wait of its segment (the stop releases it)");
		Check(mode == CpShadowMode::Load ? (scan.ok && scan.wraps == 1 && scan.waits_out == 0) : (scan.wraps == 0 && scan.waits_out == 1),
		      "wrapped in load mode only");
		SetCpShadowValidation(mode == CpShadowMode::Load ? kTestShadowVa : 0u);
		Check(ValidateNativeIb(r.ib, nullptr, NativeIbKind::Gfx), "the packet check takes it");
		SetCpShadowValidation(0);
		const auto r2 = t.Forward(dcb);
		Check(r2.ok && !r2.injected && waits_on(r2.ib) == 0, "the next buffer has none");
	}
	{
		Pm4Forwarder t;
		TestOracle    o;
		t.SetNativeLabels(&o, kTrackerVa);
		t.SetFenceAddress(kFenceVa);
		t.SetExitGuard(kAbort, kRun, kStub);
		t.SetCpShadow(kTestShadowVa, CpShadowMode::Load);
		t.SetInjectWait(kInject, true);
		const auto r = t.Forward(dcb);
		Check(r.ok && !r.injected && waits_on(r.ib) == 0 && t.InjectWaitArmed(), "a bare wait is refused while shadowing is on");
	}
	{
		Pm4Forwarder t;
		TestOracle    o;
		t.SetNativeLabels(&o, kTrackerVa);
		t.SetFenceAddress(kFenceVa);
		t.SetExitGuard(kAbort, kRun, kStub);
		t.SetInjectWait(kInject, true);
		const auto r = t.Forward(dcb);
		Check(r.ok && r.injected && waits_on(r.ib) == 1 && r.segments[0].gpu_waits.empty() && ScanWaitWraps(r.ib).wraps == 0,
		      "the bare wait without shadowing: unwrapped and not registered");
	}
	{
		// A KFD queue's (kfd-wait): a compute wait, no wrap, registered.
		Pm4Forwarder t;
		TestOracle    o;
		t.SetComputeQueue(true);
		t.SetComputeRing(true);
		t.SetNativeLabels(&o, kTrackerVa);
		t.SetFenceAddress(kFenceVa);
		t.SetInjectWait(kInject);
		std::vector<uint32_t> acb;
		Append(acb, IT_DISPATCH_DIRECT, {1u, 1u, 1u, 1u}, true);
		const auto r = t.Forward(acb);
		Check(r.ok && r.injected && waits_on(r.ib) == 1 && r.segments[0].gpu_waits.size() == 1 &&
		          ValidateNativeIb(r.ib, nullptr, NativeIbKind::Compute),
		      "on a compute ring: the compute wait, registered");
	}
	// SetInjectShader (fault, spin): one dispatch of Kyty's shader before the guest's, once, in either shadow mode.
	for (const CpShadowMode mode: {CpShadowMode::Load, CpShadowMode::Off}) {
		constexpr uint64_t kCode = 0x400001010000ull;
		Pm4Forwarder      t;
		TestOracle         o;
		t.SetNativeLabels(&o, kTrackerVa);
		t.SetFenceAddress(kFenceVa);
		t.SetExitGuard(kAbort, kRun, kStub);
		t.SetCpShadow(mode == CpShadowMode::Off ? 0u : kTestShadowVa, mode);
		t.SetInjectShader(kCode);
		auto dispatches = [](const std::vector<uint32_t>& ib, uint32_t* first_pgm) {
			uint32_t n = 0, pgm = 0;
			for (const auto& p: Decode(ib)) {
				if (p.op == IT_SET_SH_REG && p.body.size() >= 2 && p.body[0] == 0x20Cu) {
					pgm = p.body[1];
				}
				if (p.op == IT_DISPATCH_DIRECT) {
					if (n++ == 0) {
						*first_pgm = pgm;
					}
				}
			}
			return n;
		};
		const auto r   = t.Forward(dcb);
		uint32_t   pgm = 0;
		Check(r.ok && r.injected && dispatches(r.ib, &pgm) == 2 && pgm == static_cast<uint32_t>(kCode >> 8u),
		      "the injected dispatch runs Kyty's shader before the guest's");
		SetCpShadowValidation(mode == CpShadowMode::Load ? kTestShadowVa : 0u);
		Check(ValidateNativeIb(r.ib, nullptr, NativeIbKind::Gfx), "the packet check takes the injected dispatch");
		SetCpShadowValidation(0);
		const auto r2 = t.Forward(dcb);
		Check(r2.ok && !r2.injected && dispatches(r2.ib, &pgm) == 1, "the next buffer has only the guest's");
	}
}

// KYTY_NATIVE_GPU_AUDIT (SetAudit): the guest's sync packets field by field, from its own dwords.
size_t Form(Libs::Graphics::NativeGpu::AuditSync s) {
	return static_cast<size_t>(s);
}

void TestAuditSyncFields() {
	using Libs::Graphics::NativeGpu::AuditSync;
	Pm4Forwarder t;
	t.SetAudit(true);
	t.SetFenceAddress(kFenceVa);
	static uint32_t label   = 1;
	static uint64_t label64 = 1;
	const uint64_t  a       = reinterpret_cast<uint64_t>(&label);
	const uint64_t  a64     = reinterpret_cast<uint64_t>(&label64);
	std::vector<uint32_t> dcb;
	// WAIT_REG_MEM: EQUAL on memory by the PFP, CACHE_POLICY 1. WAIT_REG_MEM_64: GREATER_EQUAL, a reserved bit (12) set.
	Append(dcb, 0x3Cu, {3u | (1u << 4u) | (1u << 8u) | (1u << 25u), static_cast<uint32_t>(a), static_cast<uint32_t>(a >> 32u), 1u, 0xffffffffu, 4u},
	       false);
	Append(dcb, 0x93u,
	       {5u | (1u << 4u) | (1u << 12u), static_cast<uint32_t>(a64), static_cast<uint32_t>(a64 >> 32u), 1u, 0u, 0xffffffffu, 0u, 4u}, false);
	// libSceAgc's RELEASE_MEM (BOTTOM_OF_PIPE_TS, end of pipe, GLM_WB, CACHE_POLICY 2, 32-bit data to L2) and Kyty's marker.
	AppendGuestRelease(dcb, 1, 0, 0x202000300ull, 5, 1, 0x28u | (5u << 8u) | (1u << 12u) | (2u << 25u));
	AppendReleaseMarker(dcb, 1, 0, 0x202000304ull, 6, 0);
	// WRITE_DATA to memory with WR_CONFIRM and CACHE_POLICY 3, and a libSceAgc debug-marker string.
	Append(dcb, IT_WRITE_DATA, {(5u << 8u) | (1u << 20u) | (3u << 25u), 0x02020400u, 0x2u, 7u}, false);
	Append(dcb, IT_WRITE_DATA, {0u, 0xc343u, 0u, 0x41414141u}, false);
	// ACQUIRE_MEM: the engine bit, GL2_INV and GL2_WB.
	Append(dcb, IT_ACQUIRE_MEM, {1u << 31u, 0xffffffffu, 0xffu, 0u, 0u, 4u, (1u << 14u) | (1u << 15u)}, false);
	const auto  r = t.Forward(dcb);
	const auto& s = r.sync;
	Check(r.ok && r.refusals.empty(), "the audited buffer forwards");
	Check(s.packets[Form(AuditSync::Wait)] == 1 && s.policy[Form(AuditSync::Wait)][1] == 1 && s.engine[Form(AuditSync::Wait)][1] == 1 &&
	          s.wait_function[0][3] == 1 && s.wait_mem_space[0][1] == 1 && s.wait_operation[0][0] == 1 && s.odd[Form(AuditSync::Wait)] == 0,
	      "WAIT_REG_MEM's fields");
	Check(s.packets[Form(AuditSync::Wait64)] == 1 && s.wait_function[1][5] == 1 && s.odd[Form(AuditSync::Wait64)] == 1 &&
	          s.odd_bits[Form(AuditSync::Wait64)] == (1u << 12u),
	      "WAIT_REG_MEM_64's fields, the reserved bit reported");
	Check(s.policy_lost[Form(AuditSync::Wait)] == 1 && s.policy_lost[Form(AuditSync::Wait64)] == 0,
	      "the barrier a wait becomes drops its CACHE_POLICY");
	Check(s.packets[Form(AuditSync::Release)] == 1 && s.policy[Form(AuditSync::Release)][2] == 1 && s.release_event[0][0x28] == 1 &&
	          s.release_gcr[0][0] == 1 && s.release_dst_sel[0][1] == 1 && s.release_data_sel[0][1] == 1 && s.release_int_sel[0][0] == 1,
	      "libSceAgc's RELEASE_MEM fields");
	Check(s.packets[Form(AuditSync::ReleaseMarker)] == 1 && s.release_event[1][0x28] == 1 && s.policy[Form(AuditSync::ReleaseMarker)][0] == 1,
	      "Kyty's marker counted apart");
	Check(s.packets[Form(AuditSync::WriteData)] == 1 && s.write_markers == 1 && s.write_dst_sel[5] == 1 && s.write_confirm == 1 &&
	          s.policy[Form(AuditSync::WriteData)][3] == 1,
	      "WRITE_DATA's fields, debug-marker strings apart");
	Check(s.packets[Form(AuditSync::Acquire)] == 1 && s.engine[Form(AuditSync::Acquire)][1] == 1 && s.acquire_gcr[14] == 1 &&
	          s.acquire_gcr[15] == 1 && s.odd[Form(AuditSync::Acquire)] == 0,
	      "ACQUIRE_MEM's engine and GCR bits");
	// Summed as the backend does, into 64-bit counts.
	Libs::Graphics::NativeGpu::SyncAuditT<uint64_t> sum;
	sum.Add(s);
	sum.Add(s);
	Check(sum.packets[Form(AuditSync::Wait)] == 2 && sum.release_gcr[0][0] == 2 && sum.odd_bits[Form(AuditSync::Wait64)] == (1u << 12u),
	      "sums add the counts and OR the bits");
	Pm4Forwarder off;
	off.SetFenceAddress(kFenceVa);
	const auto ro = off.Forward(dcb);
	Check(ro.ok && ro.sync.packets[Form(AuditSync::Wait)] == 0 && ro.sync.packets[Form(AuditSync::Release)] == 0,
	      "without the audit nothing is recorded");
}

// policy_lost: the title asked a CACHE_POLICY, and the GPU runs a packet of the forwarder's instead of the title's.
void TestAuditPolicyLost() {
	using Libs::Graphics::NativeGpu::AuditSync;
	Pm4Forwarder t;
	TestOracle    o;
	t.SetNativeLabels(&o, kTrackerVa);
	t.SetFenceAddress(kFenceVa);
	t.SetAudit(true);
	o.plan = LabelOracle::Plan::Native;
	static uint32_t label = 0;
	const uint64_t  addr  = reinterpret_cast<uint64_t>(&label);
	std::vector<uint32_t> dcb;
	Append(dcb, IT_DISPATCH_DIRECT, {1u, 1u, 1u, 1u}, false);
	Append(dcb, 0x3Cu, {3u | (1u << 4u) | (2u << 25u), static_cast<uint32_t>(addr), static_cast<uint32_t>(addr >> 32u), 1u, 0xffffffffu, 4u},
	       false);
	Append(dcb, IT_DISPATCH_DIRECT, {1u, 1u, 1u, 1u}, false);
	const auto r = t.Forward(dcb);
	Check(r.ok && r.stats.waits_native == 1 && r.sync.policy_lost[Form(AuditSync::Wait)] == 1, "the wait in our form loses its policy");
	t.SetWaitsVerbatim(true);
	const auto rv = t.Forward(dcb);
	Check(rv.ok && rv.stats.waits_native == 1 && rv.sync.policy_lost[Form(AuditSync::Wait)] == 0, "as written it keeps it");

	// Releases in the guest's event keep it (CACHE_POLICY 3, libSceAgc's), also one whose interrupt the tracker raises
	// (it goes as written without the interrupt); the barrier's event (EVENT_INDEX 0, which LabelEventCntl does not
	// keep) does not.
	std::vector<uint32_t> rel;
	AppendGuestRelease(rel, 1, 0, 0x202000300ull, 5, 1);
	AppendGuestRelease(rel, 1, 0, 0x202000304ull, 5, 0, 0x06000014u);
	AppendGuestRelease(rel, 0, 2, 0, 0);
	AppendGuestRelease(rel, 1, 0, 0x202000308ull, 5);
	const auto rr = t.Forward(rel);
	Check(rr.ok && rr.sync.packets[Form(AuditSync::Release)] == 4 && rr.sync.policy[Form(AuditSync::Release)][3] == 4 &&
	          rr.sync.policy_lost[Form(AuditSync::Release)] == 1,
	      "one of four releases loses its policy");
}

// audit_waits: each wait a segment runs as a GPU wait or a barrier, with the first point after it.
void TestAuditWaitsRecorded() {
	Pm4Forwarder t;
	TestOracle    o;
	t.SetNativeLabels(&o, kTrackerVa);
	t.SetFenceAddress(kFenceVa);
	t.SetAudit(true);
	static uint32_t label = 0;
	static uint32_t other = 0;
	const uint64_t  a     = reinterpret_cast<uint64_t>(&label);
	const uint64_t  b     = reinterpret_cast<uint64_t>(&other);
	std::vector<uint32_t> dcb;
	Append(dcb, IT_DISPATCH_DIRECT, {1u, 1u, 1u, 1u}, false);
	AppendReleaseMarker(dcb, 1, 2, a, 1, 5); // the GPU writes the label (a wake point), then an interrupt (another)
	AppendWait(dcb, a, 1);                   // decided by that write: a GPU wait
	Append(dcb, IT_DISPATCH_DIRECT, {1u, 1u, 1u, 1u}, false);
	AppendWait(dcb, b, 3); // the oracle: met, a barrier
	Append(dcb, IT_DISPATCH_DIRECT, {1u, 1u, 1u, 1u}, false);
	o.plan       = LabelOracle::Plan::Met;
	const auto r = t.Forward(dcb);
	Check(r.ok && r.segments.size() == 1 && r.segments[0].audit_waits.size() == 2 && r.segments[0].points.size() == 3,
	      "both waits recorded in their segment");
	const auto& w = r.segments[0].audit_waits;
	const auto& p = r.segments[0].points;
	Check(!w[0].barrier && w[0].local && !w[0].met && w[0].wait.addr == a && w[0].wait.ref == 1 && w[0].next_point == 2 &&
	          p[0].kind == TrackerPoint::Kind::Wake && p[1].kind == TrackerPoint::Kind::Interrupt && p[0].dw == p[1].dw,
	      "the GPU wait comes after the points flushed before it");
	Check(w[1].barrier && !w[1].local && w[1].wait.addr == b && w[1].next_point == 2 && p[2].kind == TrackerPoint::Kind::End && p[2].dw > p[1].dw,
	      "the barrier comes before the segment's end");
	// A held wait is not among them: it is the next segment's.
	o.plan        = LabelOracle::Plan::Split;
	const auto rs = t.Forward(dcb);
	Check(rs.ok && rs.segments.size() == 2 && rs.segments[1].held && rs.segments[0].audit_waits.size() == 1 && rs.segments[1].audit_waits.empty(),
	      "the held wait is the segment's `wait`");
}

// refusals: what refused the buffer, each opcode and reason once.
void TestAuditRefusalReasons() {
	using Libs::Graphics::NativeGpu::RefuseWhy;
	Pm4Forwarder t;
	t.SetAudit(true);
	t.SetFenceAddress(kFenceVa);
	std::vector<uint32_t> dcb;
	Append(dcb, IT_DISPATCH_DIRECT, {1u, 1u, 1u, 1u}, false);
	Append(dcb, 0x3Cu, {3u, 0x1234u, 0u, 1u, 0xffffffffu, 4u}, false); // MEM_SPACE 0: a register wait
	const auto r = t.Forward(dcb);
	Check(!r.ok && r.refusals.size() == 1 && r.refusals[0].why == RefuseWhy::RegisterWait && r.refusals[0].op == 0x3Cu &&
	          r.refusals[0].dw == 5 && r.refusals[0].count == 1 && r.refusals[0].nd == 5 && r.refusals[0].d[0] == dcb[5] &&
	          r.refusals[0].d[1] == 3u,
	      "a register wait refuses the buffer with its reason and dwords");
	// Soft refusals: each packet once, the end of the walk not again.
	std::vector<uint32_t> soft;
	Append(soft, 0xA1u, {0u}, false);
	Append(soft, IT_DISPATCH_DIRECT, {1u, 1u, 1u, 1u}, false);
	Append(soft, 0xA1u, {1u}, false);
	Append(soft, 0xB2u, {0u, 0u}, false);
	const auto rs = t.Forward(soft);
	Check(!rs.ok && rs.refusals.size() == 2 && rs.refusals[0].op == 0xA1u && rs.refusals[0].why == RefuseWhy::Unknown &&
	          rs.refusals[0].count == 2 && rs.refusals[0].dw == 0 && rs.refusals[1].op == 0xB2u && rs.refusals[1].count == 1,
	      "unknown opcodes once per packet");
	Check(std::string(Libs::Graphics::NativeGpu::RefuseWhyName(RefuseWhy::RegisterWait)) == "register wait", "reasons have names");
	// A GDS release without a partition is a soft refusal that names its packet now (the log said op 0x00 at dw 0).
	Pm4Forwarder g;
	TestOracle    o;
	g.SetNativeLabels(&o, kTrackerVa);
	g.SetAudit(true);
	std::vector<uint32_t> gds;
	Append(gds, IT_DISPATCH_DIRECT, {1u, 1u, 1u, 1u}, false);
	AppendReleaseMarker(gds, 5, 0, 0x1000u, 0, 0);
	const auto rg = g.Forward(gds);
	Check(!rg.ok && rg.unknown_op == IT_NOP && rg.unknown_dw == 5 && rg.refusals.size() == 1 && rg.refusals[0].why == RefuseWhy::ReleaseGds,
	      "the GDS release names its packet");
}

// AgcDcbResetQueue op 0x200: PIXEL_PIPE_STAT_CONTROL as libSceAgc writes it goes to the GPU as written, and its control
// word (0x07fffc00) is not taken for an address the GPU touches.
void TestResetPixelPipeStat() {
	Pm4Forwarder t;
	t.SetFenceAddress(kFenceVa);
	const std::vector<uint32_t> sony = {0xc0024600u, 0x00000138u, 0x07fffc00u, 0u};
	std::vector<uint32_t>       dcb  = sony;
	Append(dcb, IT_DISPATCH_DIRECT, {1u, 1u, 1u, 1u}, false);
	const auto r = t.Forward(dcb);
	Check(r.ok && std::search(r.ib.begin(), r.ib.end(), sony.begin(), sony.end()) != r.ib.end(), "op 0x200's packet goes as written");
	bool control_ref = false;
	for (const auto& ref: r.refs) {
		control_ref = control_ref || (ref.addr <= 0x07fffc00ull && 0x07fffc00ull < ref.addr + std::max<uint64_t>(ref.size, 1));
	}
	Check(!control_ref, "PIXEL_PIPE_STAT_CONTROL's control word is no GPU reference");
	// The occlusion dump (0x39) still references its counters.
	std::vector<uint32_t> dump;
	Append(dump, IT_EVENT_WRITE, {0x139u, 0x10000000u, 0x2u}, false);
	Check(HasRef(t.Forward(dump).refs, 0x210000000ull, 256, false), "PIXEL_PIPE_STAT_DUMP references its counters");
}

// marker_nops: a NOP with header bits 7:2 set counts under its marker value; fillers and libSceAgc's padding (bits 7:2
// clear) do not count.
void TestAuditMarkerNops() {
	Pm4Forwarder t;
	t.SetAudit(true);
	t.SetFenceAddress(kFenceVa);
	std::vector<uint32_t> dcb;
	dcb.push_back(0xffff1000u); // AgcCbNop's one-dword filler
	Append(dcb, IT_NOP, {0u, 0u}, false);
	Append(dcb, IT_NOP, {0x1234u}, false, 0x0Bu); // R_PUSH_MARKER
	Append(dcb, IT_NOP, {0x1234u}, false, 0x0Bu);
	Append(dcb, IT_NOP, {0u}, false, 0x09u); // R_DISPATCH_RESET
	Append(dcb, IT_DISPATCH_DIRECT, {1u, 1u, 1u, 1u}, false);
	const auto r = t.Forward(dcb);
	uint32_t   total = 0;
	for (uint32_t c: r.sync.marker_nops) {
		total += c;
	}
	Check(r.ok && r.sync.marker_nops[0x0B] == 2 && r.sync.marker_nops[0x09] == 1 && total == 3,
	      "marker NOPs counted by marker value, fillers not");
	Pm4Forwarder q;
	q.SetFenceAddress(kFenceVa);
	Check(q.Forward(dcb).sync.marker_nops[0x0B] == 0, "marker NOPs counted only with the audit on");
}

// With the audit on, the GPU gets the same IB, segments and points, and the same buffers are refused.
void TestAuditIbUnchanged() {
	static uint32_t labels[4] = {0u, 1u, 0u, 0u};
	const auto      at        = [](int i) { return reinterpret_cast<uint64_t>(&labels[i]); };
	std::vector<uint32_t> dcb;
	Append(dcb, IT_SET_SH_REG, {0x240u, 0x11u}, true);
	Append(dcb, IT_DISPATCH_DIRECT, {1u, 1u, 1u, 1u}, false);
	AppendGuestRelease(dcb, 1, 0, at(0), 1);
	AppendWait(dcb, at(0), 1); // local
	AppendReleaseMarker(dcb, 1, 2, at(2), 7, 3);
	Append(dcb, 0x3Cu, {3u | (1u << 4u) | (3u << 25u), static_cast<uint32_t>(at(1)), static_cast<uint32_t>(at(1) >> 32u), 1u, 0xffffffffu, 4u},
	       false);
	Append(dcb, IT_WRITE_DATA, {(5u << 8u) | (1u << 20u), static_cast<uint32_t>(at(3)), static_cast<uint32_t>(at(3) >> 32u), 9u}, false);
	Append(dcb, IT_WRITE_DATA, {0u, 0xc343u, 0u, 0x41414141u}, false);
	Append(dcb, IT_ACQUIRE_MEM, {0u, 0xffffffffu, 0xffu, 0u, 0u, 4u, 1u << 14u}, false);
	Append(dcb, IT_DRAW_INDEX_AUTO, {3u, 2u}, false);
	AppendWait(dcb, at(2), 8); // the oracle decides
	Append(dcb, IT_DISPATCH_DIRECT, {2u, 1u, 1u, 1u}, false);
	std::vector<uint32_t> refused = dcb;
	Append(refused, 0xA1u, {0u}, false);
	for (const auto plan: {LabelOracle::Plan::Native, LabelOracle::Plan::Met, LabelOracle::Plan::Split}) {
		for (const bool compute: {false, true}) {
			Pm4Forwarder on, off;
			TestOracle    o_on, o_off;
			const std::pair<Pm4Forwarder*, TestOracle*> both[2] = {{&on, &o_on}, {&off, &o_off}};
			for (const auto& [t, o]: both) {
				o->plan = plan;
				t->SetNativeLabels(o, kTrackerVa);
				t->SetFenceAddress(kFenceVa);
				t->SetComputeQueue(compute);
				t->SetComputeRing(compute);
			}
			on.SetAudit(true);
			for (const auto* buffer: {&dcb, &refused, &dcb}) {
				const auto a = on.Forward(*buffer);
				const auto b = off.Forward(*buffer);
				Check(a.ok == b.ok && a.ib == b.ib && a.cpu_tail == b.cpu_tail && a.segments.size() == b.segments.size() &&
				          std::memcmp(&a.stats, &b.stats, sizeof(a.stats)) == 0,
				      "the audit leaves the IB and the stats alone");
				for (size_t k = 0; k < a.segments.size(); k++) {
					const Pm4Segment& x = a.segments[k];
					const Pm4Segment& y = b.segments[k];
					bool              same = x.begin == y.begin && x.end == y.end && x.held == y.held && x.barrier_dw == y.barrier_dw &&
					            x.barrier_len == y.barrier_len && x.wait_dw == y.wait_dw && x.wait_len == y.wait_len &&
					            x.points.size() == y.points.size() && x.gpu_waits.size() == y.gpu_waits.size() && y.audit_waits.empty();
					for (size_t i = 0; same && i < x.points.size(); i++) {
						same = x.points[i].dw == y.points[i].dw && x.points[i].kind == y.points[i].kind;
					}
					Check(same, "and the segments and their points");
				}
				Check(b.refusals.empty() && (a.ok || !a.refusals.empty()), "refusals are recorded with the audit only");
				Check(compute || buffer == &refused || (a.ok && (plan != LabelOracle::Plan::Split || a.segments.size() == 3)),
				      "the gfx buffer forwards (cut at both of its waits the oracle decides when it splits)");
			}
		}
	}
}

// Level 2 reads the register tables through the backend's guest read when process_vm_readv cannot (guest memory the
// GPU backing maps); what they hold is counted, and a title's WAIT_REG_MEM is written down with its surroundings.
namespace AuditReadTest {
uint8_t*              g_hidden = nullptr; // a page process_vm_readv cannot read
std::vector<uint32_t> g_table;
uint64_t              Read(uint64_t va, void* dst, uint64_t bytes) {
	const auto base = reinterpret_cast<uint64_t>(g_hidden);
	if (va < base || va >= base + 4096) {
		return 0;
	}
	const uint64_t n = std::min<uint64_t>(bytes, base + g_table.size() * 4 - va);
	std::memcpy(dst, reinterpret_cast<const uint8_t*>(g_table.data()) + (va - base), n);
	return n;
}
} // namespace AuditReadTest

namespace {

using Libs::Graphics::NativeGpu::CpuAtomicMem;
using Libs::Graphics::NativeGpu::RefuseWhy;

constexpr uint32_t IT_COND_EXEC_T     = 0x22;
constexpr uint32_t IT_ATOMIC_MEM_T    = 0x1E;
constexpr uint32_t IT_COPY_DATA_T     = 0x40;
constexpr uint32_t IT_MEM_SEMAPHORE_T = 0x39;

bool RefusedFor(const Pm4ForwardResult& r, RefuseWhy why) {
	for (const auto& f: r.refusals) {
		if (f.why == why) {
			return true;
		}
	}
	return false;
}

std::vector<TrackerPoint> AllPoints(const Pm4ForwardResult& r) {
	std::vector<TrackerPoint> out;
	for (const auto& seg: r.segments) {
		out.insert(out.end(), seg.points.begin(), seg.points.end());
	}
	return out;
}

// COPY_DATA (SetCopyData, KYTY_NATIVE_GPU_COPY_DATA): refused unless on; then memory, an immediate or the GPU clock into
// memory as written, an immediate into memory the GPU cannot write as the tracker's store, the rest refused by form.
void TestCopyData() {
	static uint32_t src_word = 5;
	const uint64_t  src      = reinterpret_cast<uint64_t>(&src_word);
	const uint64_t  dst      = 0x202000400ull;
	auto copy = [](uint32_t control, uint64_t from, uint64_t to) {
		std::vector<uint32_t> cb;
		Append(cb, IT_COPY_DATA_T,
		       {control, static_cast<uint32_t>(from), static_cast<uint32_t>(from >> 32u), static_cast<uint32_t>(to), static_cast<uint32_t>(to >> 32u)},
		       false);
		return cb;
	};
	const uint32_t mem_to_mem = 1u | (5u << 8u) | (1u << 20u);              // SRC_SEL memory, DST_SEL memory, WR_CONFIRM
	const uint32_t imm_to_mem = 5u | (5u << 8u) | (1u << 16u) | (1u << 20u); // a 64-bit immediate
	const uint32_t clock      = 9u | (5u << 8u) | (1u << 16u);
	{
		Pm4Forwarder t;
		TestOracle    o;
		t.SetNativeLabels(&o, kTrackerVa);
		t.SetAudit(true); // the refusals' reasons
		auto r = t.Forward(copy(mem_to_mem, src, dst));
		Check(!r.ok && r.unknown_op == IT_COPY_DATA_T && RefusedFor(r, RefuseWhy::Unknown), "COPY_DATA refused while its switch is off");
	}
	Pm4Forwarder t;
	TestOracle    o;
	t.SetNativeLabels(&o, kTrackerVa);
	t.SetAudit(true); // the refusals' reasons
	t.SetCopyData(true, false);
	for (uint32_t control: {mem_to_mem, imm_to_mem, clock}) {
		const auto cb = copy(control, control == imm_to_mem ? 0x0000000900000008ull : src, dst);
		auto       r  = t.Forward(cb);
		Check(r.ok && std::search(r.ib.begin(), r.ib.end(), cb.begin(), cb.end()) != r.ib.end(), "COPY_DATA as the title wrote it");
		Check(PassesBothChecks(r.ib, NativeIbKind::Gfx), "COPY_DATA passes both packet checks");
		if (control == mem_to_mem) {
			Check(HasRef(r.refs, src, 4, false), "a memory source is made resident");
		}
	}
	// An atomic's result (6) as written on the gfx ring.
	{
		const auto cb = copy(6u | (5u << 8u), 0u, dst);
		auto       rs = t.Forward(cb);
		Check(rs.ok && std::search(rs.ib.begin(), rs.ib.end(), cb.begin(), cb.end()) != rs.ib.end() && PassesBothChecks(rs.ib, NativeIbKind::Gfx),
		      "COPY_DATA of an atomic's result as written");
		uint32_t bad = 0;
		Check(ValidateNativeIb(std::vector<uint32_t> {0xc0044002u, 6u | (5u << 8u), 0u, 0u, static_cast<uint32_t>(dst), static_cast<uint32_t>(dst >> 32u)}, &bad, NativeIbKind::Compute),
		      "and on a compute ring");
	}
	// A register source (SRC_SEL 0), GDS (3) or perf counters (4) refuse.
	for (uint32_t sel: {0u, 3u, 4u}) {
		auto r = t.Forward(copy(sel | (5u << 8u), src, dst));
		Check(!r.ok && RefusedFor(r, RefuseWhy::CopyDataForm), "COPY_DATA from registers, GDS, counters or atomics refused");
	}
	auto rr = t.Forward(copy(1u | (0u << 8u), src, 0x1234u));
	Check(!rr.ok && RefusedFor(rr, RefuseWhy::CopyDataForm), "COPY_DATA to a register refused");
	// Memory the GPU cannot write: an immediate is the tracker's store, memory to memory refuses.
	Pm4Forwarder u;
	TestOracle    ou;
	ou.unwritable = dst;
	u.SetNativeLabels(&ou, kTrackerVa);
	u.SetAudit(true); // the refusals' reasons
	u.SetCopyData(true, false);
	auto ri = u.Forward(copy(5u | (5u << 8u), 0x77u, dst));
	bool cpu_store = false;
	for (const auto& p: AllPoints(ri)) {
		cpu_store = cpu_store || (p.kind == TrackerPoint::Kind::CpuWrite && p.addr == dst && p.data == std::vector<uint32_t>({0x77u}));
	}
	Check(ri.ok && Count(Decode(ri.ib), IT_COPY_DATA_T) == 0 && cpu_store, "an immediate into unwritable memory is the tracker's store");
	auto rm = u.Forward(copy(mem_to_mem, src, dst));
	Check(!rm.ok && RefusedFor(rm, RefuseWhy::CopyDataForm), "memory to unwritable memory refused");
	// MEC: only with its own switch, with the title's plain header (probe mecplain, 2.11).
	Pm4Forwarder c;
	TestOracle    oc;
	c.SetNativeLabels(&oc, kTrackerVa);
	c.SetAudit(true); // the refusals' reasons
	c.SetComputeQueue(true);
	c.SetComputeRing(true);
	c.SetCopyData(true, false);
	Check(!c.Forward(copy(mem_to_mem, src, dst)).ok, "COPY_DATA on MEC refused without KYTY_NATIVE_GPU_MEC_COPY_DATA");
	c.SetCopyData(true, true);
	auto rc = c.Forward(copy(mem_to_mem, src, dst));
	const auto pc = Decode(rc.ib);
	const auto* cp = FindFirst(pc, IT_COPY_DATA_T);
	Check(rc.ok && cp != nullptr && !cp->compute && PassesBothChecks(rc.ib, NativeIbKind::Compute), "COPY_DATA on MEC with the title's plain header");
}

// ATOMIC_MEM (SetAtomicOps, KYTY_NATIVE_GPU_ATOMIC_OPS): any integer op as written on the gfx ring, on the CPU
// where the GPU does not run it, returning or not; float ops, COMMAND 3 and a loop that cannot end refuse.
void TestAtomicOps() {
	const uint64_t addr = 0x202000500ull;
	auto atomic = [&](uint32_t control, uint64_t src, uint64_t cmp) {
		std::vector<uint32_t> cb;
		Append(cb, IT_ATOMIC_MEM_T,
		       {control, static_cast<uint32_t>(addr), static_cast<uint32_t>(addr >> 32u), static_cast<uint32_t>(src), static_cast<uint32_t>(src >> 32u),
		        static_cast<uint32_t>(cmp), static_cast<uint32_t>(cmp >> 32u), 0u},
		       false);
		return cb;
	};
	Pm4Forwarder t;
	TestOracle    o;
	t.SetNativeLabels(&o, kTrackerVa);
	t.SetAudit(true); // the refusals' reasons
	Check(!t.Forward(atomic(0x4fu, 1, 0)).ok, "ATOMIC_MEM ADD_32 refused while the switch is off");
	t.SetAtomicOps(true);
	for (uint32_t op: {0x47u, 0x48u, 0x4fu, 0x50u, 0x51u, 0x54u, 0x56u, 0x57u, 0x58u, 0x59u, 0x6fu, 0x78u, 0x79u, 0x268u, 0x0fu, 0x27u,
	                   0x108u /* CMPSWAP_RTN_32, COMMAND 1 */, 0x128u}) {
		const auto cb = atomic(op, 3, 2);
		auto       r  = t.Forward(cb);
		Check(r.ok && std::search(r.ib.begin(), r.ib.end(), cb.begin(), cb.end()) != r.ib.end(), "an integer ATOMIC_MEM op as written");
		Check(PassesBothChecks(r.ib, NativeIbKind::Gfx), "the integer ATOMIC_MEM passes both packet checks");
	}
	for (uint32_t op: {0x41u /* FCMPSWAP */, 0x34fu /* COMMAND 3 */, 0x148u /* no-return CMPSWAP, COMMAND 1: never ends */, 0x10fu}) {
		auto r = t.Forward(atomic(op, 3, 2));
		Check(!r.ok && RefusedFor(r, RefuseWhy::AtomicForm), "float, endless-loop or unknown-command ATOMIC_MEM refused");
	}
	Pm4Forwarder u;
	TestOracle    ou;
	ou.unwritable = addr;
	u.SetNativeLabels(&ou, kTrackerVa);
	u.SetAudit(true); // the refusals' reasons
	u.SetAtomicOps(true);
	auto ru = u.Forward(atomic(0x48u, 9, 4));
	bool cpu = false;
	for (const auto& p: AllPoints(ru)) {
		cpu = cpu || (p.kind == TrackerPoint::Kind::Atomic && p.addr == addr && p.data == std::vector<uint32_t>({0x48u, 9u, 0u, 4u, 0u}));
	}
	Check(ru.ok && Count(Decode(ru.ib), IT_ATOMIC_MEM_T) == 0 && cpu, "the tracker gets the op, source and compare");

	// The tracker's CPU side, by TC_OP.
	uint32_t w = 10;
	Check(CpuAtomicMem(&w, 0x4fu, 5, 0) && w == 15, "ADD_32");
	Check(CpuAtomicMem(&w, 0x50u, 20, 0) && w == 0xfffffffbu, "SUB_32 wraps");
	Check(CpuAtomicMem(&w, 0x51u, 3, 0) && w == 0xfffffffbu, "SMIN_32 keeps the negative");
	Check(CpuAtomicMem(&w, 0x52u, 3, 0) && w == 3u, "UMIN_32");
	Check(CpuAtomicMem(&w, 0x53u, 7, 0) && w == 7u, "SMAX_32");
	Check(CpuAtomicMem(&w, 0x58u, 7, 0) && w == 0u, "INC_32 wraps to 0 at the source");
	Check(CpuAtomicMem(&w, 0x58u, 7, 0) && w == 1u, "INC_32");
	Check(CpuAtomicMem(&w, 0x59u, 7, 0) && w == 0u && CpuAtomicMem(&w, 0x59u, 7, 0) && w == 7u, "DEC_32 wraps to the source below 0");
	Check(CpuAtomicMem(&w, 0x48u, 42, 7) && w == 42u, "CMPSWAP_32 when the compare holds");
	Check(CpuAtomicMem(&w, 0x48u, 1, 6) && w == 42u, "CMPSWAP_32 leaves it otherwise");
	Check(!CpuAtomicMem(&w, 0x148u, 1, 6) && w == 42u, "a looping CMPSWAP whose compare never holds gives up");
	Check(CpuAtomicMem(&w, 0x56u, 0x100, 0) && w == 0x12au && CpuAtomicMem(&w, 0x57u, 0x2u, 0) && w == 0x128u, "OR_32, XOR_32");
	uint64_t q = 1;
	Check(CpuAtomicMem(&q, 0x6fu, 0x100000000ull, 0) && q == 0x100000001ull, "ADD_64");
	Check(CpuAtomicMem(&q, 0x67u, 5, 0) && q == 5u && CpuAtomicMem(&q, 0x75u, 4, 0) && q == 4u, "SWAP_64, AND_64 (libSceAgc's)");
	Check(!CpuAtomicMem(&q, 0x41u, 1, 0), "a float op is not done");
}

// MEM_SEMAPHORE (SetMemSemaphore).
void TestMemSemaphoreAnd3A() {
	const uint64_t addr = 0x202000600ull;
	std::vector<uint32_t> cb;
	Append(cb, IT_MEM_SEMAPHORE_T, {static_cast<uint32_t>(addr), static_cast<uint32_t>(addr >> 32u), 6u << 29u}, false);
	Pm4Forwarder t;
	TestOracle    o;
	t.SetNativeLabels(&o, kTrackerVa);
	t.SetAudit(true); // the refusals' reasons
	auto off = t.Forward(cb);
	Check(!off.ok && off.unknown_op == IT_MEM_SEMAPHORE_T, "MEM_SEMAPHORE refused while the switch is off");
	t.SetMemSemaphore(Pm4Forwarder::MemSemaphore::Forward);
	auto on = t.Forward(cb);
	Check(on.ok && Count(Decode(on.ib), IT_MEM_SEMAPHORE_T) == 0, "MEM_SEMAPHORE forwarded with the switch, never as written");
	Check(!PassesBothChecks(cb, NativeIbKind::Gfx) && !PassesBothChecks(cb, NativeIbKind::Compute), "0x39 as written fails the packet checks");
}

// DRAW_INDEX_MULTI_INST (0x3A), AgcDcbDrawIndexMultiInstanced: N, the object-id table, MAX_SIZE, the index buffer, the
// index count and the initiator. Never as written: NUM_INSTANCES N and one DRAW_INDEX_2; N 0 is nothing; an index
// count of 0 leaves the index registers set and draws nothing; never on MEC.
void TestMultiInst() {
	constexpr uint32_t IT_MULTI_INST         = 0x3Au;
	constexpr uint32_t IT_INDEX_BASE_T       = 0x26u;
	constexpr uint32_t IT_INDEX_BUFFER_SIZE_T = 0x13u;
	constexpr uint32_t IT_DRAW_INDEX_OFFSET_T = 0x35u;
	constexpr uint64_t kTable = 0x230000000ull;
	constexpr uint64_t kIndex = 0x240000000ull;
	auto multi = [&](uint32_t n, uint32_t index_count, uint32_t initiator) {
		return std::vector<uint32_t> {0xc0073a00u,
		                              n,
		                              static_cast<uint32_t>(kTable),
		                              static_cast<uint32_t>(kTable >> 32u),
		                              index_count != 0 ? index_count : 1u,
		                              static_cast<uint32_t>(kIndex),
		                              static_cast<uint32_t>(kIndex >> 32u),
		                              index_count,
		                              initiator};
	};
	// The packet just before `p` in the IB.
	auto before = [](const std::vector<Packet>& pkts, const Packet* p) -> const Packet* {
		return p != nullptr && p != pkts.data() ? p - 1 : nullptr;
	};

	{
		constexpr uint32_t IT_DRAW_INDEX_2_T = 0x27u;
		Pm4Forwarder         off;
		std::vector<uint32_t> dcb;
		Append(dcb, IT_SET_UCONFIG_REG, {0x243u, 1u}, false); // VGT_INDEX_TYPE = 32-bit
		const auto pkt = multi(3u, 36u, 0xA0u);
		dcb.insert(dcb.end(), pkt.begin(), pkt.end());
		auto          r    = off.Forward(dcb);
		const auto    pkts = Decode(r.ib);
		const Packet* d    = FindFirst(pkts, IT_DRAW_INDEX_2_T);
		const Packet* n    = before(pkts, d);
		Check(r.ok && r.stats.draws == 1 && r.stats.multi_inst == 1 && Count(pkts, IT_MULTI_INST) == 0 && d != nullptr &&
		          d->body == std::vector<uint32_t> {36u, static_cast<uint32_t>(kIndex), static_cast<uint32_t>(kIndex >> 32u), 36u, 0u},
		      "0x3A by default: one DRAW_INDEX_2 of the same buffer, without UNROLLED_INST and NOT_EOP");
		Check(n != nullptr && n->op == IT_NUM_INSTANCES && n->body == std::vector<uint32_t> {3u}, "with NUM_INSTANCES N right before it");
		Check(HasRef(r.refs, kIndex, 36u * 4u, false) && !HasRef(r.refs, kTable, 0, false), "the index buffer referenced, the table not read");
		uint32_t bad = 0;
		Check(ValidateNativeIb(r.ib, &bad, NativeIbKind::Gfx), "the IB passes the strict gfx-ring check");
	}

	Pm4Forwarder t;
	{
		std::vector<uint32_t> dcb;
		Append(dcb, IT_SET_UCONFIG_REG, {0x243u, 1u}, false); // VGT_INDEX_TYPE = 32-bit
		const auto pkt = multi(3u, 36u, 0x80u);
		dcb.insert(dcb.end(), pkt.begin(), pkt.end());
		uint32_t bad = 0;
		Check(!PassesBothChecks(pkt, NativeIbKind::Gfx) && !ValidateNativeIb(pkt, &bad, NativeIbKind::Gfx),
		      "0x3A as written passes neither packet check, with UNROLLED_INST or not");
		Check(!ValidateNativeIb(multi(3u, 36u, 0xA0u), &bad, NativeIbKind::Gfx), "nor with NOT_EOP");

		// The packet sets VGT_DMA_BASE as INDEX_BASE does: a later DRAW_INDEX_OFFSET_2 draws from that buffer, in this
		// DCB and the next (the index buffer it reads is referenced). A fresh forwarder, so the base can only come from
		// this DCB's packet.
		Pm4Forwarder f;
		std::vector<uint32_t> later = dcb;
		Append(later, IT_DRAW_INDEX_OFFSET_T, {0x40u, 5u, 6u, 0u}, false);
		auto rl = f.Forward(later);
		Check(rl.ok && Count(Decode(rl.ib), IT_DRAW_INDEX_OFFSET_T) == 1 && HasRef(rl.refs, kIndex, 0, false),
		      "a later DRAW_INDEX_OFFSET_2 sees the packet's index base");
		std::vector<uint32_t> next;
		Append(next, IT_DRAW_INDEX_OFFSET_T, {0x40u, 7u, 6u, 0u}, false);
		auto rn = f.Forward(next);
		Check(rn.ok && Count(Decode(rn.ib), IT_DRAW_INDEX_OFFSET_T) == 1 && HasRef(rn.refs, kIndex, 0, false),
		      "and so does one in the next DCB");
	}
	{
		auto r = t.Forward(multi(0u, 36u, 0x80u));
		const auto pkts = Decode(r.ib);
		Check(r.ok && r.stats.draws == 0 && r.stats.multi_inst == 0 && Count(pkts, IT_MULTI_INST) == 0 && Count(pkts, IT_NUM_INSTANCES) == 0 &&
		          Count(pkts, IT_INDEX_BASE_T) == 0 && !HasRef(r.refs, kTable, 0, false) && !HasRef(r.refs, kIndex, 0, false),
		      "N 0: no draw and no state change");
	}
	{
		Pm4Forwarder z;
		auto r = z.Forward(multi(2u, 0u, 0x80u));
		const auto    pkts = Decode(r.ib);
		const Packet* n    = FindFirst(pkts, IT_NUM_INSTANCES);
		const Packet* b    = FindFirst(pkts, IT_INDEX_BASE_T);
		const Packet* sz   = FindFirst(pkts, IT_INDEX_BUFFER_SIZE_T);
		Check(r.ok && r.stats.draws == 0 && r.stats.multi_inst == 1 && Count(pkts, IT_MULTI_INST) == 0 && n != nullptr && n->body[0] == 2u &&
		          b != nullptr && b->body[0] == static_cast<uint32_t>(kIndex) && b->body[1] == static_cast<uint32_t>(kIndex >> 32u) &&
		          sz != nullptr && sz->body[0] == 1u && !HasRef(r.refs, kTable, 0, false),
		      "an index count of 0: NUM_INSTANCES, INDEX_BASE and INDEX_BUFFER_SIZE, no draw (the PS5 writes them, the stock CP would not)");
	}
	{
		Pm4Forwarder c;
		c.SetComputeQueue(true);
		c.SetComputeRing(true);
		c.SetAudit(true);
		auto r = c.Forward(multi(3u, 36u, 0x80u));
		Check(!r.ok && r.unknown_op == IT_MULTI_INST && RefusedFor(r, RefuseWhy::GraphicsOnMec), "0x3A on MEC refused");
	}
}

// COND_EXEC in any form (SetCondExec, KYTY_NATIVE_GPU_COND_EXEC): on the gfx ring as written behind a PFP_SYNC_ME, its
// count the forwarded range; what would leave the GPU's stream inside the range refuses.
void TestCondExecRecount() {
	// The forwarder reads a wait's word from host memory: the waits below wait on these, not on made-up addresses.
	static volatile uint32_t wait_word_a = 0;
	static volatile uint32_t wait_word_b = 0;
	const uint64_t           wait_a      = reinterpret_cast<uint64_t>(&wait_word_a);
	const uint64_t           wait_b      = reinterpret_cast<uint64_t>(&wait_word_b);
	static uint32_t flag = 1;
	const uint64_t  fa   = reinterpret_cast<uint64_t>(&flag);
	auto cond_exec = [&](std::vector<uint32_t>& cb, uint32_t count) {
		Append(cb, IT_COND_EXEC_T, {static_cast<uint32_t>(fa), static_cast<uint32_t>(fa >> 32u), 0u, count}, false);
	};
	const std::vector<uint32_t> after = {Pkt3(IT_DISPATCH_DIRECT, 4, false), 7u, 7u, 7u, 1u};
	std::vector<uint32_t>       range;
	Append(range, IT_DRAW_INDEX_AUTO, {3u, 2u}, false);
	Append(range, IT_WRITE_DATA, {(5u << 8u), 0x02020700u, 0x2u, 9u}, false); // a label, WR_CONFIRM added
	Append(range, IT_EVENT_WRITE, {0x00000407u}, false);
	std::vector<uint32_t> dcb;
	cond_exec(dcb, static_cast<uint32_t>(range.size()));
	dcb.insert(dcb.end(), range.begin(), range.end());
	dcb.insert(dcb.end(), after.begin(), after.end());
	{
		Pm4Forwarder t;
		TestOracle    o;
		t.SetNativeLabels(&o, kTrackerVa);
		t.SetAudit(true); // the refusals' reasons
		auto r = t.Forward(dcb);
		Check(!r.ok && RefusedFor(r, RefuseWhy::CondExecForm), "a title's COND_EXEC refused while the switch is off");
	}
	Pm4Forwarder t;
	TestOracle    o;
	t.SetNativeLabels(&o, kTrackerVa);
	t.SetAudit(true); // the refusals' reasons
	t.SetCondExec(true);
	auto r = t.Forward(dcb);
	Check(r.ok && r.stats.cond_execs == 1, "a title's COND_EXEC forwarded");
	// Where the COND_EXEC on the flag sits in `ib`, and whether PFP_SYNC_ME is right in front of it.
	auto find_cond = [&](const std::vector<uint32_t>& ib, bool* synced) {
		size_t found = 0;
		for (size_t i = 2; i + 5 <= ib.size(); i++) {
			if (ib[i] == Pkt3(IT_COND_EXEC_T, 4, false) && ib[i + 1] == static_cast<uint32_t>(fa)) {
				found   = i;
				*synced = ib[i - 2] == ((3u << 30u) | (0x42u << 8u));
			}
		}
		return found;
	};
	bool         synced = true;
	const size_t at     = find_cond(r.ib, &synced);
	Check(at != 0 && !synced && r.stats.pfp_syncs_emitted == 0, "the title's COND_EXEC as written, no PFP_SYNC_ME of ours in front of it");
	const uint32_t count = r.ib[at + 4];
	Check(at + 5 + count + after.size() <= r.ib.size() && std::equal(after.begin(), after.end(), r.ib.begin() + at + 5 + count),
	      "its count reaches exactly the forwarded range's end");
	Check(PassesBothChecks(r.ib, NativeIbKind::Gfx), "the COND_EXEC passes both packet checks");
	bool unknown = false;
	for (const auto& seg: r.segments) {
		for (const auto& w: seg.writes) {
			unknown = unknown || (w.addr == 0x202020700ull && !w.known);
		}
	}
	Check(unknown, "a label written in the range is unknown afterwards");

	// Kyty moved something of its own in front of the range: a tracker store the queued points flush there (a label the
	// GPU cannot write), or the start of a held segment (a wait nobody satisfies yet). Then PFP_SYNC_ME goes first.
	{
		Pm4Forwarder m;
		TestOracle    om;
		om.unwritable = 0x202020800ull;
		m.SetNativeLabels(&om, kTrackerVa);
		m.SetCondExec(true);
		std::vector<uint32_t> stored;
		Append(stored, IT_WRITE_DATA, {(5u << 8u) | (1u << 20u), 0x02020800u, 0x2u, 3u}, false);
		stored.insert(stored.end(), dcb.begin(), dcb.end());
		const auto rs = m.Forward(stored);
		bool       ss = false;
		Check(rs.ok && find_cond(rs.ib, &ss) != 0 && ss, "a tracker store flushed before the range: PFP_SYNC_ME first");
		Check(PassesBothChecks(rs.ib, NativeIbKind::Gfx), "and it passes both packet checks");
		om.plan = LabelOracle::Plan::Split;
		std::vector<uint32_t> held;
		Append(held, IT_DISPATCH_DIRECT, {1u, 1u, 1u, 1u}, false);
		AppendWait(held, wait_b, 1);
		held.insert(held.end(), dcb.begin(), dcb.end());
		const auto rh = m.Forward(held);
		bool       sh = false;
		Check(rh.ok && rh.segments.size() == 2 && rh.segments[1].held && find_cond(rh.ib, &sh) != 0 && sh,
		      "a COND_EXEC first in a held segment: PFP_SYNC_ME first");
		std::vector<uint32_t> later = held;
		later.insert(later.begin() + static_cast<std::ptrdiff_t>(held.size() - dcb.size()), after.begin(), after.end());
		const auto rl = m.Forward(later);
		bool       sl = true;
		Check(rl.ok && find_cond(rl.ib, &sl) != 0 && !sl, "a title packet between the held wait and the COND_EXEC: as written");
	}

	// A range the forwarding lengthens: a GPU wait in it, which an exit guard (COND_EXEC + chain) follows.
	{
		constexpr uint64_t kAbort = 0x400000fff808ull, kRun = 0x400000fff80cull, kStub = 0x400000ffffe0ull;
		Pm4Forwarder g;
		TestOracle    og;
		og.plan = LabelOracle::Plan::Native;
		g.SetNativeLabels(&og, kTrackerVa);
		g.SetWaitsVerbatim(true);
		g.SetFenceAddress(kFenceVa);
		g.SetExitGuard(kAbort, kRun, kStub);
		g.SetCondExec(true);
		std::vector<uint32_t> waits;
		std::vector<uint32_t> in_range;
		Append(in_range, IT_DISPATCH_DIRECT, {1u, 1u, 1u, 1u}, false);
		AppendWait(in_range, wait_a, 1);
		cond_exec(waits, static_cast<uint32_t>(in_range.size()));
		waits.insert(waits.end(), in_range.begin(), in_range.end());
		waits.insert(waits.end(), after.begin(), after.end());
		auto rg = g.Forward(waits);
		size_t gat = 0;
		for (size_t i = 2; i + 5 <= rg.ib.size(); i++) {
			if (rg.ib[i] == Pkt3(IT_COND_EXEC_T, 4, false) && rg.ib[i + 1] == static_cast<uint32_t>(fa)) {
				gat = i;
			}
		}
		Check(rg.ok && gat != 0 && rg.ib[gat + 4] > in_range.size() && gat + 5 + rg.ib[gat + 4] + after.size() <= rg.ib.size() &&
		          std::equal(after.begin(), after.end(), rg.ib.begin() + gat + 5 + rg.ib[gat + 4]),
		      "a range the forwarding lengthens gets the longer count");
	}

	// A register write that leaves a value only the GPU knows (no CP shadowing here), or a range past the buffer, refuses.
	std::vector<uint32_t> reg;
	cond_exec(reg, 3);
	Append(reg, IT_SET_CONTEXT_REG, {0x9u, 0x5u}, false);
	reg.insert(reg.end(), after.begin(), after.end());
	Check(!t.Forward(reg).ok, "a register write inside the range refuses without CP shadowing");
	std::vector<uint32_t> past;
	cond_exec(past, 100);
	past.insert(past.end(), after.begin(), after.end());
	Check(!t.Forward(past).ok, "a range past the buffer refuses");
	std::vector<uint32_t> split; // a wait no write satisfies: the IB would be cut inside the range
	cond_exec(split, 7);
	AppendWait(split, wait_b, 1);
	split.insert(split.end(), after.begin(), after.end());
	Check(!t.Forward(split).ok, "a segment cut inside the range refuses");
}

// A title's COND_EXEC over a draw with its own context (as a title writes it with libSceAgc): a push then clear, the draw's
// context, SH and UCONFIG registers from tables, the draw, the pop, and the flag cleared by DMA_DATA. The CP runs or skips
// the whole range, as on the PS5: the context is the one before the range either way, the SH and UCONFIG registers are
// the table's or the old ones. With CP shadowing in load mode S holds what the CP ran and the next preamble LOADs it, so
// the GPU then has the PS5's values whichever way the flag went; without it a register only the GPU knows refuses the
// buffer, and a range whose registers end as they began forwards anyway. A pop inside the range of a push made before
// it refuses.
void TestCondExecRegisters() {
	static uint32_t agc_flags[2] = {0, 1}; // libSceAgc's push and pop flags
	static uint32_t title_flag   = 0;
	const uint64_t  af           = reinterpret_cast<uint64_t>(agc_flags);
	const uint64_t  tf           = reinterpret_cast<uint64_t>(&title_flag);
	static const std::vector<uint32_t> defaults = {0x10Fu, 0xCu};  // the clear's context (verbatim table)
	static const std::vector<uint32_t> sh_table = {0x00Cu, 0xB0u}; // the draw's SH registers
	static const std::vector<uint32_t> uc_table = {0x24Au, 0x7u};  // and UCONFIG
	auto piece = [&](std::vector<uint32_t>& d, uint32_t op) { // libSceAgc's check and flag swap around a push or pop
		const uint64_t f = af + (op == 2 ? 4u : 0u);
		d.insert(d.end(), {0xc0032200u, static_cast<uint32_t>(f), static_cast<uint32_t>(f >> 32u), 0u, 8u});
		d.insert(d.end(), {0xc0064900u, 0x28u | (5u << 8u) | (3u << 25u), (1u << 16u) | (4u << 24u), 0u, 0u, 0u, 0u, 0x08100000u | op});
		d.insert(d.end(), {0xc0071e00u, 0x40000267u, static_cast<uint32_t>(af), static_cast<uint32_t>(af >> 32u), op == 2 ? 0u : 1u,
		                   op == 2 ? 1u : 0u, 0u, 0u, 6u});
	};
	auto range = [&](bool sh_uc) {
		std::vector<uint32_t> d;
		piece(d, 3);
		d.insert(d.end(), {0xc0012800u, 0u, 0x80018001u, 0xc0001200u, 1u}); // CONTEXT_CONTROL, push
		AppendIndirect(d, IT_SET_CONTEXT_REG_INDIRECT, defaults, 0x80000000u);
		if (sh_uc) {
			AppendIndirect(d, IT_SET_SH_REG_INDIRECT, sh_table, 0x80000000u);
			AppendIndirect(d, IT_SET_UCONFIG_REG_INDIRECT, uc_table, 0x80000000u);
		}
		Append(d, IT_EVENT_WRITE, {0x2eu}, false);
		Append(d, IT_DRAW_INDEX_AUTO, {3u, 2u}, false);
		d.insert(d.end(), {0xc0012800u, 0u, 0x80018003u});
		piece(d, 2);
		d.insert(d.end(), {0xc0001200u, 2u}); // pop
		d.insert(d.end(), {0xc0055000u, 0xc0300000u, 0u, 0u, static_cast<uint32_t>(tf), static_cast<uint32_t>(tf >> 32u), 0x40000004u});
		return d;
	};
	const std::vector<uint32_t> after = {Pkt3(IT_DRAW_INDEX_AUTO, 2, false), 3u, 2u};
	auto dcb_of = [&](bool sh_uc) {
		const auto            in = range(sh_uc);
		std::vector<uint32_t> d;
		Append(d, IT_COND_EXEC_T, {static_cast<uint32_t>(tf), static_cast<uint32_t>(tf >> 32u), 0u, static_cast<uint32_t>(in.size())}, false);
		d.insert(d.end(), in.begin(), in.end());
		d.insert(d.end(), after.begin(), after.end());
		return d;
	};
	auto make = [&](CpShadowMode mode, bool gpu_pushpop) {
		auto t = std::make_unique<Pm4Forwarder>();
		static TestOracle o;
		t->SetNativeLabels(&o, kTrackerVa);
		t->SetFenceAddress(kFenceVa);
		t->SetCpShadow(mode == CpShadowMode::Off ? 0u : kTestShadowVa, mode);
		t->SetCpShadowPushPop(gpu_pushpop);
		t->SetCondExec(true);
		t->SetAudit(true);
		Start(*t, {{0x10Fu, 0xAu}}, {{0x00Cu, 0xA0u}}, {{0x24Au, 0x3u}});
		return t;
	};
	for (const bool gpu_pushpop: {false, true}) {
		for (const uint32_t flag: {0u, 1u}) {
			auto  t   = make(CpShadowMode::Load, gpu_pushpop);
			ToyCp cp;
			cp.Seed(*t);
			cp.flag_va = tf;
			cp.flag    = &title_flag;
			title_flag = flag;
			const auto dcb = dcb_of(true);
			auto       r   = t->Forward(dcb);
			Check(r.ok && r.stats.cond_execs == 1, "a title's COND_EXEC over a draw with its own context forwards");
			if (!r.ok) {
				std::fprintf(stderr, "    refused at dw %u, detail:", r.unknown_dw);
				for (uint32_t v: r.unknown_detail) {
					std::fprintf(stderr, " 0x%08x", v);
				}
				std::fprintf(stderr, "\n");
				continue;
			}
			size_t at = 0;
			for (size_t i = 0; i + 5 <= r.ib.size(); i++) {
				if (r.ib[i] == Pkt3(IT_COND_EXEC_T, 4, false) && r.ib[i + 1] == static_cast<uint32_t>(tf)) {
					at = i;
				}
			}
			Check(at != 0 && at + 5 + r.ib[at + 4] + after.size() <= r.ib.size() &&
			          std::equal(after.begin(), after.end(), r.ib.begin() + static_cast<std::ptrdiff_t>(at + 5 + r.ib[at + 4])),
			      "its count reaches exactly the forwarded range's end");
			SetCpShadowValidation(kTestShadowVa);
			Check(PassesBothChecks(r.ib, NativeIbKind::Gfx), "the range passes both packet checks");
			SetCpShadowValidation(0);
			cp.Job(AsJob(r.ib));
			Check(title_flag == 0u, "the range ran or was skipped as a whole: the flag is clear either way");
			Check(cp.cx[0x10F] == 0xAu, "the context is the one before the range either way");
			Check(cp.sh[0x00C] == (flag != 0 ? 0xB0u : 0xA0u) && cp.uc[0x24A] == (flag != 0 ? 0x7u : 0x3u),
			      flag != 0 ? "run: the table's SH and UCONFIG registers" : "skipped: the old SH and UCONFIG registers");
			// The next buffer starts with a preamble: what it gives the GPU comes from S, the CP's own record.
			std::vector<uint32_t> next;
			Append(next, IT_DRAW_INDEX_AUTO, {3u, 2u}, false);
			auto rn = t->Forward(next);
			Check(rn.ok, "the next buffer forwards");
			cp.Foreign();
			cp.Job(AsJob(rn.ib));
			Check(cp.cx[0x10F] == 0xAu && cp.sh[0x00C] == (flag != 0 ? 0xB0u : 0xA0u) && cp.uc[0x24A] == (flag != 0 ? 0x7u : 0x3u),
			      "after the next preamble the GPU has the PS5's registers whichever way the flag went");
		}
	}
	{
		auto t = make(CpShadowMode::Off, false);
		auto r = t->Forward(dcb_of(true));
		Check(!r.ok && RefusedFor(r, RefuseWhy::CondExecForm), "without CP shadowing a register only the GPU knows refuses");
		auto t2 = make(CpShadowMode::Off, false);
		auto r2 = t2->Forward(dcb_of(false));
		Check(r2.ok && r2.stats.cond_execs == 1, "a range whose registers end as they began forwards without CP shadowing too");
	}
	{
		auto                  t = make(CpShadowMode::Load, false);
		std::vector<uint32_t> d = {0xc0001200u, 1u}; // a push before the range
		std::vector<uint32_t> in = {0xc0001200u, 2u};
		Append(d, IT_COND_EXEC_T, {static_cast<uint32_t>(tf), static_cast<uint32_t>(tf >> 32u), 0u, static_cast<uint32_t>(in.size())}, false);
		d.insert(d.end(), in.begin(), in.end());
		d.insert(d.end(), after.begin(), after.end());
		auto r = t->Forward(d);
		Check(!r.ok && RefusedFor(r, RefuseWhy::CondExecForm), "a pop inside the range of a push made before it refuses");
	}
}

// The title's COND_EXEC over a draw with its own context as it wrote it (the refused buffer of the crash, its range dword
// for dword): EXEC_COUNT 0x69 on its flag, over libSceAgc's push then clear, the draw's context, SH and UCONFIG tables, the
// draw, the pop and the flag cleared by DMA_DATA. Only the tables' addresses are moved to this test's memory.
std::vector<uint32_t> CondTitleRange() {
	static const uint32_t kRange[] = {
	    0xc0032200u, 0x1bdcff0cu, 0x00000010u, 0x00000000u, 0x00000069u, 0xc0032200u, 0x0013e000u, 0x00000002u,
	    0x00000000u, 0x00000008u, 0xc0064900u, 0x06000528u, 0x04010000u, 0x00000000u, 0x00000000u, 0x00000000u,
	    0x00000000u, 0x08100003u, 0xc0071e00u, 0x40000267u, 0x0013e000u, 0x00000002u, 0x00000001u, 0x00000000u,
	    0x00000000u, 0x00000000u, 0x00000006u, 0xc0012800u, 0x00000000u, 0x80018001u, 0xc0001200u, 0x00000001u,
	    0xc0039f00u, 0x0013c000u, 0x00000002u, 0x80000000u, 0x00000400u, 0xc0004600u, 0x0000002eu, 0xc0039f00u,
	    0x4b2513b8u, 0x00000010u, 0x80000000u, 0x00000046u, 0xc0036300u, 0x0a3f3748u, 0x00000009u, 0x80000000u,
	    0x00000006u, 0xc0039f00u, 0x0a3f3778u, 0x00000009u, 0x80000000u, 0x0000000au, 0xc0036300u, 0x0a3f38a8u,
	    0x00000009u, 0x80000000u, 0x00000006u, 0xc0039f00u, 0x0a3f38d8u, 0x00000009u, 0x80000000u, 0x00000009u,
	    0xc0036400u, 0x4b2503b8u, 0x00000010u, 0x80000000u, 0x00000005u, 0xc0002f00u, 0x00000001u, 0xc0012d00u,
	    0x00000003u, 0x00000002u, 0xc0002f00u, 0x00000001u, 0xc0012800u, 0x00000000u, 0x80018003u, 0xc0032200u,
	    0x0013e004u, 0x00000002u, 0x00000000u, 0x00000008u, 0xc0064900u, 0x06000528u, 0x04010000u, 0x00000000u,
	    0x00000000u, 0x00000000u, 0x00000000u, 0x08100002u, 0xc0071e00u, 0x40000267u, 0x0013e000u, 0x00000002u,
	    0x00000000u, 0x00000001u, 0x00000000u, 0x00000000u, 0x00000006u, 0xc0001200u, 0x00000002u, 0xc0055000u,
	    0xc0300000u, 0x00000000u, 0x00000000u, 0x1bdcff0cu, 0x00000010u, 0x40000004u,
	};
	static_assert(sizeof(kRange) / 4u == 5u + 0x69u, "the COND_EXEC and its 0x69 dwords");
	// The seven tables: where their packet is in the range, and their pairs (as many as the packet loads).
	auto pairs_of = [](uint32_t n, uint32_t first, uint32_t value) {
		std::vector<uint32_t> p;
		for (uint32_t i = 0; i < n; i++) {
			p.push_back(first + i);
			p.push_back(value + i);
		}
		return p;
	};
	static std::vector<uint32_t> defaults = [&] {
		auto p = pairs_of(0x400u, 0u, 0u); // the clear's context: every register 0 but the viewport's
		p[2u * 0x10Fu + 1u] = 0xCu;
		return p;
	}();
	static std::vector<uint32_t> cx1 = pairs_of(0x46u, 0x110u, 0x3f000000u);
	static std::vector<uint32_t> sh1 = pairs_of(6u, 0x00Cu, 0xB0u);
	static std::vector<uint32_t> cx2 = pairs_of(10u, 0x191u, 0x20u);
	static std::vector<uint32_t> sh2 = pairs_of(6u, 0x08Cu, 0xC0u);
	static std::vector<uint32_t> cx3 = pairs_of(9u, 0x1A0u, 0x30u);
	static std::vector<uint32_t> uc  = {0x242u, 4u, 0x24Au, 0x7u, 0x24Bu, 0u, 0x25Bu, 0u, 0x262u, 0u};
	const std::pair<uint32_t, const std::vector<uint32_t>*> tables[] = {{32u, &defaults}, {39u, &cx1}, {44u, &sh1}, {49u, &cx2},
	                                                                   {54u, &sh2},       {59u, &cx3}, {64u, &uc}};
	std::vector<uint32_t> range(std::begin(kRange), std::end(kRange));
	for (const auto& [at, t]: tables) {
		Check(t->size() / 2u == range[at + 4u], "a test table as long as the packet loads");
		const auto va    = reinterpret_cast<uint64_t>(t->data());
		range[at + 1u] = static_cast<uint32_t>(va);
		range[at + 2u] = static_cast<uint32_t>(va >> 32u);
	}
	return range;
}

// The title's COND_EXEC as it wrote it (CondTitleRange); the flag keeps its address (the toy CP reads it from a word here).
// Forwarded with CP shadowing in load mode, the CPU or the GPU doing the push and pop, run with the flag set and clear: the
// count reaches the forwarded range's end and the GPU ends with the PS5's registers.
void TestCondExecTitleForm() {
	constexpr uint64_t          kFlag = 0x101bdcff0cull;
	static uint32_t             flag  = 0;
	const std::vector<uint32_t> range = CondTitleRange();
	const std::vector<uint32_t> after = {Pkt3(IT_DRAW_INDEX_AUTO, 2, false), 3u, 2u};
	std::vector<uint32_t>       dcb   = range;
	dcb.insert(dcb.end(), after.begin(), after.end());
	for (const bool gpu_pushpop: {false, true}) {
		for (const uint32_t set: {0u, 1u}) {
			auto       t = std::make_unique<Pm4Forwarder>();
			TestOracle o;
			t->SetNativeLabels(&o, kTrackerVa);
			t->SetFenceAddress(kFenceVa);
			t->SetCpShadow(kTestShadowVa, CpShadowMode::Load);
			t->SetCpShadowPushPop(gpu_pushpop);
			t->SetCondExec(true);
			t->SetAudit(true);
			Start(*t, {{0x10Fu, 0xAu}}, {{0x00Cu, 0xA0u}}, {{0x24Au, 0x3u}});
			ToyCp cp;
			cp.Seed(*t);
			cp.flag_va = kFlag;
			cp.flag    = &flag;
			flag       = set;
			auto r     = t->Forward(dcb);
			Check(r.ok && r.stats.cond_execs == 1, "the title's COND_EXEC as written forwards");
			if (!r.ok) {
				std::fprintf(stderr, "    refused at dw %u, detail:", r.unknown_dw);
				for (uint32_t v: r.unknown_detail) {
					std::fprintf(stderr, " 0x%08x", v);
				}
				std::fprintf(stderr, "\n");
				continue;
			}
			size_t at = 0;
			for (size_t i = 0; i + 5 <= r.ib.size(); i++) {
				if (r.ib[i] == 0xc0032200u && r.ib[i + 1] == 0x1bdcff0cu && r.ib[i + 2] == 0x10u) {
					at = i;
				}
			}
			Check(at != 0 && r.ib[at + 3] == 0u && at + 5 + r.ib[at + 4] + after.size() <= r.ib.size() &&
			          std::equal(after.begin(), after.end(), r.ib.begin() + static_cast<std::ptrdiff_t>(at + 5 + r.ib[at + 4])),
			      "as written, its count the forwarded range's");
			SetCpShadowValidation(kTestShadowVa);
			Check(PassesBothChecks(r.ib, NativeIbKind::Gfx), "it passes both packet checks");
			SetCpShadowValidation(0);
			cp.Job(AsJob(r.ib));
			Check(flag == 0u, "the flag is clear after it either way");
			Check(cp.cx[0x10F] == 0xAu, "the context is the one before it either way");
			Check(set != 0 || (cp.cx[0x110] == ToyCp::Csb(0x110) && cp.cx[0x191] == ToyCp::Csb(0x191)), "skipped: no context write of it reaches the GPU");
			Check(cp.sh[0x00C] == (set != 0 ? 0xB0u : 0xA0u) && cp.sh[0x08C] == (set != 0 ? 0xC0u : 0u) &&
			          cp.uc[0x24A] == (set != 0 ? 0x7u : 0x3u),
			      set != 0 ? "run: the draw's SH and UCONFIG registers" : "skipped: the old ones");
			std::vector<uint32_t> next;
			Append(next, IT_DRAW_INDEX_AUTO, {3u, 2u}, false);
			auto rn = t->Forward(next);
			cp.Foreign();
			cp.Job(AsJob(rn.ib));
			Check(rn.ok && cp.cx[0x10F] == 0xAu && cp.sh[0x00C] == (set != 0 ? 0xB0u : 0xA0u) && cp.uc[0x24A] == (set != 0 ? 0x7u : 0x3u),
			      "after the next preamble too");
		}
	}
}

// The same block split over two of the title's segments, one COND_EXEC each on the same flag (the refused buffer of the
// second crash: EXEC_COUNT 0x27 on its flag over libSceAgc's push then clear, the clear's table, the EVENT_WRITE and the first
// context table, the range ending where the segment does; then EXEC_COUNT 0x42 over the rest of the block, the pop and the
// flag's clear). The first range leaves the push open, the second pops it: the CP runs both or skips both, as on the PS5.
// Forwarded in one buffer, as two chunks with a preamble each (gamescope's job between them) or streamed, the CPU or the
// GPU doing the push and pop, run with the flag set and clear: nothing refuses, each count reaches its forwarded range's
// end, and the GPU ends with the PS5's registers. The pop in a range on another flag refuses; outside any range, and in
// libSceAgc's queue reset (its COND_EXEC on the push flag kept), it runs.
void TestCondExecSplitPush() {
	constexpr uint64_t    kFlag = 0x101bdebf2cull;
	static uint32_t       flag  = 0;
	std::vector<uint32_t> block = CondTitleRange();
	block[1]   = static_cast<uint32_t>(kFlag);
	block[107] = static_cast<uint32_t>(kFlag); // its DMA_DATA's destination
	auto cond_on = [](uint64_t f, uint32_t count) {
		return std::vector<uint32_t> {0xc0032200u, static_cast<uint32_t>(f), static_cast<uint32_t>(f >> 32u), 0u, count};
	};
	std::vector<uint32_t> first = cond_on(kFlag, 0x27u);
	first.insert(first.end(), block.begin() + 5, block.begin() + 44);
	std::vector<uint32_t> second = cond_on(kFlag, 0x42u);
	second.insert(second.end(), block.begin() + 44, block.end());
	const std::vector<uint32_t> after = {Pkt3(IT_DRAW_INDEX_AUTO, 2, false), 3u, 2u};
	second.insert(second.end(), after.begin(), after.end());
	const std::vector<uint32_t> logged = {0xc0032200u, 0x1bdebf2cu, 0x00000010u, 0x00000000u, 0x00000027u};
	Check(std::equal(logged.begin(), logged.end(), first.begin()) && first.size() == 5u + 0x27u && second.size() == 5u + 0x42u + after.size() &&
	          first[30] == 0xc0001200u && first[31] == 1u && second[5 + 57] == 0xc0001200u && second[5 + 58] == 2u,
	      "the first range as logged, with the push; the second with the pop");
	auto make = [&](bool gpu_pushpop, TestOracle& o) {
		auto t = std::make_unique<Pm4Forwarder>();
		t->SetNativeLabels(&o, kTrackerVa);
		t->SetFenceAddress(kFenceVa);
		t->SetCpShadow(kTestShadowVa, CpShadowMode::Load);
		t->SetCpShadowPushPop(gpu_pushpop);
		t->SetCondExec(true);
		t->SetAudit(true);
		Start(*t, {{0x10Fu, 0xAu}}, {{0x00Cu, 0xA0u}}, {{0x24Au, 0x3u}});
		return t;
	};
	auto refused = [](const Pm4ForwardResult& r) {
		if (!r.ok) {
			std::fprintf(stderr, "    refused at dw %u, detail:", r.unknown_dw);
			for (uint32_t v: r.unknown_detail) {
				std::fprintf(stderr, " 0x%08x", v);
			}
			std::fprintf(stderr, "\n");
		}
	};
	// Each COND_EXEC on the flag in `ib`, with where its count ends.
	auto ranges = [&](const std::vector<uint32_t>& ib) {
		std::vector<std::pair<size_t, size_t>> out;
		for (size_t i = 0; i + 5 <= ib.size(); i++) {
			if (ib[i] == 0xc0032200u && ib[i + 1] == static_cast<uint32_t>(kFlag) && ib[i + 2] == 0x10u && ib[i + 3] == 0u) {
				out.emplace_back(i, i + 5 + ib[i + 4]);
			}
		}
		return out;
	};
	auto ends_before = [&](const std::vector<uint32_t>& ib, size_t end, const std::vector<uint32_t>& what) {
		return end + what.size() <= ib.size() && std::equal(what.begin(), what.end(), ib.begin() + static_cast<std::ptrdiff_t>(end));
	};
	// `seeded`: a register no job of ours wrote holds what S was seeded with (a preamble after another process's job LOADs
	// it from S), else the toy CP's clear state.
	auto check_gpu = [&](ToyCp& cp, uint32_t set, const char* what, const std::array<uint32_t, 2>* seeded) {
		Check(flag == 0u, "the flag is clear after them either way");
		Check(cp.cx[0x10F] == 0xAu, "the context is the one before them either way");
		Check(set != 0 || (cp.cx[0x110] == (seeded != nullptr ? (*seeded)[0] : ToyCp::Csb(0x110)) &&
		                   cp.cx[0x191] == (seeded != nullptr ? (*seeded)[1] : ToyCp::Csb(0x191))),
		      "skipped: no context write of them reaches the GPU");
		Check(cp.sh[0x00C] == (set != 0 ? 0xB0u : 0xA0u) && cp.sh[0x08C] == (set != 0 ? 0xC0u : 0u) && cp.uc[0x24A] == (set != 0 ? 0x7u : 0x3u), what);
	};
	auto check_next = [&](Pm4Forwarder& t, ToyCp& cp, uint32_t set) {
		std::vector<uint32_t> next;
		Append(next, IT_DRAW_INDEX_AUTO, {3u, 2u}, false);
		auto rn = t.Forward(next);
		cp.Foreign();
		cp.Job(AsJob(rn.ib));
		Check(rn.ok && cp.cx[0x10F] == 0xAu && cp.sh[0x00C] == (set != 0 ? 0xB0u : 0xA0u) && cp.uc[0x24A] == (set != 0 ? 0x7u : 0x3u),
		      "after the next preamble too");
	};
	std::vector<uint32_t> whole = first;
	whole.insert(whole.end(), second.begin(), second.end());
	for (const bool gpu_pushpop: {false, true}) {
		for (const uint32_t set: {0u, 1u}) {
			// One buffer.
			{
				TestOracle o;
				auto       t = make(gpu_pushpop, o);
				ToyCp      cp;
				cp.Seed(*t);
				cp.flag_va = kFlag;
				cp.flag    = &flag;
				flag       = set;
				auto r     = t->Forward(whole);
				refused(r);
				Check(r.ok && r.stats.cond_execs == 2, "the two ranges forward in one buffer");
				const auto rs = ranges(r.ib);
				Check(rs.size() == 2 && rs[0].second <= rs[1].first && ends_before(r.ib, rs[1].second, after),
				      "each count reaches its forwarded range's end, the second's the draw after it");
				SetCpShadowValidation(kTestShadowVa);
				Check(PassesBothChecks(r.ib, NativeIbKind::Gfx), "they pass both packet checks");
				SetCpShadowValidation(0);
				cp.Job(AsJob(r.ib));
				check_gpu(cp, set, set != 0 ? "run: the draw's SH and UCONFIG registers" : "skipped: the old ones", nullptr);
				check_next(*t, cp, set);
			}
			// Two chunks, each with its preamble, another process's job between them; then streamed, the second without one.
			for (const bool stream: {false, true}) {
				TestOracle o;
				auto       t = make(gpu_pushpop, o);
				ToyCp      cp;
				cp.Seed(*t);
				cp.flag_va = kFlag;
				cp.flag    = &flag;
				flag       = set;
				const std::array<uint32_t, 2> seeded = {cp.s[kCpShadowContextDw + 0x110], cp.s[kCpShadowContextDw + 0x191]};
				t->SetPreambleFromStart(true);
				auto ra = t->Forward(first);
				t->SetNoPreamble(stream);
				auto rb = t->Forward(second);
				t->SetNoPreamble(false);
				t->SetPreambleFromStart(false);
				refused(ra);
				refused(rb);
				Check(ra.ok && rb.ok && ra.stats.cond_execs == 1 && rb.stats.cond_execs == 1,
				      "the chunk with the push left open and the one with its pop forward");
				const auto rsa = ranges(ra.ib), rsb = ranges(rb.ib);
				Check(rsa.size() == 1 && rsa[0].second <= ra.ib.size() && rsb.size() == 1 && ends_before(rb.ib, rsb[0].second, after),
				      "each chunk's count reaches its forwarded range's end");
				SetCpShadowValidation(kTestShadowVa);
				Check(PassesBothChecks(ra.ib, NativeIbKind::Gfx) && PassesBothChecks(rb.ib, NativeIbKind::Gfx), "both pass both packet checks");
				SetCpShadowValidation(0);
				if (stream) {
					std::vector<uint32_t> ib = ra.ib;
					ib.insert(ib.end(), rb.ib.begin(), rb.ib.end());
					cp.Job(AsJob(ib));
				} else {
					cp.Job(AsJob(ra.ib));
					Check(cp.cx[0x10F] == (set != 0 ? 0xCu : 0xAu), "between them: the clear's context where the CP ran the push, the old one where not");
					cp.Foreign();
					cp.Job(AsJob(rb.ib));
				}
				check_gpu(cp, set, stream ? "streamed: the PS5's registers" : "chunked: the PS5's registers", stream ? nullptr : &seeded);
				check_next(*t, cp, set);
			}
		}
	}
	// The pop in a range on another flag: which way that one went says nothing of the push.
	{
		TestOracle            o;
		auto                  t     = make(true, o);
		std::vector<uint32_t> other = cond_on(kFlag + 0x40u, 0x42u);
		other.insert(other.end(), second.begin() + 5, second.end());
		std::vector<uint32_t> d = first;
		d.insert(d.end(), other.begin(), other.end());
		auto r = t->Forward(d);
		Check(!r.ok && RefusedFor(r, RefuseWhy::CondExecForm) && r.unknown_detail.size() == 9 && r.unknown_detail[5] == 10u &&
		          r.unknown_detail[6] == 5u + 57u,
		      "a pop in a range on another flag refuses (kCondPushOpen at the pop)");
		auto t2 = make(true, o);
		Check(t2->Forward(first).ok && !t2->Forward(other).ok, "in the next chunk too");
	}
	// The pop outside any range: the title pops where the CP pushed, so the push ran.
	{
		TestOracle o;
		auto       t = make(true, o);
		ToyCp      cp;
		cp.Seed(*t);
		cp.flag_va = kFlag;
		cp.flag    = &flag;
		flag       = 1;
		std::vector<uint32_t> d = first;
		d.insert(d.end(), second.begin() + 5, second.end());
		auto r = t->Forward(d);
		refused(r);
		Check(r.ok && r.stats.cond_execs == 1, "a pop outside any range after it forwards");
		cp.Job(AsJob(r.ib));
		Check(cp.cx[0x10F] == 0xAu && cp.sh[0x00C] == 0xB0u, "and pops the context the range pushed");
		auto rp = t->Forward(first);
		Check(rp.ok, "the next range with a push forwards: none is open");
	}
	// libSceAgc's queue reset while it is open: its pop on libSceAgc's push flag, which the title's push set where the CP
	// ran it. The COND_EXEC stays, over the pop.
	{
		TestOracle            o;
		auto                  t     = make(true, o);
		const uint64_t        af    = 0x20013e000ull; // libSceAgc's push and pop flags, as the range's check names them
		std::vector<uint32_t> reset = cond_on(af, 11u);
		reset.insert(reset.end(), {0xc0001200u, 2u, 0xc0071e00u, 0x40000267u, static_cast<uint32_t>(af), static_cast<uint32_t>(af >> 32u), 0u, 1u, 0u, 0u, 6u});
		std::vector<uint32_t> d = first;
		d.insert(d.end(), reset.begin(), reset.end());
		d.insert(d.end(), after.begin(), after.end());
		auto r = t->Forward(d);
		refused(r);
		size_t at = 0;
		for (size_t i = 0; i + 5 <= r.ib.size(); i++) {
			if (r.ib[i] == 0xc0032200u && r.ib[i + 1] == static_cast<uint32_t>(af) && r.ib[i + 2] == 2u) {
				at = i;
			}
		}
		const auto in   = at != 0 ? Decode(std::vector<uint32_t>(r.ib.begin() + static_cast<std::ptrdiff_t>(at + 5),
		                                                         r.ib.begin() + static_cast<std::ptrdiff_t>(at + 5 + r.ib[at + 4])))
		                          : std::vector<Packet> {};
		Check(r.ok && r.stats.cond_execs == 2 && at != 0 && FindFirst(in, IT_LOAD_CX) != nullptr && ends_before(r.ib, at + 5 + r.ib[at + 4], after),
		      "the queue reset's COND_EXEC stays over the GPU pop");
		auto r2 = make(true, o)->Forward(reset);
		Check(r2.ok && r2.stats.cond_execs == 0, "without an open push it is left out as before");
	}
}

// A title's COND_EXEC in an ACB (SetCondExec) goes to MEC as written, plain header and count recomputed (probe condexec
// 31.10, mecplain 2.11). Exit guards inside its range get one right after it, so none skips past the range's end, and
// SplitIbAtPackets keeps the range in one IB. No PFP_SYNC_ME on MEC; a register write inside still refuses (no CP shadowing there).
void TestCondExecMec() {
	using Libs::Graphics::NativeGpu::SplitIbAtPackets;
	constexpr uint64_t kAbort = 0x400000fff808ull, kRun = 0x400000fff80cull, kStub = 0x400000ffffe0ull;
	static uint32_t          flag      = 1;
	static volatile uint32_t wait_word = 0;
	static uint32_t          cpu_word  = 0;
	const uint64_t           fa        = reinterpret_cast<uint64_t>(&flag);
	const uint64_t           wa        = reinterpret_cast<uint64_t>(&wait_word);
	const uint64_t           ca        = reinterpret_cast<uint64_t>(&cpu_word);
	auto forwarder = [&](TestOracle& o) {
		auto t = std::make_unique<Pm4Forwarder>();
		t->SetNativeLabels(&o, kTrackerVa);
		t->SetFenceAddress(kFenceVa);
		t->SetAudit(true); // the refusals' reasons
		t->SetComputeQueue(true);
		t->SetComputeRing(true);
		t->SetCondExec(true);
		t->SetExitGuard(kAbort, kRun, kStub);
		return t;
	};
	// Before the range a WRITE_DATA the GPU cannot write (a tracker point the COND_EXEC flushes in front of it); in the
	// range a wait the GPU runs (its guard) and 800 dispatches (a periodic guard); after it one more dispatch.
	std::vector<uint32_t> range;
	Append(range, 0x3Cu, {3u | (1u << 4u), static_cast<uint32_t>(wa), static_cast<uint32_t>(wa >> 32u), 0u, 0xffffffffu, 4u}, false);
	for (uint32_t i = 0; i < 800; i++) {
		Append(range, IT_DISPATCH_DIRECT, {1u, 1u, 1u, 1u}, false);
	}
	const std::vector<uint32_t> after = {Pkt3(IT_DISPATCH_DIRECT, 4, false), 7u, 7u, 7u, 1u};
	std::vector<uint32_t>       acb;
	Append(acb, IT_WRITE_DATA, {5u << 8u, static_cast<uint32_t>(ca), static_cast<uint32_t>(ca >> 32u), 1u}, false);
	Append(acb, IT_COND_EXEC_T, {static_cast<uint32_t>(fa), static_cast<uint32_t>(fa >> 32u), 0u, static_cast<uint32_t>(range.size())}, false);
	acb.insert(acb.end(), range.begin(), range.end());
	acb.insert(acb.end(), after.begin(), after.end());
	TestOracle o;
	o.plan       = LabelOracle::Plan::Native;
	o.unwritable = ca;
	auto       t = forwarder(o);
	const auto r = t->Forward(acb);
	size_t     at = 0;
	for (size_t i = 0; i + 5 <= r.ib.size(); i++) {
		if ((r.ib[i] & ~2u) == Pkt3(IT_COND_EXEC_T, 4, false) && r.ib[i + 1] == static_cast<uint32_t>(fa)) {
			at = i;
		}
	}
	Check(r.ok && r.stats.cond_execs == 1 && at != 0 && r.ib[at] == Pkt3(IT_COND_EXEC_T, 4, false), "a title's COND_EXEC on MEC, plain header");
	const uint32_t count = r.ib[at + 4];
	const size_t   end   = at + 5 + count;
	// Right after the range our guard (5 dwords), then the title's next packet.
	Check(end + 5 + after.size() <= r.ib.size() && r.ib[end] == Pkt3(IT_COND_EXEC_T, 4, true) && r.ib[end + 1] == static_cast<uint32_t>(kRun) &&
	          std::equal(after.begin(), after.end(), r.ib.begin() + static_cast<std::ptrdiff_t>(end + 5)),
	      "its count reaches exactly the forwarded range's end");
	Check(Count(Decode(r.ib), 0x42u) == 0 && r.stats.pfp_syncs_emitted == 0, "no PFP_SYNC_ME on MEC, though a tracker store moved in front");
	Check(PassesBothChecks(r.ib, NativeIbKind::Compute), "the ACB passes both compute packet checks");
	// The guards: some inside the range, one right after it, none inside skipping past its end.
	uint32_t inside = 0;
	bool     right_after = false, past = false;
	for (const auto& seg: r.segments) {
		for (const uint32_t g: seg.guards) {
			const size_t header = g - 4u;
			right_after         = right_after || header == end;
			if (header > at && header < end) {
				inside++;
				past = past || g + 1u + r.ib[g] > end;
			}
		}
	}
	Check(inside >= 2 && right_after && !past, "exit guards inside the range end at it, a guard right after it");
	Check(at >= 5 && r.ib[at - 5] == Pkt3(IT_COND_EXEC_T, 4, true) && r.ib[at - 4] == static_cast<uint32_t>(kRun) && at + r.ib[at - 1] == end,
	      "the guard right before the COND_EXEC skips the whole range");
	// Cut for slots of 1 Ki dwords up to the whole IB (none at all where a piece cannot fit): no IB ends inside the range,
	// also where the guard before the COND_EXEC would end its stretch at a guard inside the range.
	bool cut_in = false;
	for (size_t max_dw = 1024; max_dw <= r.ib.size() + 8u; max_dw += 7u) {
		const auto pieces = SplitIbAtPackets(r.ib, max_dw);
		for (const auto& [off, len]: pieces) {
			cut_in = cut_in || (off > at && off < end);
		}
	}
	Check(!cut_in, "SplitIbAtPackets keeps the range in one IB");

	// A register write inside the range still refuses on MEC (no CP shadowing there).
	std::vector<uint32_t> reg;
	Append(reg, IT_COND_EXEC_T, {static_cast<uint32_t>(fa), static_cast<uint32_t>(fa >> 32u), 0u, 3u}, false);
	Append(reg, IT_SET_SH_REG, {0x240u, 0x5u}, false);
	reg.insert(reg.end(), after.begin(), after.end());
	TestOracle o2;
	const auto r2 = forwarder(o2)->Forward(reg);
	Check(!r2.ok && RefusedFor(r2, RefuseWhy::CondExecForm), "a register write inside the range refuses on MEC");
	auto as_written = forwarder(o2);
	as_written->SetRingIbSpans(true);
	as_written->SetDirectSpans({{static_cast<uint32_t>(reg.size()), static_cast<uint32_t>(after.size()), reinterpret_cast<uint64_t>(after.data())}}, {}, {}, {});
	Check(as_written->Forward(reg).ok, "in a buffer that goes to its queue as written it is the copy's");
	// Without the exit guards: no guard of ours, the plain COND_EXEC alone.
	TestOracle o3;
	o3.plan = LabelOracle::Plan::Native;
	Pm4Forwarder plain;
	plain.SetNativeLabels(&o3, kTrackerVa);
	plain.SetFenceAddress(kFenceVa);
	plain.SetComputeQueue(true);
	plain.SetComputeRing(true);
	plain.SetCondExec(true);
	std::vector<uint32_t> small;
	Append(small, IT_COND_EXEC_T, {static_cast<uint32_t>(fa), static_cast<uint32_t>(fa >> 32u), 0u, 5u}, false);
	Append(small, IT_DISPATCH_DIRECT, {1u, 1u, 1u, 1u}, false);
	small.insert(small.end(), after.begin(), after.end());
	const auto r3 = plain.Forward(small);
	Check(r3.ok && r3.stats.cond_execs == 1 && PassesBothChecks(r3.ib, NativeIbKind::Compute), "a small range without guards");
	// The title's COND_EXEC is refused with SetCondExec off, on MEC as on the gfx ring.
	plain.SetCondExec(false);
	Check(!plain.Forward(small).ok, "with SetCondExec off it refuses on MEC");
}

// COPY_DATA beyond TestCopyData: libSceAgc's prefetch-parser form, the selects and engines that refuse, a 64-bit copy's
// alignment, and the tracker's CPU clock where the GPU's is not used (KYTY_NATIVE_GPU_CPU_TIMESTAMPS=1, memory the GPU
// cannot write, an address the 64-bit clock cannot take).
void TestCopyDataForms() {
	alignas(8) static uint32_t src_words[2] = {5u, 6u};
	const uint64_t             src          = reinterpret_cast<uint64_t>(&src_words[0]);
	const uint64_t             dst          = 0x202000400ull;
	auto copy = [](uint32_t control, uint64_t from, uint64_t to) {
		std::vector<uint32_t> cb;
		Append(cb, IT_COPY_DATA_T,
		       {control, static_cast<uint32_t>(from), static_cast<uint32_t>(from >> 32u), static_cast<uint32_t>(to), static_cast<uint32_t>(to >> 32u)},
		       false);
		return cb;
	};
	auto as_written = [](const Pm4ForwardResult& r, const std::vector<uint32_t>& cb) {
		return r.ok && std::search(r.ib.begin(), r.ib.end(), cb.begin(), cb.end()) != r.ib.end();
	};
	auto timestamp = [](const Pm4ForwardResult& r, uint64_t addr, uint32_t size) {
		bool found = false;
		for (const auto& p: AllPoints(r)) {
			found = found || (p.kind == TrackerPoint::Kind::Timestamp && p.addr == addr && p.size == size);
		}
		return found;
	};
	auto label_written = [](const Pm4ForwardResult& r, uint64_t addr) {
		return std::any_of(r.label_writes.begin(), r.label_writes.end(), [&](const auto& w) { return w.first == addr; });
	};
	const uint32_t mem_to_mem = 1u | (5u << 8u) | (1u << 20u);
	const uint32_t clock64    = 9u | (5u << 8u) | (1u << 16u);
	Pm4Forwarder t;
	TestOracle    o;
	t.SetNativeLabels(&o, kTrackerVa);
	t.SetAudit(true); // the refusals' reasons
	t.SetCopyData(true, false);
	// AgcDcbCopyData's prefetch-parser form (ENGINE_SEL 1), TC_L2 select on both sides, a 32-bit immediate at a 4-byte
	// address: as written.
	for (uint32_t control: {mem_to_mem | (1u << 30u), 2u | (2u << 8u), 5u | (5u << 8u)}) {
		const auto cb = copy(control, control == (5u | (5u << 8u)) ? 0x77u : src, control == (5u | (5u << 8u)) ? dst + 4u : dst);
		const auto r  = t.Forward(cb);
		Check(as_written(r, cb) && PassesBothChecks(r.ib, NativeIbKind::Gfx), "COPY_DATA in libSceAgc's forms as written");
	}
	// The constant engine; GDS atomic returns (7, 8) and the system clock (10); GDS, perf counters and DC registers (3, 4,
	// 6) as the destination; a 64-bit copy at an address that is not 8-byte aligned, on either side.
	for (const auto& cb: {copy(mem_to_mem | (2u << 30u), src, dst), copy(7u | (5u << 8u), src, dst), copy(8u | (5u << 8u), src, dst),
	                      copy(10u | (5u << 8u), src, dst), copy(1u | (3u << 8u), src, dst), copy(1u | (4u << 8u), src, dst),
	                      copy(1u | (6u << 8u), src, dst), copy(5u | (5u << 8u) | (1u << 16u), 0x77u, dst + 4u),
	                      copy(mem_to_mem | (1u << 16u), src + 4u, dst), copy(clock64, 0u, dst + 4u)}) {
		const auto r = t.Forward(cb);
		Check(!r.ok && RefusedFor(r, RefuseWhy::CopyDataForm), "COPY_DATA of another engine, select or alignment refused");
	}
	// The tracker's CPU clock: KYTY_NATIVE_GPU_CPU_TIMESTAMPS=1; memory the GPU cannot write; a 32-bit clock at an address
	// that is not 8-byte aligned. The label is still this buffer's write.
	{
		Pm4Forwarder c;
		TestOracle    oc;
		c.SetNativeLabels(&oc, kTrackerVa);
		c.SetCopyData(true, false);
		c.SetCpuTimestamps(true);
		const auto r = c.Forward(copy(clock64, 0u, dst));
		Check(r.ok && Count(Decode(r.ib), IT_COPY_DATA_T) == 0 && timestamp(r, dst, 8) && label_written(r, dst),
		      "COPY_DATA of the clock is the tracker's CPU clock with KYTY_NATIVE_GPU_CPU_TIMESTAMPS=1");
	}
	{
		Pm4Forwarder u;
		TestOracle    ou;
		ou.unwritable = dst;
		u.SetNativeLabels(&ou, kTrackerVa);
		u.SetCopyData(true, false);
		const auto r = u.Forward(copy(clock64, 0u, dst));
		Check(r.ok && Count(Decode(r.ib), IT_COPY_DATA_T) == 0 && timestamp(r, dst, 8) && label_written(r, dst),
		      "COPY_DATA of the clock into memory the GPU cannot write is the tracker's");
		const auto ri = u.Forward(copy(5u | (5u << 8u), 0x77u, dst));
		Check(ri.ok && label_written(ri, dst), "the tracker's immediate store is this buffer's label write");
	}
	{
		const auto r = t.Forward(copy(9u | (5u << 8u), 0u, dst + 4u));
		Check(r.ok && Count(Decode(r.ib), IT_COPY_DATA_T) == 0 && timestamp(r, dst + 4u, 4), "a 32-bit clock off an 8-byte boundary is the tracker's");
	}
	// MEC: an immediate and the clock as written, the title's plain header kept (probe mecplain, 2.11); ENGINE_SEL as
	// written (MEC never reads it).
	Pm4Forwarder m;
	TestOracle    om;
	m.SetNativeLabels(&om, kTrackerVa);
	m.SetAudit(true); // the refusals' reasons
	m.SetComputeQueue(true);
	m.SetComputeRing(true);
	m.SetCopyData(false, true);
	for (uint32_t control: {5u | (5u << 8u) | (1u << 16u), clock64}) {
		auto       cb = copy(control, 0x0000000900000008ull, dst);
		const auto r  = m.Forward(cb);
		Check(as_written(r, cb) && PassesBothChecks(r.ib, NativeIbKind::Compute), "COPY_DATA on MEC as written, plain header");
	}
	{
		auto       cb = copy(mem_to_mem | (1u << 30u), src, dst);
		const auto rp = m.Forward(cb);
		Check(as_written(rp, cb) && PassesBothChecks(rp.ib, NativeIbKind::Compute), "COPY_DATA on MEC with ENGINE_SEL 1 as written");
	}
	const auto rm = m.Forward(copy(mem_to_mem | (2u << 30u), src, dst));
	Check(!rm.ok && RefusedFor(rm, RefuseWhy::CopyDataForm), "COPY_DATA on MEC with ENGINE_SEL 2 refused, as on the gfx ring");
}

// An integer ATOMIC_MEM on MEC goes as written (probe atomicops and mecplain on compute ring 1, 2.11), and its value is
// not known when forwarding: a wait on it in the same ACB is held, not planned as met or given to the GPU.
void TestAtomicMecLabel() {
	static volatile uint32_t word = 0;
	const uint64_t           addr = reinterpret_cast<uint64_t>(&word);
	const std::vector<uint32_t> add = {0x4fu, static_cast<uint32_t>(addr), static_cast<uint32_t>(addr >> 32u), 1u, 0u, 0u, 0u, 0u};
	Pm4Forwarder t;
	TestOracle    o;
	o.plan = LabelOracle::Plan::Native; // would send the wait to the GPU, if asked
	t.SetNativeLabels(&o, kTrackerVa);
	t.SetFenceAddress(kFenceVa);
	t.SetComputeQueue(true);
	t.SetComputeRing(true);
	t.SetAtomicOps(true);
	std::vector<uint32_t> acb;
	Append(acb, IT_DISPATCH_DIRECT, {1u, 1u, 1u, 1u}, false);
	Append(acb, IT_ATOMIC_MEM_T, add, false);
	auto r = t.Forward(acb);
	std::vector<uint32_t> pk = {Pkt3(IT_ATOMIC_MEM_T, 8, false)};
	pk.insert(pk.end(), add.begin(), add.end());
	Check(r.ok && r.stats.atomics_mec == 1 && r.stats.atomics_cpu == 0 && std::search(r.ib.begin(), r.ib.end(), pk.begin(), pk.end()) != r.ib.end(),
	      "an ADD_32 on MEC as written, plain header");
	Check(PassesBothChecks(r.ib, NativeIbKind::Compute), "and passes both compute packet checks");
	bool unknown = false;
	for (const auto& w: r.segments.back().writes) {
		unknown = unknown || (w.addr == addr && w.gpu && !w.known);
	}
	Check(unknown, "its result is recorded as an unknown GPU write");
	AppendWait(acb, addr, 1);
	auto rw = t.Forward(acb);
	Check(rw.ok && rw.segments.size() == 2 && rw.segments[1].held && o.asked == 0, "a wait on it in the same ACB is held");
	Check(PassesBothChecks(rw.ib, NativeIbKind::Compute), "and the ACB passes both compute packet checks");
	// A returning compare-swap with COMMAND 1 (the loop) has not run on MEC: the tracker's, as before.
	std::vector<uint32_t> cas;
	Append(cas, IT_DISPATCH_DIRECT, {1u, 1u, 1u, 1u}, false);
	Append(cas, IT_ATOMIC_MEM_T, {0x108u, static_cast<uint32_t>(addr), static_cast<uint32_t>(addr >> 32u), 1u, 0u, 0u, 0u, 0u}, false);
	auto rc = t.Forward(cas);
	Check(rc.ok && rc.stats.atomics_mec == 0 && rc.stats.atomics_cpu == 1 && Count(Decode(rc.ib), IT_ATOMIC_MEM_T) == 0,
	      "a COMMAND 1 compare-swap on MEC goes to the tracker");
}

// Every compare function 1..6 has Kyty's own GPU form (EmitNativeWait; probe waitforms 2.11), 32 and 64 bits, the ME and
// the PFP; MEC takes them as written.
void TestWaitFunctionsAll() {
	static uint64_t label = 0;
	const uint64_t  addr  = reinterpret_cast<uint64_t>(&label);
	for (const uint32_t function: {1u, 2u, 6u}) {
		for (const bool wide: {false, true}) {
			for (const bool pfp: {false, true}) {
				// CACHE_POLICY STREAM and poll interval 10: Kyty's form drops both.
				const uint32_t        control = function | (1u << 4u) | (pfp ? 1u << 8u : 0u) | (1u << 25u);
				std::vector<uint32_t> d;
				Append(d, IT_DISPATCH_DIRECT, {1u, 1u, 1u, 1u}, false);
				if (wide) {
					Append(d, 0x93u, {control, static_cast<uint32_t>(addr), static_cast<uint32_t>(addr >> 32u), 7u, 0u, 0xffu, 0u, 10u}, false);
				} else {
					Append(d, 0x3Cu, {control, static_cast<uint32_t>(addr), static_cast<uint32_t>(addr >> 32u), 7u, 0xffu, 10u}, false);
				}
				Pm4Forwarder t;
				TestOracle    o;
				o.plan = LabelOracle::Plan::Native;
				t.SetNativeLabels(&o, kTrackerVa);
				t.SetFenceAddress(kFenceVa);
				t.SetWaitsVerbatim(false);
				const auto r    = t.Forward(d);
				const auto pkts = Decode(r.ib);
				const auto* w   = FindFirst(pkts, wide ? 0x93u : 0x3Cu);
				bool        ours = false;
				for (const auto& p: pkts) {
					ours = ours || (p.op == (wide ? 0x93u : 0x3Cu) && p.body[0] == (control & ~(3u << 25u)) && p.body.back() == 4u);
				}
				Check(r.ok && r.segments.size() == 1 && r.stats.waits_native == 1 && w != nullptr && ours,
				      "a LESS, LESS_EQUAL or GREATER wait runs on the GPU in Kyty's form, the title's function, width and engine");
				Check(PassesBothChecks(r.ib, NativeIbKind::Gfx), "and passes both gfx packet checks");
				// MEC: the title's packet as written, plain header.
				Pm4Forwarder c;
				TestOracle    oc;
				oc.plan = LabelOracle::Plan::Native;
				c.SetNativeLabels(&oc, kTrackerVa);
				c.SetFenceAddress(kFenceVa);
				c.SetComputeQueue(true);
				c.SetComputeRing(true);
				const auto rc = c.Forward(d);
				Check(rc.ok && rc.stats.waits_native == 1 && std::search(rc.ib.begin(), rc.ib.end(), d.begin() + 5, d.end()) != rc.ib.end() &&
				          PassesBothChecks(rc.ib, NativeIbKind::Compute),
				      "on MEC the same wait goes as written and passes both compute packet checks");
			}
		}
	}
	// ALWAYS keeps its handling: no GPU form of ours, so with the title's waits as written off it is held.
	std::vector<uint32_t> d;
	Append(d, IT_DISPATCH_DIRECT, {1u, 1u, 1u, 1u}, false);
	Append(d, 0x3Cu, {0u | (1u << 4u), static_cast<uint32_t>(addr), static_cast<uint32_t>(addr >> 32u), 7u, 0xffu, 4u}, false);
	Pm4Forwarder t;
	TestOracle    o;
	o.plan = LabelOracle::Plan::Native;
	t.SetNativeLabels(&o, kTrackerVa);
	t.SetFenceAddress(kFenceVa);
	t.SetWaitsVerbatim(false);
	const auto r = t.Forward(d);
	Check(r.ok && r.stats.waits_native == 0, "an ALWAYS wait has no GPU form of ours");
}

// UCONFIG registers probe uconfig-w (2.11) wrote harmlessly on the gfx ring go as written there: GE_USER_VGPR1-3,
// GE_PC_ALLOC, TA_CS_BC_BASE_ADDR/_HI and the registers of AgcInit's reset defaults. The unprobed rest stays dropped.
// MEC drops them all as before (none ran there).
void TestRegisterForms() {
	constexpr uint32_t IT_DMA_DATA_T    = 0x50u;
	constexpr uint32_t IT_WRITE_DATA_T  = 0x37u;
	constexpr uint32_t IT_SET_CONTEXT_T = 0x69u;
	constexpr uint32_t IT_SET_SH_T      = 0x76u;
	const uint64_t     dst              = 0x230000000ull;
	auto dma = [&](uint32_t src, uint32_t command) {
		std::vector<uint32_t> cb;
		Append(cb, IT_DMA_DATA_T, {1u << 31u, src, 0u, static_cast<uint32_t>(dst), static_cast<uint32_t>(dst >> 32u), command}, false);
		return cb;
	};
	uint32_t bad = 0;
	for (const uint32_t src: {0x30148u, 0x30150u, 0x30158u, 0x30174u, 0x3017cu, 0x30184u}) {
		const auto    cb = dma(src, 4u | (1u << 26u));
		Pm4Forwarder t;
		auto          r = t.Forward(cb);
		Check(r.ok && std::search(r.ib.begin(), r.ib.end(), cb.begin(), cb.end()) != r.ib.end() && !HasRef(r.refs, src, 0, false),
		      "DMA_DATA of an atomic's result as written, its source no memory");
		Check(ValidateNativeIb(r.ib, &bad, NativeIbKind::Gfx), "and passes the gfx-ring check");
	}
	{
		Pm4Forwarder t;
		t.SetAudit(true);
		auto r = t.Forward(dma(0x30000u, 4u | (1u << 26u)));
		Check(r.ib.empty() || !r.ok || FindFirst(Decode(r.ib), IT_DMA_DATA_T) == nullptr, "DMA_DATA from another register does not go");
		Pm4Forwarder d;
		d.SetAudit(true);
		auto rd = d.Forward(dma(0x30174u, 4u | (2u << 26u)));
		Check(!rd.ok || FindFirst(Decode(rd.ib), IT_DMA_DATA_T) == nullptr, "nor one with a register destination");
		Pm4Forwarder c;
		c.SetComputeQueue(true);
		c.SetComputeRing(true);
		c.SetAudit(true);
		auto rc = c.Forward(dma(0x30174u, 4u | (1u << 26u)));
		const auto    pc   = Decode(rc.ib);
		const Packet* copy = FindFirst(pc, 0x40u);
		Check(rc.ok && FindFirst(pc, IT_DMA_DATA_T) == nullptr && copy != nullptr && copy->compute &&
		          copy->body == std::vector<uint32_t> {6u | (5u << 8u) | (1u << 20u), 0u, 0u, static_cast<uint32_t>(dst), static_cast<uint32_t>(dst >> 32u)} &&
		          ValidateNativeIb(rc.ib, &bad, NativeIbKind::Compute),
		      "on MEC, which it took down, COPY_DATA of the return data instead");
		Pm4Forwarder g;
		g.SetComputeQueue(true);
		g.SetComputeRing(true);
		g.SetAudit(true);
		auto rg = g.Forward(dma(0x3017cu, 4u | (1u << 26u)));
		Check(!rg.ok && RefusedFor(rg, RefuseWhy::DmaForm), "a GDS result on MEC refuses");
	}
	Check(!ValidateNativeIb(std::vector<uint32_t> {0xc0055002u, 1u << 31u, 0x30174u, 0u, static_cast<uint32_t>(dst), static_cast<uint32_t>(dst >> 32u),
	                                               4u | (1u << 26u)}, &bad, NativeIbKind::Compute),
	      "the compute-ring check refuses it too");

	auto wr = [&](uint32_t control, uint32_t reg, std::initializer_list<uint32_t> values) {
		std::vector<uint32_t> body {control, reg, 0u};
		body.insert(body.end(), values.begin(), values.end());
		std::vector<uint32_t> cb;
		cb.push_back(0xc0003700u | ((static_cast<uint32_t>(body.size()) - 1u) << 16u));
		cb.insert(cb.end(), body.begin(), body.end());
		return cb;
	};
	{
		Pm4Forwarder t;
		auto          r    = t.Forward(wr(0u, 0xa08eu, {0xfu, 0xeu}));
		const auto    pkts = Decode(r.ib);
		Check(r.ok && Count(pkts, IT_WRITE_DATA_T) == 0 && Count(pkts, IT_SET_CONTEXT_T) >= 2, "WRITE_DATA to context registers as SET_CONTEXT_REG");
		bool first = false, second = false;
		for (const auto& p: pkts) {
			first  = first || (p.op == IT_SET_CONTEXT_T && p.body == std::vector<uint32_t> {0x8eu, 0xfu});
			second = second || (p.op == IT_SET_CONTEXT_T && p.body == std::vector<uint32_t> {0x8fu, 0xeu});
		}
		Check(first && second, "each register in turn");
		Check(ValidateNativeIb(r.ib, &bad, NativeIbKind::Gfx), "and passes the gfx-ring check");
	}
	{
		Pm4Forwarder t;
		auto          r    = t.Forward(wr(1u << 16u, 0x2c0cu, {7u}));
		const auto    pkts = Decode(r.ib);
		bool          set  = false;
		for (const auto& p: pkts) {
			set = set || (p.op == IT_SET_SH_T && p.body == std::vector<uint32_t> {0xcu, 7u});
		}
		Check(r.ok && set && Count(pkts, IT_WRITE_DATA_T) == 0, "WRITE_DATA to an SH register as SET_SH_REG");
	}
	{
		Pm4Forwarder t;
		auto          r    = t.Forward(wr(1u << 16u, 0xc248u, {3u}));
		const auto    pkts = Decode(r.ib);
		bool          set  = false;
		for (const auto& p: pkts) {
			set = set || (p.op == IT_SET_UCONFIG_REG && p.body == std::vector<uint32_t> {0x248u, 3u});
		}
		Check(r.ok && set, "WRITE_DATA to an allowed UCONFIG register as SET_UCONFIG_REG");
		Pm4Forwarder d;
		auto          rd = d.Forward(wr(1u << 16u, 0xc2c0u, {3u}));
		Check(rd.ok && rd.stats.uconfig_skipped == 1 && rd.skipped_uconfig.count(0x2c0u) == 1, "another UCONFIG register is dropped, as a SET of it");
		Pm4Forwarder o;
		o.SetAudit(true);
		auto ro = o.Forward(wr(1u << 16u, 0x1234u, {3u}));
		Check(!ro.ok && RefusedFor(ro, RefuseWhy::WriteDataRegister), "a register outside the three spaces refuses");
	}
}

void TestUconfigProbed() {
	for (const uint32_t off: {0x25Cu, 0x25Du, 0x25Eu, 0x260u, 0x380u, 0x381u, 0x035u, 0x03Cu, 0x2BBu, 0x2C4u, 0x2D3u, 0x2E4u,
	                          0x41Du}) {
		Check(Pm4Forwarder::UconfigAllowed(off), "a probed UCONFIG register is allowed");
	}
	for (const uint32_t off: {0x342u, 0x343u, 0x2C0u, 0x2C3u, 0x2D4u, 0x2ECu, 0x420u}) {
		Check(!Pm4Forwarder::UconfigAllowed(off), "an unprobed UCONFIG register stays dropped");
	}
	std::vector<uint32_t> dcb;
	Append(dcb, IT_SET_UCONFIG_REG, {0x25Cu, 1u, 2u, 3u}, false);
	Append(dcb, IT_SET_UCONFIG_REG, {0x260u, 0x40u}, false);
	Append(dcb, IT_SET_UCONFIG_REG, {0x380u, 0x1000u, 0x2u}, false);
	Append(dcb, IT_SET_UCONFIG_REG, {0x2C0u, 0x5u}, false);
	Append(dcb, IT_DISPATCH_DIRECT, {1u, 1u, 1u, 1u}, false);
	Pm4Forwarder t;
	auto          r = t.Forward(dcb);
	Check(r.ok && r.stats.uconfig_skipped == 1 && r.skipped_uconfig.count(0x2C0u) == 1 &&
	          std::search(r.ib.begin(), r.ib.end(), dcb.begin(), dcb.begin() + 12) != r.ib.end(),
	      "on the gfx ring the three packets as written, 0x2C0 dropped");
	uint32_t bad = 0;
	Check(ValidateNativeIb(r.ib, &bad, NativeIbKind::Gfx), "the IB passes the gfx-ring check");

	Pm4Forwarder c;
	c.SetComputeQueue(true);
	c.SetComputeRing(true);
	std::vector<uint32_t> bc;
	Append(bc, IT_SET_UCONFIG_REG, {0x380u, 0x1000u, 0x2u}, true);
	Append(bc, IT_DISPATCH_DIRECT, {1u, 1u, 1u, 1u}, true);
	auto rc = c.Forward(bc);
	const auto    pc = Decode(rc.ib);
	const Packet* uc = FindFirst(pc, IT_SET_UCONFIG_REG);
	Check(rc.ok && rc.unknown_ops.empty() && rc.stats.uconfig_skipped == 0 && Count(pc, IT_SET_UCONFIG_REG) >= 2 && uc != nullptr &&
	          uc->body == std::vector<uint32_t> {0x380u, 0x1000u},
	      "on MEC TA_CS_BC_BASE_ADDR goes, one register a packet");
	Check(ValidateNativeIb(rc.ib, &bad, NativeIbKind::Compute), "the IB passes the compute-ring check");
	std::vector<uint32_t> bg;
	Append(bg, IT_SET_UCONFIG_REG, {0x25Cu, 1u}, true);
	Append(bg, IT_DISPATCH_DIRECT, {1u, 1u, 1u, 1u}, true);
	auto rv = c.Forward(bg);
	Check(rv.ok && rv.stats.uconfig_skipped == 1 && rv.skipped_uconfig.count(0x25Cu) == 1, "GE_USER_VGPR1 stays dropped on MEC");
	Check(!ValidateNativeIb(std::vector<uint32_t> {0xc0017902u, 0x25Cu, 1u}, &bad, NativeIbKind::Compute),
	      "the compute-ring check takes no other UCONFIG write");
	static std::vector<uint32_t> pairs = {0x380u, 0x1000u, 0x381u, 0x2u};
	std::vector<uint32_t>        table;
	AppendIndirect(table, IT_SET_UCONFIG_REG_INDIRECT, pairs);
	Append(table, IT_DISPATCH_DIRECT, {1u, 1u, 1u, 1u}, true);
	auto rt = c.Forward(table);
	Check(rt.ok && rt.unknown_ops.empty() && rt.stats.uconfig_skipped == 0 && Count(Decode(rt.ib), IT_SET_UCONFIG_REG) >= 2,
	      "and from a register table too, as SET_UCONFIG_REG");
	std::vector<uint32_t> ge;
	Append(ge, IT_SET_UCONFIG_REG, {0x260u, 0x40u}, true);
	Append(ge, IT_DISPATCH_DIRECT, {1u, 1u, 1u, 1u}, true);
	auto rg = c.Forward(ge);
	Check(rg.ok && rg.unknown_ops.empty() && rg.stats.uconfig_skipped == 1 && rg.skipped_uconfig.count(0x260u) == 1,
	      "GE_PC_ALLOC on MEC is dropped as before, the ACB still forwards");
}

// IntegerAtomicOp, op by op: with KYTY_NATIVE_GPU_ATOMIC_OPS=1 exactly gfx10's integer TC_OPs, returning or not, without
// the float ones, COMMAND 0 or 2, or 1 on a returning compare-swap; libSceAgc's swap and AND (0x67, 0x75) whatever the
// switch.
void TestAtomicOpTable() {
	const uint64_t addr = 0x202000500ull;
	Pm4Forwarder  on;
	TestOracle     oo;
	on.SetNativeLabels(&oo, kTrackerVa);
	on.SetAudit(true); // the refusals' reasons
	on.SetAtomicOps(true);
	Pm4Forwarder off;
	TestOracle    of;
	off.SetNativeLabels(&of, kTrackerVa);
	for (uint32_t engine = 0; engine < 2; engine++) {
		for (uint32_t command = 0; command < 4; command++) {
			for (uint32_t tc_op = 0; tc_op < 0x80u; tc_op++) {
				const uint32_t control = tc_op | (command << 8u) | (engine << 30u);
				const uint32_t base    = tc_op & 0x1fu;
				const bool     agc     = tc_op == 0x67u || tc_op == 0x75u;
				const bool     integer = base == 0x07u || base == 0x08u || (base >= 0x0fu && base <= 0x19u);
				const bool     want    = agc || (integer && (command == 0u || command == 2u || (command == 1u && base == 0x08u && (tc_op & 0x40u) == 0)));
				std::vector<uint32_t> cb;
				Append(cb, IT_ATOMIC_MEM_T, {control, static_cast<uint32_t>(addr), static_cast<uint32_t>(addr >> 32u), 3u, 0u, 2u, 0u, 0u}, false);
				const auto r = on.Forward(cb);
				Check(r.ok == want && (want ? std::search(r.ib.begin(), r.ib.end(), cb.begin(), cb.end()) != r.ib.end()
				                            : RefusedFor(r, RefuseWhy::AtomicForm)),
				      "ATOMIC_MEM: exactly the integer ops pass with KYTY_NATIVE_GPU_ATOMIC_OPS=1");
				Check(off.Forward(cb).ok == agc, "ATOMIC_MEM: only libSceAgc's swap and AND pass without it");
			}
		}
	}
}

// MEM_SEMAPHORE (SetMemSemaphore) beyond TestMemSemaphoreAnd3A: signal and wait in libSceAgc's form are forwarded and
// their IBs pass both packet checks while 0x39 itself passes neither; any other select, a client code or a fourth dword
// refuse.
void TestMemSemaphoreForms() {
	alignas(8) static volatile uint64_t counter = 0; // a forwarded wait reads it on the CPU (already met?)
	const uint64_t                      addr    = reinterpret_cast<uint64_t>(&counter);
	auto sem = [&](uint32_t control, bool extra) {
		std::vector<uint32_t> cb;
		std::vector<uint32_t> body = {static_cast<uint32_t>(addr), static_cast<uint32_t>(addr >> 32u), control};
		if (extra) {
			body.push_back(0u);
		}
		Append(cb, IT_MEM_SEMAPHORE_T, body, false);
		return cb;
	};
	Pm4Forwarder t;
	TestOracle    o;
	t.SetNativeLabels(&o, kTrackerVa);
	t.SetAudit(true); // the refusals' reasons
	t.SetMemSemaphore(Pm4Forwarder::MemSemaphore::Forward);
	for (uint32_t control: {6u << 29u, (6u << 29u) | (1u << 20u) | (1u << 16u), 7u << 29u, (7u << 29u) | (1u << 16u)}) {
		const auto cb = sem(control, false);
		const auto r  = t.Forward(cb);
		Check(r.ok && Count(Decode(r.ib), IT_MEM_SEMAPHORE_T) == 0 && PassesBothChecks(r.ib, NativeIbKind::Gfx),
		      "MEM_SEMAPHORE signal and wait forwarded, the IB passes both packet checks");
		Check(!PassesBothChecks(cb, NativeIbKind::Gfx), "the packet as written passes neither");
	}
	for (const auto& cb: {sem(5u << 29u, false), sem(0u, false), sem((6u << 29u) | (1u << 24u), false), sem(7u << 29u, true)}) {
		const auto r = t.Forward(cb);
		Check(!r.ok && RefusedFor(r, RefuseWhy::SemaphoreForm), "MEM_SEMAPHORE in another form refused");
	}
}

// MEM_SEMAPHORE forwarded (SetMemSemaphore Forward, the backend's default): 0x39 never reaches the CP (the stock ME
// took the board down on it). A signal is our barrier and then a no-return 64-bit ATOMIC_MEM add (SIGNAL_TYPE 0) or swap
// (1) of 1, COMMAND 2 on the micro engine; a wait is a WAIT_REG_MEM_64 for != 0 through the guest-wait path, then an
// ATOMIC_MEM subtract of 1. On MEC or memory the GPU cannot write the atomics are the tracker's.
void TestMemSemaphoreForwarded() {
	using MemSemaphore = Pm4Forwarder::MemSemaphore;
	alignas(8) static volatile uint64_t counter = 0;
	const uint64_t                      addr    = reinterpret_cast<uint64_t>(&counter);
	constexpr uint32_t                  kPolicy = 3u << 25u; // BYPASS (MemSemaphorePolicy's default)
	constexpr uint32_t                  kAtomic = kPolicy | (2u << 8u);
	auto signal = [&](std::vector<uint32_t>& cb, bool write) {
		Append(cb, IT_MEM_SEMAPHORE_T, {static_cast<uint32_t>(addr), static_cast<uint32_t>(addr >> 32u), (6u << 29u) | (write ? 1u << 20u : 0u)}, false);
	};
	auto wait = [&](std::vector<uint32_t>& cb) {
		Append(cb, IT_MEM_SEMAPHORE_T, {static_cast<uint32_t>(addr), static_cast<uint32_t>(addr >> 32u), (7u << 29u) | (1u << 16u)}, false);
	};
	auto is_atomic = [&](const Packet& p, uint32_t tc_op) {
		return p.op == IT_ATOMIC_MEM_T && p.body == std::vector<uint32_t>({kAtomic | tc_op, static_cast<uint32_t>(addr), static_cast<uint32_t>(addr >> 32u), 1u,
		                                                                    0u, 0u, 0u, 0u});
	};
	auto is_wait = [&](const Packet& p, uint32_t engine) {
		return p.op == 0x93u && p.body == std::vector<uint32_t>({kPolicy | (engine << 8u) | (1u << 4u) | 4u, static_cast<uint32_t>(addr),
		                                                         static_cast<uint32_t>(addr >> 32u), 0u, 0u, 0xffffffffu, 0xffffffffu, 4u});
	};
	// The index of the first packet `pred` holds for, past `from`; pkts.size() if none.
	auto find = [](const std::vector<Packet>& pkts, size_t from, auto pred) {
		for (size_t i = from; i < pkts.size(); i++) {
			if (pred(pkts[i])) {
				return i;
			}
		}
		return pkts.size();
	};
	auto fence_release = [](const Packet& p) {
		return p.op == 0x49u && p.body.size() >= 4 && p.body[2] == static_cast<uint32_t>(kFenceVa) && p.body[3] == static_cast<uint32_t>(kFenceVa >> 32u);
	};
	auto fence_wait = [](const Packet& p) {
		return p.op == 0x3Cu && p.body.size() >= 3 && p.body[1] == static_cast<uint32_t>(kFenceVa) && p.body[2] == static_cast<uint32_t>(kFenceVa >> 32u);
	};
	auto no_semaphore = [](const Pm4ForwardResult& r) {
		return Count(Decode(r.ib), IT_MEM_SEMAPHORE_T) == 0 && std::find(r.ib.begin(), r.ib.end(), Pkt3(IT_MEM_SEMAPHORE_T, 3, false)) == r.ib.end();
	};
	auto forwarder = [&](TestOracle& o, bool compute) {
		auto t = std::make_unique<Pm4Forwarder>();
		t->SetNativeLabels(&o, kTrackerVa);
		t->SetFenceAddress(kFenceVa);
		t->SetAudit(true); // the refusals' reasons
		t->SetMemSemaphore(MemSemaphore::Forward);
		if (compute) {
			t->SetComputeQueue(true);
			t->SetComputeRing(true);
		}
		return t;
	};
	counter = 0;

	// The switch: a bare forwarder and Refuse refuse it, Forward does not pass 0x39 on.
	{
		std::vector<uint32_t> cb;
		signal(cb, false);
		Pm4Forwarder bare;
		TestOracle    ob;
		bare.SetNativeLabels(&ob, kTrackerVa);
		bare.SetAudit(true); // the refusals' reasons
		auto rb = bare.Forward(cb);
		Check(!rb.ok && rb.unknown_op == IT_MEM_SEMAPHORE_T && RefusedFor(rb, RefuseWhy::Unknown), "MEM_SEMAPHORE refused by a bare forwarder");
		bare.SetMemSemaphore(MemSemaphore::Refuse);
		Check(!bare.Forward(cb).ok, "MEM_SEMAPHORE refused with Refuse");
		bare.SetMemSemaphore(MemSemaphore::Forward);
		auto rt = bare.Forward(cb);
		Check(rt.ok && no_semaphore(rt), "Forward leaves no 0x39 in the IB");
		// Without native labels there is no tracker or label bookkeeping to build it on: refused as before.
		Pm4Forwarder plain;
		plain.SetAudit(true); // the refusals' reasons
		plain.SetMemSemaphore(MemSemaphore::Forward);
		auto rp = plain.Forward(cb);
		Check(!rp.ok && RefusedFor(rp, RefuseWhy::SemaphoreForm), "MEM_SEMAPHORE without native labels refused");
	}
	// Signals on the gfx ring: barrier, then ADD_64 (SIGNAL_TYPE 0) or SWAP_64 (1) of 1, no 0x39.
	for (const bool write: {false, true}) {
		TestOracle            o;
		auto                  t = forwarder(o, false);
		std::vector<uint32_t> cb;
		signal(cb, write);
		auto       r    = t->Forward(cb);
		const auto pkts = Decode(r.ib);
		const auto rel  = find(pkts, 0, fence_release);
		const auto fw   = find(pkts, rel, fence_wait);
		const auto at   = find(pkts, 0, [&](const Packet& p) { return is_atomic(p, write ? 0x67u : 0x6fu); });
		Check(r.ok && no_semaphore(r) && Count(pkts, IT_ATOMIC_MEM_T) == 1, "a signal is one ATOMIC_MEM, no 0x39");
		Check(rel < fw && fw < at && at < pkts.size(), "the signal's atomic follows our barrier (end of pipe, and the wait for it)");
		Check(!pkts[at].compute && (pkts[at].body[0] >> 30u) == 0u, "on the micro engine, the gfx header");
		Check(PassesBothChecks(r.ib, NativeIbKind::Gfx), "a forwarded signal passes both packet checks");
		Check(o.asked == 0, "a signal asks the oracle nothing");
		bool written = false;
		for (const auto& w: r.segments.back().writes) {
			written = written || (w.addr == addr && w.wide && w.gpu && w.nonzero);
		}
		Check(written, "the counter's write is recorded as the GPU's, not 0");
	}
	// A signal on MEC: our barrier on the compute ring, then the ADD_64 on MEC, BYPASS, plain header (probe atomicops and
	// mecplain on compute ring 1, 2.11), nothing for the tracker.
	{
		TestOracle            o;
		auto                  t = forwarder(o, true);
		std::vector<uint32_t> cb;
		signal(cb, false);
		auto       r    = t->Forward(cb);
		const auto pkts = Decode(r.ib);
		bool       cpu  = false;
		for (const auto& p: AllPoints(r)) {
			cpu = cpu || p.kind == TrackerPoint::Kind::Atomic;
		}
		const auto rel = find(pkts, 0, fence_release);
		const auto at  = find(pkts, 0, [&](const Packet& p) { return is_atomic(p, 0x6fu); });
		Check(r.ok && no_semaphore(r) && Count(pkts, IT_ATOMIC_MEM_T) == 1 && !cpu && r.stats.atomics_mec == 1, "a signal on MEC is MEC's ADD_64");
		Check(rel < at && at < pkts.size() && !pkts[at].compute, "after our barrier, the plain header");
		Check(PassesBothChecks(r.ib, NativeIbKind::Compute), "a forwarded signal passes both packet checks on MEC");
	}
	// Memory the GPU cannot write on the gfx ring: the tracker's atomics too.
	{
		TestOracle o;
		o.unwritable = addr;
		auto                  t = forwarder(o, false);
		std::vector<uint32_t> cb;
		signal(cb, true);
		auto r   = t->Forward(cb);
		bool cpu = false;
		for (const auto& p: AllPoints(r)) {
			cpu = cpu || (p.kind == TrackerPoint::Kind::Atomic && p.addr == addr && p.data[0] == (kAtomic | 0x67u));
		}
		Check(r.ok && no_semaphore(r) && Count(Decode(r.ib), IT_ATOMIC_MEM_T) == 0 && cpu, "a signal on unwritable memory is the tracker's SWAP_64");
	}
	// Signal then wait in one buffer: our signal is the latest write to the counter, so the wait runs on the GPU as the
	// guest-form WAIT_REG_MEM_64 for != 0 (PFP), then SUB_64; nothing held, the oracle not asked.
	{
		TestOracle o;
		o.plan = LabelOracle::Plan::Split; // would hold it, if asked
		auto t = forwarder(o, false);
		t->SetWaitsVerbatim(true);
		std::vector<uint32_t> cb;
		signal(cb, false);
		wait(cb);
		auto       r    = t->Forward(cb);
		const auto pkts = Decode(r.ib);
		const auto add  = find(pkts, 0, [&](const Packet& p) { return is_atomic(p, 0x6fu); });
		const auto w    = find(pkts, add, [&](const Packet& p) { return is_wait(p, 1u); });
		const auto sub  = find(pkts, w, [&](const Packet& p) { return is_atomic(p, 0x70u); });
		Check(r.ok && no_semaphore(r) && sub < pkts.size(), "signal, wait: ADD_64, the wait for != 0, SUB_64 in order");
		Check(r.segments.size() == 1 && o.asked == 0 && r.stats.waits_native == 1, "the wait on our own signal runs on the GPU");
		Check(PassesBothChecks(r.ib, NativeIbKind::Gfx), "signal and wait pass both packet checks");
		// Without SetWaitsVerbatim the wait is Kyty's form (EmitNativeWait): != is a proven function (probe waitforms),
		// so the same 64-bit PFP wait runs on the GPU, without the title's CACHE_POLICY.
		TestOracle o2;
		auto       t2 = forwarder(o2, false);
		auto       r2 = t2->Forward(cb);
		const auto p2 = Decode(r2.ib);
		const auto w2 = find(p2, 0, [&](const Packet& p) {
			return p.op == 0x93u && p.body == std::vector<uint32_t>({(1u << 8u) | (1u << 4u) | 4u, static_cast<uint32_t>(addr),
			                                                         static_cast<uint32_t>(addr >> 32u), 0u, 0u, 0xffffffffu, 0xffffffffu, 4u});
		});
		Check(r2.ok && no_semaphore(r2) && r2.segments.size() == 1 && r2.stats.waits_native == 1 && w2 < p2.size(),
		      "without guest-form waits the != wait runs on the GPU in Kyty's form, the title's function, width and engine");
		Check(Count(p2, 0x42u) == 0 && PassesBothChecks(r2.ib, NativeIbKind::Gfx), "with no PFP_SYNC_ME, and passes both packet checks");
		// A second wait: the subtract left the counter unknown, so it is held.
		std::vector<uint32_t> twice = cb;
		wait(twice);
		auto r3 = t->Forward(twice);
		Check(r3.ok && no_semaphore(r3) && r3.segments.size() == 2 && r3.segments[1].held, "a second wait after the subtract is held");
		Check(Count(Decode(r3.ib), IT_ATOMIC_MEM_T) == 3, "and its subtract still follows");
	}
	// A wait with no known writer: the oracle decides. Split holds it on the CPU (function NOT_EQUAL, 64-bit, ref 0) with
	// the subtract in the held piece; Met is our barrier, then the subtract; Native the guest-form wait.
	{
		TestOracle o;
		o.plan = LabelOracle::Plan::Split;
		auto                  t = forwarder(o, false);
		std::vector<uint32_t> cb;
		wait(cb);
		auto r = t->Forward(cb);
		Check(r.ok && no_semaphore(r) && o.asked == 1 && o.last.function == 4u && o.last.wide && o.last.ref == 0u && o.last.mask == ~0ull &&
		          o.last.addr == addr,
		      "the oracle is asked about != 0 on the 64-bit counter");
		// The empty piece before the wait is left out.
		Check(r.segments.back().held && r.segments.back().wait.function == 4u && r.segments.back().wait.wide, "held on the CPU");
		const std::vector<uint32_t> held(r.ib.begin() + r.segments.back().begin, r.ib.begin() + r.segments.back().end);
		const auto                  hp = Decode(held);
		Check(find(hp, 0, [&](const Packet& p) { return is_atomic(p, 0x70u); }) < hp.size(), "the subtract runs in the held piece");
		Check(PassesBothChecks(r.ib, NativeIbKind::Gfx), "a held wait passes both packet checks");

		TestOracle om;
		om.plan    = LabelOracle::Plan::Met;
		auto t2    = forwarder(om, false);
		auto r2    = t2->Forward(cb);
		auto p2    = Decode(r2.ib);
		auto fence = find(p2, 0, fence_release);
		Check(r2.ok && r2.segments.size() == 1 && fence < find(p2, fence, [&](const Packet& p) { return is_atomic(p, 0x70u); }) &&
		          find(p2, 0, [&](const Packet& p) { return is_atomic(p, 0x70u); }) < p2.size(),
		      "a wait memory already meets: our barrier, then the subtract");

		TestOracle on;
		on.plan = LabelOracle::Plan::Native;
		auto t3 = forwarder(on, false);
		t3->SetWaitsVerbatim(true);
		auto r3 = t3->Forward(cb);
		auto p3 = Decode(r3.ib);
		Check(r3.ok && r3.segments.size() == 1 && find(p3, 0, [&](const Packet& p) { return is_wait(p, 1u); }) < p3.size() &&
		          PassesBothChecks(r3.ib, NativeIbKind::Gfx),
		      "a wait the oracle sends to the GPU: the guest-form WAIT_REG_MEM_64");
	}
	// A wait on MEC the oracle sends to the GPU (a KFD queue): the guest form on the micro engine, then MEC's SUB_64.
	{
		TestOracle o;
		o.plan = LabelOracle::Plan::Native;
		auto                  t = forwarder(o, true);
		std::vector<uint32_t> cb;
		wait(cb);
		auto       r    = t->Forward(cb);
		const auto pkts = Decode(r.ib);
		bool       cpu  = false;
		for (const auto& p: AllPoints(r)) {
			cpu = cpu || p.kind == TrackerPoint::Kind::Atomic;
		}
		const auto w   = find(pkts, 0, [&](const Packet& p) { return is_wait(p, 0u); });
		const auto sub = find(pkts, w, [&](const Packet& p) { return is_atomic(p, 0x70u); });
		Check(r.ok && no_semaphore(r) && w < pkts.size() && sub < pkts.size() && Count(pkts, IT_ATOMIC_MEM_T) == 1 && !cpu,
		      "a wait on MEC: the guest-form wait, then MEC's SUB_64");
		Check(PassesBothChecks(r.ib, NativeIbKind::Compute), "a forwarded wait passes both packet checks on MEC");
	}
	// Forms libSceAgc does not write still refuse when forwarding.
	{
		TestOracle o;
		auto       t = forwarder(o, false);
		for (const uint32_t control: {5u << 29u, (6u << 29u) | (1u << 24u), (7u << 29u) | 1u}) {
			std::vector<uint32_t> cb;
			Append(cb, IT_MEM_SEMAPHORE_T, {static_cast<uint32_t>(addr), static_cast<uint32_t>(addr >> 32u), control}, false);
			auto r = t->Forward(cb);
			Check(!r.ok && RefusedFor(r, RefuseWhy::SemaphoreForm), "MEM_SEMAPHORE in another form refused when forwarding");
		}
	}
	// The strict packet check itself never gets 0x39 from a forwarding, and still refuses it on MEC.
	{
		using Libs::Graphics::NativeGpu::SetNativeIbValidation;
		using Libs::Graphics::NativeGpu::ValidateNativeIb;
		std::vector<uint32_t> raw;
		signal(raw, false);
		SetNativeIbValidation(true);
		Check(!ValidateNativeIb(raw, nullptr, NativeIbKind::Compute), "the strict check refuses 0x39 on MEC");
		SetNativeIbValidation(false);
	}
	Check(counter == 0, "forwarding never touches the counter");
}

} // namespace

// SetDirectSpans: the plan's segments run as IB2s from the title's memory between the cuts the
// forwarder walks; the copy takes the writes the plan kept, the waits and writes are the segment's, and a mismatch
// refuses the buffer.
void TestPassthroughSpans() {
	using Libs::Graphics::NativeGpu::DirectReg;
	using Libs::Graphics::NativeGpu::DirectRefusal;
	using Libs::Graphics::NativeGpu::DirectSpan;
	using Libs::Graphics::NativeGpu::DirectWait;
	using Libs::Graphics::NativeGpu::DirectWrite;
	alignas(8) static uint32_t label_words[2] = {}; // the forwarder reads a wait's label when it forwards the wait
	const uint64_t kLabel = reinterpret_cast<uint64_t>(label_words);
	// The title's buffer, in memory: the spans' dwords are never read but for a cut wait's packet.
	std::vector<uint32_t> dcb;
	Append(dcb, IT_SET_CONTEXT_REG, {0x10u, 5u}, false);
	Append(dcb, IT_SET_SH_REG, {0x0Cu, 7u}, false);
	Append(dcb, IT_NUM_INSTANCES, {2u}, false);
	const uint32_t write_dw = static_cast<uint32_t>(dcb.size());
	Append(dcb, IT_WRITE_DATA, {(5u << 8u) | (1u << 20u), static_cast<uint32_t>(kLabel), static_cast<uint32_t>(kLabel >> 32u), 1u}, false);
	const uint32_t wait_dw = static_cast<uint32_t>(dcb.size());
	Append(dcb, 0x3Cu, {0x13u, static_cast<uint32_t>(kLabel), static_cast<uint32_t>(kLabel >> 32u), 1u, 0xffffffffu, 4u}, false);
	Append(dcb, IT_DRAW_INDEX_AUTO, {3u, 0u}, false);
	const uint32_t seg1 = static_cast<uint32_t>(dcb.size());
	AppendGuestRelease(dcb, 0, 2, 0x202000400ull, 0, 0, 0x06000514u, 0x0800009cu); // a flip's interrupt: a cut
	const uint32_t cut = static_cast<uint32_t>(dcb.size());
	Append(dcb, IT_SET_CONTEXT_REG, {0x11u, 9u}, false);
	Append(dcb, IT_DRAW_INDEX_AUTO, {3u, 0u}, false);
	const uint32_t seg2 = static_cast<uint32_t>(dcb.size()) - cut;
	const uint64_t kVa  = reinterpret_cast<uint64_t>(dcb.data());
	// What the forwarder walks: the cut alone.
	const std::vector<uint32_t> stream(dcb.begin() + seg1, dcb.begin() + cut);
	WaitCond wc;
	wc.addr     = kLabel;
	wc.ref      = 1u;
	wc.mask     = 0xffffffffu;
	wc.function = 3u;
	const std::vector<DirectWait> waits = {{kVa + 4ull * wait_dw, 7u, true, false, wc}};
	// The plan's kept writes: PA_SC_SHADER_CONTROL, an SH register the heads SET, UCONFIG, NUM_INSTANCES.
	const std::vector<DirectReg> regs = {{0, 0x310u, 0x5u}, {1, 0x216u, 0xffu}, {2, 0x242u, 4u}, {3, 0u, 2u}, {0, 0x310u, 0x6u}};
	const std::vector<DirectSpan>  spans  = {{0u, seg1, kVa, 0u, 1u, 0u, 4u}, {static_cast<uint32_t>(stream.size()), seg2, kVa + 4ull * cut, 1u, 0u, 4u, 1u}};
	const std::vector<DirectWrite> writes = {{kLabel, kLabel + 4u, kVa + 4ull * write_dw}};
	auto has_ib2 = [](const std::vector<uint32_t>& ib, uint64_t va, uint32_t dwords) {
		for (size_t k = 0; k + 3 < ib.size(); k++) {
			if (ib[k] == 0xc0023f00u && ib[k + 1] == static_cast<uint32_t>(va) && ib[k + 2] == static_cast<uint32_t>(va >> 32u) &&
			    ib[k + 3] == (dwords | (1u << 23u) | (3u << 28u))) {
				return true;
			}
		}
		return false;
	};
	auto session = [&](Pm4Forwarder& t, TestOracle& o) {
		t.SetNativeLabels(&o, kTrackerVa);
		t.SetCpShadow(kTestShadowVa, CpShadowMode::Load);
		t.SetCpShadowWaitOff(true);
		t.SetDirectSession(true);
	};
	{
		// As the session runs it: CP shadowing in load mode, the head from S without UCONFIG.
		Pm4Forwarder t;
		TestOracle    o;
		session(t, o);
		t.SetDirectSpans(spans, writes, waits, regs);
		auto r = t.Forward(stream);
		Check(r.ok && r.direct_refused == DirectRefusal::None && r.stats.passthrough_spans == 3 && r.stats.passthrough_dw == seg1 + seg2 &&
		          r.stats.passthrough_waits == 1 && r.stats.passthrough_after_waits == 0,
		      "passthrough: both spans called, the first cut at its wait");
		Check(has_ib2(r.ib, kVa, wait_dw) && has_ib2(r.ib, kVa + 4ull * (wait_dw + 7u), seg1 - wait_dw - 7u) &&
		          has_ib2(r.ib, kVa + 4ull * cut, seg2),
		      "passthrough: IB2s with CACHE_POLICY 3 at the spans, around the wait");
		const auto pkts = Decode(r.ib);
		Check(!SetsReg(pkts, IT_SET_CONTEXT_REG, 0x10u) && !SetsReg(pkts, IT_SET_CONTEXT_REG, 0x11u) && Count(pkts, IT_DRAW_INDEX_AUTO) == 0 &&
		          Count(pkts, IT_WRITE_DATA) == 0,
		      "passthrough: the spans' packets are not copied");
		// The wait between the IB2s: as written, shadowing off around it, the tracker's store (the wake) before it.
		size_t wait_at = r.ib.size();
		for (size_t k = 0; k + 7 <= r.ib.size(); k++) {
			if (std::equal(dcb.begin() + wait_dw, dcb.begin() + wait_dw + 7, r.ib.begin() + static_cast<std::ptrdiff_t>(k))) {
				wait_at = k;
			}
		}
		Check(wait_at < r.ib.size() && r.ib[wait_at - 3] == 0xc0012800u && r.ib[wait_at - 2] == 0u && r.ib[wait_at - 1] == 0x80000000u &&
		          IsTrackerPacket(r.ib, static_cast<uint32_t>(wait_at - 3 - 3)),
		      "passthrough: the span's wait runs from the passthrough, wrapped, after the tracker's store");
		bool on_after = false;
		for (size_t k = wait_at + 7; k + 2 < r.ib.size() && !on_after; k++) {
			on_after = r.ib[k] == 0xc0012800u && r.ib[k + 1] == 0u && r.ib[k + 2] == 0x81010002u;
		}
		Check(on_after, "passthrough: shadowing on again after it, without UCONFIG");
		const Packet* acq = FindFirst(pkts, IT_ACQUIRE_MEM);
		Check(acq != nullptr && acq->body.size() == 7 && acq->body[1] == 0xffffffffu && acq->body[2] == 0x00ffffffu && acq->body[5] == 0xau,
		      "passthrough: a global ACQUIRE_MEM before the spans");
		uint32_t rel = 0;
		for (const auto& p: pkts) {
			rel += p.op == 0x49u && ((p.body[1] >> 24u) & 7u) == 0u ? 1u : 0u;
		}
		Check(rel >= 1, "passthrough: the interrupt between the spans is forwarded (the tracker's release)");
		bool irq = false, wake = false, wait = false;
		for (const auto& seg: r.segments) {
			for (const auto& p: seg.points) {
				irq  = irq || (p.kind == TrackerPoint::Kind::Interrupt && p.ctx == 0x0800009cu);
				wake = wake || (p.kind == TrackerPoint::Kind::Wake && p.addr == kLabel);
			}
			for (const auto& w: seg.gpu_waits) {
				wait = wait || (w.addr == kLabel && w.ref == 1u && w.function == 3u && w.point < 0);
			}
		}
		Check(irq && wake && wait, "passthrough: the flip's interrupt point, a wake for the span's label write, the span's wait for a stop");
		SetCpShadowValidation(kTestShadowVa);
		Check(ValidateNativeIb(r.ib, nullptr, NativeIbKind::Gfx), "passthrough: the IB passes the gfx packet check");
		SetCpShadowValidation(0);
		// The copy took the kept writes: the next buffer's head SETs them.
		std::vector<uint32_t> draw;
		Append(draw, IT_DRAW_INDEX_AUTO, {3u, 0u}, false);
		const auto next = Decode(t.Forward(draw).ib);
		bool prim = false, inst = true, shader_control = false, mgmt = false;
		for (const auto& p: next) {
			prim           = prim || ((p.op == IT_SET_UCONFIG_REG_INDEX || p.op == IT_SET_UCONFIG_REG) && p.body.size() >= 2 &&
			                (p.body[0] & 0xffffu) == 0x242u && p.body[1] == 4u);
			inst           = inst && (p.op != IT_NUM_INSTANCES || p.body[0] == 2u);
			shader_control = shader_control || (p.op == IT_SET_CONTEXT_REG && p.body.size() >= 2 && p.body[0] == 0x310u && (p.body[1] & ~4u) == (6u & ~4u));
			mgmt           = mgmt || (p.op == IT_SET_SH_REG && p.body.size() >= 2 && p.body[0] == 0x216u && p.body[1] == 0xffu);
		}
		Check(prim && inst && shader_control && mgmt, "passthrough: the kept writes of the spans reach the copy and the next head");
		auto again = t.Forward(stream);
		Check(again.ok && again.stats.passthrough_spans == 0, "passthrough: SetDirectSpans is for one buffer");
	}
	{
		// Writes in another order than the packets, one of them a block: each span takes its own, the block is one write
		// with one wake at its first dword, a longer write that is no WRITE_DATA has none.
		const std::vector<DirectWrite> blocks = {{0x202000800ull, 0x202000840ull, kVa + 4ull * cut, true},
		                                         {0x202001000ull, 0x202002000ull, kVa + 4ull * cut},
		                                         {kLabel, kLabel + 4u, kVa + 4ull * write_dw},
		                                         {0x202000600ull, 0x202000604ull, kVa + 4ull * seg1}};
		Pm4Forwarder t;
		TestOracle    o;
		session(t, o);
		t.SetDirectSpans(spans, blocks, waits, regs);
		const auto r = t.Forward(stream);
		std::vector<uint64_t> wakes;
		uint32_t              block_dw = 0;
		for (const auto& seg: r.segments) {
			for (const auto& p: seg.points) {
				if (p.kind == TrackerPoint::Kind::Wake && p.addr != 0x202000400ull) {
					wakes.push_back(p.addr);
				}
			}
			for (const auto& w: seg.writes) {
				block_dw += w.addr == 0x202000800ull ? w.span_dw : 0u;
			}
		}
		Check(r.ok && wakes == std::vector<uint64_t> {kLabel, 0x202000800ull} && block_dw == 16u && r.stats.passthrough_writes == 2,
		      "passthrough: a block of data is one write and one wake, whatever the writes' order");
	}
	{
		// A wait another ring's work releases: PFP_SYNC_ME, the guard, a quiet point right after it.
		Pm4Forwarder t;
		TestOracle    o;
		session(t, o);
		t.SetExitGuard(0x400000fff808ull, 0, 0x400000ffffe0ull);
		std::vector<DirectWait> after = waits;
		after[0].after                = true;
		t.SetDirectSpans(spans, writes, after, regs);
		const auto r = t.Forward(stream);
		bool point = false;
		for (const auto& seg: r.segments) {
			for (const auto& w: seg.gpu_waits) {
				point = point || (w.point >= 0 && static_cast<size_t>(w.point) < seg.points.size() &&
				                  seg.points[static_cast<size_t>(w.point)].kind == TrackerPoint::Kind::Passed);
			}
		}
		Check(r.ok && r.stats.passthrough_after_waits == 1 && point, "passthrough: another ring's wait gets its quiet point");
	}
	{
		// A wait on the span's own work stays inside the IB2.
		Pm4Forwarder t;
		TestOracle    o;
		session(t, o);
		std::vector<DirectWait> in = waits;
		in[0].cut                  = false;
		t.SetDirectSpans(spans, writes, in, regs);
		const auto r = t.Forward(stream);
		Check(r.ok && r.stats.passthrough_spans == 2 && r.stats.passthrough_waits == 0 && r.stats.passthrough_waits_inline == 1 && has_ib2(r.ib, kVa, seg1),
		      "passthrough: an inline wait leaves its span whole");
	}
	{
		// A gate: a wait on a word the CPU writes, put in the stream as written, between two spans. The forwarder holds
		// the rest on the CPU (Pm4Segment::held); the spans before it write GL2 back, the next span's call has GL2
		// invalidated before it, and the held segment records that span with its hash.
		alignas(8) static uint32_t gate_word[2] = {};
		const uint64_t             kGate        = reinterpret_cast<uint64_t>(gate_word);
		std::vector<uint32_t>      gated(stream);
		const uint32_t             gate_at = static_cast<uint32_t>(gated.size());
		Append(gated, 0x3Cu, {0x13u, static_cast<uint32_t>(kGate), static_cast<uint32_t>(kGate >> 32u), 1u, 0xffffffffu, 4u}, false);
		const std::vector<DirectSpan> gspans = {{0u, seg1, kVa, 0u, 1u, 0u, 4u},
		                                        {static_cast<uint32_t>(gated.size()), seg2, kVa + 4ull * cut, 1u, 0u, 4u, 1u}};
		Pm4Forwarder t;
		TestOracle    o;
		session(t, o);
		t.SetDirectSpans(gspans, writes, waits, regs);
		const auto r = t.Forward(gated);
		const Pm4Segment* held = nullptr;
		for (const auto& seg: r.segments) {
			held = seg.held ? &seg : held;
		}
		Check(r.ok && r.stats.passthrough_gates == 1 && r.stats.passthrough_gate_spans == 1 && held != nullptr && held->wait.addr == kGate &&
		          held->span_checks.size() == 1 && held->span_checks[0].va == kVa + 4ull * cut && held->span_checks[0].dw == seg2 &&
		          held->span_checks[0].hash == Libs::Graphics::NativeGpu::SpanHash(dcb.data() + cut, seg2),
		      "gate: the rest held on the CPU, its span checked again when the gate opens");
		const auto pkts = Decode(r.ib);
		size_t wb = pkts.size(), inv = pkts.size(), ib2 = pkts.size();
		for (size_t k = 0; k < pkts.size(); k++) {
			if (pkts[k].op == IT_ACQUIRE_MEM && pkts[k].body.size() == 7 && pkts[k].body[6] == ((1u << 4u) | (1u << 15u))) {
				wb = k;
			}
			if (pkts[k].op == IT_ACQUIRE_MEM && pkts[k].body.size() == 7 && wb < k && (pkts[k].body[6] & (1u << 14u)) != 0 && inv == pkts.size()) {
				inv = k;
			}
			if (pkts[k].op == 0x3Fu && pkts[k].body[0] == static_cast<uint32_t>(kVa + 4ull * cut)) {
				ib2 = k;
			}
		}
		Check(wb < inv && inv < ib2 && ib2 < pkts.size(), "gate: GL2 written back before it, invalidated after it, before the span");
		(void)gate_at;
	}
	auto refused = [&](std::vector<DirectSpan> sp, std::vector<DirectWrite> wr, std::vector<DirectWait> wt, std::vector<DirectReg> rg,
	                   DirectRefusal want, uint64_t unwritable, const char* what, bool display = false) {
		Pm4Forwarder t;
		TestOracle    o;
		o.unwritable = unwritable;
		t.SetNativeLabels(&o, kTrackerVa);
		Start(t, {{0x10u, 1u}}, {}, {});
		if (display) {
			t.AddDisplayRange(0x200000000ull, 0x2000000ull);
		}
		t.SetDirectSpans(std::move(sp), std::move(wr), std::move(wt), std::move(rg));
		auto r = t.Forward(stream);
		Check(!r.ok && r.direct_refused == want, what);
		// The refused walk changed nothing: the same buffer without spans forwards as without the passthrough.
		Pm4Forwarder u;
		TestOracle    o2;
		o2.unwritable = unwritable;
		u.SetNativeLabels(&o2, kTrackerVa);
		Start(u, {{0x10u, 1u}}, {}, {});
		if (display) {
			u.AddDisplayRange(0x200000000ull, 0x2000000ull);
		}
		Check(t.Forward(stream).ib == u.Forward(stream).ib, "a refused buffer leaves the forwarder as it was");
	};
	refused({{0u, 0u, kVa}}, {}, {}, {}, DirectRefusal::Span, 0, "an empty span");
	refused({{0u, seg1, kVa}, {static_cast<uint32_t>(stream.size()) + 1u, seg2, kVa + 4ull * cut}}, {}, {}, {}, DirectRefusal::Span, 0,
	        "a span past the stream");
	refused({{0u, seg1, kVa, 0u, 1u}}, {}, {{kVa + 4ull * cut, 7u, true, false, wc}}, {}, DirectRefusal::Span, 0, "a wait outside its span");
	refused(spans, writes, waits, regs, DirectRefusal::Unwritable, kLabel, "a span writing a label the GPU cannot write");
	// CB_COLOR0_BASE in the display range, INFO with DCC_ENABLE.
	refused({{0u, seg1, kVa, 0u, 0u, 0u, 2u}}, {}, {}, {{0, 0x318u, 0x2000000u}, {0, 0x31Cu, 0x10008824u}}, DirectRefusal::DisplayDcc, 0,
	        "a span binding a video-out buffer with DCC", true);
}

// Packets the scan cuts because the CP must not get them, between two spans of a direct session: the passthrough's own forms.
void TestPassthroughRewrites() {
	using Libs::Graphics::NativeGpu::DirectRefusal;
	using Libs::Graphics::NativeGpu::DirectSpan;
	alignas(8) static uint32_t counter[2] = {};
	const uint64_t             kCounter   = reinterpret_cast<uint64_t>(counter);
	std::vector<uint32_t>      dcb;
	Append(dcb, IT_DRAW_INDEX_AUTO, {3u, 0u}, false);
	const uint64_t        kVa = reinterpret_cast<uint64_t>(dcb.data());
	const auto            lo = static_cast<uint32_t>(kCounter), hi = static_cast<uint32_t>(kCounter >> 32u);
	std::vector<uint32_t> stream;
	Append(stream, 0x39u, {lo, hi, 6u << 29u}, false);
	Append(stream, 0x39u, {lo, hi, 7u << 29u}, false);
	Append(stream, 0x3Au, {2u, 0x1000u, 0u, 3u, 0x2000u, 0u, 3u, 0xa0u}, false);
	AppendGuestRelease(stream, 0, 0, 0, 0, 0, 0x0000062fu, 0u); // an end-of-shader event without data
	Append(stream, IT_WRITE_DATA, {0u, 0xc0a2u, 0u, 1u}, false);
	Append(stream, IT_WRITE_DATA, {0u, 0xa010u, 0u, 9u}, false);
	const std::vector<DirectSpan> spans = {{0u, 3u, kVa, 0u, 0u, 0u, 0u}, {static_cast<uint32_t>(stream.size()), 3u, kVa, 0u, 0u, 0u, 0u}};
	Pm4Forwarder                 t;
	TestOracle                    o;
	t.SetNativeLabels(&o, kTrackerVa);
	t.SetCpShadow(kTestShadowVa, CpShadowMode::Load);
	t.SetCpShadowWaitOff(true);
	t.SetDirectSession(true);
	t.SetMemSemaphore(Pm4Forwarder::MemSemaphore::Forward);
	t.SetAtomicOps(true);
	t.SetDirectSpans(spans, {}, {}, {});
	const auto r = t.Forward(stream);
	Check(r.ok && r.direct_refused == DirectRefusal::None && r.stats.passthrough_spans == 2, "passthrough rewrites: the buffer runs");
	// Between the two calls: the signal's add, the wait, its subtract, the draw, the context register; none of the packets.
	std::vector<uint32_t> ops;
	uint32_t              calls = 0;
	for (const auto& p: Decode(r.ib)) {
		calls += p.op == 0x3Fu && p.body.size() == 3 && p.body[0] == static_cast<uint32_t>(kVa) ? 1u : 0u;
		if (calls == 1 && (p.op == 0x1Eu || p.op == IT_DRAW_INDEX_2 || (p.op == 0x93u && p.body[1] == lo) ||
		                   (p.op == IT_SET_CONTEXT_REG && p.body[0] == 0x10u))) {
			ops.push_back(p.op);
		}
		Check(p.op != 0x39u && p.op != 0x3Au && !(p.op == IT_SET_UCONFIG_REG && p.body[0] == 0xa2u), "passthrough rewrites: never as written");
		Check(p.op != 0x49u || ((p.body[0] >> 8u) & 0xfu) != 6u || (p.body[1] >> 29u) == 1u, "passthrough rewrites: index 6 with data only");
	}
	Check(calls == 2 && ops == std::vector<uint32_t> {0x1Eu, 0x93u, 0x1Eu, IT_DRAW_INDEX_2, IT_SET_CONTEXT_REG},
	      "passthrough rewrites: in their place between the spans");
	SetCpShadowValidation(kTestShadowVa);
	Check(ValidateNativeIb(r.ib, nullptr, NativeIbKind::Gfx), "passthrough rewrites: the packet check takes the IB");
	SetCpShadowValidation(0);
}

// A COND_EXEC's range the passthrough has a copy of ends before the span behind it: the CP runs that span whatever the flag.
void TestPassthroughCondEnd() {
	using Libs::Graphics::NativeGpu::DirectSpan;
	static uint32_t flag = 0;
	const uint64_t  fa   = reinterpret_cast<uint64_t>(&flag);
	std::vector<uint32_t> behind;
	Append(behind, IT_DRAW_INDEX_AUTO, {3u, 2u}, false);
	const uint64_t        va = reinterpret_cast<uint64_t>(behind.data());
	std::vector<uint32_t> stream;
	Append(stream, IT_COND_EXEC_T, {static_cast<uint32_t>(fa), static_cast<uint32_t>(fa >> 32u), 0u, 3u}, false);
	Append(stream, IT_DRAW_INDEX_AUTO, {6u, 2u}, false);
	const uint32_t range_end = static_cast<uint32_t>(stream.size());
	for (const bool last: {true, false}) {
		if (!last) {
			Append(stream, IT_DRAW_INDEX_AUTO, {9u, 2u}, false);
		}
		Pm4Forwarder t;
		TestOracle    o;
		t.SetNativeLabels(&o, kTrackerVa);
		t.SetCpShadow(kTestShadowVa, CpShadowMode::Load);
		t.SetDirectSession(true);
		t.SetCondExec(true);
		t.SetDirectSpans({{range_end, 3u, va}}, {}, {}, {});
		const auto r  = t.Forward(stream);
		size_t     at = 0;
		for (size_t i = 0; i + 5 <= r.ib.size(); i++) {
			at = r.ib[i] == Pkt3(IT_COND_EXEC_T, 4, false) && r.ib[i + 1] == static_cast<uint32_t>(fa) ? i : at;
		}
		const size_t end = at + 5u + (at != 0 ? r.ib[at + 4] : 0u);
		Check(r.ok && at != 0 && end + 1 < r.ib.size() && r.ib[at + 4] >= 3u && r.ib[end] == 0xc0023f00u && r.ib[end + 1] == static_cast<uint32_t>(va),
		      last ? "a range at the stream's end: the span after it is outside" : "a range, then a span: the span is outside");
	}
}

// A COND_EXEC in the passthrough over spans, waits and other ranges (the plan's CondBegin and CondEnd): the CP reads its flag once
// and runs all of it or none of it, and what comes behind the range always. Run with each flag set and clear.
void TestPassthroughCondRange() {
	using Libs::Graphics::NativeGpu::DirectReg;
	using Libs::Graphics::NativeGpu::DirectRefusal;
	using Libs::Graphics::NativeGpu::DirectSpan;
	using Libs::Graphics::NativeGpu::DirectWait;
	alignas(8) static uint32_t words[4] = {}; // the waits' labels
	constexpr uint64_t         kFlag    = 0x101bdcff0cull;
	static uint32_t            flag     = 0;
	const uint64_t             label    = reinterpret_cast<uint64_t>(words);
	auto sh = [](uint32_t reg, uint32_t v) { return std::vector<uint32_t> {Pkt3(IT_SET_SH_REG, 2, false), reg, v}; };
	// The title's: [0x0C = 1] COND { [0x0D = 2, wait, 0x0E = 3] COND { [0x0F = 4] } } [0x10 = 5].
	const auto before = sh(0x0Cu, 1u), inner = sh(0x0Fu, 4u), behind = sh(0x10u, 5u);
	auto       in     = sh(0x0Du, 2u);
	const uint32_t wait_dw = static_cast<uint32_t>(in.size());
	Append(in, 0x3Cu, {0x13u, static_cast<uint32_t>(label), static_cast<uint32_t>(label >> 32u), 1u, 0xffffffffu, 4u}, false);
	const auto after_wait = sh(0x0Eu, 3u);
	in.insert(in.end(), after_wait.begin(), after_wait.end());
	const auto va = [](const std::vector<uint32_t>& v) { return reinterpret_cast<uint64_t>(v.data()); };
	// What the passthrough's stream has for it.
	auto stream_of = [&](uint32_t gate_dw) {
		std::vector<uint32_t> s;
		if (gate_dw != 0) {
			Append(s, 0x3Cu, {0x13u, static_cast<uint32_t>(label + 8), static_cast<uint32_t>(label >> 32u), 1u, 0xffffffffu, 4u}, false);
		}
		Append(s, IT_COND_EXEC_T, {static_cast<uint32_t>(kFlag), static_cast<uint32_t>(kFlag >> 32u), 0u, 7u}, false);
		Append(s, IT_COND_EXEC_T, {static_cast<uint32_t>(kFlag), static_cast<uint32_t>(kFlag >> 32u), 0u, 1u}, false);
		s.push_back(0xffff1000u);
		s.push_back(0xffff1000u);
		return s;
	};
	auto spans_of = [&](uint32_t g) {
		return std::vector<DirectSpan> {{0u, 3u, va(before), 0u, 0u, 0u, 1u},
		                                {g + 5u, static_cast<uint32_t>(in.size()), va(in), 0u, 1u, 1u, 2u},
		                                {g + 10u, 3u, va(inner), 1u, 0u, 3u, 1u},
		                                {g + 12u, 3u, va(behind), 1u, 0u, 4u, 1u}};
	};
	WaitCond wc;
	wc.addr     = label;
	wc.ref      = 1u;
	wc.mask     = 0xffffffffu;
	wc.function = 3u;
	const std::vector<DirectWait> waits = {{va(in) + 4ull * wait_dw, 7u, true, true, wc}};
	const std::vector<DirectReg>  regs  = {{1, 0x0Cu, 1u}, {1, 0x0Du, 2u}, {1, 0x0Eu, 3u}, {1, 0x0Fu, 4u}, {1, 0x10u, 5u}};
	auto session = [&](Pm4Forwarder& t, TestOracle& o) {
		t.SetNativeLabels(&o, kTrackerVa);
		t.SetFenceAddress(kFenceVa);
		t.SetCpShadow(kTestShadowVa, CpShadowMode::Load);
		t.SetCpShadowWaitOff(true);
		t.SetDirectSession(true);
		t.SetCondExec(true);
		Start(t, {}, {{0x0Cu, 0u}, {0x0Du, 0u}, {0x0Eu, 0u}, {0x0Fu, 0u}, {0x10u, 0u}}, {});
	};
	for (const uint32_t set: {0u, 1u}) {
		Pm4Forwarder t;
		TestOracle    o;
		session(t, o);
		ToyCp cp;
		cp.Seed(t);
		cp.waits_unshadowed = true;
		cp.flag_va          = kFlag;
		cp.flag             = &flag;
		flag                = set;
		t.SetDirectSpans(spans_of(0), {}, waits, regs);
		const auto r = t.Forward(stream_of(0));
		Check(r.ok && r.direct_refused == DirectRefusal::None && r.stats.cond_execs == 2 && r.stats.passthrough_spans == 5 && r.stats.passthrough_after_waits == 1,
		      "spans, a wait and a range in a COND_EXEC's range");
		SetCpShadowValidation(kTestShadowVa);
		Check(PassesBothChecks(r.ib, NativeIbKind::Gfx), "the range passes both packet checks");
		SetCpShadowValidation(0);
		cp.Job(AsJob(r.ib));
		Check(cp.sh[0x0C] == 1u && cp.sh[0x10] == 5u, "what is before and behind the range runs whatever the flag");
		Check(cp.sh[0x0D] == 2u * set && cp.sh[0x0E] == 3u * set && cp.sh[0x0F] == 4u * set, "the range runs whole or not at all");
		Check(cp.waits == set, "its wait too");
		// The next job, behind another process's: the GPU's values.
		std::vector<uint32_t> next;
		Append(next, IT_DRAW_INDEX_AUTO, {3u, 2u}, false);
		const auto rn = t.Forward(next);
		cp.Foreign();
		cp.Job(AsJob(rn.ib));
		Check(rn.ok && cp.sh[0x0C] == 1u && cp.sh[0x10] == 5u && cp.sh[0x0D] == 2u * set && cp.sh[0x0E] == 3u * set && cp.sh[0x0F] == 4u * set,
		      "and after the next head");
	}
	{
		// Behind a gate: GL2 is invalidated before the range, not in it.
		Pm4Forwarder t;
		TestOracle    o;
		session(t, o);
		const auto stream = stream_of(7);
		t.SetDirectSpans(spans_of(7), {}, waits, regs);
		const auto r    = t.Forward(stream);
		const auto pkts = Decode(r.ib);
		size_t     cond = pkts.size(), inv = pkts.size();
		for (size_t k = 0; k < pkts.size(); k++) {
			if (pkts[k].op == IT_COND_EXEC_T && pkts[k].body[0] == static_cast<uint32_t>(kFlag) && cond == pkts.size()) {
				cond = k;
			}
			if (pkts[k].op == IT_ACQUIRE_MEM && (pkts[k].body[6] & (1u << 14u)) != 0) {
				inv = k;
			}
		}
		Check(r.ok && r.segments.size() == 2 && r.segments[1].held && cond < pkts.size() && inv < cond, "a gate, then a range: GL2 invalidated before it");
	}
	{
		// A range that ends past the one it begins in, and a wait that holds the rest on the CPU inside one: no layout.
		Pm4Forwarder t;
		TestOracle    o;
		session(t, o);
		auto past = stream_of(0);
		past[9]   = 2u;
		past[4]   = 6u;
		Check(!t.Forward(past).ok, "a range past the end of the one it begins in refuses");
		std::vector<uint32_t> held;
		Append(held, IT_COND_EXEC_T, {static_cast<uint32_t>(kFlag), static_cast<uint32_t>(kFlag >> 32u), 0u, 7u}, false);
		Append(held, 0x3Cu, {0x13u, static_cast<uint32_t>(label + 8), static_cast<uint32_t>(label >> 32u), 1u, 0xffffffffu, 4u}, false);
		Check(!t.Forward(held).ok, "a hold inside a range refuses");
		o.plan = LabelOracle::Plan::Native;
		Check(t.Forward(held).ok, "the same wait on the GPU runs in it");
	}
}

// SetDirectSession: the head without UCONFIG (enables 0x81010002, no LOAD_UCONFIG, UCONFIG SET from the copy) and full
// LOAD lists; the packet check takes its enables; without it the head is as before.
// A compute buffer as written on a KFD queue (SetRingIbSpans): each span a guest IB stand-in the submitter makes an IB of
// the queue's ring, a wait on another ring's work cut between two of them and run from the passthrough, no packet of the spans
// copied or walked, no exit guards, and the spans' SH writes in the copy.
void TestAcbRingIbSpans() {
	using Libs::Graphics::NativeGpu::AcbAsWrittenWhy;
	using Libs::Graphics::NativeGpu::DirectReg;
	using Libs::Graphics::NativeGpu::DirectRefusal;
	using Libs::Graphics::NativeGpu::DirectSpan;
	using Libs::Graphics::NativeGpu::DirectWait;
	using Libs::Graphics::NativeGpu::DirectWrite;
	using Libs::Graphics::NativeGpu::GuestIbAt;
	alignas(8) static uint32_t label_words[2] = {};
	const uint64_t             kLabel        = reinterpret_cast<uint64_t>(label_words);
	std::vector<uint32_t>      acb;
	Append(acb, IT_SET_SH_REG, {0x240u, 7u}, false);
	Append(acb, IT_DISPATCH_DIRECT, {1u, 1u, 1u, 1u}, false);
	const uint32_t wait_dw = static_cast<uint32_t>(acb.size());
	Append(acb, 0x3Cu, {0x13u, static_cast<uint32_t>(kLabel), static_cast<uint32_t>(kLabel >> 32u), 1u, 0xffffffffu, 4u}, false);
	Append(acb, IT_DISPATCH_DIRECT, {2u, 1u, 1u, 1u}, false);
	const uint32_t write_dw = static_cast<uint32_t>(acb.size());
	Append(acb, IT_WRITE_DATA, {(5u << 8u) | (1u << 20u), static_cast<uint32_t>(kLabel), static_cast<uint32_t>(kLabel >> 32u), 2u}, false);
	const uint64_t kVa = reinterpret_cast<uint64_t>(acb.data());
	uint32_t       bad = 0;
	Check(AcbAsWrittenWhy(acb, &bad) == nullptr, "acb as written: SET_SH_REG, dispatches, a wait and a label write run on MEC");
	{
		std::vector<uint32_t> irq = acb;
		AppendGuestRelease(irq, 0, 1, 0, 0, 1, 0x06000514u, 0xau);
		Check(AcbAsWrittenWhy(irq, &bad) != nullptr && bad == acb.size(), "acb as written: not with a release that raises an interrupt");
		std::vector<uint32_t> ib = acb;
		Append(ib, 0x3Fu, {0x1000u, 0u, 8u | (1u << 23u)}, false);
		Check(AcbAsWrittenWhy(ib, &bad) != nullptr, "acb as written: not with an IB (MEC runs none from a user queue's IB)");
		std::vector<uint32_t> marker = acb;
		marker.push_back(0xc0001000u | (1u << 2u));
		marker.push_back(0u);
		Check(AcbAsWrittenWhy(marker, &bad) != nullptr, "acb as written: not with a marker NOP");
	}
	WaitCond wc;
	wc.addr     = kLabel;
	wc.ref      = 1u;
	wc.mask     = 0xffffffffu;
	wc.function = 3u;
	const std::vector<DirectWait>  waits  = {{kVa + 4ull * wait_dw, 7u, true, true, wc}};
	const std::vector<DirectReg>   regs   = {{1, 0x240u, 7u}};
	const std::vector<DirectSpan>  spans  = {{0u, static_cast<uint32_t>(acb.size()), kVa, 0u, 1u, 0u, 1u}};
	const std::vector<DirectWrite> writes = {{kLabel, kLabel + 4u, kVa + 4ull * write_dw}};
	TestOracle    o;
	Pm4Forwarder t;
	t.SetNativeLabels(&o, kTrackerVa);
	t.SetComputeQueue(true);
	t.SetComputeRing(true);
	t.SetExitGuard(0, 0x400000fff80cull, 0);
	t.SetDirectSpans(spans, writes, waits, regs);
	t.SetRingIbSpans(true);
	const std::vector<uint32_t> none;
	const auto                  r = t.Forward(none);
	std::vector<std::pair<uint64_t, uint32_t>> guest;
	uint32_t ib_packets = 0, cond = 0;
	for (const auto& p: Decode(r.ib)) {
		ib_packets += p.op == 0x3Fu ? 1u : 0u;
		cond += p.op == 0x22u ? 1u : 0u;
	}
	for (size_t k = 0; k < r.ib.size(); k++) {
		uint64_t va  = 0;
		uint32_t len = 0;
		if (GuestIbAt(r.ib, k, &va, &len)) {
			guest.emplace_back(va, len);
		}
	}
	Check(r.ok && r.direct_refused == DirectRefusal::None && r.stats.passthrough_spans == 2 && r.stats.passthrough_dw == acb.size() &&
	          r.stats.passthrough_waits == 1 && r.stats.passthrough_after_waits == 1,
	      "acb spans: the buffer in two stretches around its wait");
	Check(guest.size() == 2 && guest[0] == std::make_pair(kVa, wait_dw) &&
	          guest[1] == std::make_pair(kVa + 4ull * (wait_dw + 7u), static_cast<uint32_t>(acb.size()) - wait_dw - 7u),
	      "acb spans: guest IB stand-ins at the stretches");
	Check(ib_packets == 0 && cond == 0, "acb spans: no INDIRECT_BUFFER and no exit guard in the queue's IB");
	Check(std::search(r.ib.begin(), r.ib.end(), acb.begin() + wait_dw, acb.begin() + wait_dw + 7) != r.ib.end() &&
	          Count(Decode(r.ib), IT_DISPATCH_DIRECT) == 0,
	      "acb spans: the wait runs from the passthrough as written, the dispatches stay in guest memory");
	bool wake = false, passed = false;
	for (const auto& seg: r.segments) {
		for (const auto& p: seg.points) {
			wake   = wake || (p.kind == TrackerPoint::Kind::Wake && p.addr == kLabel);
			passed = passed || p.kind == TrackerPoint::Kind::Passed;
		}
	}
	Check(wake && passed, "acb spans: a wake for the label write, a quiet point after the other ring's wait");
	Check(ValidateNativeIb(r.ib, nullptr, NativeIbKind::Compute), "acb spans: the compute packet check takes the IB");
	std::vector<uint32_t> next;
	Append(next, IT_DISPATCH_DIRECT, {1u, 1u, 1u, 1u}, false);
	bool user = false;
	for (const auto& p: Decode(t.Forward(next).ib)) {
		user = user || (p.op == IT_SET_SH_REG && p.body.size() >= 2 && p.body[0] == 0x240u && p.body[1] == 7u);
	}
	Check(user, "acb spans: the next buffer's preamble sets what the spans wrote");
	// Not on a compute ring without it: the spans are dropped and the buffer forwarded as it is.
	Pm4Forwarder plain;
	plain.SetNativeLabels(&o, kTrackerVa);
	plain.SetComputeQueue(true);
	plain.SetComputeRing(true);
	plain.SetDirectSpans(spans, writes, waits, regs);
	Check(plain.Forward(acb).stats.passthrough_spans == 0, "acb spans: only with SetRingIbSpans");
}

// A direct session's flip of a copied video-out buffer: the pass in the passthrough, its DCC learned from the spans' kept color
// target writes, run with shadowing off and the compute registers LOADed back from S after it.
void TestPassthroughDisplayCopy() {
	using Libs::Graphics::NativeGpu::DirectReg;
	using Libs::Graphics::NativeGpu::DirectRefusal;
	using Libs::Graphics::NativeGpu::DirectSpan;
	using Libs::Graphics::NativeGpu::DirectWait;
	using Libs::Graphics::NativeGpu::DirectWrite;
	constexpr uint64_t kCode   = 0x400003fed000ull;
	constexpr uint64_t kTable  = 0x400003fed100ull;
	constexpr uint64_t kLabel  = 0x7000001000ull;
	constexpr uint64_t kSource = 0x2100800000ull;
	constexpr uint64_t kDcc    = 0x2107c01000ull;
	constexpr uint32_t kCtx    = 0x08000005u;
	static uint64_t    noted   = 0;
	const auto         copies  = [](Pm4Forwarder::DisplayCopy* out, size_t) -> size_t {
        Pm4Forwarder::DisplayCopy c;
        c.label     = kLabel;
        c.source    = kSource;
        c.size      = 32ull << 20u;
        c.meta_size = 160ull << 10u;
        c.plain     = 0x2200000000ull;
        c.table     = kTable;
        c.width     = 3840;
        c.height    = 2160;
        out[0]      = c;
        return 1;
	};
	const auto dcc         = [](uint64_t, uint64_t at, uint32_t, uint32_t) { noted = at; };
	const auto flip_source = [](uint32_t ctx) -> uint64_t { return ctx == kCtx ? kLabel : 0; };
	std::vector<uint32_t> dcb;
	Append(dcb, IT_DRAW_INDEX_AUTO, {3u, 2u}, false);
	const uint32_t seg = static_cast<uint32_t>(dcb.size());
	Append(dcb, 0x49u, {0x06200504u, 0x02010000u | (1u << 30u), static_cast<uint32_t>(kLabel), static_cast<uint32_t>(kLabel >> 32u), 1u, 0u, kCtx},
	       false);
	const uint64_t              kVa = reinterpret_cast<uint64_t>(dcb.data());
	const std::vector<uint32_t> stream(dcb.begin() + seg, dcb.end());
	const std::vector<DirectReg> regs = {{0, 0x318u, static_cast<uint32_t>(kSource >> 8u)}, {0, 0x31Cu, 0x10008824u}, {0, 0x31Eu, 0x00080208u},
	                                     {0, 0x325u, static_cast<uint32_t>(kDcc >> 8u)}, {0, 0x3B8u, 0x4dc6c000u}};
	const std::vector<DirectSpan> spans = {{0u, seg, kVa, 0u, 0u, 0u, 5u}};
	Pm4Forwarder                 t;
	TestOracle                    o;
	t.SetNativeLabels(&o, kTrackerVa);
	t.SetFenceAddress(0x2000001000ull);
	t.SetCpShadow(kTestShadowVa, CpShadowMode::Load);
	t.SetCpShadowWaitOff(true);
	t.SetDirectSession(true);
	t.SetDisplayCopies(kCode, copies, dcc, flip_source);
	t.SetDirectSpans(spans, {}, {}, regs);
	const auto r    = t.Forward(stream);
	const auto pkts = Decode(r.ib);
	Check(r.ok && r.direct_refused == DirectRefusal::None && r.stats.passthrough_spans == 1 && r.stats.display_copies == 1,
	      "passthrough copy: the span called, the flip's pass in the passthrough");
	Check(noted == kDcc, "passthrough copy: the buffer's DCC learned from the span's kept writes");
	size_t pgm = 0, dispatch = 0, load = 0, off = 0;
	for (size_t k = 0; k < pkts.size(); k++) {
		const Packet& p = pkts[k];
		if (p.op == IT_SET_SH_REG && p.body.size() == 3 && p.body[0] == 0x20Cu && p.body[1] == static_cast<uint32_t>(kCode >> 8u)) {
			pgm = k;
		}
		if (p.op == IT_DISPATCH_DIRECT && dispatch == 0) {
			dispatch = k;
		}
		if (p.op == 0x5Fu && p.compute && p.body.size() == 10 && p.body[2] == 0x204u && p.body[3] == 6u && p.body[8] == 0x240u) {
			load = k;
		}
	}
	for (size_t k = 0; k < pgm; k++) {
		if (pkts[k].op == 0x28u && pkts[k].body == std::vector<uint32_t>({0u, 0x80000000u})) {
			off = k;
		}
	}
	Check(pgm != 0 && off != 0 && off < pgm, "passthrough copy: shadowing off before the pass's registers");
	Check(dispatch > pgm && load > dispatch && pkts[load - 1].op == 0x28u && pkts[load - 1].body[0] == pkts[load - 1].body[1] &&
	          (pkts[load - 1].body[1] >> 31u) != 0u,
	      "passthrough copy: loading and shadowing on, then the compute registers LOADed from S");
	bool set_after = false;
	for (size_t k = dispatch; k < pkts.size(); k++) {
		set_after = set_after || (pkts[k].op == IT_SET_SH_REG && pkts[k].body[0] >= 0x204u && pkts[k].body[0] < 0x244u);
	}
	Check(!set_after, "passthrough copy: none SET from the copy after it");
	SetCpShadowValidation(kTestShadowVa);
	Check(ValidateNativeIb(r.ib, nullptr, NativeIbKind::Gfx), "passthrough copy: the IB passes the gfx packet check");
	SetCpShadowValidation(0);
}

void TestPassthroughSessionHead() {
	using Libs::Graphics::NativeGpu::ValidateNativeIb;
	using Ranges = std::vector<std::pair<uint32_t, uint32_t>>;
	std::vector<uint32_t> draw;
	Append(draw, IT_DRAW_INDEX_AUTO, {3u, 0u}, false);
	using Libs::Graphics::NativeGpu::CpShadowNeverLoaded;
	auto head = [&](bool session, bool gated) {
		Pm4Forwarder t;
		t.SetCpShadow(kTestShadowVa, CpShadowMode::Load);
		t.SetCpShadowGatedLoads(gated);
		t.SetDirectSession(session);
		Start(t, {{0x10u, 1u}}, {{0x00Cu, 5u}, {0x240u, 10u}}, {{0x242u, 4u}, {0x24Au, 0u}, {0x25Bu, 2u}});
		return t.Forward(draw);
	};
	// Whether a LOAD of class `cx` (else SH, both headers) in `pkts` takes register `off`.
	auto loads = [&](const std::vector<Packet>& pkts, bool cx, uint32_t off) {
		for (const bool cs: {false, true}) {
			for (const auto& [first, count]: LoadRanges(pkts, cx ? IT_LOAD_CX : IT_LOAD_SH, cs)) {
				if (off >= first && off < first + count && (!cx || !cs)) {
					return true;
				}
			}
		}
		return false;
	};
	auto loads_never = [&](const std::vector<Packet>& pkts) {
		for (uint32_t off = 0; off < 0x400u; off++) {
			if ((CpShadowNeverLoaded(true, off) && loads(pkts, true, off)) || (CpShadowNeverLoaded(false, off) && loads(pkts, false, off))) {
				return true;
			}
		}
		return false;
	};
	// A LOAD of every dense offset would start a draw (VGT_DRAW_INITIATOR, after VGT_DMA_BASE) and a dispatch
	// (COMPUTE_DISPATCH_INITIATOR) at the head of every job: the state registers only, and none of those even when the
	// copy holds a key for it.
	for (const bool gated: {false, true}) {
		Pm4Forwarder t;
		t.SetCpShadow(kTestShadowVa, CpShadowMode::Load);
		t.SetCpShadowGatedLoads(gated);
		t.SetDirectSession(true);
		Start(t, {{0x10u, 1u}, {0x1fcu, 2u}}, {{0x00Cu, 5u}, {0x200u, 0x41u}, {0x22bu, 1u}}, {{0x24Au, 0u}});
		const auto pkts = Decode(t.Forward(draw).ib);
		Check(!loads_never(pkts), "session: no LOAD of a command or kernel register");
		Check(!loads(pkts, true, 0x1fcu) && !SetsReg(pkts, IT_SET_CONTEXT_REG, 0x1fcu) && !loads(pkts, false, 0x200u) &&
		          !SetsReg(pkts, IT_SET_SH_REG, 0x200u) && !loads(pkts, false, 0x22bu),
		      "session: a key of the copy at VGT_DRAW_INITIATOR, COMPUTE_DISPATCH_INITIATOR or COMPUTE_RELAUNCH is neither LOADed nor SET");
		Check(loads(pkts, true, 0x10u) && loads(pkts, true, 0x200u) && loads(pkts, false, 0x008u) && loads(pkts, false, 0x20cu) &&
		          loads(pkts, false, 0x248u) && loads(pkts, false, 0x007u) && !loads(pkts, false, 0x216u),
		      "session: the state registers are LOADed (context, PS and compute programs, user data, RSRC3), the CU masks are not");
		Check(!loads(pkts, true, 0x0d7u) && !loads(pkts, true, 0x3c0u) && !loads(pkts, false, 0x0ccu) && !loads(pkts, false, 0x300u),
		      "session: not the context registers outside the clear state, nor SH holes");
	}
	for (const bool gated: {false, true}) {
		const auto r    = head(true, gated);
		const auto pkts = Decode(r.ib);
		bool       enables = false;
		for (const auto& p: pkts) {
			enables = enables || (p.op == IT_CONTEXT_CONTROL && p.body.size() == 2 && p.body[1] == 0x81010002u);
			Check(!(p.op == IT_CONTEXT_CONTROL && p.body.size() == 2 && p.body[1] == 0x81018002u), "session: UCONFIG never shadowed");
		}
		Check(r.ok && enables && Count(pkts, IT_LOAD_UC) == 0, "session: enables without UCONFIG, no LOAD_UCONFIG_REG");
		uint32_t cx = 0, sh = 0;
		for (const auto& [first, count]: LoadRanges(pkts, IT_LOAD_CX, false)) {
			cx += count;
		}
		for (const auto& [first, count]: LoadRanges(pkts, IT_LOAD_SH, false)) {
			sh += count;
		}
		Check(cx > 0x300u && sh > 0x40u && !LoadRanges(pkts, IT_LOAD_SH, true).empty(), "session: the full context and SH lists");
		Check(SetsReg(pkts, IT_SET_UCONFIG_REG, 0x24Au) && SetsReg(pkts, IT_SET_UCONFIG_REG, 0x25Bu), "session: UCONFIG SET from the copy");
		SetCpShadowValidation(kTestShadowVa);
		Check(ValidateNativeIb(r.ib, nullptr, NativeIbKind::Gfx), "session: the head passes the packet check");
		SetCpShadowValidation(0);
	}
	const auto off  = head(false, false);
	const auto pkts = Decode(off.ib);
	Check(Count(pkts, IT_LOAD_UC) == 1 && LoadRanges(pkts, IT_LOAD_CX, false) == Ranges({{0x10u, 1u}}) &&
	          !SetsReg(pkts, IT_SET_UCONFIG_REG, 0x24Au),
	      "no session: the head as before (the keys LOADed, UCONFIG among them)");
}

// The library's graphics-buffer PRIME_UTCL2 (probe op5d) and INDEX_ATTRIBUTES_INDIRECT (probe op91) go to the gfx ring as
// written. 0x91's entry (address + INDEX * 16: index base, size, type) sets what INDEX_BASE, INDEX_BUFFER_SIZE and
// VGT_INDEX_TYPE set: the next head puts it back, the entry and the index buffer are referenced. In a span, the copy takes
// it from the writes the plan kept. A compute ring refuses both. (The heads' CP draw state is off here,
// KYTY_NATIVE_GPU_CP_STATE=0: the next buffer's draw shows the index buffer the copy holds.)
void TestIndexTableAndPrime() {
	using Libs::Graphics::NativeGpu::DirectReg;
	using Libs::Graphics::NativeGpu::DirectRefusal;
	using Libs::Graphics::NativeGpu::DirectSpan;
	using Libs::Graphics::NativeGpu::ValidateNativeIb;
	alignas(16) static uint32_t table[8] = {0u, 0u, 0u, 0u, 0x10000000u, 0x2u, 600u, 1u}; // entry 1: 600 32-bit indices
	const uint64_t              kTable   = reinterpret_cast<uint64_t>(table);
	std::vector<uint32_t>       prime, index, dcb;
	Append(prime, 0x5Du, {0x40000000u | (1u << 3u) | 3u, 0x10004000u, 0x2u, 1u}, false);
	Append(index, 0x91u, {static_cast<uint32_t>(kTable), static_cast<uint32_t>(kTable >> 32u), 1u}, false);
	dcb.insert(dcb.end(), prime.begin(), prime.end());
	dcb.insert(dcb.end(), index.begin(), index.end());
	Append(dcb, 0x35u /* IT_DRAW_INDEX_OFFSET_2 */, {600u, 0u, 300u, 0u}, false);
	std::vector<uint32_t> draw;
	Append(draw, 0x35u /* IT_DRAW_INDEX_OFFSET_2 */, {3u, 0u, 3u, 0u}, false);
	// What the copy holds after it: the next buffer's indexed draw references the entry's index buffer (base, size in
	// 4-byte indices), and its head sets VGT_INDEX_TYPE with SET_UCONFIG_REG_INDEX 2.
	auto next_has = [&](Pm4Forwarder& t, uint64_t base, uint64_t bytes, uint32_t type) {
		const auto r     = t.Forward(draw);
		bool       index = false, kind = false;
		for (const auto& ref: r.refs) {
			index = index || (ref.addr == base && ref.size == bytes && ref.index);
		}
		for (const auto& p: Decode(r.ib)) {
			kind = kind || (p.op == IT_SET_UCONFIG_REG_INDEX && p.body == std::vector<uint32_t>({0x20000243u, type}));
		}
		return r.ok && index && kind;
	};
	{
		Pm4Forwarder t;
		const auto   r = t.Forward(dcb);
		Check(r.ok && r.stats.index_state == 1 && r.stats.draws == 1, "0x5D and 0x91 forwarded");
		Check(std::search(r.ib.begin(), r.ib.end(), prime.begin(), prime.end()) != r.ib.end() &&
		          std::search(r.ib.begin(), r.ib.end(), index.begin(), index.end()) != r.ib.end(),
		      "both as written");
		Check(PassesBothChecks(r.ib, NativeIbKind::Gfx), "both packet checks take them on the gfx ring");
		bool index_ref = false;
		for (const auto& ref: r.refs) {
			index_ref = index_ref || (ref.addr == 0x210000000ull && ref.size == 2400u && ref.index);
		}
		Check(HasRef(r.refs, kTable + 16u, 16, false) && index_ref, "the entry and the index buffer it names are referenced");
		Check(next_has(t, 0x210000000ull, 2400u, 1u), "the copy holds the entry's index state for the next buffer");
	}
	{
		// An address of 0, as a register table's: dropped, the index state left as it was.
		Pm4Forwarder          t;
		std::vector<uint32_t> zero;
		Append(zero, 0x91u, {0u, 0u, 1u}, false);
		const auto r = t.Forward(zero);
		Check(r.ok && FindFirst(Decode(r.ib), 0x91u) == nullptr && !next_has(t, 0x210000000ull, 2400u, 1u),
		      "0x91 at address 0: dropped, nothing set");
	}
	{
		// Another PRIME_UTCL2 form is the kernel's: refused, and the packet check refuses it.
		Pm4Forwarder          t;
		std::vector<uint32_t> kernel;
		Append(kernel, 0x5Du, {3u, 0x10004000u, 0x2u, 1u}, false);
		const auto r = t.Forward(kernel);
		Check(!r.ok && r.unknown_op == 0x5Du, "a PRIME_UTCL2 in another form refused");
		for (const bool strict: {false, true}) {
			Libs::Graphics::NativeGpu::SetNativeIbValidation(strict);
			Check(!ValidateNativeIb(kernel, nullptr, NativeIbKind::Gfx) && !ValidateNativeIb(prime, nullptr, NativeIbKind::Compute) &&
			          !ValidateNativeIb(index, nullptr, NativeIbKind::Compute),
			      "the packet checks: the other form on gfx, either packet on a compute ring");
		}
		Libs::Graphics::NativeGpu::SetNativeIbValidation(true);
	}
	for (const auto& packet: {prime, index}) {
		Pm4Forwarder c;
		c.SetComputeQueue(true);
		c.SetComputeRing(true);
		c.SetAudit(true);
		const auto r = c.Forward(packet);
		Check(!r.ok && r.unknown_op == ((packet[0] >> 8u) & 0xffu) && RefusedFor(r, RefuseWhy::GraphicsOnMec), "0x5D, 0x91 on MEC refused");
	}
	{
		// A span holding both: the copy takes what the plan kept of 0x91 (SafeForms TestPlanIndexTable).
		std::vector<uint32_t> stream;
		Append(stream, IT_SET_CONTEXT_REG, {0x11u, 9u}, false);
		const uint64_t                kVa   = reinterpret_cast<uint64_t>(dcb.data());
		const std::vector<DirectSpan> spans = {{0u, static_cast<uint32_t>(dcb.size()), kVa, 0u, 0u, 0u, 4u}};
		const std::vector<DirectReg>  regs  = {{3, 1u, 0x10000000u}, {3, 2u, 0x2u}, {3, 3u, 600u}, {2, 0x243u, 1u}};
		Pm4Forwarder                  t;
		TestOracle                    o;
		t.SetNativeLabels(&o, kTrackerVa);
		t.SetCpShadow(kTestShadowVa, CpShadowMode::Load);
		t.SetCpShadowWaitOff(true);
		t.SetDirectSession(true);
		t.SetDirectSpans(spans, {}, {}, regs);
		const auto r = t.Forward(stream);
		Check(r.ok && r.direct_refused == DirectRefusal::None && r.stats.passthrough_spans == 1 && FindFirst(Decode(r.ib), 0x91u) == nullptr,
		      "a span with 0x5D and 0x91: called, not copied");
		Check(next_has(t, 0x210000000ull, 2400u, 1u), "the copy holds the span's index state for the next buffer");
	}
}

// The opcode table (SafeForms::OpcodeInfo) is the forwarder's and the packet checks' too. Every opcode outside the list
// known before the table: one with no stock handler is an unknown opcode; a banned one is refused by its class on either
// ring, and neither packet check takes it; one the table runs goes to the gfx ring in its form, both checks take it there,
// and a compute ring refuses it (graphics-only, or a MEC handler not probed).
std::vector<uint32_t> TableForm(uint32_t op) {
	switch (op) {
		case 0x2A: return {1u};
		case 0x34: return {6u, 0u, 0u, 0u, 0u};
		case 0x6A: return {0x11u, 9u};
		case 0x7D: return {0x80u, 5u};
		case 0x8F: return {0u, 0u, 0u};
		case 0x9A: return {0x40000001u, 0x10u, 2u, 0x10004000u, 0x2u, 8u};
		case 0x9B: return {0x30000020u, 5u};
		default: return {0u, 0u};
	}
}

void TestOpcodeTable() {
	namespace SF = Libs::Graphics::NativeGpu::SafeForms;
	using Libs::Graphics::NativeGpu::RefuseWhyName;
	using Libs::Graphics::NativeGpu::SetNativeIbValidation;
	using Libs::Graphics::NativeGpu::ValidateNativeIb;
	for (uint32_t op = 0; op < 256; op++) {
		const SF::Opcode& o = SF::OpcodeInfo(op);
		if (o.cls == SF::OpClass::Known) {
			continue; // their forms have tests of their own
		}
		std::vector<uint32_t> packet;
		Append(packet, op, TableForm(op), false);
		const SF::OpClass c = SF::PacketClass(op, packet.data() + 1, static_cast<uint32_t>(packet.size() - 1u));
		Pm4Forwarder      g, m;
		g.SetAudit(true);
		m.SetComputeQueue(true);
		m.SetComputeRing(true);
		m.SetAudit(true);
		const auto rg = g.Forward(packet);
		const auto rm = m.Forward(packet);
		if (o.cls == SF::OpClass::NoHandler) {
			Check(!rg.ok && rg.unknown_op == op && RefusedFor(rg, RefuseWhy::Unknown) && !rm.ok && RefusedFor(rm, RefuseWhy::Unknown),
			      "no stock handler: an unknown opcode on either ring");
			continue;
		}
		if (SF::Banned(c)) {
			bool named = false;
			for (const auto& f: rg.refusals) {
				named = named || (f.op == op && std::string(RefuseWhyName(f.why)) == std::string("opcode: ") + SF::OpClassName(c));
			}
			Check(!rg.ok && rg.unknown_op == op && named && !rm.ok && rm.refusals.size() == 1 && rm.refusals[0].why == rg.refusals[0].why,
			      "a banned opcode: refused by its class on either ring");
			for (const bool strict: {false, true}) {
				SetNativeIbValidation(strict);
				Check(!ValidateNativeIb(packet, nullptr, NativeIbKind::Gfx) && !ValidateNativeIb(packet, nullptr, NativeIbKind::Compute),
				      "a banned opcode: neither packet check takes it");
			}
			SetNativeIbValidation(true);
			continue;
		}
		Check(rg.ok && PassesBothChecks(rg.ib, NativeIbKind::Gfx) && PassesBothChecks(packet, NativeIbKind::Gfx), "a table opcode: forwarded on the gfx ring");
		Check(!rm.ok && RefusedFor(rm, RefuseWhy::GraphicsOnMec), "... refused on a compute ring");
		for (const bool strict: {false, true}) {
			SetNativeIbValidation(strict);
			Check(!ValidateNativeIb(packet, nullptr, NativeIbKind::Compute), "... and by the packet checks there");
		}
		SetNativeIbValidation(true);
	}
	// The packet checks' graphics-only set is the table's, INDIRECT_BUFFER added: a known opcode the table runs only on the
	// gfx ring fails both checks in a compute IB.
	for (uint32_t op = 0; op < 256; op++) {
		if (SF::OpcodeInfo(op).cls == SF::OpClass::Known && SF::GraphicsOnly(op)) {
			std::vector<uint32_t> packet;
			Append(packet, op, {0u, 0u}, true);
			SetNativeIbValidation(false);
			Check(!ValidateNativeIb(packet, nullptr, NativeIbKind::Compute), "a graphics-only opcode: the blacklist refuses it on MEC");
		}
	}
	SetNativeIbValidation(true);
}

// What the forwarder's copy takes of the table's tracked opcodes, and the forms they go in: INDEX_TYPE as written, the
// copy's VGT_INDEX_TYPE set from it (the next head sets it with SET_UCONFIG_REG_INDEX 2); SET_CONTEXT_REG_INDEX and
// SET_SH_REG_INDEX 3 as the plain SETs the stock ME runs them as; a SET_SH_REG_INDEX the PFP drops is dropped;
// DMA_DATA_FILL_MULTI's pieces are referenced.
void TestTableTracked() {
	std::vector<uint32_t> draw;
	Append(draw, 0x35u /* IT_DRAW_INDEX_OFFSET_2 */, {3u, 0u, 3u, 0u}, false);
	auto head_type = [&](Pm4Forwarder& t, uint32_t type) {
		const auto r = t.Forward(draw);
		for (const auto& p: Decode(r.ib)) {
			if (p.op == IT_SET_UCONFIG_REG_INDEX && p.body == std::vector<uint32_t>({0x20000243u, type})) {
				return r.ok;
			}
		}
		return false;
	};
	for (const uint32_t type: {0u, 1u}) {
		Pm4Forwarder          t;
		std::vector<uint32_t> dcb;
		Append(dcb, 0x2Au, {type}, false);
		const auto r = t.Forward(dcb);
		Check(r.ok && FindFirst(Decode(r.ib), 0x2Au) != nullptr && FindFirst(Decode(r.ib), 0x2Au)->body == std::vector<uint32_t>({type}),
		      "INDEX_TYPE as written");
		Check(head_type(t, type), "the copy holds its VGT_INDEX_TYPE for the next buffer");
	}
	{
		Pm4Forwarder          t;
		std::vector<uint32_t> dcb;
		Append(dcb, 0x6Au, {0x20000011u, 9u}, false);
		Append(dcb, 0x9Bu, {0x30000020u, 5u, 6u}, false);
		Append(dcb, 0x9Bu, {0x00000024u, 7u}, false);
		const auto r    = t.Forward(dcb);
		const auto pkts = Decode(r.ib);
		const Packet* cx = FindFirst(pkts, IT_SET_CONTEXT_REG);
		bool          sh = false;
		for (const auto& p: pkts) {
			sh = sh || (p.op == IT_SET_SH_REG && p.body == std::vector<uint32_t>({0x20u, 5u, 6u}));
		}
		Check(r.ok && cx != nullptr && cx->body.size() == 2 && cx->body[0] == 0x11u && FindFirst(pkts, 0x6Au) == nullptr,
		      "SET_CONTEXT_REG_INDEX 2: as SET_CONTEXT_REG of its offset");
		Check(sh && FindFirst(pkts, 0x9Bu) == nullptr && r.stats.set_sh == 1, "SET_SH_REG_INDEX 3: as SET_SH_REG; INDEX 0: dropped, as the PFP drops it");
		Check(PassesBothChecks(r.ib, NativeIbKind::Gfx), "both packet checks take them");
	}
	{
		Pm4Forwarder          t;
		std::vector<uint32_t> dcb;
		Append(dcb, 0x9Au, {0x40000001u, 0x10u, 2u, 0x10004000u, 0x2u, 8u}, false);
		const auto r = t.Forward(dcb);
		Check(r.ok && HasRef(r.refs, 0x210004000ull, 8, false) && HasRef(r.refs, 0x210004010ull, 8, false), "DMA_DATA_FILL_MULTI: both pieces referenced");
	}
	{
		// A table opcode in a form it does not run: refused by the class of those forms.
		Pm4Forwarder          t;
		std::vector<uint32_t> dcb;
		Append(dcb, 0x9Bu, {0x30000007u, 5u}, false);
		t.SetAudit(true);
		const auto r = t.Forward(dcb);
		Check(!r.ok && r.unknown_op == 0x9Bu && RefusedFor(r, RefuseWhy::OpNotTracked), "SET_SH_REG_INDEX 3 of a CU-mask register refused");
	}
}

int main() {
	// The cases count the packets a DCB turns into; the preamble's start values (PIXEL_PIPE_STAT_CONTROL,
	// the CP draw state) are board settings with their own switches, left out here.
	setenv("KYTY_NATIVE_GPU_PIXEL_PIPE_STAT", "0", 0);
	// The cases check the forwarder's forms with the strict packet check; TestValidateBlacklist the default one.
	Libs::Graphics::NativeGpu::SetNativeIbValidation(true);
	setenv("KYTY_NATIVE_GPU_CP_STATE", "0", 0);
	TestNopsOnly();
	TestContextShadowAcrossDcbs();
	TestShaderDetection();
	TestIndirectContextExpansion();
	TestIndirectShComputeBit();
	TestComputeCuClamp();
	TestUconfigWhitelist();
	TestUconfigProbed();
	TestIndirectTablesVerbatim();
	TestAgcTagsVerbatim();
	TestUconfigIndexPassthrough();
	TestUconfigIndexedRegisters();
	TestWriteData();
	TestSetPredication();
	TestDisplayDccRestore();
	TestPs5Defaults();
	TestWaitRegMemDropped();
	TestDmaData();
	TestPassthroughPackets();
	TestUnknownRefused();
	TestForcedRefusal();
	TestGpuRefs();
	TestContextDefaults();
	TestDrawIndexOffset();
	TestFmaskAsWritten();
	TestComputeQueueDispatchIndirect();
	TestCpDmaIdle();
	TestIndirectDraws();
	TestTypedIndirectBases();
	TestIndirectMultiDraws();
	TestContextStatePushPop();
	TestResetQueuePop();
	TestWaitBarrier();
	TestDisplayCopy();
	TestCompactRefs();
	TestGdsReleaseMem();
	TestPs5RegOverrides();
	TestAcquireAsWritten();
	TestLabelsWriteData();
	TestLabelsWriteDataBlock();
	TestPassthroughSpans();
	TestPassthroughRewrites();
	TestPassthroughCondEnd();
	TestPassthroughCondRange();
	TestPassthroughSessionHead();
	TestAcbRingIbSpans();
	TestPassthroughDisplayCopy();
	TestLabelsReleaseMem();
	TestLabelsAsWritten();
	TestEndOfShaderNoData();
	TestGuestInterruptsOnGpu();
	TestLabelsLocalWait();
	TestLabelsSplit();
	TestLabelsCpuTail();
	TestLibFlip();
	TestLibWaitUntilSafe();
	TestWaitFlipGroup();
	TestLibWorkloads();
	TestAgcAcbTagsAsWritten();
	TestDispatchTunnelBit();
	TestLabelWriteCovers();
	TestLabelsWait64();
	TestWaitFunctionsAll();
	TestValidateNativeIb();
	TestComputeRingPackets();
	TestComputeRingPlainHeaders();
	TestContextStateOpPackets();
	TestUnreachableLabel();
	TestGpuTimestamp();
	TestLabelsGpuOnly();
	TestLabelWriteBackOnlyForCpu();
	TestWaitedLabelAsWritten();
	TestPlanRingWait();
	TestComputeRingForQueue();
	TestSplitIbAtPackets();
	TestExitGuards();
	TestLodBankScan();
	TestLodUsageReport();
	TestLodStatsHandoff();
	TestLodBankSources();
	TestCpShadowExits();
	TestCpShadowPreamble();
	TestCpShadowGatedPreamble();
	TestValidateBlacklist();
	TestCpShadowImage();
	TestCpShadowLateTable();
	TestAgrQueueSharesRing0();
	TestCpShadowRecord();
	TestCpShadowHeldSegment();
	TestCpShadowKeepsFirstSegment();
	TestCpShadowResume();
	TestCpShadowClearState();
	TestCpShadowComputeRing();
	TestCpShadowClasses();
	TestCpShadowCompare();
	TestCpShadowStartKeys();
	TestCpShadowPushPopCpu();
	TestCpShadowPushPopGpu();
	TestCpShadowCbInserts();
	TestCpShadowWaitWrap();
	TestInjectWait();
	TestAuditSyncFields();
	TestAuditPolicyLost();
	TestAuditWaitsRecorded();
	TestAuditRefusalReasons();
	TestAuditMarkerNops();
	TestResetPixelPipeStat();
	TestCopyData();
	TestAtomicOps();
	TestAtomicMecLabel();
	TestMemSemaphoreAnd3A();
	TestMultiInst();
	TestCondExecRecount();
	TestCondExecRegisters();
	TestCondExecTitleForm();
	TestCondExecSplitPush();
	TestCondExecMec();
	TestCopyDataForms();
	TestRegisterForms();
	TestAtomicOpTable();
	TestMemSemaphoreForms();
	TestMemSemaphoreForwarded();
	TestAuditIbUnchanged();
	TestIndexTableAndPrime();
	TestOpcodeTable();
	TestTableTracked();
	std::puts("NativeGpuPm4ForwarderTests: all passed");
	return 0;
}
