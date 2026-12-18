#include "common/emulatorConfig.h"
#include "common/logging/log.h"
#include "common/subsystems.h"
#include "common/threads.h"
#include "graphics/shader/shader.h"
#include "kernel/eventQueue.h"
#include "kernel/memory.h"
#include "libs/agc.h"

#include <algorithm>
#include <array>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

// The words libSceAgc's packet builders write, as libSceAgc writes them: each builder Kyty implements is
// called on a CPU buffer and its dwords compared with the expected ones.

namespace {

using namespace Libs::Graphics;

int g_failures = 0;

void Check(bool value, const char* text) {
	if (!value) {
		std::fprintf(stderr, "AgcHleWordsTests: failed: %s\n", text);
		g_failures++;
	}
}

// Gen5::CommandBuffer's layout (libSceAgc's: 0x38 bytes).
struct Cb {
	using Callback = KYTY_SYSV_ABI bool (*)(Cb*, uint32_t, void*);
	uint32_t* bottom      = nullptr;
	uint32_t* top         = nullptr;
	uint32_t* cursor_up   = nullptr;
	uint32_t* cursor_down = nullptr;
	Callback  callback    = nullptr;
	void*     user_data   = nullptr;
	uint32_t  reserved_dw = 0;
};
static_assert(sizeof(Cb) == 0x38);

struct Buffer {
	std::vector<uint32_t> mem;
	Cb                    cb;
	explicit Buffer(uint32_t dw = 1024): mem(dw, 0xdeadbeefu) {
		cb.bottom      = mem.data();
		cb.top         = mem.data() + dw;
		cb.cursor_up   = mem.data();
		cb.cursor_down = mem.data() + dw;
	}
	Gen5::CommandBuffer* operator()() { return reinterpret_cast<Gen5::CommandBuffer*>(&cb); }
	[[nodiscard]] uint32_t used() const { return static_cast<uint32_t>(cb.cursor_up - mem.data()); }
};

bool Words(const uint32_t* p, std::initializer_list<uint32_t> expected, const char* what) {
	uint32_t i = 0;
	for (uint32_t w: expected) {
		if (p == nullptr || p[i] != w) {
			std::fprintf(stderr, "AgcHleWordsTests: %s: word %u is 0x%08x, expected 0x%08x\n", what, i, p != nullptr ? p[i] : 0u, w);
			g_failures++;
			return false;
		}
		i++;
	}
	return true;
}

void InitSubsystems() {
	static Common::Subsystems subsystems;
	Common::InitializeThreads();
	subsystems.Initialize<Config::Lifecycle>();
	Config::ConfigOptions options;
	options.printf_direction = Config::LogDirection::Silent;
	Config::Load(options);
	subsystems.Initialize<Log::Lifecycle>();
	subsystems.Initialize<Libs::LibKernel::Memory::Lifecycle>();
}

constexpr uint64_t kAddr = 0x0000123456789ab4ull;

KYTY_SYSV_ABI bool GrowFails(Cb* /*cb*/, uint32_t /*dw*/, void* /*user*/) {
	return false;
}

KYTY_SYSV_ABI bool GrowMustNotRun(Cb* /*cb*/, uint32_t /*dw*/, void* /*user*/) {
	std::abort();
}

void TestReserve() {
	// The packet starts at the cursor rounded up to 4 bytes.
	Buffer b;
	b.cb.cursor_up = reinterpret_cast<uint32_t*>(reinterpret_cast<uintptr_t>(b.mem.data()) + 2u);
	auto* cmd      = Gen5::AgcDcbClearState(b(), 1);
	Check(cmd == b.mem.data() + 1, "a packet starts at the cursor rounded up to 4 bytes");
	Check(b.cb.cursor_up == b.mem.data() + 3, "the cursor moves past the aligned packet");

	// The strict reserve fails when the grow callback does; nothing is written.
	Buffer full(4);
	full.cb.cursor_up = full.mem.data() + 3;
	full.cb.callback  = GrowFails;
	Check(Gen5::AgcDcbClearState(full(), 1) == nullptr, "a failed grow callback is NULL");
	Check(full.cb.cursor_up == full.mem.data() + 3, "a failed reserve leaves the cursor");

	// reserved_dw + N past 32 bits fails without the callback.
	Buffer over(4);
	over.cb.cursor_up   = over.mem.data() + 4;
	over.cb.reserved_dw = 0xffffffffu;
	over.cb.callback    = GrowMustNotRun;
	Check(Gen5::AgcDcbClearState(over(), 1) == nullptr, "an overflowing reserve is NULL");
}

void TestSimpleBuilders() {
	{
		Buffer b;
		Words(Gen5::AgcDcbClearState(b(), 0x13), {0xc0001200u, 3u}, "ClearState");
	}
	{
		Buffer b;
		Words(Gen5::AgcDcbSetCfRegisterDirect(b(), ShaderRegister {0x12345u, 7u}), {0xc0016800u, 0x2345u, 7u}, "SetCfRegisterDirect");
	}
	{
		Buffer         b;
		const uint32_t values[3] = {1, 2, 3};
		Words(Gen5::AgcDcbSetCfRegisterRangeDirect(b(), 0x10010u, values, 3), {0xc0036800u, 0x10u, 1u, 2u, 3u}, "SetCfRegisterRangeDirect");
		Check(b.used() == 5, "SetCfRegisterRangeDirect size");
	}
	{
		Buffer b;
		Words(Gen5::AgcDcbCondExec(b(), nullptr, 0x10), {0xc0032200u, 0u, 0u, 0u, 0x10u}, "CondExec on a zero address");
	}
	{
		Buffer b;
		auto*  regs = reinterpret_cast<const volatile ShaderRegister*>(kAddr);
		Words(Gen5::AgcDcbSetUcRegistersIndirect(b(), regs, 5),
		      {0xc0036400u, static_cast<uint32_t>(kAddr) & ~3u, static_cast<uint32_t>(kAddr >> 32u), 0x80000000u, 5u},
		      "SetUcRegistersIndirect without header bit 2");
	}
	{
		Buffer b;
		Words(Gen5::AgcDcbSetIndexBuffer(b(), 0x1001), {0xc0012600u, 0x1000u, 0u}, "SetIndexBuffer clears bit 0");
	}
	{
		Buffer b;
		Words(Gen5::AgcDcbEventWrite(b(), 0x7a, nullptr), {0xc0004600u, 0x3au}, "EventWrite masks the type");
	}
	{
		Buffer b;
		Check(Gen5::AgcDcbDrawIndex(b(), 3, nullptr, 0) != nullptr, "DrawIndex with no index address");
	}
	{
		Buffer b;
		auto*  rel = Gen5::AgcCbReleaseMem(b(), 0x28, 0, 2, 0, nullptr, 7, 0, 0, 0, 5, 0);
		Check(rel != nullptr && ((rel[2] >> 16u) & 3u) == 2u && ((rel[2] >> 29u) & 7u) == 7u && ((rel[2] >> 24u) & 7u) == 5u,
		      "ReleaseMem masks dst, data_sel and interrupt");
	}
}

void TestAtomicGdsAndPrime() {
	{
		Buffer b;
		auto*  cmd = Gen5::AgcDcbAtomicGds(b(), 1, 0x2a5, 1, 1, 0x7f, 0x11, 0x22, 0x12345678u, 0xa, 0x100000002ull, 0x300000004ull);
		Words(cmd, {0xc0091d00u, 0x40050025u, 0x13fu, 0x11u, 0x22u, 0x00340078u, 0xau, 2u, 1u, 4u, 3u}, "DcbAtomicGds op bit 5: no bit 17");
	}
	{
		Buffer b;
		Words(Gen5::AgcDcbAtomicGds(b(), 1, 0x05, 1, 0, 0, 0, 0, 0, 0, 0, 0), {0xc0091d00u, 0x40020005u}, "DcbAtomicGds command 1: bit 17");
	}
	{
		Buffer b;
		Words(Gen5::AgcDcbAtomicGds_v2(b(), 1, 0x2a5, 1, 0, 0, 0, 0, 0, 0, 0, 0), {0xc0091d00u, 0x400500a5u}, "DcbAtomicGds op[7:0]");
	}
	{
		Buffer b;
		Words(Gen5::AgcAcbAtomicGds(b(), 0x2a5, 1, 0, 0, 0, 0, 0, 0, 0, 0), {0xc0091d00u, 0x00050025u}, "AcbAtomicGds");
	}
	{
		Buffer b;
		Words(Gen5::AgcAcbAtomicGds_v2(b(), 0x85, 1, 0, 0, 0, 0, 0, 0, 0, 0), {0xc0091d00u, 0x00020085u}, "AcbAtomicGds op[7:0]");
	}
	{
		Buffer b;
		Words(Gen5::AgcDcbPrimeUtcl2(b(), 7, 1, 0x123456789abcdull, 0x10),
		      {0xc0035d00u, 0x4000000fu, 0x67898000u, 0x12345u, 0x10u}, "DcbPrimeUtcl2 with bit 30");
	}
	{
		Buffer b;
		Words(Gen5::AgcAcbPrimeUtcl2(b(), 7, 1, 0x123456789abcdull, 0x10),
		      {0xc0035d00u, 0x0000000fu, 0x67898000u, 0x12345u, 0x10u}, "AcbPrimeUtcl2 without bit 30");
	}
}

void TestMemSemaphore() {
	const auto* a  = reinterpret_cast<const volatile void*>(kAddr);
	const auto  lo = static_cast<uint32_t>(kAddr);
	const auto  hi = static_cast<uint32_t>(kAddr >> 32u);
	{
		Buffer b;
		auto*  cmd = Gen5::AgcDcbMemSemaphore(b(), a, 1, 1, 6);
		Words(cmd, {0xc0027900u, 0x342u, 0xc9010000u | hi, lo, 0xc0011000u}, "DcbMemSemaphore signal: start, NOP");
		Words(cmd + 7, {0xc0023900u, lo & ~7u, hi, 0xc0110000u}, "DcbMemSemaphore signal: packet");
		Check(b.used() == 11, "DcbMemSemaphore signal size");
	}
	{
		Buffer b;
		Words(Gen5::AgcDcbMemSemaphore(b(), a, 0, 0, 7),
		      {0xc0027900u, 0x342u, 0xc9020000u | hi, lo, 0xc0023900u, lo & ~7u, hi, 0xe0000000u, 0xc0017904u, 0x342u, 0xc9000000u},
		      "DcbMemSemaphore wait");
	}
	{
		Buffer b;
		Words(Gen5::AgcDcbMemSemaphore(b(), a, 0, 0, 3), {0xc0027900u, 0x342u, 0xc9020000u | hi, lo, 0xc0023900u, lo & ~7u, hi, 0x60000000u},
		      "DcbMemSemaphore other op");
		Check(b.used() == 8, "DcbMemSemaphore other op: 8 dwords");
	}
	{
		Buffer b;
		Words(Gen5::AgcAcbMemSemaphore(b(), a, 0, 0, 7),
		      {0xc0021000u, 0x342u, 0xc9020000u | hi, lo, 0xc0023900u, lo & ~7u, hi, 0xe0000000u, 0xc0011000u, 0x342u, 0xc9000000u},
		      "AcbMemSemaphore wait: the tags as NOPs of their size");
	}
}

void TestMarkers() {
	{
		Buffer b;
		auto*  cmd = Gen5::AgcDcbSetMarkerSpan(b(), "abcdefghXYZ", 8, 0);
		Words(cmd, {0xc0027904u, 0x342u, 0xc0010000u, 0x64636261u, 0xc0033704u, 0x06010000u, 0xc343u, 0u, 0x68676665u}, "DcbSetMarkerSpan");
		Check(b.used() == 9, "DcbSetMarkerSpan size");
	}
	{
		Buffer b;
		Words(Gen5::AgcAcbPushMarkerSpan(b(), "ab", 2, 0), {0xc0021000u, 0x342u, 0xc1008000u, 0x00006261u}, "AcbPushMarkerSpan");
	}
	{
		Buffer b;
		auto*  cmd = Gen5::AgcAcbSetMarkerSpan(b(), "abcdefghXYZ", 8, 0);
		Words(cmd, {0xc0021000u, 0x342u, 0xc0010000u, 0x64636261u, 0xc0031000u, 0x06010000u, 0xc343u, 0u, 0x68676665u},
		      "AcbSetMarkerSpan: the tag and its WRITE_DATA as NOPs");
		Check(b.used() == 9, "AcbSetMarkerSpan size");
	}
	{
		Buffer b;
		Words(Gen5::AgcAcbPopMarker(b()), {0xc0011000u, 0x342u, 0xc2000000u}, "AcbPopMarker");
		Buffer d;
		Words(Gen5::AgcDcbPopMarker(d()), {0xc0017904u, 0x342u, 0xc2000000u}, "DcbPopMarker as written");
	}
	{
		Buffer b;
		Check(Gen5::AgcDcbPushMarkerSpan(b(), nullptr, 5, 0) == nullptr && b.used() == 0, "a span without a string is NULL, cursor unmoved");
	}
	{
		Buffer b;
		Check(Gen5::AgcDcbSetWorkloadStreamInactive(b(), 3) == nullptr, "an unregistered stream is NULL");
		std::array<uint8_t, 32> stream {};
		Check(Gen5::AgcDriverRegisterWorkloadStream(3, stream.data()) == 0, "register stream 3");
		Words(Gen5::AgcDcbSetWorkloadStreamInactive(b(), 3), {0xc0027904u, 0x342u, 0xcc000003u, 0u, 0xc0033704u, 0x06010000u, 0xc343u, 0u, 0u},
		      "DcbSetWorkloadStreamInactive");
		Words(Gen5::AgcAcbSetWorkloadStreamInactive(b(), 3), {0xc0021000u, 0x342u, 0xcc000003u, 0u, 0xc0031000u, 0x06010000u, 0xc343u, 0u, 0u},
		      "AcbSetWorkloadStreamInactive");
	}
}

uint64_t Addr(const uint32_t* p) {
	return (static_cast<uint64_t>(p[1]) << 32u) | p[0];
}

void TestStateSlots() {
	Check(Gen5::AgcSuspendPoint() == static_cast<int>(0x8a6c002fu), "SuspendPoint before AgcInit");
	{
		Buffer b;
		Check(Gen5::AgcDcbResetQueueCurrent(b()) == nullptr, "ResetQueue of the current slot before AgcInit");
	}
	Check(Gen5::AgcInit(nullptr, 11) == 0, "AgcInit 11");
	Check(Gen5::AgcInit(nullptr, 11) == 0, "AgcInit 11 again");
	Check(Gen5::AgcInit(nullptr, 10) == 0, "AgcInit 10, the second slot");
	Check(Gen5::AgcInit(nullptr, 9) == static_cast<int>(0x8a6c0004u), "a third version");

	const auto     defaults = Gen5::AgcStartStateDefaults(11);
	const uint32_t cx_pairs = static_cast<uint32_t>(defaults.context.size());

	Buffer b;
	auto*  cmd = Gen5::AgcDcbResetQueue(b(), 0x7ff, 0);
	Check(cmd == b.mem.data() && b.used() == 77, "DcbResetQueue 0x7ff: 77 dwords");
	Words(cmd, {0xffff1000u, 0xc0027904u, 0x342u, 0xce0007ffu, 11u, 0xc0004600u, 0x407u, 0xc0004600u, 0x410u, 0xc0032200u}, "DcbResetQueue head");
	Words(cmd + 25, {0xc0039f00u}, "DcbResetQueue context");
	Words(cmd + 28, {0x80000000u, cx_pairs, 0xc0036300u}, "DcbResetQueue context count, SH");
	Words(cmd + 33, {0x80000000u, 174u, 0xc0036400u}, "DcbResetQueue SH count, UCONFIG");
	Words(cmd + 38, {0x80000000u, 49u, 0xc0002f00u, 1u, 0xc0017a00u, 0x20000243u, 0x480u, 0xc0012600u, 0u, 0u, 0xc0001300u, 0xffffffffu,
	                 0xc0021102u, 1u, 0u, 0u, 0xc0021100u, 1u, 0u, 0u, 0xc0065800u, 0x86007fc0u, 0xfffffffeu, 0xffu, 1u, 0u, 0x19u, 0xc3e1u,
	                 0xc0004600u, 0x2eu, 0xc0004600u, 0x2cu, 0xc0024600u, 0x138u, 0x07fffc00u, 0u, 0xc0017904u, 0x342u, 0xce800000u},
	      "DcbResetQueue tail");

	// The context table: the version's defaults (public under internal), sorted, no stubs.
	const auto* cx = reinterpret_cast<const ShaderRegister*>(Addr(cmd + 26));
	bool        sorted = true;
	for (uint32_t i = 1; i < cx_pairs; i++) {
		sorted = sorted && cx[i - 1].offset < cx[i].offset;
	}
	Check(sorted, "the context table is sorted");
	bool same = true;
	for (uint32_t i = 0; i < cx_pairs; i++) {
		same = same && cx[i].offset == defaults.context[i].first && cx[i].value == defaults.context[i].second;
	}
	Check(same, "the context table is the version's defaults");

	// The UCONFIG tail: the 8 registers of the named state, as AgcInit's swaps leave them.
	Buffer t;
	auto*  tail = Gen5::AgcDcbResetQueue(t(), 0x800, 0);
	Words(tail + 5, {0xc0036400u}, "UCONFIG tail header");
	Words(tail + 9, {8u}, "UCONFIG tail count");
	const auto*                   uc       = reinterpret_cast<const ShaderRegister*>(Addr(tail + 6));
	const std::array<uint32_t, 8> expected = {0x3a, 0x3b, 0x3c, 0x39, 0x38, 0x37, 0x36, 0x35};
	for (uint32_t i = 0; i < 8; i++) {
		Check(uc[i].offset == expected[i], "UCONFIG tail register");
	}
	Buffer h;
	auto*  head = Gen5::AgcDcbResetQueue(h(), 0x4, 0);
	Words(head + 9, {49u}, "UCONFIG without the tail");
	Words(head + 5, {0xc0036400u}, "UCONFIG head header");
	// No (0xa2, 0) pair left; in their place the table's first other pair, the table's size and count unchanged.
	{
		const auto* hu       = reinterpret_cast<const ShaderRegister*>(Addr(head + 6));
		bool        no_a2    = true;
		uint32_t    repeats  = 0;
		for (uint32_t i = 0; i < 49u; i++) {
			no_a2 = no_a2 && hu[i].offset != 0xa2u;
			repeats += hu[i].offset == hu[0].offset && hu[i].value == hu[0].value ? 1u : 0u;
		}
		Check(no_a2, "the UCONFIG table has no 0xa2");
		Check(hu[0].offset == 0x242u && repeats > 1u, "0xa2's places hold the first other pair, VGT_PRIMITIVE_TYPE");
		Check(Addr(head + 6) == Addr(tail + 6) - 8ull * 49u && uc[0].offset == 0x3au, "the table keeps its size: the tail right after");
		Check(Gen5::AgcIsDefaultTableRegister(2, 0xa2u), "0xa2 still a default register of the table");
	}

	// The empty slot of an index nothing set up, and bit 22 never for the title's call.
	Buffer e;
	Words(Gen5::AgcDcbResetQueue(e(), 0x1, 1) + 1, {0xc0027904u, 0x342u, 0xce000001u, 10u}, "the second slot's marker");

	// Context-state ops.
	{
		Buffer c;
		Words(Gen5::AgcDcbContextStateOp(c(), 0), {0xc0039f00u, cmd[26], cmd[27], 0x80000000u, cx_pairs}, "ContextStateOp clear");
	}
	{
		Buffer c;
		auto*  p = Gen5::AgcDcbContextStateOp(c(), 1);
		Check(p == c.mem.data() && c.used() == 27, "ContextStateOp push: 27 dwords from the COND_EXEC");
		Words(p, {0xc0032200u}, "push: COND_EXEC");
		Words(p + 4, {8u, 0xc0064900u}, "push: RELEASE_MEM");
		Words(p + 12, {0x08100001u, 0xc0071e00u, 0x40000267u}, "push: kernel context, ATOMIC_MEM");
		Words(p + 22, {0xc0012800u, 0u, 0x80018001u, 0xc0001200u, 1u}, "push: CONTEXT_CONTROL, CLEAR_STATE");
	}
	{
		Buffer c;
		Check(Gen5::AgcDcbContextStateOp(c(), 5) == nullptr, "ContextStateOp 5 is NULL");
		Words(c.mem.data(), {0xc0001200u, 5u}, "ContextStateOp 5 writes CLEAR_STATE");
	}
	{
		Buffer c;
		auto*  p = Gen5::AgcDcbContextStateOpNoSave(c(), 2);
		Words(p, {0xc0012800u, 0u, 0x80018003u, 0xc0001200u, 2u}, "ContextStateOp without save: pop");
		Check(c.used() == 5, "pop without save: 5 dwords");
	}
	{
		Buffer c;
		auto*  p = Gen5::AgcDcbContextStateOpNoSave(c(), 3);
		Words(p, {0xc0012800u, 0u, 0x80018001u, 0xc0001200u, 1u, 0xc0039f00u}, "ContextStateOp without save: push then clear");
		Check(c.used() == 10, "push then clear without save: 10 dwords");
	}

	// The ACB reset with the compute SH defaults: 37 registers in 9 runs, 220 bytes.
	{
		Buffer c;
		auto*  p = Gen5::AgcAcbResetQueue(c(), 0x82, 0);
		Check(c.used() == 64, "AcbResetQueue 0x82: 64 dwords");
		Words(p, {0xc0021000u, 0x342u, 0xce000082u, 11u, 0xc0004600u, 0x407u, 0xc0037600u, 0x204u}, "AcbResetQueue head and blob");
		Words(p + 61, {0xc0011000u, 0x342u, 0xce800000u}, "AcbResetQueue end");
	}
	{
		Buffer c;
		Check(Gen5::AgcAcbResetComputeDefaults(c()) != nullptr && c.used() == 55, "the compute defaults alone");
	}
}

// sceAgcDriverSetFlip and sceAgcDriverWaitUntilSafeForRendering: the words they write, and the padding bodies they
// leave as they were.
void TestFlipBlocks() {
	constexpr uint64_t kLabel = 0x0000123456789ab0ull;
	{
		std::vector<uint32_t> m(64, 0xdeadbeefu);
		Gen5::AgcWriteSetFlipBlock(m.data(), false, 1, 1u, 0x1122334455667788ll, 0x08000005u, kLabel, 2u);
		Words(m.data(), {0xc0027904u, 0x342u, 0xc7010108u, 2u, 0xc0043704u, 0x06010000u, 0xc343u, 0u, 0x55667788u, 0x11223344u,
		                 0xc0064900u, 0x06200504u, 0x42010000u, 0x56789ab0u, 0x1234u, 1u, 0u, 0x08000005u, 0xc02c1000u},
		      "DCB SetFlip");
		Check(std::all_of(m.begin() + 19, m.end(), [](uint32_t w) { return w == 0xdeadbeefu; }), "SetFlip leaves its padding's body");
	}
	{
		// An ACB's, index -2 (no label), and a context whose bits 12-13 give t: p = 7.
		std::vector<uint32_t> m(64, 0xdeadbeefu);
		Gen5::AgcWriteSetFlipBlock(m.data(), true, -2, 2u, 0, 0x08002000u, 0, 0u);
		Words(m.data(), {0xc0021000u, 0x342u, 0xc70122f7u, 0u, 0xc0041000u, 0x06010000u, 0xc343u, 0u, 0u, 0u, 0xc0064900u, 0x0620062fu,
		                 0x02010000u, 0u, 0u, 0u, 0u, 0x08002000u, 0xc02c1000u},
		      "ACB SetFlip of index -2");
	}
	{
		std::vector<uint32_t> m(32, 0xdeadbeefu);
		Gen5::AgcWriteWaitUntilSafeBlock(m.data(), false, 2, kLabel);
		Words(m.data(), {0xc0017904u, 0x342u, 0xcb000002u, 0xc0079300u, 0x06000113u, 0x56789ab0u, 0x1234u, 0u, 0u, 0xffffffffu, 0xffffffffu,
		                 0x40u, 0xc0017904u, 0x342u, 0xcb000022u, 0xc00f1000u},
		      "DCB WaitUntilSafeForRendering");
		Check(std::all_of(m.begin() + 16, m.end(), [](uint32_t w) { return w == 0xdeadbeefu; }),
		      "WaitUntilSafeForRendering leaves its padding's body");
	}
	{
		std::vector<uint32_t> m(32, 0xdeadbeefu);
		Gen5::AgcWriteWaitUntilSafeBlock(m.data(), true, -1, 0);
		Words(m.data(), {0xc0011000u, 0x342u, 0xcb00001fu, 0xc0071000u}, "ACB WaitUntilSafeForRendering of index -1: the NOP");
		Check(std::all_of(m.begin() + 4, m.begin() + 12, [](uint32_t w) { return w == 0xdeadbeefu; }), "the 9-dword NOP's body is not written");
		Words(m.data() + 12, {0xc0011000u, 0x342u, 0xcb00003fu, 0xc00f1000u}, "its end marker and padding header");
	}
	{
		std::vector<uint32_t> m(32, 0xdeadbeefu);
		Gen5::AgcWriteWaitUntilSafeBlock(m.data(), true, 2, kLabel);
		Words(m.data(), {0xc0011000u, 0x342u, 0xcb000002u, 0xc0079300u, 0x06000113u}, "ACB WaitUntilSafeForRendering: the begin tag as a NOP");
		Words(m.data() + 12, {0xc0011000u, 0x342u, 0xcb000022u, 0xc00f1000u}, "the end tag as a NOP");
	}
}

// A compute buffer's waits: the tags around the WAIT_REG_MEM are NOPs of their size, and the patch functions find the
// wait behind either form.
void TestWaitPatches() {
	const auto* a  = reinterpret_cast<const volatile void*>(kAddr);
	const auto  lo = static_cast<uint32_t>(kAddr);
	const auto  hi = static_cast<uint32_t>(kAddr >> 32u);
	constexpr uint64_t kOther = 0x0000654321abcdf0ull;
	const auto*        other  = reinterpret_cast<const volatile void*>(kOther);
	for (const bool acb: {false, true}) {
		for (const uint8_t size: {uint8_t {0}, uint8_t {1}}) {
			Buffer     b;
			const bool wide = size != 0;
			auto*      cmd  = acb ? Gen5::AgcAcbWaitRegMem(b(), size, 3, 0, a, 0x1111u, 0xffu, 0)
			                      : Gen5::AgcDcbWaitRegMem(b(), size, 3, 0, 0, a, 0x1111u, 0xffu, 0);
			const uint32_t wait_dw = wide ? 9u : 7u;
			Check(cmd != nullptr && b.used() == 4u + wait_dw + 3u, "the wait's size");
			if (cmd == nullptr) {
				continue;
			}
			const uint32_t begin = acb ? 0xc0021000u : 0xc0027904u;
			const uint32_t end   = acb ? 0xc0011000u : 0xc0017904u;
			Words(cmd, {begin, 0x342u, (wide ? 0xc8020000u : 0xc8010000u) | hi, lo, wide ? 0xc0079300u : 0xc0053c00u}, "the wait's begin tag");
			Words(cmd + 4 + wait_dw, {end, 0x342u, 0xc8000000u}, "the wait's end tag");

			Check(Gen5::AgcWaitRegMemPatchAddress(cmd, other) == 0, "PatchAddress takes the wait");
			Words(cmd, {begin, 0x342u, (wide ? 0xc8020000u : 0xc8010000u) | static_cast<uint32_t>(kOther >> 32u), static_cast<uint32_t>(kOther)},
			      "PatchAddress: the tag's address");
			Words(cmd + 6, {static_cast<uint32_t>(kOther), static_cast<uint32_t>(kOther >> 32u)}, "PatchAddress: the wait's address");
			Check(Gen5::AgcWaitRegMemPatchReference(cmd, 0x2222u) == 0 && cmd[8] == 0x2222u, "PatchReference");
			Check(Gen5::AgcWaitRegMemPatchCompareFunction(cmd, 5) == 0 && (cmd[5] & 7u) == 5u, "PatchCompareFunction");
			Check(Gen5::AgcWaitRegMemPatchMask(cmd, 0x0fu) == 0, "PatchMask");
			Check(cmd[0] == begin, "a patch leaves the tag's header");
		}
	}
	// A NOP of the same size is the tag only with the tag's register and value in its body, and only a plain NOP.
	constexpr int kInvalidPacket = static_cast<int>(0x8a6c000cu);
	{
		Buffer b;
		auto*  cmd = Gen5::AgcAcbWaitRegMem(b(), 0, 3, 0, a, 1u, 0xffu, 0);
		cmd[1]     = 0x343u;
		Check(Gen5::AgcWaitRegMemPatchAddress(cmd, other) == kInvalidPacket, "a NOP with another register is not the tag");
		cmd[1] = 0x342u;
		cmd[0] = 0xc0021004u;
		Check(Gen5::AgcWaitRegMemPatchReference(cmd, 2u) == kInvalidPacket, "a NOP with a type in bits 7:2 is not the tag");
		cmd[0] = 0xc0021000u;
		cmd[2] = 0xc9010000u;
		Check(Gen5::AgcWaitRegMemPatchMask(cmd, 2u) == kInvalidPacket, "a NOP with another tag is not the wait's");
		cmd[2] = 0xc8010000u | hi;
		Check(Gen5::AgcWaitRegMemPatchMask(cmd, 2u) == 0, "the stand-in again");
	}
	{
		Buffer b;
		auto*  nop = Gen5::AgcCbNop(b(), 4);
		Check(nop != nullptr && Gen5::AgcWaitRegMemPatchAddress(nop, other) == kInvalidPacket, "AgcCbNop is not a tag");
	}
}

// The grow callback of a chained buffer: it moves the buffer to new memory.
struct Chain {
	std::vector<uint32_t> next;
	explicit Chain(uint32_t dw): next(dw, 0xdeadbeefu) {}
};
KYTY_SYSV_ABI bool GrowMoves(Cb* cb, uint32_t /*dw*/, void* user) {
	auto* c         = static_cast<Chain*>(user);
	cb->bottom      = c->next.data();
	cb->top         = c->next.data() + c->next.size();
	cb->cursor_up   = c->next.data();
	cb->cursor_down = cb->top;
	return true;
}

// DISPATCH_INITIATOR bit 13: as given in a DCB, never in an ACB. AgcCbDispatch writes both kinds; a buffer an ACB builder
// wrote into last is an ACB, one a DCB builder wrote into last a DCB.
void TestDispatchInitiator() {
	{
		Buffer b;
		Check(Gen5::AgcDcbEventWrite(b(), 0x7, nullptr) != nullptr, "a DCB builder");
		Words(Gen5::AgcCbDispatch(b(), 1, 2, 3, 0xa038u), {0xc0031500u, 1u, 2u, 3u, 0xa079u}, "DCB dispatch: bits 15 and 13 as given");
		Words(Gen5::AgcCbDispatch(b(), 1, 1, 1, 0xffffffffu), {0xc0031500u, 1u, 1u, 1u, 0xa079u}, "DCB dispatch: the modifier masked");
	}
	{
		Buffer b;
		Check(Gen5::AgcAcbPopMarker(b()) != nullptr, "an ACB builder");
		Words(Gen5::AgcCbDispatch(b(), 1, 2, 3, 0xa038u), {0xc0031500u, 1u, 2u, 3u, 0x8079u}, "ACB dispatch: no bit 13");
		Words(Gen5::AgcCbDispatch(b(), 4, 5, 6, 0x2000u), {0xc0031500u, 4u, 5u, 6u, 0x41u}, "the next ACB dispatch too");
		const auto*      args = reinterpret_cast<const volatile void*>(kAddr);
		Words(Gen5::AgcAcbDispatchIndirect(b(), args, 0xa008u),
		      {0xc0021600u, static_cast<uint32_t>(kAddr), static_cast<uint32_t>(kAddr >> 32u), 0x8049u}, "ACB DispatchIndirect: no bit 13");

		// The same CommandBuffer set over other memory: a DCB again until an ACB builder writes into it.
		std::vector<uint32_t> other(256, 0xdeadbeefu);
		b.cb.bottom      = other.data();
		b.cb.top         = other.data() + other.size();
		b.cb.cursor_up   = other.data();
		b.cb.cursor_down = b.cb.top;
		Words(Gen5::AgcCbDispatch(b(), 1, 1, 1, 0x2000u), {0xc0031500u, 1u, 1u, 1u, 0x2041u}, "a reused CommandBuffer over other memory");
		Check(Gen5::AgcAcbPopMarker(b()) != nullptr, "an ACB builder on it");
		Words(Gen5::AgcCbDispatch(b(), 1, 1, 1, 0x2000u), {0xc0031500u, 1u, 1u, 1u, 0x41u}, "an ACB again");

		// An ACB builder that writes through a DCB one leaves the buffer an ACB; a DCB builder makes it a DCB.
		Check(Gen5::AgcAcbWaitRegMem(b(), 0, 3, 0, args, 1u, 0xffu, 0) != nullptr, "AcbWaitRegMem");
		Words(Gen5::AgcCbDispatch(b(), 1, 1, 1, 0x2000u), {0xc0031500u, 1u, 1u, 1u, 0x41u}, "still an ACB after AcbWaitRegMem");
		Check(Gen5::AgcDcbEventWrite(b(), 0x7, nullptr) != nullptr, "a DCB builder on it");
		Words(Gen5::AgcCbDispatch(b(), 1, 1, 1, 0x2000u), {0xc0031500u, 1u, 1u, 1u, 0x2041u}, "a DCB now");
	}
	{
		// An ACB the grow callback moves to new memory stays one.
		Chain  chain(256);
		Buffer b(6);
		b.cb.callback  = reinterpret_cast<Cb::Callback>(GrowMoves);
		b.cb.user_data = &chain;
		Check(Gen5::AgcAcbPopMarker(b()) != nullptr && b.used() == 3, "an ACB builder");
		auto* cmd = Gen5::AgcCbDispatch(b(), 1, 1, 1, 0x2000u);
		Check(cmd == chain.next.data(), "the dispatch lands in the new memory");
		Words(cmd, {0xc0031500u, 1u, 1u, 1u, 0x41u}, "a moved ACB's dispatch: no bit 13");
		Words(Gen5::AgcCbDispatch(b(), 1, 1, 1, 0x2000u), {0xc0031500u, 1u, 1u, 1u, 0x41u}, "and the next one in the new memory");
	}
	{
		// A DCB the grow callback moves stays a DCB.
		Chain  chain(300);
		Buffer b(6);
		b.cb.callback  = reinterpret_cast<Cb::Callback>(GrowMoves);
		b.cb.user_data = &chain;
		Check(Gen5::AgcDcbEventWrite(b(), 0x7, nullptr) != nullptr && b.used() == 2, "a DCB builder");
		Words(Gen5::AgcCbDispatch(b(), 1, 1, 1, 0x2000u), {0xc0031500u, 1u, 1u, 1u, 0x2041u}, "a moved DCB's dispatch: bit 13");
	}
}

void TestDriver() {
	Check(Gen5Driver::AgcDriverSubmitMultiDcbs(nullptr, nullptr, 0) == static_cast<int>(0x8a6d0109u), "an empty multi submit");
	Libs::LibKernel::EventQueue::KernelEvent ev;
	ev.filter = Libs::LibKernel::EventQueue::KERNEL_EVFILT_GRAPHICS;
	ev.ident  = 0;
	ev.data   = static_cast<intptr_t>((0x1234ull << 16u) | 0xff00u);
	Check(Gen5Driver::AgcDriverGetEqEventType(&ev) == ((0x1234ull << 16u) | 0xff00u), "GetEqEventType is the data");
	Check(Gen5Driver::AgcDriverGetEqContextId(&ev) == 0x1234u, "GetEqContextId is data >> 16");
}

} // namespace

int main() {
	InitSubsystems();
	TestReserve();
	TestSimpleBuilders();
	TestAtomicGdsAndPrime();
	TestMemSemaphore();
	TestMarkers();
	TestStateSlots();
	TestFlipBlocks();
	TestWaitPatches();
	TestDispatchInitiator();
	TestDriver();
	if (g_failures != 0) {
		std::fprintf(stderr, "AgcHleWordsTests: %d failed\n", g_failures);
		return 1;
	}
	std::puts("AgcHleWordsTests: all passed");
	return 0;
}
