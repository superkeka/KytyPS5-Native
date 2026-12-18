#ifndef EMULATOR_SRC_GRAPHICS_NATIVE_GPU_NATIVEPASSTHROUGH_H_
#define EMULATOR_SRC_GRAPHICS_NATIVE_GPU_NATIVEPASSTHROUGH_H_

// What the forwarder gets for a buffer that runs from the title's memory, laid out from its plan (SafeForms::Plan):
// the stream it walks (the plan's cuts) and the spans between them. Guest memory is reached only through PassthroughLayout::Guest,
// so it runs off the board on recorded buffers (tests/NativeGpuFrameReplay.cpp).

#include "graphics/native_gpu/nativePm4.h"
#include "graphics/native_gpu/nativeSafeForms.h"

#include <array>
#include <bitset>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

namespace Libs::Graphics::NativeGpu {

const std::bitset<1024>& PassthroughKeepContext();
const std::bitset<1024>& PassthroughKeepSh();

class PassthroughLayout {
public:
	struct Guest {
		std::function<size_t(uint64_t va, void* dst, size_t bytes)> read; // the bytes it could read
		std::function<bool(uint64_t va)>                            gpu_mapped;
	};
	// The forwarder's stream for a plan: its cuts in plan order, each segment a span before the cut after it, with the
	// waits it holds and the writes the copy keeps. A Call, Chain or AfterWait adds nothing (the scan has entered the
	// targets, and the passthrough puts the AfterWait's point after its wait); a pop of an empty slot is skipped (the CP's pop
	// does nothing then). WaitUntilSafe goes with the end tag and NOP after it, which the forwarder recognizes it by; the
	// segment that held them starts after them. nullptr when it could be built, else why not.
	// `stop`: the REWIND the worker cut the job at (0: none). `mec`: an ACB's plan, whose waits MEC runs on its one engine.
	const char* Lay(const SafeForms::Plan& plan, uint64_t stop, const Guest& guest, std::vector<uint32_t>* stream, bool mec = false);

	// The last plan's, for Pm4Forwarder::SetDirectSpans (which may take them).
	std::vector<DirectSpan> spans;
	std::vector<DirectWait> waits;
	std::vector<DirectReg>  regs;
	// Counted over the plans.
	uint64_t                empty_pops = 0; // pops of an empty slot left out
	uint64_t                stop_valid = 0; // plans ended at `stop` whose REWIND the scan saw valid
	std::array<uint64_t, 4> gate_items {};  // CPU-wait gates, 0x8E, REWINDs valid at the scan, REWIND gates

private:
	std::vector<size_t> m_ranges; // where the open COND_EXEC ranges begin in the stream
};

} // namespace Libs::Graphics::NativeGpu

#endif // EMULATOR_SRC_GRAPHICS_NATIVE_GPU_NATIVEPASSTHROUGH_H_
