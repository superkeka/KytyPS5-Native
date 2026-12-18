#ifndef EMULATOR_SRC_GRAPHICS_NATIVE_GPU_NATIVERECORD_H_
#define EMULATOR_SRC_GRAPHICS_NATIVE_GPU_NATIVERECORD_H_

// A title's buffers for a few flips, each with the guest memory its scan and forwarding read: what
// native_gpu_frame_replay runs again off the GPU, to see what our CPU work on a frame costs from build to build.
// Started by the control socket ("record N"); the file is the title's data and stays on the machine.

#include "graphics/native_gpu/nativePm4.h"
#include "graphics/native_gpu/nativeSafeForms.h"

#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace Libs::Graphics::NativeGpu {

// The file: kRecordMagic, then per buffer a RecordBuffer, its ranges (RecordRange, then their bytes, each padded to 8),
// its PlanWait answers (a byte each, padded to 8) and the label addresses of `known`.
constexpr uint64_t kRecordMaxBytes = 512u << 20u;
constexpr char     kRecordMagic[8] = {'K', 'Y', 'T', 'Y', 'R', 'E', 'C', '2'};
struct RecordBuffer {
	uint64_t frame    = 0;
	uint64_t va       = 0;
	uint64_t stop     = 0; // Options::stop_va
	uint64_t mark     = 0; // the scan's number, and the last one the GPU had finished (GpuWrittenBytes)
	uint64_t finished = 0;
	uint32_t dwords   = 0;
	uint32_t slot     = 0; // the ring: 0 graphics, else a compute queue's
	uint32_t pushed   = 0; // Options::slot_pushed
	uint32_t flips    = 0; // frames shown since the buffer before it
	uint32_t ranges   = 0;
	uint32_t plans    = 0;
	uint32_t known    = 0; // addresses Options::gpu_elsewhere said yes to
	uint32_t pad      = 0;
};
struct RecordRange {
	uint64_t va    = 0;
	uint64_t bytes = 0;
};

// Used under the owner's lock but for Start and On.
class BufferRecorder {
public:
	using Read = std::function<size_t(uint64_t va, void* dst, size_t bytes)>;

	static BufferRecorder& Instance();

	// Records the buffers of the next `flips` flips into `path` (fewer past kRecordMaxBytes).
	void               Start(uint32_t flips, std::string path);
	// A frame is shown (any thread).
	void               Flip() { m_shown.fetch_add(1, std::memory_order_relaxed); }
	[[nodiscard]] bool On() const { return m_left.load(std::memory_order_acquire) != 0; }

	// The buffer at hand: a graphics one, or a compute one, which the session can take between the parts of a graphics one.
	void Use(bool compute) { m_now = &m_open[compute ? 1 : 0]; }
	// It begins.
	void Begin();
	// Guest memory [va, +bytes) was read for it.
	void Touch(uint64_t va, uint64_t bytes) {
		if (bytes != 0) {
			m_now->ranges.emplace_back(va, bytes);
		}
	}
	// A part of it was planned: the words its waits poll. Its memory is kept here, before the title goes on.
	void Planned(const SafeForms::Plan& plan, const Read& read);
	// LabelOracle::PlanWait answered for it.
	void Answer(LabelOracle::Plan plan) { m_now->plans.push_back(static_cast<uint8_t>(plan)); }
	// Options::gpu_elsewhere said yes for it.
	void Known(uint64_t addr) { m_now->known.push_back(addr); }
	// Whole: written out (frame to pushed from `b`).
	void Done(const RecordBuffer& b);

private:
	struct Open {
		std::vector<std::pair<uint64_t, uint64_t>> ranges; // va, bytes: read, not kept yet
		std::vector<RecordRange>                   kept;
		std::vector<uint64_t>                      bytes; // theirs
		std::vector<uint8_t>                       plans;
		std::vector<uint64_t>                      known;
	};
	std::atomic<uint32_t> m_left {0};
	std::atomic<uint32_t> m_shown {0}; // since the buffer written last
	std::FILE*            m_file = nullptr;
	std::string           m_path;
	std::array<Open, 2>   m_open;
	Open*                 m_now     = m_open.data();
	uint32_t              m_buffers = 0;
	uint64_t              m_written = 0;
};

} // namespace Libs::Graphics::NativeGpu

#endif // EMULATOR_SRC_GRAPHICS_NATIVE_GPU_NATIVERECORD_H_
