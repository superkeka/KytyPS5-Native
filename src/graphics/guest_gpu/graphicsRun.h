#ifndef EMULATOR_INCLUDE_EMULATOR_GRAPHICS_GRAPHICSRUN_H_
#define EMULATOR_INCLUDE_EMULATOR_GRAPHICS_GRAPHICSRUN_H_

#include "common/abi.h"
#include "common/common.h"
#include "common/threads.h"
#include "common/uniqueFunction.h"
#include "graphics/guest_gpu/command_processor/commandProcessor.h"

#include <array>
#include <atomic>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <semaphore>
#include <span>
#include <thread>

namespace Libs::Graphics {

class RenderContext;

class GuestGpu final {
public:
	explicit GuestGpu(RenderContext& renderer);
	~GuestGpu();
	KYTY_CLASS_NO_COPY(GuestGpu);

	void               Shutdown();
	[[nodiscard]] bool IsStopping();
	void               SendCommand(Common::UniqueFunction<void>&& command);
	void               SendCommandSync(Common::UniqueFunction<void>&& command);
	// Retries blocked submissions now instead of after the 100 ms stall timeout.
	void               Wake();

	// Submitted command memory is borrowed and must remain valid until GPU execution completes.
	// `flip_watermark`: NextFlipRequestId() when the guest submitted the buffer (default: now), for
	// its waits for a flip (CommandProcessor::WaitSafeForRendering).
	void Submit(std::span<const uint32_t> commands, uint64_t flip_watermark = UINT64_MAX);
	void SubmitCompute(uint32_t queue, std::span<const uint32_t> commands, uint64_t flip_watermark = UINT64_MAX);
	void SubmitFlipPreparation(uint64_t request_id);
	// A DCB's flip the GPU has just passed (native labels, from the tracker): prepared on the GPU
	// thread ahead of queued submissions, as the PS5 kernel queues it from the end-of-pipe interrupt.
	void SubmitEopFlip(int handle, int index, int flip_mode, int64_t flip_arg);
	// The same for a flip reserved by VideoOutDriver::SubmitEopFlip, whose end-of-pipe interrupt
	// (VideoOutDriver::EopFlip) has just arrived. False when the GPU is shutting down: the flip is
	// dropped (never shown).
	bool SubmitEopFlipRequest(uint64_t request_id);
	// Native rendering, from the pipeline's worker (VideoOutDriver::EopFlipAhead): the presenter's passes of
	// the reserved EOP flip with interrupt context `ctx` are recorded and submitted on the GPU thread, ahead of
	// queued submissions, and the caller waits for that. False when the GPU thread did not get to it within a
	// few milliseconds (the passes are then queued whenever it does) or no longer takes work.
	bool SubmitEopFlipAhead(uint32_t ctx);
	// Host work that records into Kyty's current command buffer on the GPU thread, like a CPU flip's
	// preparation (it does not wait behind the native pipeline): `record` runs there and returns a
	// result, and `after` gets that result once the command buffer has completed. Used by VideoOut to
	// draw the system overlay over a display buffer that was shown directly (without Vulkan). False,
	// and nothing runs, when the GPU no longer accepts work.
	bool SubmitHostTask(std::function<void*(CommandBuffer&)> record, std::function<void(void*)> after);
	// Insert an ordered graphics drain; only a previous suspend point can block the caller.
	void SuspendPoint();
	// Wait for guest command processing, including all compute queues (not native GPU completion).
	void              WaitForIdle();
	[[nodiscard]] int GetFrameNum() const;

	[[nodiscard]] static bool IsGpuThread() noexcept;

private:
	static constexpr uint32_t ComputePipeCount     = 7;
	static constexpr uint32_t QueuesPerComputePipe = 8;
	static constexpr uint32_t ComputeQueueCount    = ComputePipeCount * QueuesPerComputePipe;
	static constexpr uint32_t ComputeQueueBase     = 0x20;
	static constexpr uint32_t QueueCount           = 1 + ComputeQueueCount;

	enum class SubmissionType { Commands, FlipPreparation, SuspendPoint, EopFlip, HostTask };

	struct Submission {
		SubmissionType            type     = SubmissionType::Commands;
		uint32_t                  queue_id = 0;
		std::span<const uint32_t> commands;
		Pm4Execution              execution;
		bool                      started          = false;
		bool                      blocked          = false;
		uint64_t                  flip_request_id  = 0;           // FlipPreparation; EopFlip if reserved
		int                       eop_flip[3]      = {};          // EopFlip: handle, index, mode
		int64_t                   eop_flip_arg     = 0;
		uint64_t                  flip_watermark   = UINT64_MAX;  // NextFlipRequestId() at submission
		uint64_t                  blocked_since_ms = 0;           // first time Process left it unfinished
		bool                      blocked_logged   = false;
		uint32_t                  flip_ahead_ctx   = 0;           // EopFlip: the passes of this flip, ahead of it
		std::shared_ptr<std::binary_semaphore> flip_ahead_done;   // released when they are submitted
		std::function<void*(CommandBuffer&)> host_record;  // HostTask
		std::function<void(void*)>           host_after;   // HostTask
	};

	void              Enqueue(Submission submission);
	// Front of a queue, behind the end-of-pipe flips already there (in arrival order): a flip whose
	// interrupt came first is prepared first, and a submission that is put back unfinished does not
	// go in front of a flip it may wait for. Caller holds m_queue_mutex.
	static void       InsertAfterEopFlips(std::deque<Submission>& queue, Submission&& submission);
	void              ProcessCommands();
	bool              Process(Submission& submission);
	static void       ThreadRun(void* data);
	CommandProcessor& GetProcessor(uint32_t queue_id);

	RenderContext&                                 m_renderer;
	Common::Mutex                                  m_queue_mutex;
	std::mutex                                     m_shutdown_mutex;
	Common::CondVar                                m_work_available;
	Common::CondVar                                m_idle;
	std::array<std::deque<Submission>, QueueCount> m_queues;
	std::deque<Common::UniqueFunction<void>>       m_commands;
	std::atomic_uint32_t                           m_pending_commands {0};
	uint32_t                                       m_next_queue        = 0;
	uint32_t                                       m_submission_count  = 0;
	bool                                           m_processing        = false;
	bool                                           m_accepting         = true;
	bool                                           m_drained           = false; // the thread ran everything and stopped
	bool                                           m_stopping          = false;
	bool                                           m_wake_pending      = false;
	bool                                           m_shutdown_complete = false;
	// Completion callbacks can outlive GuestGpu during renderer shutdown.
	// How many suspend points (frames) the guest may run ahead of Kyty's command processor: 1, or
	// KYTY_NATIVE_GPU_FRAMES_AHEAD in native primary mode.
	static std::ptrdiff_t SuspendPointsAhead();
	std::shared_ptr<std::counting_semaphore<8>> m_suspend_point_ready =
	    std::make_shared<std::counting_semaphore<8>>(SuspendPointsAhead());

	std::unique_ptr<CommandProcessor>                                m_gfx_cp;
	std::array<std::unique_ptr<CommandProcessor>, ComputeQueueCount> m_compute_cp;

	std::atomic_int m_done_num = 0;
	std::jthread    m_thread;

	friend class CommandProcessor;
};
} // namespace Libs::Graphics

#endif /* EMULATOR_INCLUDE_EMULATOR_GRAPHICS_GRAPHICSRUN_H_ */
