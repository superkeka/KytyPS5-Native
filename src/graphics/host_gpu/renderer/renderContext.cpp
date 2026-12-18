#include "graphics/host_gpu/renderer/renderContext.h"

#include "common/assert.h"
#include "common/logging/log.h"
#include "graphics/guest_gpu/graphicsRun.h"
#include "graphics/native_gpu/nativeShadow.h"
#include "graphics/presentation/videoOut.h"
#include "kernel/memory.h"
#include "libs/errno.h"

#include <algorithm>
#include <cstdlib>

namespace Libs::Graphics {

RenderContext::RenderContext(GraphicContext& graphics, const std::filesystem::path& shader_store)
    : m_graphics(graphics), m_render_executor(*this), m_command_scheduler(*this, graphics),
      m_descriptor_heap(graphics, m_command_scheduler.GetMasterSemaphore()),
      m_pipeline_cache(graphics, &m_image_heap, shader_store), m_sampler_cache(graphics),
      m_buffer_cache(graphics, m_command_scheduler, m_page_manager, m_texture_cache),
      m_texture_cache(graphics, m_command_scheduler, m_page_manager, m_buffer_cache),
      m_image_heap(*this, m_page_manager), m_occlusion_queries(graphics, m_command_scheduler) {
	EXIT_NOT_IMPLEMENTED(!Common::Thread::IsMainThread());
	if (graphics.ray_query_enabled) {
		m_ray_tracing = std::make_unique<RayTracing>(*this);
	}
}

RenderContext::~RenderContext() {
	ShutdownGpu();
	m_command_scheduler.Shutdown();
}

void RenderContext::InitializeGpu(VideoOut::VideoOutDriver* video_out) {
	EXIT_IF(m_gpu != nullptr);
	m_video_out = video_out;
	m_gpu       = std::make_unique<GuestGpu>(*this);
}

void RenderContext::ShutdownGpu() {
	// The GPU object outlives the drain: a late EOP flip interrupt run there finds it no longer accepting work.
	if (m_gpu != nullptr) {
		m_gpu->Shutdown();
	}
	if (m_video_out != nullptr) {
		if (m_command_scheduler.Active()) {
			m_command_scheduler.Finish();
		}
		m_command_scheduler.DrainPriorityOperations();
	}
	m_gpu.reset();
	m_video_out = nullptr;
}

GuestGpu& RenderContext::GetGpu() const {
	EXIT_IF(m_gpu == nullptr);
	return *m_gpu;
}

VideoOut::VideoOutDriver& RenderContext::GetVideoOut() const {
	EXIT_IF(m_video_out == nullptr);
	return *m_video_out;
}

bool RenderContext::HandleFault(PageFaultAccess access, uint64_t fault_vaddr) noexcept {
	// The host reports the faulting byte, not the instruction's access width. Both caches
	// resolve its page; guessing a width can cross the end of a valid guest mapping.
	constexpr uint64_t fault_size = 1;
	if (!IsMapped(fault_vaddr, fault_size)) {
		return false;
	}
	// The access retries once the image write-backs over its page land.
	if (WaitWriteBacks(fault_vaddr, fault_size)) {
		return true;
	}
	if (access == PageFaultAccess::Write) {
		m_buffer_cache.InvalidateMemory(fault_vaddr, fault_size);
		m_texture_cache.InvalidateMemory(fault_vaddr, fault_size);
		m_image_heap.InvalidateMemory(fault_vaddr, fault_size);
	} else {
		m_buffer_cache.ReadMemory(fault_vaddr, fault_size);
	}
	return true;
}

bool RenderContext::WaitWriteBacks(uint64_t vaddr, uint64_t size) {
	const auto tick = m_texture_cache.WriteBackTick(vaddr, size);
	if (tick == 0) {
		return false;
	}
	// The GPU thread can fault inside a draw, so it submits without running deferred operations.
	if (GuestGpu::IsGpuThread()) {
		m_command_scheduler.Wait(tick);
	} else if (tick == m_command_scheduler.CurrentTick()) {
		GetGpu().SendCommandSync([this, tick] { m_command_scheduler.Wait(tick); });
	}
	m_command_scheduler.WaitPriorityOperations(tick);
	return true;
}

bool RenderContext::InvalidateMemory(uint64_t vaddr, uint64_t size, bool discard_gpu_copies) {
	// Host I/O into the range, even one running past its mapping, would fail on its inaccessible
	// pages, and a later write-back would overwrite it.
	(void)WaitWriteBacks(vaddr, size);
	if (!IsMapped(vaddr, size)) {
		return false;
	}
	if (discard_gpu_copies) {
		m_buffer_cache.DiscardGpuCopies(vaddr, size);
	} else {
		m_buffer_cache.InvalidateMemory(vaddr, size);
	}
	m_texture_cache.InvalidateMemory(vaddr, size);
	m_image_heap.InvalidateMemory(vaddr, size);
	return true;
}

uint32_t RenderContext::DownloadMemoryForDebug(uint64_t vaddr, uint64_t size) {
	const auto queued = m_texture_cache.DownloadRegionForDebug(vaddr, size);
	const auto tick   = m_command_scheduler.CurrentTick();
	m_command_scheduler.Finish();
	m_command_scheduler.WaitPriorityOperations(tick);
	return queued;
}

bool RenderContext::IsMapped(uint64_t vaddr, uint64_t size) const noexcept {
	if (!GuestRange {vaddr, size}.Valid()) {
		return false;
	}
	std::shared_lock lock(m_mapped_ranges_mutex);
	return m_mapped_ranges.Contains(vaddr, size);
}

void RenderContext::MapMemory(uint64_t vaddr, uint64_t size) {
	std::lock_guard lock(m_mapped_ranges_mutex);
	m_mapped_ranges.Add(vaddr, size);
	// In Native GPU primary mode, host Vulkan PrepareBda() never runs to drain m_bda_sync.
	if (!NativeGpu::PrimaryRendering()) {
		m_buffer_cache.QueueBdaSync(vaddr, size);
	}
}

void RenderContext::UnmapMemory(uint64_t vaddr, uint64_t size) {
	if (CommandScheduler::InDeferredOperation()) {
		EXIT("unsupported memory unmap from an asynchronous GPU completion, "
		     "addr=0x%016" PRIx64 " size=0x%016" PRIx64 "\n",
		     vaddr, size);
	}
	// The AMM window under native rendering: draws, dispatches and DMA of the title run on the GPU natively, so
	// Kyty's own caches never take ranges there, and an unmap does not wait for the GPU thread (it may be busy
	// with a whole frame's tail: AMM unmaps, and AMM maps, which clear their target first, waited 20-60 ms each,
	// behind them the title's whole APR ring).
	// KYTY_AMM_UNMAP_SYNC=1 sends these through the GPU thread as before.
	static const bool unmap_sync = [] {
		const char* v = std::getenv("KYTY_AMM_UNMAP_SYNC");
		return v != nullptr && v[0] == '1';
	}();
	if (!unmap_sync && NativeGpu::PrimaryRendering() && vaddr >= LibKernel::Memory::kExtendedMemoryBase &&
	    vaddr + size <= LibKernel::Memory::kExtendedMemoryBase + LibKernel::Memory::kExtendedMemorySize) {
		std::lock_guard lock(m_mapped_ranges_mutex);
		m_mapped_ranges.Subtract(vaddr, size);
		return;
	}
	const auto unmap = [this, vaddr, size] {
		// Check cache ownership on the GPU thread. Guest-memory callbacks can still
		// access a range with no cached data, so they must finish before it is unmapped.
		if (m_command_scheduler.Active() &&
		    (m_buffer_cache.IsRegionRegistered(vaddr, size) ||
		     m_texture_cache.IsRegionRegistered(vaddr, size) ||
		     m_command_scheduler.HasPendingPriorityOperations())) {
			const auto tick = m_command_scheduler.CurrentTick();
			m_command_scheduler.Finish();
			m_command_scheduler.WaitPriorityOperations(tick);
		}
		m_buffer_cache.InvalidateMemory(vaddr, size);
		m_texture_cache.UnmapMemory(vaddr, size);
		m_image_heap.UnmapMemory(vaddr, size);
		std::lock_guard lock(m_mapped_ranges_mutex);
		m_mapped_ranges.Subtract(vaddr, size);
	};
	// Shutdown still owns the GPU while queued rendering drains, but its command lane no
	// longer accepts external work. Use the guest GPU's state for the teardown route.
	if (m_gpu == nullptr || m_gpu->IsStopping()) {
		unmap();
		return;
	}
	m_gpu->SendCommandSync(unmap);
}

void RenderContext::PrepareBda() {
	[[maybe_unused]] static const bool logged = [] {
		Log::WriteToConsoleAndLog("GPU: using buffer device address (BDA) shader memory access.\n");
		return true;
	}();
	std::shared_lock lock(m_mapped_ranges_mutex);
	m_buffer_cache.SynchronizeBda(m_mapped_ranges);
	m_fault_process_pending = true;
}

void RenderContext::RunGarbageCollector() {
	if (m_fault_process_pending) {
		m_fault_process_pending = false;
		m_buffer_cache.ProcessFaultBuffer();
	}
	m_image_heap.RunGarbageCollector();
	m_texture_cache.ProcessDownloadImages();
	m_texture_cache.RunGarbageCollector();
	m_buffer_cache.RunGarbageCollector();
	if (m_ray_tracing) {
		m_ray_tracing->RunGarbageCollector();
	}
}

void RenderContext::AddInterruptEq(LibKernel::EventQueue::KernelEqueue eq, int event_id) {
	Common::LockGuard lock(m_interrupt_mutex);

	auto it = std::find_if(
	    m_interrupt_eqs.begin(), m_interrupt_eqs.end(),
	    [eq, event_id](const auto& entry) { return entry.eq == eq && entry.event_id == event_id; });
	if (it != m_interrupt_eqs.end()) {
		return;
	}

	m_interrupt_eqs.push_back({eq, event_id});
}

void RenderContext::DeleteInterruptEq(LibKernel::EventQueue::KernelEqueue eq, int event_id) {
	Common::LockGuard lock(m_interrupt_mutex);

	auto it = std::find_if(
	    m_interrupt_eqs.begin(), m_interrupt_eqs.end(),
	    [eq, event_id](const auto& entry) { return entry.eq == eq && entry.event_id == event_id; });
	if (it == m_interrupt_eqs.end()) {
		return;
	}

	m_interrupt_eqs.erase(it);
}

// Every guest end-of-pipe interrupt, from Kyty's command processor or the native tracker, is sorted
// here first. A context with bit 27 set is the system's, by its category in
// bits 20-26: 0 is an EOP flip's (sceVideoOutSubmitEopFlip), which submits that flip; 2 goes to the
// title as event 0x87 + (context & 0xfffff) when that is below 3; the others are the system's own.
// Only the rest reach the title's event queues under their own id.
// The data of a GPU event as a title gets it: the interrupt context in bits 16 and up, 0xff for
// the class and VMID, then the ring the interrupt came from (queue | pipe << 3 | me << 5). The graphics
// ring is ME 0 (queue 1 for a context with bits 28-30 set); a compute queue 0x20..0x57 is one hardware queue of ME 1
// and 2 in order.
static uint64_t InterruptEventData(int event_id, uint32_t context_id) {
	uint32_t ring = 0;
	if (event_id >= 0x20 && event_id < 0x58) {
		const auto i    = static_cast<uint32_t>(event_id - 0x20);
		const uint32_t me    = 1u + i / 32u;
		const uint32_t pipe  = (i % 32u) / 8u;
		const uint32_t queue = i % 8u;
		ring                 = queue | (pipe << 3u) | (me << 5u);
	} else if ((context_id & 0x70000000u) != 0) {
		ring = 1;
	}
	return (static_cast<uint64_t>(context_id & 0x0fffffffu) << 16u) | 0xff00u | ring;
}

void RenderContext::TriggerInterrupt(int event_id, uint32_t context_id) {
	const int ring_event = event_id; // the ring the interrupt came from, for the event's data
	if ((context_id & 0x08000000u) != 0) {
		const uint32_t category = (context_id >> 20u) & 0x7fu;
		if (category == 0) {
			if (m_video_out != nullptr && m_gpu != nullptr) {
				(void)m_video_out->EopFlip(context_id);
			}
			return;
		}
		if (category != 2 || (context_id & 0xfffffu) >= 3) {
			return;
		}
		event_id = static_cast<int>(0x87u + (context_id & 0xfffffu));
	}

	std::vector<InterruptEqRegistration> registrations;
	{
		Common::LockGuard lock(m_interrupt_mutex);
		for (const auto& registration: m_interrupt_eqs) {
			if (registration.event_id == event_id) {
				registrations.push_back(registration);
			}
		}
	}

	for (const auto& registration: registrations) {
		const auto result = LibKernel::EventQueue::KernelTriggerEvent(
		    registration.eq, static_cast<uintptr_t>(registration.event_id),
		    LibKernel::EventQueue::KERNEL_EVFILT_GRAPHICS,
		    reinterpret_cast<void*>(static_cast<uintptr_t>(InterruptEventData(ring_event, context_id))));
		if (result == LibKernel::KERNEL_ERROR_EBADF || result == LibKernel::KERNEL_ERROR_ENOENT) {
			DeleteInterruptEq(registration.eq, registration.event_id);
			continue;
		}
		EXIT_NOT_IMPLEMENTED(result != OK);
	}
}

} // namespace Libs::Graphics
