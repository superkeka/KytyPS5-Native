#ifndef EMULATOR_SRC_GRAPHICS_NATIVE_GPU_NATIVESUBMIT_H_
#define EMULATOR_SRC_GRAPHICS_NATIVE_GPU_NATIVESUBMIT_H_

#include "graphics/native_gpu/gemBacking.h" // KYTY_GEM_BACKING_SUPPORTED + amdgpu uAPI headers
#include "graphics/native_gpu/nativeKfd.h"
#include "graphics/native_gpu/nativePm4.h"

// Submits a forwarded IB to the amdgpu gfx ring for the BC-250 native backend, on the same DRM
// file whose GPU VM holds the guest memory bindings (GemBacking::DrmFd()). Only real Linux with the
// amdgpu uAPI has it; elsewhere this header is empty and the shadow hook compiles to a no-op.

#if KYTY_GEM_BACKING_SUPPORTED

#include <sched.h>
#include <signal.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <bitset>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <ctime>
#include <functional>
#include <span>
#include <string>
#include <thread>
#include <vector>

namespace Libs::Graphics::NativeGpu {

// Which amdgpu ring a submission runs on. The default is the gfx ring; compute rings are
// AMDGPU_HW_IP_COMPUTE, ip_instance 0, ring index a bit set in NativeSubmitter::ComputeRingMask().
// Outside the class: a default argument of the class's own member functions cannot use a nested
// type's default member initializers.
struct NativeRingTarget {
	uint32_t ip_type = AMDGPU_HW_IP_GFX;
	uint32_t ring    = 0;
};

// amdgpu_drm.h's AMDGPU_IB_FLAG_EMIT_MEM_SYNC (Linux 5.11), for older headers.
constexpr uint32_t kIbFlagEmitMemSync = 1u << 6u;

class NativeSubmitter {
public:
	// The IB lives at a GPU VA above every guest range (guest memory tops out well below this and
	// the extended-memory aperture is at 0x80000000000; the device's low VA range reaches
	// 0x800000000000, so this sits clear of both).
	static constexpr uint64_t kIbVa      = 0x400000000000ull;
	// 128 slots of ~512 KiB in async mode: a KFD queue waiting on a label keeps the slots of its IBs, and
	// a title with many compute queues (some have a dozen) must not leave the next gfx
	// IB, the one that writes that label, without a slot. Longer IBs take several slots.
	static constexpr uint64_t kIbSize    = 64ull * 1024 * 1024;
	static constexpr uint32_t kSlots     = 128;
	// The last bytes of the IB buffer are a scratch area the IB itself may write into (pipeline
	// statistics samples); IBs must stay below it.
	// 4 KiB of scratch slots, then five 32 KiB rings of GPU clock pairs (Pm4Forwarder::SetGpuTimes): the gfx ring's
	// buffers, waits and what follows its waits, the ACBs' buffers and waits.
	static constexpr uint64_t kScratchSize = 4096 + 163840;
	static constexpr uint64_t kSlotSize    = ((kIbSize - kScratchSize) / kSlots) & ~0xfffull;
	// CP register shadowing's buffer S (Pm4Forwarder::SetCpShadow) in the gap between the last slot and the
	// scratch area: the IB buffer is uncached for the GPU, CPU-mapped and in every CS's BO list, and no write of
	// a 16-bit register offset of any class leaves it (kCpShadowBytes), followed by 4 KiB kept for a pushed
	// context. Sync mode's IBs stay below it too.
	static constexpr uint64_t kCpShadowOffset  = kSlots * kSlotSize;
	static constexpr uint64_t kCpShadowReserve = kCpShadowReserveBytes; // S, then the save area P of a pushed context
	static_assert(kCpShadowOffset + kCpShadowReserve <= kIbSize - kScratchSize, "S fits between the slots and the scratch area");
	// S in VRAM (CreateCpShadowVram): right after the IB buffer's VA.
	static constexpr uint64_t kCpShadowVramVa   = kIbVa + kIbSize;
	static constexpr uint64_t kCpShadowVramSize = (kCpShadowReserve + 0xffffull) & ~0xffffull;
	// Extra DRM_IOCTL_AMDGPU_CS attempts spent waiting out a userptr revalidation (-EFAULT).
	static constexpr int      kCsRetries = 64;

	using RingTarget = NativeRingTarget;

	struct Result {
		bool   submitted = false; // the CS ioctl was accepted
		bool   completed = false; // the fence signalled before the timeout
		bool   timed_out = false; // the wait timed out
		bool   reset     = false; // the context reported a reset/guilty state afterwards
		int    err       = 0;     // negative errno from a failed ioctl
		double seconds   = 0.0;   // submit -> fence wall time
		double cs_seconds = 0.0;  // time spent inside the CS ioctl(s), retries included
		int    retries   = 0;     // extra CS attempts spent on userptr revalidation (EFAULT)
		uint64_t seq       = 0;     // async mode: the submission to wait for
	};

	// Allocates a context and the IB buffer on `drm_fd`. Returns nullptr on failure. With `gem` and
	// KYTY_NATIVE_GPU_KFD_QUEUES=1 the IB buffer is a KFD buffer, so KFD queues can run IBs from it too.
	static NativeSubmitter* Create(int drm_fd, GemBacking* gem = nullptr) {
		union drm_amdgpu_ctx ctx;
		std::memset(&ctx, 0, sizeof(ctx));
		ctx.in.op = AMDGPU_CTX_OP_ALLOC_CTX;
		if (Ioctl(drm_fd, DRM_IOCTL_AMDGPU_CTX, &ctx) != 0) {
			std::fprintf(stderr, "NativeSubmitter: context alloc failed: %s\n", std::strerror(errno));
			return nullptr;
		}

		auto* self     = new NativeSubmitter();
		self->m_drm_fd = drm_fd;
		self->m_ctx    = ctx.out.alloc.ctx_id;
		self->m_gem    = gem;

		// KYTY_NATIVE_GPU_KFD_IB=0 keeps the render-node IB buffer (and with it no KFD queue).
		const char* kfd_ib  = std::getenv("KYTY_NATIVE_GPU_KFD_IB");
		const bool  use_kfd = gem != nullptr && KfdQueuesWanted() && gem->KfdFd() >= 0 && (kfd_ib == nullptr || kfd_ib[0] != '0');
		if (!(use_kfd ? self->CreateKfdIb() : self->CreateIb())) {
			delete self;
			return nullptr;
		}
		self->CreateCpShadowVram();
		self->CreateFlushVm();
		self->QueryComputeRings();
		// Every job gets the GDS the PS5 kernel gives a title's VMID, 48 KiB from base 0, with no GWS or OA, in
		// every mode (primary mode has had it since 26.10): GDS data in RELEASE_MEM, DMA_DATA to or from GDS and
		// shaders that use GDS then run natively. With the whole GDS, GWS and OA partitions in every submission
		// (so amdgpu reprograms them for each job) the BC-250 hung within ~30 s in any title,
		// even when no packet or shader used GDS; those partitions were what hung. KYTY_NATIVE_GPU_GDS=0 gives no
		// partition (such packets and shaders stay on Kyty), =1 the whole partitions, "gds=<bytes>,gws=<n>,oa=<n>"
		// chosen sizes (0 or absent: none of that resource).
		const char* opt = std::getenv("KYTY_NATIVE_GPU_GDS");
		if (opt == nullptr) {
			opt = "gds=49152,gws=0,oa=0";
		}
		if (opt != nullptr && opt[0] != '\0' && opt[0] != '0') {
			self->CreateGds(opt);
		}
		return self;
	}

	~NativeSubmitter() {
		// Every queue off before any of their buffers goes (DestroyKfdQueues flushes the KFD TLBs in between).
		DestroyKfdQueues();
		delete m_kfd_relay;
		m_kfd_relay = nullptr;
		for (KfdQueue*& q: m_kfd_queue) {
			delete q;
			q = nullptr;
		}
		for (uint32_t h: m_gds_handles) {
			struct drm_gem_close c;
			std::memset(&c, 0, sizeof(c));
			c.handle = h;
			Ioctl(m_drm_fd, DRM_IOCTL_GEM_CLOSE, &c);
		}
		if (m_flush_fd >= 0) {
			::close(m_flush_fd);
		}
		if (m_shadow_va != 0) {
			struct drm_amdgpu_gem_va v;
			std::memset(&v, 0, sizeof(v));
			v.handle     = m_shadow_handle;
			v.operation  = AMDGPU_VA_OP_UNMAP;
			v.va_address = m_shadow_va;
			v.map_size   = kCpShadowVramSize;
			Ioctl(m_drm_fd, DRM_IOCTL_AMDGPU_GEM_VA, &v);
		}
		if (m_shadow_cpu != nullptr) {
			::munmap(m_shadow_cpu, kCpShadowVramSize);
		}
		if (m_shadow_handle != 0) {
			struct drm_gem_close c;
			std::memset(&c, 0, sizeof(c));
			c.handle = m_shadow_handle;
			Ioctl(m_drm_fd, DRM_IOCTL_GEM_CLOSE, &c);
		}
		if (m_ib_va != 0) {
			VaOp(AMDGPU_VA_OP_UNMAP, m_ib_handle, m_ib_va);
		}
		if (m_ib_cpu != nullptr) {
			::munmap(m_ib_cpu, kIbSize);
		}
		if (m_ib_kfd_handle != 0) {
			m_gem->FreeKfdBuffer(m_ib_handle, m_ib_dmabuf, m_ib_kfd_handle);
		} else if (m_ib_handle != 0) {
			struct drm_gem_close c;
			std::memset(&c, 0, sizeof(c));
			c.handle = m_ib_handle;
			Ioctl(m_drm_fd, DRM_IOCTL_GEM_CLOSE, &c);
		}
		if (m_ctx != 0) {
			union drm_amdgpu_ctx ctx;
			std::memset(&ctx, 0, sizeof(ctx));
			ctx.in.op     = AMDGPU_CTX_OP_FREE_CTX;
			ctx.in.ctx_id = m_ctx;
			Ioctl(m_drm_fd, DRM_IOCTL_AMDGPU_CTX, &ctx);
		}
	}

	[[nodiscard]] uint64_t ScratchVa() const { return m_ib_va + kIbSize - kScratchSize; }
	// The display copy's code and descriptors (Pm4Forwarder::SetDisplayCopies): the 4 KiB right below the scratch
	// area, in what S leaves of the gap. Like the rest of the IB buffer it is CPU-mapped, executable for the GPU and
	// in every CS's BO list.
	static constexpr uint64_t kDisplayCopySize = 4096;
	static_assert(kCpShadowOffset + kCpShadowReserve <= kIbSize - kScratchSize - kDisplayCopySize, "the display copy area fits after S");
	[[nodiscard]] uint64_t          DisplayCopyVa() const { return ScratchVa() - kDisplayCopySize; }
	[[nodiscard]] volatile uint8_t* DisplayCopyCpu() const {
		return static_cast<volatile uint8_t*>(m_ib_cpu) + kIbSize - kScratchSize - kDisplayCopySize;
	}
	// A job of the display copy's own, for a flip that came without the pass in a command buffer (a flip a title
	// submits from the CPU): `ib`, a multiple of 8 dwords, runs on compute ring 0 of amdgpu's from the display copy
	// area and is waited for. amdgpu ends the job with its fence, which comes after the job's shaders and writes
	// the caches back. One at a time (the caller's lock).
	static constexpr uint64_t kDisplayCopyIbOffset = 2304; // after the code (256 bytes) and 32 pairs of descriptors
	static constexpr size_t   kDisplayCopyIbDwords = 256;
	bool RunDisplayCopy(std::span<const uint32_t> ib, const std::vector<uint32_t>& bo_handles, double timeout_sec) {
		if (ib.empty() || ib.size() > kDisplayCopyIbDwords || (ib.size() & 7u) != 0) {
			return false;
		}
		auto* to = reinterpret_cast<volatile uint32_t*>(DisplayCopyCpu() + kDisplayCopyIbOffset);
		for (size_t i = 0; i < ib.size(); i++) {
			to[i] = ib[i];
		}
		__sync_synchronize();
		return RunComputeIb(DisplayCopyVa() + kDisplayCopyIbOffset, static_cast<uint32_t>(ib.size()), bo_handles, timeout_sec);
	}

	// A small job of Kyty's own on compute ring 0 of amdgpu's, with every buffer in `bo_handles`, waited for at most
	// `timeout_sec`. amdgpu's fence after it writes the caches back. True when it ran.
	bool RunComputeIb(uint64_t ib_va, uint32_t ib_dw, const std::vector<uint32_t>& bo_handles, double timeout_sec) {
		drm_amdgpu_cs_chunk_ib info;
		std::memset(&info, 0, sizeof(info));
		info.va_start    = ib_va;
		info.ib_bytes    = ib_dw * 4u;
		info.ip_type     = AMDGPU_HW_IP_COMPUTE;
		info.ip_instance = 0;
		info.ring        = 0;
		std::vector<drm_amdgpu_bo_list_entry> entries;
		entries.reserve(bo_handles.size() + m_gds_handles.size() + 1);
		drm_amdgpu_bo_list_entry e;
		std::memset(&e, 0, sizeof(e));
		e.bo_handle = m_ib_handle;
		entries.push_back(e);
		for (uint32_t h: m_gds_handles) {
			e.bo_handle = h;
			entries.push_back(e);
		}
		for (uint32_t h: bo_handles) {
			e.bo_handle = h;
			entries.push_back(e);
		}
		struct drm_amdgpu_bo_list_in list;
		std::memset(&list, 0, sizeof(list));
		list.operation    = ~0u;
		list.list_handle  = ~0u;
		list.bo_number    = static_cast<uint32_t>(entries.size());
		list.bo_info_size = sizeof(entries[0]);
		list.bo_info_ptr  = reinterpret_cast<uintptr_t>(entries.data());
		std::array<drm_amdgpu_cs_chunk, 2> chunks;
		std::memset(chunks.data(), 0, sizeof(chunks));
		chunks[0].chunk_id   = AMDGPU_CHUNK_ID_IB;
		chunks[0].length_dw  = sizeof(info) / 4;
		chunks[0].chunk_data = reinterpret_cast<uintptr_t>(&info);
		chunks[1].chunk_id   = AMDGPU_CHUNK_ID_BO_HANDLES;
		chunks[1].length_dw  = sizeof(list) / 4;
		chunks[1].chunk_data = reinterpret_cast<uintptr_t>(&list);
		const std::array<uint64_t, 2> chunk_ptrs = {reinterpret_cast<uintptr_t>(&chunks[0]), reinterpret_cast<uintptr_t>(&chunks[1])};
		union drm_amdgpu_cs cs;
		std::memset(&cs, 0, sizeof(cs));
		cs.in.ctx_id     = m_ctx;
		cs.in.num_chunks = 2;
		cs.in.chunks     = reinterpret_cast<uintptr_t>(chunk_ptrs.data());
		int r = 0;
		for (int attempt = 0; attempt <= kCsRetries; attempt++) {
			r = Ioctl(m_drm_fd, DRM_IOCTL_AMDGPU_CS, &cs);
			if (r != -EFAULT) {
				break;
			}
			struct timespec nap = {0, 500000};
			nanosleep(&nap, nullptr);
		}
		if (r != 0) {
			return false;
		}
		union drm_amdgpu_wait_cs w;
		std::memset(&w, 0, sizeof(w));
		struct timespec ts;
		clock_gettime(CLOCK_MONOTONIC, &ts);
		w.in.handle  = cs.out.handle;
		w.in.timeout = static_cast<uint64_t>(ts.tv_sec) * 1000000000ull + static_cast<uint64_t>(ts.tv_nsec) +
		               static_cast<uint64_t>(timeout_sec * 1e9);
		w.in.ip_type = AMDGPU_HW_IP_COMPUTE;
		w.in.ring    = 0;
		w.in.ctx_id  = m_ctx;
		return Ioctl(m_drm_fd, DRM_IOCTL_AMDGPU_WAIT_CS, &w) == 0 && w.out.status == 0;
	}
	[[nodiscard]] uint64_t CpShadowVa() const { return m_shadow_va != 0 ? m_shadow_va : m_ib_va + kCpShadowOffset; }
	[[nodiscard]] volatile uint32_t* CpShadowCpu() const {
		return reinterpret_cast<volatile uint32_t*>(m_shadow_cpu != nullptr ? static_cast<uint8_t*>(m_shadow_cpu)
		                                                                      : static_cast<uint8_t*>(m_ib_cpu) + kCpShadowOffset);
	}
	// amdgpu preempts gfx IBs in the middle (mid command buffer preemption: amdgpu.mcbp=1, or SR-IOV): another
	// process could then run inside one of our jobs, with our CP shadow enables on.
	[[nodiscard]] bool MidIbPreemption() const {
		struct drm_amdgpu_info_device dev;
		std::memset(&dev, 0, sizeof(dev));
		struct drm_amdgpu_info request;
		std::memset(&request, 0, sizeof(request));
		request.return_pointer = reinterpret_cast<uintptr_t>(&dev);
		request.return_size    = sizeof(dev);
		request.query          = AMDGPU_INFO_DEV_INFO;
		if (Ioctl(m_drm_fd, DRM_IOCTL_AMDGPU_INFO, &request) != 0) {
			return true; // unknown: assume it does
		}
		constexpr uint64_t kPreemption = 0x2; // AMDGPU_IDS_FLAGS_PREEMPTION, set while adev->gfx.mcbp
		return (dev.ids_flags & kPreemption) != 0;
	}

	// True when every submission owns the GFX partition of GDS (and its GWS and OA), so guest
	// packets and shaders that use GDS can run natively.
	[[nodiscard]] bool HasGds() const { return m_gds_size != 0; }
	// AMDGPU_INFO_HW_IP_INFO available_rings for compute, ip_instance 0. 0 when the kernel has none.
	[[nodiscard]] uint32_t ComputeRingMask() const { return m_compute_rings; }
	[[nodiscard]] uint32_t GfxRingMask() const { return m_gfx_rings; }
	[[nodiscard]] uint32_t GdsSize() const { return m_gds_size; }
	// Each gfx IB starts with amdgpu's cache invalidate (AMDGPU_IB_FLAG_EMIT_MEM_SYNC): IBs that call
	// into guest command buffers the CPU has rewritten (Pm4Forwarder::SetDirectRuns).
	void SetGfxMemSync(bool on) { m_gfx_mem_sync = on; }
	// How many KFD queues EnableKfdQueues can give (ring indexes 0 .. this - 1).
	static constexpr uint32_t MaxKfdQueues() { return kMaxKfdQueues; }
	// How many KFD queues EnableKfdQueues created (indexes 0 .. this - 1).
	[[nodiscard]] uint32_t KfdQueueCount() const { return m_kfd_count; }
	// KFD's queue priority (0-15) for ring index `ring`'s queue, set before its first submission.
	void SetKfdQueuePriority(uint32_t ring, uint32_t priority) {
		if (ring < kMaxKfdQueues) {
			m_kfd_priority[ring] = std::min(priority, 15u);
		}
	}
	// Called with the ring index after each KFD queue is created (it is mapped to a hardware queue by
	// then), on the submitting thread.
	void SetKfdQueueHook(std::function<void(uint32_t)> hook) { m_kfd_queue_hook = std::move(hook); }
	// Each KFD queue raises an EOP interrupt with context id `base | ring index` once created, which the
	// EOP log shows with the hardware queue it runs on (0: none).
	// The queues created already raise theirs now. Call it on the submitting thread.
	void SetKfdCalibration(uint32_t base) {
		m_kfd_calibration = base;
		for (uint32_t ring = 0; ring < kMaxKfdQueues && base != 0; ring++) {
			if (m_kfd_queue[ring] != nullptr) {
				m_kfd_queue[ring]->RaiseCalibration(base | ring);
			}
		}
	}
	// True when compute ring index `ring` runs on a KFD queue (or will, on its first submission).
	[[nodiscard]] bool OnKfdQueue(uint32_t ring) const { return ring < kMaxKfdQueues && (m_kfd_rings & (1u << ring)) != 0; }
	// One more KFD queue, past the guest queues' indexes, that only relays points of the other rings to a
	// KFD event (KfdQueue::RelayInterrupt): on the stock amdgpu only KFD queues' interrupts reach one.
	// After EnableKfdQueues; true once the queue runs.
	bool CreateKfdRelay() {
		if (m_kfd_relay == nullptr && m_kfd_count != 0) {
			// 256 KiB: some 4000 points outstanding, a few frames of a title's interrupts.
			m_kfd_relay = KfdQueue::Create(m_gem->KfdFd(), m_gem->KfdGpuId(), m_drm_fd, kKfdQueueVa + kMaxKfdQueues * kKfdQueueStride,
			                               15, 256 * 1024, m_kfd_tlb_flush);
			std::fprintf(stderr, "NativeSubmitter: KFD relay queue for interrupts%s\n", m_kfd_relay != nullptr ? "" : " failed");
		}
		return m_kfd_relay != nullptr;
	}
	// Queues an interrupt with context id `ctx` once the dword at `va` reaches `ref`; false when the
	// relay's ring is full or there is no relay. Any one thread.
	bool RelayInterrupt(uint64_t va, uint32_t ref, uint32_t ctx) { return m_kfd_relay != nullptr && m_kfd_relay->RelayInterrupt(va, ref, ctx); }
	// Invalidates the KFD VMIDs' TLBs without a KFD ioctl; true once done.
	void SetKfdTlbFlush(std::function<bool()> flush) { m_kfd_tlb_flush = std::move(flush); }

	// KYTY_NATIVE_GPU_KFD_QUEUES: compute submissions to the ring indexes in `rings` (bits below
	// kMaxKfdQueues) go to KFD user-mode queues, one per index, rung by doorbell instead of a CS
	// ioctl: a hardware queue each, as the PS5 gives each of a title's compute queues. A queue is
	// created on its index's first submission, with the priority SetKfdQueuePriority gave it. Needs
	// the KFD IB buffer; false without it.
	bool EnableKfdQueues(uint32_t rings) {
		if (m_ib_kfd_handle == 0) {
			return false;
		}
		m_kfd_rings = rings & ((1u << kMaxKfdQueues) - 1u);
		// Every queue is created now, before any work. Creating one later makes the firmware scheduler
		// preempt the running queues to rebuild its runlist, and one busy with a title's work did not
		// preempt on the BC-250 (a title's eleventh queue: "Queue preemption failed", and
		// every queue stopped). The PS5 kernel too sets a title's queues up once.
		// KYTY_NATIVE_GPU_KFD_QUEUE_COUNT (default 16) of them; more guest queues than that share.
		uint32_t count = 16;
		if (const char* v = std::getenv("KYTY_NATIVE_GPU_KFD_QUEUE_COUNT"); v != nullptr && v[0] != '\0') {
			count = static_cast<uint32_t>(std::strtoul(v, nullptr, 0));
		}
		count       = std::clamp<uint32_t>(count, 1u, kMaxKfdQueues);
		uint32_t made = 0;
		for (uint32_t ring = 0; ring < count && (m_kfd_rings & (1u << ring)) != 0; ring++) {
			EnsureKfdQueue({AMDGPU_HW_IP_COMPUTE, ring});
			if (m_kfd_queue[ring] == nullptr) {
				break;
			}
			made++;
		}
		m_kfd_rings = made == 0 ? 0u : (made >= 32 ? ~0u : (1u << made) - 1u);
		m_kfd_count = made;
		if (made == 0) {
			return false;
		}
		// KYTY_NATIVE_GPU_KFD_TRACE=1: every 0.5 s, each KFD queue's pointers and each CS slot's latest
		// submission, so a hang that takes the board down leaves its last picture in the log.
		if (const char* v = std::getenv("KYTY_NATIVE_GPU_KFD_TRACE"); v != nullptr && v[0] == '1') {
			std::thread([this] {
				for (uint32_t tick = 0;; tick++) {
					struct timespec nap = {0, 500000000};
					nanosleep(&nap, nullptr);
					std::string line = "kfd trace " + std::to_string(tick) + ":" + QueueState({});
					for (uint32_t i = 0; i < kSlots; i++) {
						const SlotUse s = m_slot[i];
						if (s.seq != 0 && Queue(s.target) == nullptr) {
							line += "\n  cs slot " + std::to_string(i) + " ip " + std::to_string(s.target.ip_type) + " ring " +
							        std::to_string(s.target.ring) + " seq " + std::to_string(s.seq) +
							        (WaitSeq(s.seq, 0.0, s.target) ? " done" : " pending");
						}
					}
					std::fprintf(stderr, "%s\n", line.c_str());
				}
			}).detach();
		}
		m_gem->SetKfdQueuesUsed();
		return true;
	}
	[[nodiscard]] volatile uint8_t* ScratchCpu() const {
		return static_cast<volatile uint8_t*>(m_ib_cpu) + kIbSize - kScratchSize;
	}

	NativeSubmitter(const NativeSubmitter&)            = delete;
	NativeSubmitter& operator=(const NativeSubmitter&) = delete;

	// Copies `ib` into the IB buffer, submits it to the gfx ring with `bo_handles` (plus the IB)
	// resident, waits up to `timeout_sec` and queries the context state.
	// Async mode (SetAsync): the IB buffer is a ring of kSlots slots and Submit returns right after
	// the CS ioctl; it only waits for the submission that last used the slot it is about to reuse.
	void SetAsync(bool async) { m_async = async; }
	[[nodiscard]] bool Async() const { return m_async; }

	// Streamed DCB (Shadow's stream mode): copies `ib` into a free slot (one whose submission has finished;
	// none is waited for, since the submission still running may be the one whose CP waits for this very
	// IB) and returns its VA, or 0 when no slot is free. The slot stays taken until `head_seq`, the CS
	// whose IB chains into it, completes.
	uint64_t WriteStreamIb(std::span<const uint32_t> ib, uint64_t head_seq, RingTarget target) {
		if (!m_async || ib.size() * 4 > kSlotSize) {
			return 0;
		}
		if (target.ip_type == AMDGPU_HW_IP_GFX && !CpShadowTailOk(ib)) {
			if (m_tail_refused++ < 4) {
				std::fprintf(stderr, "NativeSubmitter: a stream part of %zu dwords neither chains on nor ends with shadowing off; refused\n",
				             ib.size());
			}
			return 0;
		}
		uint32_t slot = kSlots;
		for (uint32_t i = 0; i < kSlots && slot == kSlots; i++) {
			if (m_slot[i].seq == 0) {
				slot = i;
			}
		}
		if (slot == kSlots) {
			for (const uint32_t i: SlotsByAge()) {
				if (WaitSeq(m_slot[i].seq, 0.0, m_slot[i].target)) {
					m_slot[i].seq = 0;
					slot = i;
					break;
				}
			}
		}
		if (slot == kSlots) {
			return 0;
		}
		std::memcpy(static_cast<uint8_t*>(m_ib_cpu) + slot * kSlotSize, ib.data(), ib.size() * 4);
		m_slot[slot].seq    = head_seq;
		m_slot[slot].target = target;
		m_slot[slot].order  = ++m_slot_order;
		if (m_replay != nullptr && target.ip_type == AMDGPU_HW_IP_GFX) {
			m_replay->slots.emplace_back(slot, m_slot[slot].order);
			m_replay->dwords += ib.size();
			m_replay->parts++;
		}
		return m_ib_va + slot * kSlotSize;
	}

	// Frame replay (Shadow's "freeze" control command): what one frame's gfx jobs were, kept so that a helper process can
	// run them again and again with the title standing still, and time each run. While a frame is set (SetReplayCapture),
	// every gfx CS, every stream part and every stream trampoline published is noted in it, in order. The IBs stay in
	// their slots: a frame whose slots were reused before the replay is not replayed.
	struct ReplayEvent {
		int32_t                 cs = -1; // a CS, its index in ReplayFrame::cs; -1: stream trampoline `n` published
		uint32_t                n  = 0;
		uint64_t                t_ns = 0; // when the title's own run did it
		uint64_t                avail_ns = 0; // when the title had made runnable all that it carries (NoteReplayAvail)
		std::array<uint32_t, 8> tramp {};
	};
	struct ReplayCs {
		uint32_t first_ib = 0; // in ReplayFrame::ibs
		uint32_t ibs      = 0;
		uint32_t bos      = 0; // in ReplayFrame::bo_lists
		uint32_t ring     = 0;
	};
	struct ReplayFrame {
		std::vector<ReplayEvent>                           events;
		std::vector<ReplayCs>                              cs;
		std::vector<drm_amdgpu_cs_chunk_ib>                ibs;
		std::vector<std::vector<drm_amdgpu_bo_list_entry>> bo_lists;
		std::vector<std::pair<uint32_t, uint64_t>>         slots; // a slot an IB of the frame sits in, and its order then
		uint64_t                                           dwords = 0;
		uint32_t                                           parts  = 0; // stream parts
	};
	void SetReplayCapture(ReplayFrame* frame) {
		m_replay          = frame;
		m_replay_avail_ns = 0;
	}
	// What goes into a batch next was the title's to run from `ns` on: its buffer submitted, the REWIND before it valid.
	void NoteReplayAvail(uint64_t ns) {
		if (m_replay != nullptr && ns > m_replay_avail_ns) {
			m_replay_avail_ns = ns;
		}
	}
	void NoteReplayPublish(uint32_t n, const volatile uint32_t* tramp) {
		if (m_replay == nullptr) {
			return;
		}
		ReplayEvent e;
		e.n        = n;
		e.t_ns     = ReplayNowNs();
		e.avail_ns = m_replay_avail_ns;
		for (size_t k = 0; k < e.tramp.size(); k++) {
			e.tramp[k] = tramp[k];
		}
		m_replay->events.push_back(e);
	}
	// A job of the replay's own (not the title's): `ib` copied into a slot outside the frame whose submission has ended.
	// The IB chunk to submit it with; 0 bytes when no slot is free.
	drm_amdgpu_cs_chunk_ib WriteReplayIb(std::span<const uint32_t> ib, ReplayFrame& frame, RingTarget target) {
		drm_amdgpu_cs_chunk_ib info;
		std::memset(&info, 0, sizeof(info));
		if (ib.empty() || ib.size() * 4 > kSlotSize) {
			return info;
		}
		for (const uint32_t i: SlotsByAge()) {
			const bool used = std::any_of(frame.slots.begin(), frame.slots.end(), [i](const auto& s) { return s.first == i; });
			if (used || (m_slot[i].seq != 0 && !WaitSeq(m_slot[i].seq, 0.0, m_slot[i].target))) {
				continue;
			}
			std::memcpy(static_cast<uint8_t*>(m_ib_cpu) + i * kSlotSize, ib.data(), ib.size() * 4);
			m_slot[i].order = ++m_slot_order; // its submission has ended: the slot is free again once the replay is over
			frame.slots.emplace_back(i, m_slot[i].order);
			info.va_start = m_ib_va + i * kSlotSize;
			info.ib_bytes = static_cast<uint32_t>(ib.size() * 4);
			info.ip_type  = target.ip_type;
			info.ring     = target.ring;
			return info;
		}
		return info;
	}

	static constexpr uint32_t kReplayMaxPasses = 128;
	static constexpr uint32_t kReplayMaxIbs    = 16; // IBs of one CS
	enum ReplayStatus : int32_t {
		kReplayOk = 0,
		kReplaySlotsReused,  // an IB of the frame was overwritten before the title stood still
		kReplayTitleBusy,    // the title's own jobs did not end
		kReplayResetFailed,  // the job that puts the labels back
		kReplaySubmitFailed, // a CS of the frame was refused
		kReplayStuck,        // a pass did not end, and the rescue did not end it either
		kReplayNoHelper,
	};
	struct ReplayRun {
		const ReplayFrame* frame  = nullptr;
		uint32_t           passes = 0;
		// More passes after those, each submission held back until as long after the first as in the title's own run:
		// what the frame takes when the GPU is fed at the title's pace and nothing else differs.
		uint32_t           paced  = 0;
		// And more after those, each submission going out as soon as the title had made its content runnable, as long
		// after the first's as then: the title's pace without the time the forwarding takes.
		uint32_t           ready  = 0;
		// A gfx job that puts the frame's labels back before every pass, a compute job that stores values their waits
		// take when a pass does not end, and a gfx job that leaves them as the title's own run of the frame had (0 bytes:
		// none). The last is `reset` again with other values: its packets are 8 dwords each, the value the sixth, one
		// packet for each of `words`, whose values the helper reads once the title's jobs have ended.
		drm_amdgpu_cs_chunk_ib reset {};
		drm_amdgpu_cs_chunk_ib rescue {};
		drm_amdgpu_cs_chunk_ib restore {};
		const uint64_t*        words      = nullptr;
		uint32_t               word_count = 0;
		// The stream's words in the scratch area (Shadow's layout).
		uint32_t flag_offset  = 0;
		uint32_t done_offset  = 0;
		uint32_t tramp_offset = 0;
		uint32_t tramps       = 0;
		// What the helper found.
		volatile int32_t status   = kReplayOk;
		volatile int32_t err      = 0;
		volatile uint32_t done    = 0; // passes that ended
		volatile bool     rescued = false;
		volatile bool     over    = false;
		volatile int32_t  restore_err = 0; // the job that leaves the labels as they were
		uint64_t          title_ns = 0; // from the stop until the title's own jobs had ended
		std::array<uint64_t, kReplayMaxPasses> pass_ns {};   // the frame's jobs: from the first submission to the last fence
		std::array<uint64_t, kReplayMaxPasses> submit_ns {}; // of it, until the last submission had gone
		std::array<uint64_t, kReplayMaxPasses> reset_ns {};  // the labels put back, before it
	};
	// Stops the whole process (SIGSTOP from a helper that shares its memory and files), runs `run.frame` `run.passes`
	// times and lets the process go on. The caller holds whatever keeps other threads from submitting meanwhile; it
	// returns once the helper is gone. False when the helper could not be started.
	bool RunReplay(ReplayRun& run) {
		for (const ReplayCs& c: run.frame->cs) {
			if (c.ibs == 0 || c.ibs > kReplayMaxIbs) {
				run.status = kReplaySubmitFailed;
				run.err    = -E2BIG;
				return false;
			}
		}
		const size_t stack_size = 512 * 1024;
		void*        stack      = ::mmap(nullptr, stack_size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_STACK, -1, 0);
		if (stack == MAP_FAILED) {
			run.status = kReplayNoHelper;
			run.err    = -errno;
			return false;
		}
		ReplayHelper helper {this, &run, ::getpid()};
		ReplayParent() = helper.parent;
		// No exit signal: the title's own SIGCHLD handling never hears of the helper.
		const int pid = ::clone(ReplayHelperMain, static_cast<uint8_t*>(stack) + stack_size, CLONE_VM | CLONE_FILES | CLONE_FS, &helper);
		if (pid < 0) {
			run.status = kReplayNoHelper;
			run.err    = -errno;
			::munmap(stack, stack_size);
			return false;
		}
		int st = 0;
		int r  = 0;
		do {
			r = ::waitpid(pid, &st, __WALL);
		} while (r < 0 && errno == EINTR);
		if (r < 0) {
			// Reaped by someone else: its last store says it is past everything that uses the stack but its exit.
			for (int i = 0; i < 20000 && !run.over; i++) {
				struct timespec nap = {0, 1000000};
				nanosleep(&nap, nullptr);
			}
			struct timespec nap = {0, 100000000};
			nanosleep(&nap, nullptr);
		}
		::munmap(stack, stack_size);
		return true;
	}

	// Called before Submit blocks on a slot still in use (Shadow ends an open stream there).
	void SetBeforeBlockingWait(std::function<void()> f) { m_before_block = std::move(f); }

	// Writes GL2 back and drops its lines, from a job on a compute ring of amdgpu's, waited for at most `timeout_sec` (0: not
	// waited for): a wait polling cached memory keeps reading the line it holds, so a CPU store reaches it only after this.
	// The job runs in a VM of its own (CreateFlushVm). In the title's it would share the VMID reserved for the gfx ring:
	// after any change to the page tables amdgpu holds the next job on that VMID until every job running on it is done, the
	// gfx job stuck in the very wait this is for among them.
	bool InvalidateGl2(double timeout_sec = 0.0) {
		if (m_flush_fd < 0) {
			return false;
		}
		drm_amdgpu_cs_chunk_ib info;
		std::memset(&info, 0, sizeof(info));
		info.va_start    = kIbVa;
		info.ib_bytes    = 8 * 4u;
		info.ip_type     = AMDGPU_HW_IP_COMPUTE;
		info.ip_instance = 0;
		info.ring        = 0;
		drm_amdgpu_bo_list_entry entry;
		std::memset(&entry, 0, sizeof(entry));
		entry.bo_handle = m_flush_handle;
		struct drm_amdgpu_bo_list_in list;
		std::memset(&list, 0, sizeof(list));
		list.operation    = ~0u;
		list.list_handle  = ~0u;
		list.bo_number    = 1;
		list.bo_info_size = sizeof(entry);
		list.bo_info_ptr  = reinterpret_cast<uintptr_t>(&entry);
		std::array<drm_amdgpu_cs_chunk, 2> chunks;
		std::memset(chunks.data(), 0, sizeof(chunks));
		chunks[0].chunk_id   = AMDGPU_CHUNK_ID_IB;
		chunks[0].length_dw  = sizeof(info) / 4;
		chunks[0].chunk_data = reinterpret_cast<uintptr_t>(&info);
		chunks[1].chunk_id   = AMDGPU_CHUNK_ID_BO_HANDLES;
		chunks[1].length_dw  = sizeof(list) / 4;
		chunks[1].chunk_data = reinterpret_cast<uintptr_t>(&list);
		const std::array<uint64_t, 2> chunk_ptrs = {reinterpret_cast<uintptr_t>(&chunks[0]), reinterpret_cast<uintptr_t>(&chunks[1])};
		union drm_amdgpu_cs cs;
		std::memset(&cs, 0, sizeof(cs));
		cs.in.ctx_id     = m_flush_ctx;
		cs.in.num_chunks = 2;
		cs.in.chunks     = reinterpret_cast<uintptr_t>(chunk_ptrs.data());
		if (Ioctl(m_flush_fd, DRM_IOCTL_AMDGPU_CS, &cs) != 0) {
			return false;
		}
		if (timeout_sec <= 0.0) {
			return true;
		}
		union drm_amdgpu_wait_cs w;
		std::memset(&w, 0, sizeof(w));
		struct timespec ts;
		clock_gettime(CLOCK_MONOTONIC, &ts);
		w.in.handle  = cs.out.handle;
		w.in.timeout = static_cast<uint64_t>(ts.tv_sec) * 1000000000ull + static_cast<uint64_t>(ts.tv_nsec) +
		               static_cast<uint64_t>(timeout_sec * 1e9);
		w.in.ip_type = AMDGPU_HW_IP_COMPUTE;
		w.in.ring    = 0;
		w.in.ctx_id  = m_flush_ctx;
		return Ioctl(m_flush_fd, DRM_IOCTL_AMDGPU_WAIT_CS, &w) == 0 && w.out.status == 0;
	}

	// Compute jobs may hold guest IB stand-ins (kGuestIbTag): Submit cuts a KFD queue's job at them.
	void SetGuestIbs(bool on) { m_guest_ibs = on; }

	// A stop (Shadow::StopGpu): destroys every KFD queue, the relay included, so the title's compute work
	// stops where it stands. Returns how many KFD destroyed.
	// Stops every queue (their buffers stay), then invalidates the KFD VMIDs' TLBs. KFD reuses a VMID for the next
	// process without a flush when that process's VM is fresh, so translations of our rings, pointers and IBs left
	// behind would let a queue of that process fetch and write through pages freed since.
	uint32_t DestroyKfdQueues() {
		uint32_t n = 0;
		for (KfdQueue* q: m_kfd_queue) {
			n += q != nullptr && q->Stop() ? 1u : 0u;
		}
		n += m_kfd_relay != nullptr && m_kfd_relay->Stop() ? 1u : 0u;
		if (n != 0 && m_kfd_tlb_flush && !m_kfd_tlb_flush()) {
			std::fprintf(stderr, "NativeSubmitter: KFD TLB flush after the queues stopped FAILED\n");
		}
		return n;
	}
	// True once every CS submission (not a KFD queue's) has completed, waiting up to `timeout_sec` each. A job amdgpu
	// reset counts as done: its fence came back with an error, and it is off the ring.
	bool CsIdle(double timeout_sec) {
		for (const SlotUse& slot: m_slot) {
			if (slot.seq != 0 && Queue(slot.target) == nullptr && WaitSeqStatus(slot.seq, timeout_sec, slot.target) == 1) {
				return false;
			}
		}
		return true;
	}
	// The exit guard (Pm4Forwarder::SetExitGuard) each part of a gfx IB too long for one slot starts
	// with after the first: a part begins where the CP returns to the ring, past the guard it left at.
	void SetGfxPartGuard(uint64_t abort_va, uint64_t stub_va) {
		m_part_guard = {(3u << 30u) | (3u << 16u) | (0x22u << 8u), static_cast<uint32_t>(abort_va), static_cast<uint32_t>(abort_va >> 32u), 0u, 4u,
		                (3u << 30u) | (2u << 16u) | (0x3fu << 8u), static_cast<uint32_t>(stub_va), static_cast<uint32_t>(stub_va >> 32u) & 0xffffu,
		                8u | (1u << 20u) | (1u << 23u)};
	}

	// Waits until every async submission so far has completed. Returns false on a timeout.
	bool WaitIdle(double timeout_sec) {
		for (SlotUse& slot: m_slot) {
			if (slot.seq != 0 && !WaitSeq(slot.seq, timeout_sec, slot.target)) {
				return false;
			}
			slot.seq = 0;
		}
		return true;
	}

	// Keeps one gfx-hub VMID for this DRM VM while its fd is open (AMDGPU_VM_OP_RESERVE_VMID), as a PS5 title's
	// VMID never changes: per-VMID state set on it (apertures, accumulation) holds for every later job. Then
	// runs the empty shadowing-off IB once, so the kernel maps the VMID to our PASID (IH_VMID_n_LUT).
	// Synchronous mode only (before SetAsync). 0 or -errno.
	int ReserveGfxVmid() {
		if (m_async) {
			return -EBUSY;
		}
		union drm_amdgpu_vm vm;
		std::memset(&vm, 0, sizeof(vm));
		vm.in.op    = AMDGPU_VM_OP_RESERVE_VMID;
		const int r = Ioctl(m_drm_fd, DRM_IOCTL_AMDGPU_VM, &vm);
		if (r != 0) {
			return r;
		}
		const Result prime = Submit(kCpShadowOff, {}, 1.0);
		if (prime.err != 0) {
			return prime.err;
		}
		if (prime.reset) {
			return -EIO;
		}
		return prime.submitted && prime.completed && !prime.timed_out ? 0 : -ETIMEDOUT;
	}

	Result Submit(std::span<const uint32_t> ib, const std::vector<uint32_t>& bo_handles,
	              double timeout_sec, RingTarget target = {}) {
		Result res;
		// An IB longer than a slot (a level load's DCB carries megabytes of inline data) is cut at
		// packet boundaries into several IBs of one CS, each in a slot of its own and padded to 8
		// dwords: the kernel runs a job's IBs back to back with the state carried over, which is what
		// the CP does with the one buffer (an INDIRECT_BUFFER packet holds at most 2^20 dwords, so a
		// long IB could not be one anyway).
		EnsureKfdQueue(target);
		// A compute job with stretches of guest memory in it (kGuestIbTag): cut there, each stretch an IB of the queue's ring.
		if (m_guest_ibs && m_async) {
			if (KfdQueue* q = Queue(target); q != nullptr) {
				std::vector<IbRun> runs;
				if (CutAtGuestIbs(ib, &runs)) {
					return SubmitKfdRuns(q, ib, runs, timeout_sec, target);
				}
			}
		}
		// Every gfx job ends with CP register shadowing off (kCpShadowOff), or chains on to a part that does.
		if (target.ip_type == AMDGPU_HW_IP_GFX && !CpShadowTailOk(ib)) {
			if (m_tail_refused++ < 4) {
				std::fprintf(stderr, "NativeSubmitter: a gfx IB of %zu dwords does not end with shadowing off (last 0x%08x); refused\n",
				             ib.size(), ib.empty() ? 0u : ib.back());
			}
			res.err = -EINVAL;
			return res;
		}
		const uint64_t                         room = m_async ? kSlotSize : kCpShadowOffset;
		std::vector<std::pair<size_t, size_t>> parts;
		if (ib.size() * 4 <= room) {
			parts.emplace_back(0, ib.size());
		} else if (m_async) {
			parts = SplitIbAtPackets(ib, room / 4 - 8 - m_part_guard.size());
		}
		const bool part_guards = parts.size() > 1 && target.ip_type == AMDGPU_HW_IP_GFX && !m_part_guard.empty();
		if (parts.empty() || parts.size() > kSlots) {
			res.err = -E2BIG;
			return res;
		}
		std::vector<uint32_t> slots;
		std::bitset<kSlots>   taken;
		for (const auto& [at, len]: parts) {
			uint32_t slot = m_async ? PickSlot(target, taken) : 0;
			if (m_async && m_slot[slot].seq != 0) {
				// No slot is free. The one picked may hold a submission that cannot end before this very one
				// goes: a streamed DCB whose CP waits for the caller's next chunk (the caller ends that chain
				// first, SetBeforeBlockingWait), or an ACB waiting for a label that a later chunk of that DCB
				// writes, which comes only after this submission. So no single slot is waited for: the first
				// submission to end gives its slot.
				if (!WaitSeq(m_slot[slot].seq, 0.0, m_slot[slot].target) && m_before_block) {
					m_before_block();
				}
				slot = WaitAnySlot(slot, taken, timeout_sec);
				if (slot == kSlots) {
					res.timed_out = true;
					return res;
				}
				m_slot[slot].seq = 0;
			}
			taken.set(slot);
			auto* dst = reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(m_ib_cpu) + slot * kSlotSize);
			size_t padded = 0;
			if (part_guards && at != 0) {
				std::memcpy(dst, m_part_guard.data(), m_part_guard.size() * 4);
				padded = m_part_guard.size();
			}
			std::memcpy(dst + padded, ib.data() + at, len * 4);
			padded += len;
			while (parts.size() > 1 && (padded & 7u) != 0) {
				dst[padded++] = 0xffff1000u;
			}
			slots.push_back(slot);
			parts[slots.size() - 1].second = padded;
		}
		const uint32_t slot = slots[0];
		__sync_synchronize();

		static const bool kfd_trace = std::getenv("KYTY_NATIVE_GPU_KFD_TRACE") != nullptr; // per submission: read once
		if (kfd_trace && m_trace_submits < 24) {
			m_trace_submits++;
			std::fprintf(stderr, "submit: ip %u ring %u, %zu dwords, slot %u, %s\n", target.ip_type, target.ring, ib.size(), slot,
			             Queue(target) != nullptr && m_async ? "KFD queue" : "CS");
		}
		if (KfdQueue* q = Queue(target); q != nullptr && m_async) {
			// The VM changed since the last KFD submission: its queues could still forward the old
			// mappings, and a wave fetching a shader through them runs garbage (an illegal
			// instruction, and KFD's trap handler halts the wave for good). SetKfdTlbFlush's flush (the
			// kyty-lodhw helper writes the invalidation, as the PS5 kernel does) is on unless
			// KYTY_NATIVE_GPU_KFD_TLB_FLUSH=0. Without it, GemBacking::FlushKfdTlb only with =1: a KFD
			// ioctl waits for every fence of the VM, a CS job waiting on the GPU for this very
			// submission among them, and under HWS it rebuilds the runlist, which preempts every KFD
			// queue, and a busy one did not preempt on the BC-250.
			KfdFlushAfterVaChanges();
			const double t0 = NowSec();
			uint64_t     seq = 0;
			// A part per slot, one IB each, under one sequence (ACBs sent while a title loads reach past a slot).
			std::vector<std::pair<uint64_t, uint32_t>> ibs;
			for (size_t k = 0; k < parts.size(); k++) {
				ibs.emplace_back(m_ib_kfd_va + slots[k] * kSlotSize, static_cast<uint32_t>(parts[k].second));
			}
			if (!q->Submit(ibs, timeout_sec, &seq)) {
				res.timed_out = true;
				return res;
			}
			if (ibs.size() > 1 && m_kfd_multi_ib++ < 8) {
				std::fprintf(stderr, "NativeSubmitter: %zu dwords to KFD queue %u as %zu IBs (sequence %llu)\n", ib.size(), target.ring,
				             ibs.size(), static_cast<unsigned long long>(seq));
			}
			for (const uint32_t s: slots) {
				m_slot[s].seq    = seq;
				m_slot[s].target = target;
				m_slot[s].order  = ++m_slot_order;
			}
			res.submitted       = true;
			res.completed       = true;
			res.seq             = seq;
			res.cs_seconds      = NowSec() - t0;
			res.seconds         = res.cs_seconds;
			return res;
		}

		std::vector<drm_amdgpu_bo_list_entry> entries;
		entries.reserve(bo_handles.size() + 1);
		drm_amdgpu_bo_list_entry e;
		std::memset(&e, 0, sizeof(e));
		e.bo_handle = m_ib_handle;
		entries.push_back(e);
		// A GDS, GWS or OA buffer in the list is what gives the job its GDS partition. Gfx and compute
		// jobs list the same buffers, so they share one partition at base 0 (the PS5 VMID partition).
		for (uint32_t h: m_gds_handles) {
			e.bo_handle = h;
			entries.push_back(e);
		}
		for (uint32_t h: bo_handles) {
			e.bo_handle = h;
			entries.push_back(e);
		}

		struct drm_amdgpu_bo_list_in list;
		std::memset(&list, 0, sizeof(list));
		list.operation    = ~0u;
		list.list_handle  = ~0u;
		list.bo_number    = static_cast<uint32_t>(entries.size());
		list.bo_info_size = sizeof(entries[0]);
		list.bo_info_ptr  = reinterpret_cast<uintptr_t>(entries.data());

		std::vector<drm_amdgpu_cs_chunk_ib> ib_infos(parts.size());
		std::vector<drm_amdgpu_cs_chunk>    chunks(parts.size() + 1);
		std::vector<uint64_t>               chunk_ptrs(parts.size() + 1);
		for (size_t k = 0; k < parts.size(); k++) {
			auto& info = ib_infos[k];
			std::memset(&info, 0, sizeof(info));
			info.va_start    = m_ib_va + slots[k] * kSlotSize;
			info.ib_bytes    = static_cast<uint32_t>(parts[k].second * 4);
			info.ip_type     = target.ip_type;
			info.ip_instance = 0;
			info.ring        = target.ring;
			// The job's cache invalidate, once in front of it: the parts after the first carry on in the same job.
			if (m_gfx_mem_sync && target.ip_type == AMDGPU_HW_IP_GFX && k == 0) {
				info.flags |= kIbFlagEmitMemSync;
			}
			std::memset(&chunks[k], 0, sizeof(chunks[k]));
			chunks[k].chunk_id   = AMDGPU_CHUNK_ID_IB;
			chunks[k].length_dw  = sizeof(info) / 4;
			chunks[k].chunk_data = reinterpret_cast<uintptr_t>(&info);
		}
		auto& bo_chunk = chunks.back();
		std::memset(&bo_chunk, 0, sizeof(bo_chunk));
		bo_chunk.chunk_id   = AMDGPU_CHUNK_ID_BO_HANDLES;
		bo_chunk.length_dw  = sizeof(list) / 4;
		bo_chunk.chunk_data = reinterpret_cast<uintptr_t>(&list);
		for (size_t k = 0; k < chunks.size(); k++) {
			chunk_ptrs[k] = reinterpret_cast<uintptr_t>(&chunks[k]);
		}

		union drm_amdgpu_cs cs;
		std::memset(&cs, 0, sizeof(cs));
		cs.in.ctx_id     = m_ctx;
		cs.in.num_chunks = static_cast<uint32_t>(chunks.size());
		cs.in.chunks     = reinterpret_cast<uintptr_t>(chunk_ptrs.data());

		const double t0 = NowSec();
		// userptr BOs (the external ranges outside direct memory) are revalidated against
		// the CPU page tables at submit; a guest write to one between validation passes makes the CS
		// return -EFAULT, and the caller is expected to retry, exactly as Mesa does. The pages settle
		// within a few attempts; cap it so a persistently bad range still disables the path cleanly.
		int r = 0;
		for (int attempt = 0; attempt <= kCsRetries; attempt++) {
			r = Ioctl(m_drm_fd, DRM_IOCTL_AMDGPU_CS, &cs);
			if (r != -EFAULT) {
				break;
			}
			res.retries++;
			struct timespec nap = {0, 500000}; // 0.5 ms
			nanosleep(&nap, nullptr);
		}
		res.cs_seconds = NowSec() - t0;
		if (r != 0) {
			res.err = r;
			return res;
		}
		res.submitted      = true;
		const uint64_t seq = cs.out.handle;
		if (m_async) {
			for (const uint32_t used: slots) {
				m_slot[used].seq    = seq;
				m_slot[used].target = target;
				m_slot[used].order  = ++m_slot_order;
			}
			if (m_replay != nullptr && target.ip_type == AMDGPU_HW_IP_GFX) {
				ReplayFrame& f = *m_replay;
				ReplayCs     c;
				c.first_ib = static_cast<uint32_t>(f.ibs.size());
				c.ibs      = static_cast<uint32_t>(ib_infos.size());
				c.ring     = target.ring;
				f.ibs.insert(f.ibs.end(), ib_infos.begin(), ib_infos.end());
				const bool same = !f.bo_lists.empty() && f.bo_lists.back().size() == entries.size() &&
				                  std::memcmp(f.bo_lists.back().data(), entries.data(), entries.size() * sizeof(entries[0])) == 0;
				if (!same) {
					f.bo_lists.push_back(entries);
				}
				c.bos = static_cast<uint32_t>(f.bo_lists.size() - 1);
				for (size_t k = 0; k < slots.size(); k++) {
					f.slots.emplace_back(slots[k], m_slot[slots[k]].order);
					f.dwords += parts[k].second;
				}
				ReplayEvent e;
				e.cs       = static_cast<int32_t>(f.cs.size());
				e.t_ns     = ReplayNowNs();
				e.avail_ns = m_replay_avail_ns;
				f.cs.push_back(c);
				f.events.push_back(e);
			}
			res.completed    = true;
			res.seq          = seq;
			res.seconds      = NowSec() - t0;
			return res;
		}

		union drm_amdgpu_wait_cs w;
		std::memset(&w, 0, sizeof(w));
		struct timespec ts;
		clock_gettime(CLOCK_MONOTONIC, &ts);
		w.in.handle  = seq;
		w.in.timeout = static_cast<uint64_t>(ts.tv_sec) * 1000000000ull +
		               static_cast<uint64_t>(ts.tv_nsec) + static_cast<uint64_t>(timeout_sec * 1e9);
		w.in.ip_type = target.ip_type;
		w.in.ring    = target.ring;
		w.in.ctx_id  = m_ctx;
		r            = Ioctl(m_drm_fd, DRM_IOCTL_AMDGPU_WAIT_CS, &w);
		res.seconds  = NowSec() - t0;
		if (r != 0) {
			res.err = r;
			return res;
		}
		if (w.out.status != 0) {
			res.timed_out = true;
		} else {
			res.completed = true;
		}
		res.reset = ContextReset();
		return res;
	}

	[[nodiscard]] int DrmFd() const { return m_drm_fd; }

	// COMPUTE_STATIC_THREAD_MGMT_SE0..3 masks of the CUs amdgpu found at init (AMDGPU_INFO_DEV_INFO
	// cu_bitmap: SH0 in the low 16 bits, SH1 in the high ones); zeros when the query fails.
	[[nodiscard]] std::array<uint32_t, 4> InitCuMasks() const {
		std::array<uint32_t, 4>     masks {};
		struct drm_amdgpu_info_device dev;
		std::memset(&dev, 0, sizeof(dev));
		struct drm_amdgpu_info request;
		std::memset(&request, 0, sizeof(request));
		request.return_pointer = reinterpret_cast<uintptr_t>(&dev);
		request.return_size    = sizeof(dev);
		request.query          = AMDGPU_INFO_DEV_INFO;
		if (Ioctl(m_drm_fd, DRM_IOCTL_AMDGPU_INFO, &request) != 0) {
			return masks;
		}
		for (uint32_t se = 0; se < 4; se++) {
			masks[se] = (dev.cu_bitmap[se][0] & 0xffffu) | ((dev.cu_bitmap[se][1] & 0xffffu) << 16u);
		}
		return masks;
	}

	// The KFD queues' state for a timeout report (every queue: a gfx wait may be stuck on one); empty
	// without KFD queues.
	[[nodiscard]] std::string QueueState(RingTarget /*target*/) const {
		std::string out;
		for (uint32_t ring = 0; ring < kMaxKfdQueues; ring++) {
			if (m_kfd_queue[ring] != nullptr) {
				char text[192];
				m_kfd_queue[ring]->Describe(text, sizeof(text));
				out += "\n  ring " + std::to_string(ring) + " " + text;
			}
		}
		return out;
	}

	bool WaitSeq(uint64_t seq, double timeout_sec, RingTarget target = {}) { return WaitSeqStatus(seq, timeout_sec, target) == 0; }
	// WaitSeq that tells why: 0 signalled, 1 not yet (the timeout ran out), or -errno. A job amdgpu reset comes back with
	// its fence error: -ETIME for the guilty one, -ECANCELED for the context's later ones (amdgpu_fence's re-emit), -ENODEV
	// once the device is gone. A KFD queue's sequence is 0 or 1. Thread-safe: an ioctl on fixed state.
	int WaitSeqStatus(uint64_t seq, double timeout_sec, RingTarget target = {}) {
		if (const KfdQueue* q = Queue(target); q != nullptr) {
			return q->Wait(seq, timeout_sec) ? 0 : 1;
		}
		// A ring's submissions end in order and its sequence numbers only grow: one known to have ended tells of every
		// earlier one, with no ioctl. The streamed DCB's slot search asked the kernel about one slot after another,
		// 65,000 WAIT_CS a second on one thread (a title on the BC-250), most for slots long done.
		std::atomic<uint64_t>* done = DoneSeq(target);
		if (done != nullptr && seq != 0 && seq <= done->load(std::memory_order_acquire)) {
			return 0;
		}
		union drm_amdgpu_wait_cs w;
		std::memset(&w, 0, sizeof(w));
		struct timespec ts;
		clock_gettime(CLOCK_MONOTONIC, &ts);
		w.in.handle  = seq;
		w.in.timeout = static_cast<uint64_t>(ts.tv_sec) * 1000000000ull + static_cast<uint64_t>(ts.tv_nsec) +
		               static_cast<uint64_t>(timeout_sec * 1e9);
		w.in.ip_type = target.ip_type;
		w.in.ring    = target.ring;
		w.in.ctx_id  = m_ctx;
		const int r  = Ioctl(m_drm_fd, DRM_IOCTL_AMDGPU_WAIT_CS, &w);
		if (r == 0 && w.out.status == 0 && done != nullptr) {
			uint64_t known = done->load(std::memory_order_relaxed);
			while (known < seq && !done->compare_exchange_weak(known, seq, std::memory_order_release, std::memory_order_relaxed)) {
			}
		}
		return r != 0 ? r : (w.out.status == 0 ? 0 : 1);
	}
	// The highest sequence of `target`'s ring known to have ended (amdgpu CS rings; nullptr for an out-of-range one).
	std::atomic<uint64_t>* DoneSeq(RingTarget target) {
		return target.ip_type < kDoneIps && target.ring < kDoneRings ? &m_done_seq[target.ip_type][target.ring] : nullptr;
	}
	// The slots outside `taken` in the order they were last submitted, oldest first: the oldest is the likeliest to
	// have ended, and once it has, the done-sequence answers for the others of its ring.
	std::array<uint32_t, kSlots> SlotsByAge() const {
		std::array<uint32_t, kSlots> by_age {};
		for (uint32_t i = 0; i < kSlots; i++) {
			by_age[i] = i;
		}
		std::sort(by_age.begin(), by_age.end(), [this](uint32_t a, uint32_t b) { return m_slot[a].order < m_slot[b].order; });
		return by_age;
	}
	// The watchdog's look at a submission: WaitSeqStatus without waiting.
	int PollSeq(uint64_t seq, RingTarget target = {}) { return WaitSeqStatus(seq, 0.0, target); }
	// AMDGPU_CTX_OP_QUERY_STATE2's flags for our context (AMDGPU_CTX_QUERY2_FLAGS_*); 0 when the query fails. RESET alone
	// moves with any reset of the device, another process's per-queue reset included; GUILTY and VRAMLOST are ours.
	[[nodiscard]] uint32_t ContextState() const {
		union drm_amdgpu_ctx ctx;
		std::memset(&ctx, 0, sizeof(ctx));
		ctx.in.op     = AMDGPU_CTX_OP_QUERY_STATE2;
		ctx.in.ctx_id = m_ctx;
		return Ioctl(m_drm_fd, DRM_IOCTL_AMDGPU_CTX, &ctx) == 0 ? static_cast<uint32_t>(ctx.out.state.flags) : 0u;
	}
	// The VM's last GPU page fault (AMDGPU_INFO_GPUVM_FAULT, Linux 6.10; the kernel keeps the last one per PASID and
	// never clears it; KFD queues share the VM after ACQUIRE_VM). False when the kernel does not have the query.
	bool GpuvmFault(uint64_t* addr, uint32_t* status, uint32_t* vmhub) const {
		struct {
			uint64_t addr;
			uint32_t status;
			uint32_t vmhub;
		} f {};
		struct drm_amdgpu_info request;
		std::memset(&request, 0, sizeof(request));
		request.return_pointer = reinterpret_cast<uintptr_t>(&f);
		request.return_size    = sizeof(f);
		request.query          = kInfoGpuvmFault;
		if (Ioctl(m_drm_fd, DRM_IOCTL_AMDGPU_INFO, &request) != 0) {
			return false;
		}
		*addr   = f.addr;
		*status = f.status;
		*vmhub  = f.vmhub;
		return true;
	}
	// Reserved private KFD VA for KfdEopEvent's 32 KiB signal page (past the 31 compute queues + relay queue).
	static constexpr uint64_t kKfdSignalPageVa = 0x6e0000000000ull + 32ull * 0x10000000ull;

	static constexpr uint32_t kInfoGpuvmFault = 0x23; // AMDGPU_INFO_GPUVM_FAULT, for older uapi headers

private:
	// A KFD queue per guest compute queue, up to the tracker's 32 slots less the gfx one (PS5 titles
	// address 56; more than this share).
	static constexpr uint32_t kMaxKfdQueues   = 31;
	static constexpr uint64_t kKfdQueueVa     = 0x6e0000000000ull; // above GemBacking's KFD allocations
	static constexpr uint64_t kKfdQueueStride = 0x10000000ull;

	NativeSubmitter() = default;

	// Creates `target`'s KFD queue on its first submission (EnableKfdQueues). A queue that cannot be
	// created leaves the index to the CS ring of that number.
	void EnsureKfdQueue(RingTarget target) {
		if (target.ip_type != AMDGPU_HW_IP_COMPUTE || target.ring >= kMaxKfdQueues || (m_kfd_rings & (1u << target.ring)) == 0 ||
		    m_kfd_queue[target.ring] != nullptr) {
			return;
		}
		m_kfd_queue[target.ring] = KfdQueue::Create(m_gem->KfdFd(), m_gem->KfdGpuId(), m_drm_fd,
		                                            kKfdQueueVa + target.ring * kKfdQueueStride, m_kfd_priority[target.ring],
		                                            KfdQueue::kRingBytes, m_kfd_tlb_flush);
		std::fprintf(stderr, "NativeSubmitter: KFD queue for compute index %u (priority %u)%s\n", target.ring,
		             m_kfd_priority[target.ring], m_kfd_queue[target.ring] != nullptr ? "" : " failed");
		if (m_kfd_queue[target.ring] == nullptr) {
			m_kfd_rings &= ~(1u << target.ring);
		} else {
			if (m_kfd_calibration != 0) {
				m_kfd_queue[target.ring]->RaiseCalibration(m_kfd_calibration | target.ring);
			}
			if (m_kfd_queue_hook) {
				m_kfd_queue_hook(target.ring);
			}
		}
	}

	[[nodiscard]] KfdQueue* Queue(RingTarget target) const {
		return target.ip_type == AMDGPU_HW_IP_COMPUTE && target.ring < kMaxKfdQueues ? m_kfd_queue[target.ring] : nullptr;
	}

	// The IB buffer as a KFD buffer (uncached on the GPU like CreateIb's), imported into m_drm_fd and
	// mapped at kIbVa as well: CS jobs and KFD queues share the slots and the scratch area.
	bool CreateKfdIb() {
		if (!m_gem->CreateKfdBuffer(kIbSize, true, &m_ib_handle, &m_ib_dmabuf, &m_ib_kfd_va, &m_ib_kfd_handle)) {
			std::fprintf(stderr, "NativeSubmitter: KFD IB buffer failed\n");
			return false;
		}
		void* p = ::mmap(nullptr, kIbSize, PROT_READ | PROT_WRITE, MAP_SHARED, m_ib_dmabuf, 0);
		if (p == MAP_FAILED) {
			std::fprintf(stderr, "NativeSubmitter: KFD IB mmap failed: %s\n", std::strerror(errno));
			return false;
		}
		m_ib_cpu = p;
		if (VaOp(AMDGPU_VA_OP_MAP, m_ib_handle, kIbVa) != 0) {
			std::fprintf(stderr, "NativeSubmitter: KFD IB GEM_VA at 0x%llx failed: %s\n", static_cast<unsigned long long>(kIbVa),
			             std::strerror(errno));
			return false;
		}
		m_ib_va = kIbVa;
		std::fprintf(stderr, "NativeSubmitter: IB buffer is a KFD buffer (KFD VA 0x%llx)\n", static_cast<unsigned long long>(m_ib_kfd_va));
		return true;
	}

	static int Ioctl(int fd, unsigned long request, void* arg) {
		int r = -1;
		do {
			r = ::ioctl(fd, request, arg);
		} while (r == -1 && (errno == EINTR || errno == EAGAIN));
		return r == -1 ? -errno : 0;
	}

	static double NowSec() {
		struct timespec ts;
		clock_gettime(CLOCK_MONOTONIC, &ts);
		return static_cast<double>(ts.tv_sec) + static_cast<double>(ts.tv_nsec) * 1e-9;
	}

	int VaOp(uint32_t op, uint32_t handle, uint64_t va) const {
		struct drm_amdgpu_gem_va v;
		std::memset(&v, 0, sizeof(v));
		v.handle       = handle;
		v.operation    = op;
		v.flags        = AMDGPU_VM_PAGE_READABLE | AMDGPU_VM_PAGE_WRITEABLE | AMDGPU_VM_PAGE_EXECUTABLE;
		v.va_address   = va;
		v.offset_in_bo = 0;
		v.map_size     = kIbSize;
		return Ioctl(m_drm_fd, DRM_IOCTL_AMDGPU_GEM_VA, &v);
	}

	// InvalidateGl2's VM: the render node opened once more, with a context and one page holding the IB, written once.
	void CreateFlushVm() {
		constexpr uint64_t                       kBytes = 4096;
		static constexpr std::array<uint32_t, 8> kIb    = {(3u << 30u) | (6u << 16u) | (0x58u << 8u) | 2u, // ACQUIRE_MEM, compute
		                                                   0u,
		                                                   0xffffffffu,
		                                                   0xffffffu,
		                                                   0u,
		                                                   0u,
		                                                   0xau,
		                                                   0x8000u | 0x4000u | 0x200u | 0x100u}; // GL2_WB, GL2_INV, GL1_INV, GLV_INV
		const std::string self = "/proc/self/fd/" + std::to_string(m_drm_fd); // opened anew: a DRM file and a VM of its own
		const int         fd   = ::open(self.c_str(), O_RDWR | O_CLOEXEC);
		auto              fail = [fd](const char* what) {
			std::fprintf(stderr, "NativeSubmitter: no VM for the GL2 flushes: %s: %s\n", what, std::strerror(errno));
			if (fd >= 0) {
				::close(fd);
			}
		};
		if (fd < 0) {
			return fail("open");
		}
		union drm_amdgpu_ctx ctx;
		std::memset(&ctx, 0, sizeof(ctx));
		ctx.in.op = AMDGPU_CTX_OP_ALLOC_CTX;
		if (Ioctl(fd, DRM_IOCTL_AMDGPU_CTX, &ctx) != 0) {
			return fail("context");
		}
		union drm_amdgpu_gem_create c;
		std::memset(&c, 0, sizeof(c));
		c.in.bo_size      = kBytes;
		c.in.alignment    = kBytes;
		c.in.domains      = AMDGPU_GEM_DOMAIN_GTT;
		c.in.domain_flags = AMDGPU_GEM_CREATE_CPU_GTT_USWC | AMDGPU_GEM_CREATE_UNCACHED;
		if (Ioctl(fd, DRM_IOCTL_AMDGPU_GEM_CREATE, &c) != 0) {
			return fail("buffer");
		}
		const uint32_t           handle = c.out.handle;
		union drm_amdgpu_gem_mmap m;
		std::memset(&m, 0, sizeof(m));
		m.in.handle = handle;
		if (Ioctl(fd, DRM_IOCTL_AMDGPU_GEM_MMAP, &m) != 0) {
			return fail("buffer offset");
		}
		void* p = ::mmap(nullptr, kBytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, static_cast<off_t>(m.out.addr_ptr));
		if (p == MAP_FAILED) {
			return fail("mmap");
		}
		std::memcpy(p, kIb.data(), sizeof(kIb));
		__sync_synchronize();
		::munmap(p, kBytes);
		struct drm_amdgpu_gem_va v;
		std::memset(&v, 0, sizeof(v));
		v.handle     = handle;
		v.operation  = AMDGPU_VA_OP_MAP;
		v.flags      = AMDGPU_VM_PAGE_READABLE | AMDGPU_VM_PAGE_EXECUTABLE;
		v.va_address = kIbVa;
		v.map_size   = kBytes;
		if (Ioctl(fd, DRM_IOCTL_AMDGPU_GEM_VA, &v) != 0) {
			return fail("map");
		}
		m_flush_fd     = fd; // closing it frees the context and the buffer
		m_flush_ctx    = ctx.out.alloc.ctx_id;
		m_flush_handle = handle;
	}

	void QueryComputeRings() {
		struct drm_amdgpu_info_hw_ip ip;
		std::memset(&ip, 0, sizeof(ip));
		struct drm_amdgpu_info request;
		std::memset(&request, 0, sizeof(request));
		request.return_pointer          = reinterpret_cast<uintptr_t>(&ip);
		request.return_size             = sizeof(ip);
		request.query                   = AMDGPU_INFO_HW_IP_INFO;
		request.query_hw_ip.type        = AMDGPU_HW_IP_COMPUTE;
		request.query_hw_ip.ip_instance = 0;
		if (Ioctl(m_drm_fd, DRM_IOCTL_AMDGPU_INFO, &request) != 0) {
			std::fprintf(stderr, "NativeSubmitter: AMDGPU_INFO_HW_IP_INFO(compute) failed: %s\n", std::strerror(errno));
			return;
		}
		m_compute_rings = ip.available_rings;
		std::fprintf(stderr, "NativeSubmitter: compute rings mask 0x%x\n", m_compute_rings);
		// Graphics rings: one on stock amdgpu for Navi1x, two with the BC-250's patched one
		// (bc250_gfx_queues=2: gfx pipe 0 queues 0 and 1, the PS5's main ring and its "AGR" ring).
		std::memset(&ip, 0, sizeof(ip));
		request.query_hw_ip.type = AMDGPU_HW_IP_GFX;
		if (Ioctl(m_drm_fd, DRM_IOCTL_AMDGPU_INFO, &request) == 0) {
			m_gfx_rings = ip.available_rings;
			std::fprintf(stderr, "NativeSubmitter: gfx rings mask 0x%x\n", m_gfx_rings);
		}
	}

	static bool EnvIsZero(const char* name) {
		const char* v = std::getenv(name);
		return v != nullptr && v[0] == '0';
	}
	// CP register shadowing's S in a buffer of its own (KYTY_NATIVE_GPU_CP_SHADOW_MEM). In the IB buffer S is
	// system memory the GPU reads uncached, and the LOADs of each shadow preamble (~650 registers, about nine
	// preambles a frame) read it through the fabric dword by dword: load mode took 4.8-6.7 ms a
	// buffer instead of 3.0 without shadowing and missed 18-28% of its vsyncs instead of 3.6%, while record mode,
	// which shadows every SET into S but LOADs nothing, cost nothing. The PS5's S, like all its GPU memory, is
	// GDDR6 behind GL2. Always valid (no BO list entry), CPU-visible for the seed Kyty writes before the first job;
	// the CPU's later reads of it (CpShadowCheck, dumps) may miss values still in GL2.
	//
	// KYTY_NATIVE_GPU_CP_SHADOW_MEM: gtt (default) a CPU-cached GTT buffer the GPU reaches through GL2, like the title's
	// memory; vram; ib (S in the IB buffer, uncached). With the title's memory all resident a frame costs the same
	// with each (GPU busy 13.2 ms a frame against 9.4 without shadowing): what shadowing costs now lies elsewhere. GTT
	// because the BC-250's 512 MiB of VRAM fill up and TTM may move a VRAM buffer out; nothing moves a GTT one.
	void CreateCpShadowVram() {
		const char* mem  = std::getenv("KYTY_NATIVE_GPU_CP_SHADOW_MEM");
		const bool  vram = mem != nullptr && std::strcmp(mem, "vram") == 0;
		if ((mem != nullptr && std::strcmp(mem, "ib") == 0) || EnvIsZero("KYTY_NATIVE_GPU_CP_SHADOW_VRAM")) {
			return;
		}
		union drm_amdgpu_gem_create c;
		std::memset(&c, 0, sizeof(c));
		c.in.bo_size      = kCpShadowVramSize;
		c.in.alignment    = 64 * 1024;
		c.in.domains      = vram ? AMDGPU_GEM_DOMAIN_VRAM : AMDGPU_GEM_DOMAIN_GTT;
		c.in.domain_flags = (vram ? AMDGPU_GEM_CREATE_CPU_ACCESS_REQUIRED : 0u) | AMDGPU_GEM_CREATE_VM_ALWAYS_VALID;
		if (Ioctl(m_drm_fd, DRM_IOCTL_AMDGPU_GEM_CREATE, &c) != 0) {
			std::fprintf(stderr, "NativeSubmitter: CP shadow VRAM buffer failed: %s; S stays in the IB buffer\n", std::strerror(errno));
			return;
		}
		m_shadow_handle = c.out.handle;
		union drm_amdgpu_gem_mmap m;
		std::memset(&m, 0, sizeof(m));
		m.in.handle = m_shadow_handle;
		void* p     = MAP_FAILED;
		if (Ioctl(m_drm_fd, DRM_IOCTL_AMDGPU_GEM_MMAP, &m) == 0) {
			p = ::mmap(nullptr, kCpShadowVramSize, PROT_READ | PROT_WRITE, MAP_SHARED, m_drm_fd, static_cast<off_t>(m.out.addr_ptr));
		}
		struct drm_amdgpu_gem_va v;
		std::memset(&v, 0, sizeof(v));
		v.handle     = m_shadow_handle;
		v.operation  = AMDGPU_VA_OP_MAP;
		v.flags      = AMDGPU_VM_PAGE_READABLE | AMDGPU_VM_PAGE_WRITEABLE;
		v.va_address = kCpShadowVramVa;
		v.map_size   = kCpShadowVramSize;
		if (p == MAP_FAILED || Ioctl(m_drm_fd, DRM_IOCTL_AMDGPU_GEM_VA, &v) != 0) {
			std::fprintf(stderr, "NativeSubmitter: CP shadow VRAM buffer map failed: %s; S stays in the IB buffer\n", std::strerror(errno));
			if (p != MAP_FAILED) {
				::munmap(p, kCpShadowVramSize);
			}
			struct drm_gem_close cl;
			std::memset(&cl, 0, sizeof(cl));
			cl.handle = m_shadow_handle;
			Ioctl(m_drm_fd, DRM_IOCTL_GEM_CLOSE, &cl);
			m_shadow_handle = 0;
			return;
		}
		m_shadow_cpu = p;
		m_shadow_va  = kCpShadowVramVa;
		std::fprintf(stderr, "NativeSubmitter: CP shadow S in %s at 0x%llx (KYTY_NATIVE_GPU_CP_SHADOW_MEM=gtt|vram|ib)\n", vram ? "VRAM" : "cached GTT",
		             static_cast<unsigned long long>(m_shadow_va));
	}

	bool CreateIb() {
		union drm_amdgpu_gem_create c;
		std::memset(&c, 0, sizeof(c));
		c.in.bo_size      = kIbSize;
		c.in.alignment    = 64 * 1024;
		c.in.domains      = AMDGPU_GEM_DOMAIN_GTT;
		// Write-combined, like Mesa's IBs, and uncached on the GPU: the slots are rewritten in place, and
		// the CP fetching a reused slot through GL2 can execute stale lines of the previous IB there
		// (mem_probe on the BC-250: the third job from one IB address ran the second one's commands).
		c.in.domain_flags = AMDGPU_GEM_CREATE_CPU_GTT_USWC | AMDGPU_GEM_CREATE_UNCACHED;
		if (Ioctl(m_drm_fd, DRM_IOCTL_AMDGPU_GEM_CREATE, &c) != 0) {
			std::fprintf(stderr, "NativeSubmitter: IB GEM_CREATE failed: %s\n", std::strerror(errno));
			return false;
		}
		m_ib_handle = c.out.handle;

		union drm_amdgpu_gem_mmap m;
		std::memset(&m, 0, sizeof(m));
		m.in.handle = m_ib_handle;
		if (Ioctl(m_drm_fd, DRM_IOCTL_AMDGPU_GEM_MMAP, &m) != 0) {
			std::fprintf(stderr, "NativeSubmitter: IB GEM_MMAP failed: %s\n", std::strerror(errno));
			return false;
		}
		void* p = ::mmap(nullptr, kIbSize, PROT_READ | PROT_WRITE, MAP_SHARED, m_drm_fd,
		                 static_cast<off_t>(m.out.addr_ptr));
		if (p == MAP_FAILED) {
			std::fprintf(stderr, "NativeSubmitter: IB mmap failed: %s\n", std::strerror(errno));
			return false;
		}
		m_ib_cpu = p;

		if (VaOp(AMDGPU_VA_OP_MAP, m_ib_handle, kIbVa) != 0) {
			std::fprintf(stderr, "NativeSubmitter: IB GEM_VA at 0x%llx failed: %s\n",
			             static_cast<unsigned long long>(kIbVa), std::strerror(errno));
			return false;
		}
		m_ib_va = kIbVa;
		return true;
	}

	// Allocates the whole GFX partition of GDS and its GWS and OA resources once. PS5 titles address
	// GDS directly (counters, ordered append), so the native jobs need the same partition from offset
	// 0. Optional: without it, packets that use GDS are not forwarded.
	void CreateGds(const char* spec) {
		struct drm_amdgpu_info_gds gds;
		std::memset(&gds, 0, sizeof(gds));
		struct drm_amdgpu_info request;
		std::memset(&request, 0, sizeof(request));
		request.return_pointer = reinterpret_cast<uintptr_t>(&gds);
		request.return_size    = sizeof(gds);
		request.query          = AMDGPU_INFO_GDS_CONFIG;
		const bool queried = Ioctl(m_drm_fd, DRM_IOCTL_AMDGPU_INFO, &request) == 0;
		// Newer kernels report GDS only through the compute-partition and total fields (the GFX
		// partition fields read 0), so take the largest of each.
		uint32_t gds_size = std::max({gds.gds_gfx_partition_size, gds.compute_partition_size, gds.gds_total_size});
		uint32_t gws_size = std::max(gds.gws_per_gfx_partition, gds.gws_per_compute_partition);
		uint32_t oa_size  = std::max(gds.oa_per_gfx_partition, gds.oa_per_compute_partition);
		if (std::strcmp(spec, "1") != 0) {
			auto field = [&](const char* key, uint32_t limit) -> uint32_t {
				const char* at = std::strstr(spec, key);
				return at == nullptr ? 0u : std::min(limit, static_cast<uint32_t>(std::strtoul(at + std::strlen(key), nullptr, 0)));
			};
			gds_size = field("gds=", gds_size);
			gws_size = field("gws=", gws_size);
			oa_size  = field("oa=", oa_size);
		}
		if (!queried || gds_size == 0) {
			std::fprintf(stderr, "NativeSubmitter: no GDS config, GDS packets are not forwarded\n");
			return;
		}
		const struct {
			uint32_t domain;
			uint64_t size;
		} parts[] = {{AMDGPU_GEM_DOMAIN_GDS, gds_size}, {AMDGPU_GEM_DOMAIN_GWS, gws_size}, {AMDGPU_GEM_DOMAIN_OA, oa_size}};
		for (const auto& part: parts) {
			if (part.size == 0) {
				continue;
			}
			union drm_amdgpu_gem_create c;
			std::memset(&c, 0, sizeof(c));
			c.in.bo_size   = part.size;
			c.in.alignment = 1;
			c.in.domains   = part.domain;
			if (Ioctl(m_drm_fd, DRM_IOCTL_AMDGPU_GEM_CREATE, &c) != 0) {
				std::fprintf(stderr, "NativeSubmitter: GEM_CREATE in domain 0x%x (%llu) failed: %s\n", part.domain,
				             static_cast<unsigned long long>(part.size), std::strerror(errno));
				continue;
			}
			m_gds_handles.push_back(c.out.handle);
			if (part.domain == AMDGPU_GEM_DOMAIN_GDS) {
				m_gds_size = static_cast<uint32_t>(part.size);
			}
		}
		std::fprintf(stderr, "NativeSubmitter: GDS %u bytes, GWS %u, OA %u allocated for every job\n", m_gds_size,
		             gws_size, oa_size);
	}

	bool ContextReset() const {
		union drm_amdgpu_ctx ctx;
		std::memset(&ctx, 0, sizeof(ctx));
		ctx.in.op     = AMDGPU_CTX_OP_QUERY_STATE2;
		ctx.in.ctx_id = m_ctx;
		if (Ioctl(m_drm_fd, DRM_IOCTL_AMDGPU_CTX, &ctx) != 0) {
			return false;
		}
		return ctx.out.state.flags != 0;
	}

	int      m_drm_fd    = -1;
	uint32_t m_ctx       = 0;
	uint32_t m_ib_handle = 0;
	void*    m_ib_cpu    = nullptr;
	uint64_t m_ib_va     = 0;
	uint32_t m_shadow_handle = 0;       // CreateCpShadowVram
	void*    m_shadow_cpu    = nullptr;
	uint64_t m_shadow_va     = 0;
	int      m_flush_fd     = -1; // CreateFlushVm
	uint32_t m_flush_ctx    = 0;
	uint32_t m_flush_handle = 0;
	GemBacking* m_gem           = nullptr;
	int         m_ib_dmabuf     = -1; // CreateKfdIb
	uint64_t    m_ib_kfd_va     = 0;
	uint64_t    m_ib_kfd_handle = 0;
	KfdQueue*   m_kfd_queue[kMaxKfdQueues] {};
	KfdQueue*   m_kfd_relay = nullptr; // CreateKfdRelay
	uint32_t    m_kfd_rings = 0;                     // ring indexes whose submissions go to KFD queues
	uint32_t    m_kfd_count = 0;                     // KFD queues created (EnableKfdQueues)
	uint64_t    m_kfd_va_changes = 0;                // GemBacking::VaChanges at the last KFD TLB flush
	uint64_t    m_kfd_flushed_changes = 0;           // GemBacking::VaChanges at the last successful KFD TLB flush
	uint32_t    m_kfd_tlb_flushes = 0;
	uint32_t    m_kfd_guest_jobs  = 0;
	bool        m_guest_ibs       = false; // SetGuestIbs
	std::array<uint32_t, kMaxKfdQueues> m_kfd_priority = [] {
		std::array<uint32_t, kMaxKfdQueues> a {};
		a.fill(7);
		return a;
	}();
	std::function<void(uint32_t)> m_kfd_queue_hook; // SetKfdQueueHook
	uint32_t m_kfd_calibration = 0; // SetKfdCalibration
	std::function<bool()>         m_kfd_tlb_flush;  // SetKfdTlbFlush
	uint32_t    m_trace_submits = 0; // KYTY_NATIVE_GPU_KFD_TRACE
	uint32_t    m_tail_refused  = 0; // gfx IBs refused by the CpShadowTailOk check
	uint32_t    m_kfd_multi_ib  = 0; // KFD submissions of more than one IB, logged
	struct SlotUse {
		uint64_t   seq   = 0;
		uint64_t   order = 0; // when it was last submitted
		RingTarget target;
	};

	// The replay's helper: a process of its own in this address space, so the stop does not stop it. It runs on system
	// calls and what RunReplay's caller left in memory: no allocation, no locks, no stdio, nothing of the title's memory.
	struct ReplayHelper {
		NativeSubmitter* self;
		ReplayRun*       run;
		pid_t            parent;
	};
	static pid_t& ReplayParent() {
		static pid_t parent = 0;
		return parent;
	}
	// The helper dies: the title goes on rather than staying stopped for good.
	static void ReplayFault(int) {
		::syscall(SYS_kill, ReplayParent(), SIGCONT);
		::syscall(SYS_exit_group, 1);
	}
	static int ReplayHelperMain(void* arg) {
		auto* h = static_cast<ReplayHelper*>(arg);
		for (const int sig: {SIGSEGV, SIGBUS, SIGILL, SIGFPE, SIGABRT}) {
			struct sigaction sa;
			std::memset(&sa, 0, sizeof(sa));
			sa.sa_handler = ReplayFault;
			::sigaction(sig, &sa, nullptr);
		}
		::syscall(SYS_kill, h->parent, SIGSTOP);
		h->self->ReplayBody(*h->run);
		h->run->over = true;
		::syscall(SYS_kill, h->parent, SIGCONT);
		::syscall(SYS_exit_group, 0);
		return 0;
	}
	static uint64_t ReplayNowNs() {
		struct timespec ts;
		clock_gettime(CLOCK_MONOTONIC, &ts);
		return static_cast<uint64_t>(ts.tv_sec) * 1000000000ull + static_cast<uint64_t>(ts.tv_nsec);
	}
	static void ReplaySleepUs(long us) {
		struct timespec nap = {us / 1000000, (us % 1000000) * 1000};
		::syscall(SYS_nanosleep, &nap, nullptr);
	}
	int ReplayIoctl(unsigned long request, void* arg) const {
		for (;;) {
			if (::syscall(SYS_ioctl, m_drm_fd, request, arg) == 0) {
				return 0;
			}
			const int e = errno;
			if (e != EINTR && e != EAGAIN) {
				return -e;
			}
		}
	}
	// 0 signalled, 1 not within `timeout_ns`, or -errno.
	int ReplayWait(uint64_t seq, uint32_t ip_type, uint32_t ring, uint64_t timeout_ns) const {
		union drm_amdgpu_wait_cs w;
		std::memset(&w, 0, sizeof(w));
		w.in.handle  = seq;
		w.in.timeout = ReplayNowNs() + timeout_ns;
		w.in.ip_type = ip_type;
		w.in.ring    = ring;
		w.in.ctx_id  = m_ctx;
		const int r  = ReplayIoctl(DRM_IOCTL_AMDGPU_WAIT_CS, &w);
		return r != 0 ? r : (w.out.status == 0 ? 0 : 1);
	}
	int ReplaySubmit(const drm_amdgpu_cs_chunk_ib* ibs, uint32_t count, const std::vector<drm_amdgpu_bo_list_entry>& bos, uint64_t* seq) const {
		struct drm_amdgpu_bo_list_in list;
		std::memset(&list, 0, sizeof(list));
		list.operation    = ~0u;
		list.list_handle  = ~0u;
		list.bo_number    = static_cast<uint32_t>(bos.size());
		list.bo_info_size = sizeof(bos[0]);
		list.bo_info_ptr  = reinterpret_cast<uintptr_t>(bos.data());
		drm_amdgpu_cs_chunk chunks[kReplayMaxIbs + 1];
		uint64_t            chunk_ptrs[kReplayMaxIbs + 1];
		std::memset(chunks, 0, sizeof(chunks));
		for (uint32_t k = 0; k < count; k++) {
			chunks[k].chunk_id   = AMDGPU_CHUNK_ID_IB;
			chunks[k].length_dw  = sizeof(ibs[0]) / 4;
			chunks[k].chunk_data = reinterpret_cast<uintptr_t>(&ibs[k]);
			chunk_ptrs[k]        = reinterpret_cast<uintptr_t>(&chunks[k]);
		}
		chunks[count].chunk_id   = AMDGPU_CHUNK_ID_BO_HANDLES;
		chunks[count].length_dw  = sizeof(list) / 4;
		chunks[count].chunk_data = reinterpret_cast<uintptr_t>(&list);
		chunk_ptrs[count]        = reinterpret_cast<uintptr_t>(&chunks[count]);
		union drm_amdgpu_cs cs;
		std::memset(&cs, 0, sizeof(cs));
		cs.in.ctx_id     = m_ctx;
		cs.in.num_chunks = count + 1;
		cs.in.chunks     = reinterpret_cast<uintptr_t>(chunk_ptrs);
		int r = 0;
		for (int attempt = 0; attempt <= kCsRetries; attempt++) {
			r = ReplayIoctl(DRM_IOCTL_AMDGPU_CS, &cs);
			if (r != -EFAULT) {
				break;
			}
			ReplaySleepUs(500);
		}
		*seq = cs.out.handle;
		return r;
	}
	void ReplayBody(ReplayRun& run) {
		const ReplayFrame& f      = *run.frame;
		const uint64_t     t_stop = ReplayNowNs();
		ReplaySleepUs(15000); // every thread of the title has stopped
		for (const auto& [slot, order]: f.slots) {
			if (m_slot[slot].order != order) {
				run.status = kReplaySlotsReused;
				return;
			}
		}
		// What the title had on amdgpu's rings ends by itself: nothing it waits for is the stopped process's to give.
		const uint64_t title_until = t_stop + 500000000ull;
		for (const SlotUse& s: m_slot) {
			if (s.seq == 0 || Queue(s.target) != nullptr) {
				continue;
			}
			const uint64_t now = ReplayNowNs();
			if (const int st = ReplayWait(s.seq, s.target.ip_type, s.target.ring, title_until > now ? title_until - now : 0); st != 0) {
				run.status = kReplayTitleBusy;
				run.err    = st;
				return;
			}
		}
		run.title_ns = ReplayNowNs() - t_stop;
		ReplaySleepUs(5000); // its compute queues' last jobs
		if (run.restore.ib_bytes != 0) {
			auto* ib = reinterpret_cast<volatile uint32_t*>(static_cast<uint8_t*>(m_ib_cpu) + (run.restore.va_start - m_ib_va));
			for (uint32_t k = 0; k < run.word_count; k++) {
				ib[8u * k + 5u] = *reinterpret_cast<const volatile uint32_t*>(run.words[k]);
			}
			__sync_synchronize();
		}
		bool labels_moved = false;
		auto* flag = reinterpret_cast<volatile uint32_t*>(ScratchCpu() + run.flag_offset);
		auto* done = reinterpret_cast<volatile uint32_t*>(ScratchCpu() + run.done_offset);
		bool     streams = false;
		uint32_t first_n = 0;
		for (const ReplayEvent& e: f.events) {
			if (e.cs < 0) {
				streams = true;
				first_n = e.n;
				break;
			}
		}
		const uint32_t flag_end = *flag;
		const uint32_t done_end = *done;
		const auto&    own_bos  = f.bo_lists.back();
		bool           stuck    = false;
		auto           rescue   = [&]() {
            if (run.rescued || run.rescue.ib_bytes == 0) {
                return false;
            }
            run.rescued  = true;
            uint64_t seq = 0;
            return ReplaySubmit(&run.rescue, 1, own_bos, &seq) == 0;
		};
		const uint32_t all     = run.passes + run.paced + run.ready;
		const uint32_t passes  = all < kReplayMaxPasses ? all : kReplayMaxPasses;
		const uint64_t t_first = f.events.empty() ? 0 : f.events.front().t_ns;
		const uint64_t a_first = f.events.empty() ? 0 : f.events.front().avail_ns;
		for (uint32_t pass = 0; pass < passes && !stuck; pass++) {
			const bool     paced   = pass >= run.passes;
			const bool     ready   = pass >= run.passes + run.paced && a_first != 0;
			uint64_t       lead    = 0; // ready: the latest content so far, after the first's
			const uint64_t t_reset = ReplayNowNs();
			if (run.reset.ib_bytes != 0) {
				uint64_t seq = 0;
				int      r   = ReplaySubmit(&run.reset, 1, own_bos, &seq);
				if (r == 0) {
					r = ReplayWait(seq, run.reset.ip_type, run.reset.ring, 500000000ull);
				}
				if (r != 0) {
					run.status = kReplayResetFailed;
					run.err    = r;
					stuck      = r == 1; // it stores and nothing else: the ring does not go on
					break;
				}
				labels_moved = true;
			}
			if (streams) {
				// As before the frame's first part was published: the CP waits for each part where the title's own did.
				*flag = first_n - 1u;
				*done = first_n - 1u;
				__sync_synchronize();
			}
			const uint64_t t0       = ReplayNowNs();
			uint64_t       deadline = t0 + 1000000000ull;
			uint64_t       last[2]  = {0, 0};
			bool           failed   = false;
			run.reset_ns[pass]      = t0 - t_reset;
			for (const ReplayEvent& e: f.events) {
				if (paced && !failed) {
					// No later than 200 ms in: a frame with a hitch in it is not waited out.
					uint64_t off = e.t_ns > t_first ? e.t_ns - t_first : 0;
					if (ready) {
						lead = e.avail_ns > a_first && e.avail_ns - a_first > lead ? e.avail_ns - a_first : lead;
						off  = lead;
					}
					const uint64_t when = t0 + (off < 200000000ull ? off : 200000000ull);
					for (uint64_t now = ReplayNowNs(); now < when; now = ReplayNowNs()) {
						if (when - now > 100000ull) {
							ReplaySleepUs(static_cast<long>((when - now - 60000ull) / 1000ull));
						}
					}
				}
				if (e.cs >= 0) {
					if (failed) {
						continue;
					}
					const ReplayCs& c   = f.cs[static_cast<size_t>(e.cs)];
					uint64_t        seq = 0;
					if (const int r = ReplaySubmit(&f.ibs[c.first_ib], c.ibs, f.bo_lists[c.bos], &seq); r != 0) {
						failed     = true;
						run.status = kReplaySubmitFailed;
						run.err    = r;
						continue;
					}
					last[c.ring & 1u] = seq;
					continue;
				}
				// A trampoline is reused only once the CP has left behind the part that used it last.
				while (e.n > run.tramps && static_cast<int32_t>(*done - (e.n - run.tramps)) < 0) {
					if (ReplayNowNs() > deadline) {
						if (!rescue()) {
							stuck = true;
							break;
						}
						deadline = ReplayNowNs() + 1000000000ull;
					}
					ReplaySleepUs(50);
				}
				if (stuck) {
					break;
				}
				auto* t = reinterpret_cast<volatile uint32_t*>(ScratchCpu() + run.tramp_offset + 32u * (e.n % run.tramps));
				for (size_t k = 0; k < e.tramp.size(); k++) {
					t[k] = e.tramp[k];
				}
				__sync_synchronize();
				*flag = e.n;
				__sync_synchronize();
			}
			run.submit_ns[pass] = ReplayNowNs() - t0;
			for (uint32_t ring = 0; ring < 2 && !stuck; ring++) {
				while (last[ring] != 0) {
					const uint64_t now = ReplayNowNs();
					const int      st  = ReplayWait(last[ring], AMDGPU_HW_IP_GFX, ring, deadline > now ? deadline - now : 0);
					if (st == 0) {
						break;
					}
					if (st < 0 || !rescue()) {
						stuck   = true;
						run.err = st;
						break;
					}
					deadline = ReplayNowNs() + 1000000000ull;
				}
			}
			if (stuck) {
				break;
			}
			run.pass_ns[pass] = ReplayNowNs() - t0;
			run.done          = pass + 1;
			if (failed || run.rescued) {
				break;
			}
		}
		if (stuck) {
			run.status = kReplayStuck;
			return;
		}
		// The stream's words and the labels as the title left them.
		*flag = flag_end;
		*done = done_end;
		__sync_synchronize();
		if (labels_moved && run.restore.ib_bytes != 0) {
			uint64_t seq = 0;
			int      r   = ReplaySubmit(&run.restore, 1, own_bos, &seq);
			if (r == 0) {
				r = ReplayWait(seq, run.restore.ip_type, run.restore.ring, 500000000ull);
			}
			run.restore_err = r;
		}
	}
	ReplayFrame* m_replay          = nullptr; // SetReplayCapture
	uint64_t     m_replay_avail_ns = 0;

	// A free slot, or one whose submission has finished; failing that the oldest slot of `target`'s
	// own ring, so a compute ring parked on a WAIT_REG_MEM never holds up the submission that would
	// release it (with shared round-robin slots, that is a deadlock). Only then the oldest overall.
	// Slots in the `taken` mask are skipped (the other IBs of the same CS).
	void KfdFlushAfterVaChanges() {
		static const int flush_env = [] {
			const char* v = std::getenv("KYTY_NATIVE_GPU_KFD_TLB_FLUSH");
			return v == nullptr || v[0] == '\0' ? -1 : (v[0] == '1' ? 1 : 0);
		}();
		const bool flush = flush_env == 1 || (flush_env == -1 && m_kfd_tlb_flush);
		if (const uint64_t changes = m_gem->VaChanges(); flush && changes != m_kfd_va_changes) {
			const double tf = NowSec();
			const bool   ok = m_kfd_tlb_flush ? m_kfd_tlb_flush() : m_gem->FlushKfdTlb();
			m_kfd_va_changes = changes;
			if (ok) {
				m_kfd_flushed_changes = changes;
				m_gem->ReleaseRetired(changes);
			}
			if (m_kfd_tlb_flushes++ < 8 || !ok) {
				std::fprintf(stderr, "NativeSubmitter: KFD TLB flush after GEM_VA changes %s, %.1f ms\n", ok ? "done" : "FAILED",
				             (NowSec() - tf) * 1e3);
			}
		} else if (flush && m_gem->HasRetired() && m_kfd_flushed_changes != 0) {
			m_gem->ReleaseRetired(m_kfd_flushed_changes);
		}
	}

	// A compute job cut at its guest IB stand-ins: dwords [at, at + len) of the job, or `len` dwords of guest memory at va.
	struct IbRun {
		bool     guest = false;
		size_t   at    = 0;
		uint32_t len   = 0;
		uint64_t va    = 0;
	};
	// False when the job holds none. Runs of the job's own that hold only filler NOPs are left out.
	static bool CutAtGuestIbs(std::span<const uint32_t> ib, std::vector<IbRun>* runs) {
		size_t from = 0;
		bool   any  = false;
		auto   own  = [&](size_t to) {
            for (size_t i = from; i < to; i++) {
                if (ib[i] != 0xffff1000u) {
                    runs->push_back({false, from, static_cast<uint32_t>(to - from), 0});
                    break;
                }
            }
		};
		for (size_t dw = 0; dw < ib.size();) {
			const uint32_t h = ib[dw];
			uint64_t       va  = 0;
			uint32_t       len = 0;
			if (GuestIbAt(ib, dw, &va, &len)) {
				own(dw);
				runs->push_back({true, 0, len, va});
				any  = true;
				dw  += kGuestIbNopDw;
				from = dw;
				continue;
			}
			dw += (h >> 30u) == 3u && (h & 0x3fffff00u) != 0x3fff1000u ? ((h >> 16u) & 0x3fffu) + 2u : 1u;
		}
		if (any) {
			own(ib.size());
		}
		return any;
	}

	// Submit's KFD path for a job cut at guest IBs: the job's own runs packed into slots (each IB 8-dword aligned and
	// padded), the guest's IBs between them, all on the queue's ring in order under one sequence (several when there are
	// more IBs than one submission holds; the slots wait for the last).
	Result SubmitKfdRuns(KfdQueue* q, std::span<const uint32_t> ib, const std::vector<IbRun>& runs, double timeout_sec,
	                     RingTarget target) {
		Result                                     res;
		constexpr size_t                           kSlotDw = kSlotSize / 4;
		std::vector<std::pair<uint64_t, uint32_t>> ibs;
		std::vector<uint32_t>                      used;
		std::bitset<kSlots>                        taken;
		uint32_t                                   slot = kSlots;
		size_t                                     off  = 0;
		auto take = [&]() {
			slot = PickSlot(target, taken);
			if (m_slot[slot].seq != 0) {
				if (!WaitSeq(m_slot[slot].seq, 0.0, m_slot[slot].target) && m_before_block) {
					m_before_block();
				}
				slot = WaitAnySlot(slot, taken, timeout_sec);
				if (slot == kSlots) {
					return false;
				}
				m_slot[slot].seq = 0;
			}
			taken.set(slot);
			used.push_back(slot);
			off = 0;
			return true;
		};
		for (const IbRun& run: runs) {
			if (run.guest) {
				ibs.emplace_back(run.va, run.len);
				continue;
			}
			const std::span<const uint32_t> own = ib.subspan(run.at, run.len);
			std::vector<std::pair<size_t, size_t>> pieces;
			if (own.size() + 8 <= kSlotDw) {
				pieces.emplace_back(0, own.size());
			} else {
				pieces = SplitIbAtPackets(own, kSlotDw - 8);
			}
			if (pieces.empty()) {
				res.err = -E2BIG;
				return res;
			}
			for (const auto& [at, len]: pieces) {
				const size_t padded = (len + 7u) & ~size_t {7};
				if (slot == kSlots || off + padded > kSlotDw) {
					if (used.size() == kSlots || !take()) {
						res.timed_out = true;
						return res;
					}
				}
				auto* dst = reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(m_ib_cpu) + slot * kSlotSize) + off;
				std::memcpy(dst, own.data() + at, len * 4);
				for (size_t i = len; i < padded; i++) {
					dst[i] = 0xffff1000u;
				}
				ibs.emplace_back(m_ib_kfd_va + slot * kSlotSize + off * 4, static_cast<uint32_t>(padded));
				off += padded;
			}
		}
		__sync_synchronize();
		KfdFlushAfterVaChanges();
		const double     t0  = NowSec();
		uint64_t         seq = 0;
		constexpr size_t kIbsPerSubmit = 512; // well inside the ring with the ACQUIRE_MEM and the fence
		for (size_t i = 0; i < ibs.size(); i += kIbsPerSubmit) {
			const size_t n = std::min(kIbsPerSubmit, ibs.size() - i);
			if (!q->Submit(std::span<const std::pair<uint64_t, uint32_t>>(ibs.data() + i, n), timeout_sec, &seq)) {
				res.timed_out = true;
				return res;
			}
		}
		if (m_kfd_guest_jobs++ < 4) {
			std::fprintf(stderr, "NativeSubmitter: %zu dwords to KFD queue %u as %zu IBs, guest memory among them (sequence %llu)\n",
			             ib.size(), target.ring, ibs.size(), static_cast<unsigned long long>(seq));
		}
		for (const uint32_t s: used) {
			m_slot[s].seq    = seq;
			m_slot[s].target = target;
			m_slot[s].order  = ++m_slot_order;
		}
		res.submitted  = true;
		res.completed  = true;
		res.seq        = seq;
		res.cs_seconds = NowSec() - t0;
		res.seconds    = res.cs_seconds;
		return res;
	}

	uint32_t PickSlot(RingTarget target, const std::bitset<kSlots>& taken = {}) {
		for (uint32_t step = 0; step < kSlots; step++) {
			const uint32_t i = (m_pick_cursor + step) & (kSlots - 1u);
			if (taken[i]) {
				continue;
			}
			if (m_slot[i].seq == 0) {
				m_pick_cursor = (i + 1u) & (kSlots - 1u);
				return i;
			}
			if (WaitSeq(m_slot[i].seq, 0.0, m_slot[i].target)) {
				m_slot[i].seq = 0;
				m_pick_cursor = (i + 1u) & (kSlots - 1u);
				return i;
			}
		}
		uint32_t own = kSlots, any = kSlots;
		for (uint32_t i = 0; i < kSlots; i++) {
			if (taken[i]) {
				continue;
			}
			const bool same = m_slot[i].target.ip_type == target.ip_type && m_slot[i].target.ring == target.ring;
			if (same && (own == kSlots || m_slot[i].order < m_slot[own].order)) {
				own = i;
			}
			if (any == kSlots || m_slot[i].order < m_slot[any].order) {
				any = i;
			}
		}
		const uint32_t chosen = own != kSlots ? own : any;
		m_pick_cursor         = (chosen + 1u) & (kSlots - 1u);
		return chosen;
	}
	// Every slot is in use: waits until the submission of any slot outside `taken` ends and returns that
	// slot, or kSlots after `timeout_sec`. Between looks at them all it waits a moment on `first`.
	uint32_t WaitAnySlot(uint32_t first, const std::bitset<kSlots>& taken, double timeout_sec) {
		const double deadline = NowSec() + timeout_sec;
		for (;;) {
			for (uint32_t i = 0; i < kSlots; i++) {
				if (!taken[i] && (m_slot[i].seq == 0 || WaitSeq(m_slot[i].seq, 0.0, m_slot[i].target))) {
					return i;
				}
			}
			const double left = deadline - NowSec();
			if (left <= 0.0) {
				return kSlots;
			}
			if (WaitSeq(m_slot[first].seq, std::min(left, 0.001), m_slot[first].target)) {
				return first;
			}
		}
	}
	bool     m_async     = false;
	bool     m_gfx_mem_sync = false;
	std::function<void()> m_before_block; // SetBeforeBlockingWait
	std::vector<uint32_t> m_part_guard;   // SetGfxPartGuard
	uint64_t m_slot_order  = 0;
	uint32_t m_pick_cursor = 0;
	SlotUse  m_slot[kSlots];
	static constexpr uint32_t kDoneIps = 4, kDoneRings = 8;
	std::atomic<uint64_t> m_done_seq[kDoneIps][kDoneRings] {}; // DoneSeq
	uint32_t m_compute_rings = 0; // bitmask from AMDGPU_INFO_HW_IP_INFO
	uint32_t m_gfx_rings     = 1; // the same for the graphics rings
	std::vector<uint32_t> m_gds_handles; // GDS, GWS and OA buffers listed in every submission
	uint32_t              m_gds_size = 0;
};

} // namespace Libs::Graphics::NativeGpu

#endif // KYTY_GEM_BACKING_SUPPORTED

#endif // EMULATOR_SRC_GRAPHICS_NATIVE_GPU_NATIVESUBMIT_H_
