#ifndef EMULATOR_SRC_GRAPHICS_NATIVE_GPU_NATIVEKFD_H_
#define EMULATOR_SRC_GRAPHICS_NATIVE_GPU_NATIVEKFD_H_

#include "graphics/native_gpu/gemBacking.h"

#if KYTY_GEM_BACKING_SUPPORTED

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <functional>
#include <span>
#include <utility>

#include <fcntl.h>
#include <linux/kfd_ioctl.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

namespace Libs::Graphics::NativeGpu {

// A KFD user-mode compute queue: a PM4 ring of our own in the GPU VM of the GemBacking's render-node
// file, submitted by writing its write pointer to a doorbell, with no CS ioctl. This is how the PS5
// kernel gives a title its compute queues (a hardware queue per queue, rung directly), and what the
// forwarder's asynchronous compute buffers run on with KYTY_NATIVE_GPU_KFD_QUEUES=1.
//
// Every IB the queue runs is followed by an end-of-pipe RELEASE_MEM of its sequence number to the
// queue's fence dword, so a submission is done once Fence() has reached it. The IB itself, and all
// memory it reaches, must be KFD buffers (GemBacking with KYTY_NATIVE_GPU_KFD_MEMORY): KFD keeps those
// resident, while a render-node buffer is only valid during a CS that lists it.
//
// Queue creation follows the kernel's checks (kfd_queue_acquire_buffers): a 4 KiB EOP buffer in VRAM,
// a context save area of exactly cwsr_size plus 32 bytes per wave, a write/read pointer page, and the
// doorbell mapped through the process's whole 8 KiB doorbell slice.
class KfdQueue {
public:
	static constexpr uint32_t kRingBytes = 64 * 1024; // the ring's default size

	// `va` is a private GPU VA range of at least 64 MiB for the queue's own buffers.
	// `priority` is KFD's queue priority, 0-15. The v10 MQD manager turns it into the pipe priority alone
	// (CP_HQD_PIPE_PRIORITY: 0-6 low, 7-10 medium, 11-15 high); CP_HQD_QUEUE_PRIORITY stays 0.
	// `ring_bytes`: the ring's size, a power of two from 4 KiB to 1 MiB.
	// `flush_tlb` invalidates the KFD VMIDs' TLBs once the queue's buffers are mapped. The stock amdgpu
	// without the firmware scheduler never does: a process gets VMID 8 again, and its queue's CP read
	// the previous process's ring and pointers at the same addresses through stale entries (CPF faults
	// at the pointer page, an illegal opcode) until the board rebooted.
	static KfdQueue* Create(int kfd_fd, uint32_t gpu_id, int drm_fd, uint64_t va, uint32_t priority = 7,
	                        uint32_t ring_bytes = kRingBytes, const std::function<bool()>& flush_tlb = {}) {
		auto* q          = new KfdQueue();
		q->m_kfd         = kfd_fd;
		q->m_gpu         = gpu_id;
		q->m_drm         = drm_fd;
		q->m_ring_dwords = ring_bytes / 4;
		uint32_t cu = 0, cwsr = 0, ctl = 0;
		ReadTopology(gpu_id, &cu, &cwsr, &ctl);
		const uint64_t debug = (static_cast<uint64_t>(cu) * 32 * 32 + 63) & ~63ull; // 32 waves per CU, 32 bytes each
		const uint64_t save  = (cwsr + debug + 4095) & ~4095ull;
		// The flags kfd_probe's queue runs with (cached, coherent GTT).
		constexpr uint32_t gtt = KFD_IOC_ALLOC_MEM_FLAGS_GTT | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE |
		                         KFD_IOC_ALLOC_MEM_FLAGS_EXECUTABLE | KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE |
		                         KFD_IOC_ALLOC_MEM_FLAGS_COHERENT;
		if (cu == 0 || cwsr == 0 || !q->Alloc(&q->m_ring, va, ring_bytes, gtt) || !q->Alloc(&q->m_ptrs, va + 0x100000, 4096, gtt) ||
		    // The CP's fetcher reaches the EOP buffer with execute permission (an end-of-pipe RELEASE_MEM
		    // without it is a permission fault on the queue's VMID).
		    !q->Alloc(&q->m_eop, va + 0x200000, 4096,
		              KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE | KFD_IOC_ALLOC_MEM_FLAGS_EXECUTABLE |
		                  KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE) ||
		    !q->Alloc(&q->m_save, va + 0x1000000, save, gtt)) {
			std::fprintf(stderr, "KfdQueue: buffers for a queue failed (%u CUs, cwsr %u)\n", cu, cwsr);
			delete q;
			return nullptr;
		}
		std::memset(q->m_ring.cpu, 0, ring_bytes);
		std::memset(q->m_ptrs.cpu, 0, 4096);
		if (flush_tlb && !flush_tlb()) {
			std::fprintf(stderr, "KfdQueue: KFD TLB flush before the queue failed\n");
		}
		struct kfd_ioctl_create_queue_args a {};
		a.ring_base_address        = q->m_ring.va;
		a.write_pointer_address    = q->m_ptrs.va;
		a.read_pointer_address     = q->m_ptrs.va + kRptrOffset;
		a.ring_size                = ring_bytes;
		a.gpu_id                   = gpu_id;
		a.queue_type               = KFD_IOC_QUEUE_TYPE_COMPUTE;
		a.queue_percentage         = 100;
		a.queue_priority           = priority;
		a.eop_buffer_address       = q->m_eop.va;
		a.eop_buffer_size          = 4096;
		a.ctx_save_restore_address = q->m_save.va;
		a.ctx_save_restore_size    = cwsr;
		a.ctl_stack_size           = ctl;
		int r = q->KfdIoctl(AMDKFD_IOC_CREATE_QUEUE, &a);
		if (r != 0) {
			std::fprintf(stderr, "KfdQueue: CREATE_QUEUE failed: %s\n", std::strerror(-r));
			delete q;
			return nullptr;
		}
		q->m_queue_id    = a.queue_id;
		q->m_has_queue   = true;
		constexpr uint64_t kSlice = 8192;
		void* db = ::mmap(nullptr, kSlice, PROT_READ | PROT_WRITE, MAP_SHARED, kfd_fd, static_cast<off_t>(a.doorbell_offset & ~(kSlice - 1)));
		if (db == MAP_FAILED) {
			std::fprintf(stderr, "KfdQueue: doorbell mmap failed: %s\n", std::strerror(errno));
			delete q;
			return nullptr;
		}
		q->m_db_page  = db;
		q->m_doorbell = reinterpret_cast<volatile uint64_t*>(static_cast<uint8_t*>(db) + (a.doorbell_offset & (kSlice - 1)));
		// A first packet right away (a fence write), as kfd_probe does: the queue is known to run before
		// any work depends on it.
		const uint64_t s = ++q->m_seq;
		q->Push(Pkt3(0x37, 4)); // WRITE_DATA: memory, write confirm
		q->Push((5u << 8u) | (1u << 20u));
		q->Push(static_cast<uint32_t>(q->FenceVa()));
		q->Push(static_cast<uint32_t>(q->FenceVa() >> 32u));
		q->Push(static_cast<uint32_t>(s));
		__sync_synchronize();
		*reinterpret_cast<volatile uint64_t*>(q->m_ptrs.cpu) = q->m_wptr;
		__sync_synchronize();
		*q->m_doorbell = q->m_wptr;
		if (!q->Wait(s, 1.0)) {
			std::fprintf(stderr, "KfdQueue: queue %u does not run its first packet\n", q->m_queue_id);
			delete q;
			return nullptr;
		}
		return q;
	}

	~KfdQueue() {
		if (m_has_queue) {
			struct kfd_ioctl_destroy_queue_args d {};
			d.queue_id = m_queue_id;
			KfdIoctl(AMDKFD_IOC_DESTROY_QUEUE, &d);
		}
		if (m_db_page != nullptr) {
			::munmap(m_db_page, 8192);
		}
		Free(&m_save);
		Free(&m_eop);
		Free(&m_ptrs);
		Free(&m_ring);
	}

	// Destroys the queue (KFD dequeues it, a wave or a WAIT_REG_MEM in flight included: kfd_probe stopwait)
	// and keeps its buffers. Its doorbell then rings nothing. True when KFD did.
	bool Stop() {
		if (!m_has_queue) {
			return false;
		}
		struct kfd_ioctl_destroy_queue_args d {};
		d.queue_id  = m_queue_id;
		m_has_queue = false;
		return KfdIoctl(AMDKFD_IOC_DESTROY_QUEUE, &d) == 0;
	}

	KfdQueue(const KfdQueue&)            = delete;
	KfdQueue& operator=(const KfdQueue&) = delete;

	// Runs the `dwords` of IB at GPU VA `ib_va`, then writes the returned sequence number to the fence.
	// False when the ring stayed full for `timeout_sec`.
	bool Submit(uint64_t ib_va, uint32_t dwords, double timeout_sec, uint64_t* seq) {
		const std::pair<uint64_t, uint32_t> ib[1] = {{ib_va, dwords}};
		return Submit(ib, timeout_sec, seq);
	}
	// One submission of several IBs run back to back (an ACB longer than a submitter slot, cut at packet
	// boundaries), with one sequence for them all: the queue carries its state from one IB to the next as it
	// does through one long IB.
	bool Submit(std::span<const std::pair<uint64_t, uint32_t>> ibs, double timeout_sec, uint64_t* seq) {
		const uint32_t     kPacket = 8 + 4 * static_cast<uint32_t>(ibs.size()) + 8; // ACQUIRE_MEM + INDIRECT_BUFFERs + RELEASE_MEM
		const double       end     = Now() + timeout_sec;
		while (m_wptr + kPacket - Rptr() > m_ring_dwords - 8) {
			if (Now() > end) {
				return false;
			}
			::sched_yield();
		}
		const uint64_t s = ++m_seq;
		// Before every IB, what amdgpu puts before every IB of a CS (gfx_v10_0_emit_mem_sync): an ACQUIRE_MEM
		// that writes back and invalidates GL2, GLM, GL1, GLV, GLK and GLI. GL2 caches guest memory (GTT,
		// MTYPE NC) and does not see the title's CPU stores, so without it a dispatch read descriptors the
		// title had rewritten since (SQC faults at garbage addresses once tracker
		// stores stopped invalidating GL2); on the PS5 memory shared with the GPU is coherent. Once per
		// submitted ACB, not at every label. KYTY_NATIVE_GPU_KFD_IB_SYNC=0 leaves it out, =1 also ends the
		// IB with amdgpu's fence form.
		// Not needed while the title's shared memory maps coherent (GemBacking::AnyCoherentType, the default),
		// as on the PS5, where its CPU stores live; =1 or =2 brings it back.
		static const char* const ib_sync_env = std::getenv("KYTY_NATIVE_GPU_KFD_IB_SYNC");
		static const bool        ib_acquire  = ib_sync_env == nullptr || ib_sync_env[0] == '\0'
		                                           ? !GemBacking::AnyCoherentType()
		                                           : ib_sync_env[0] != '0';
		static const bool        ib_sync     = ib_sync_env != nullptr && ib_sync_env[0] == '1';
		if (ib_acquire) {
			Push(Pkt3(0x58, 7));
			Push(0u);
			Push(0xffffffffu);
			Push(0x00ffffffu);
			Push(0u);
			Push(0u);
			Push(0x0000000au);
			Push(1u | (1u << 4u) | (1u << 5u) | (1u << 7u) | (1u << 8u) | (1u << 9u) | (1u << 14u) | (1u << 15u));
		}
		// INDIRECT_BUFFER: address (dword aligned), size and VALID; the queue's own VMID runs it.
		for (const auto& [ib_va, dwords]: ibs) {
			Push(Pkt3(0x3f, 3));
			Push(static_cast<uint32_t>(ib_va) & ~3u);
			Push(static_cast<uint32_t>(ib_va >> 32u));
			Push(dwords | (1u << 23u));
		}
		// RELEASE_MEM end of pipe, the 32-bit data written past the caches: the queue's own sequence, which
		// only says the IB finished (its slot can be reused). With KYTY_NATIVE_GPU_KFD_IB_SYNC=1 amdgpu's
		// fence form (CACHE_FLUSH_AND_INV_TS_EVENT, GLM and GL2 written back in sequence); else bottom of
		// pipe without cache actions, the title's releases make its results visible.
		Push(Pkt3(0x49, 7));
		Push(ib_sync ? 0x14u | (5u << 8u) | (1u << 12u) | (1u << 13u) | (1u << 21u) | (1u << 22u) | (3u << 25u)
		             : 0x28u | (5u << 8u) | (3u << 25u));
		Push(1u << 29u);
		Push(static_cast<uint32_t>(FenceVa()));
		Push(static_cast<uint32_t>(FenceVa() >> 32u));
		Push(static_cast<uint32_t>(s));
		Push(0u);
		Push(0u);
		__sync_synchronize();
		*reinterpret_cast<volatile uint64_t*>(m_ptrs.cpu) = m_wptr;
		__sync_synchronize();
		*m_doorbell = m_wptr;
		*seq        = s;
		return true;
	}

	// An end-of-pipe interrupt with context id `ctx` (and the next sequence number to the fence), so the
	// EOP log (KfdEopLog) shows which hardware queue (me, pipe, queue) this queue runs on.
	void RaiseCalibration(uint32_t ctx) {
		const uint64_t s = ++m_seq;
		Push(Pkt3(0x49, 7));
		Push(0x28u | (5u << 8u) | (3u << 25u)); // bottom of pipe, as Submit's fence
		Push((1u << 29u) | (2u << 24u));        // 32-bit data, INT_SEL 2
		Push(static_cast<uint32_t>(FenceVa()));
		Push(static_cast<uint32_t>(FenceVa() >> 32u));
		Push(static_cast<uint32_t>(s));
		Push(0u);
		Push(ctx);
		__sync_synchronize();
		*reinterpret_cast<volatile uint64_t*>(m_ptrs.cpu) = m_wptr;
		__sync_synchronize();
		*m_doorbell = m_wptr;
	}

	// Waits on the GPU until the dword at `va` is at least `ref`, then raises an end-of-pipe interrupt
	// with context id `ctx` (and the next sequence number to the fence). A KFD queue's interrupts reach
	// KFD events on the stock amdgpu, which drops those of render-node submissions: this relays a
	// point the gfx ring passes to such an event. False when the ring is full (nothing queued).
	bool RelayInterrupt(uint64_t va, uint32_t ref, uint32_t ctx) {
		constexpr uint32_t kPacket = 7 + 8; // WAIT_REG_MEM + RELEASE_MEM
		if (m_wptr + kPacket - Rptr() > m_ring_dwords - 8) {
			return false;
		}
		const uint64_t s = ++m_seq;
		Push(Pkt3(0x3c, 6));
		Push(5u | (1u << 4u)); // greater or equal, memory
		Push(static_cast<uint32_t>(va) & ~3u);
		Push(static_cast<uint32_t>(va >> 32u));
		Push(ref);
		Push(0xffffffffu);
		Push(4u); // poll interval, as the forwarder's waits
		Push(Pkt3(0x49, 7));
		Push(0x28u | (5u << 8u) | (3u << 25u)); // bottom of pipe, as Submit's fence
		Push((1u << 29u) | (2u << 24u));        // 32-bit data, INT_SEL 2
		Push(static_cast<uint32_t>(FenceVa()));
		Push(static_cast<uint32_t>(FenceVa() >> 32u));
		Push(static_cast<uint32_t>(s));
		Push(0u);
		Push(ctx);
		__sync_synchronize();
		*reinterpret_cast<volatile uint64_t*>(m_ptrs.cpu) = m_wptr;
		__sync_synchronize();
		*m_doorbell = m_wptr;
		return true;
	}

	// The last sequence number the queue has finished (32-bit wrap-around compare with Reached).
	[[nodiscard]] uint32_t Fence() const { return *reinterpret_cast<volatile const uint32_t*>(static_cast<uint8_t*>(m_ptrs.cpu) + kFenceOffset); }
	[[nodiscard]] bool     Reached(uint64_t seq) const { return static_cast<int32_t>(Fence() - static_cast<uint32_t>(seq)) >= 0; }

	// Where the queue stands, for a timeout report.
	void Describe(char* out, size_t size) const {
		const uint64_t rptr = *reinterpret_cast<volatile const uint64_t*>(static_cast<uint8_t*>(m_ptrs.cpu) + kRptrOffset);
		std::snprintf(out, size, "queue %u: wptr %llu, rptr %llu (ring %u dwords), fence %u of %llu submitted", m_queue_id,
		              static_cast<unsigned long long>(m_wptr), static_cast<unsigned long long>(rptr), m_ring_dwords, Fence(),
		              static_cast<unsigned long long>(m_seq));
	}

	// Waits until `seq` is done; false on a timeout.
	bool Wait(uint64_t seq, double timeout_sec) const {
		const double end = Now() + timeout_sec;
		while (!Reached(seq)) {
			if (Now() > end) {
				return false;
			}
			struct timespec nap = {0, 50000};
			nanosleep(&nap, nullptr);
		}
		return true;
	}

	// True when KFD sized its queues' wave save areas for more CUs than amdgpu counted at init (the
	// BC-250's patched amdgpu: every CU the chip has), so waves may run on CUs enabled after init.
	static bool SaveAreaCoversLateCus(uint32_t gpu_id) {
		uint32_t cu = 0, cwsr = 0, ctl = 0, counted = 0;
		ReadTopology(gpu_id, &cu, &cwsr, &ctl, &counted);
		return cu > counted;
	}

	// The CUs KFD sized a queue's wave save area for, from its topology: cwsr_size is the control stack plus 0x55000
	// bytes of wave state per CU (gfx10: VGPRs, SGPRs, LDS, hardware registers), the control stack 12 bytes for each of
	// 32 waves per CU plus a 48-byte header, page aligned and at most 0x7000. The control stack alone does not tell 36,
	// 38 and 40 CUs apart (16 KiB each), and a save area sized for 40 on a 36-CU board is a page too big: KFD refuses
	// the queue. Neither formula matching (another chip): the control stack decides between `physical` and `counted`.
	static uint32_t SaveAreaCus(uint32_t counted, uint32_t physical, uint32_t cwsr, uint32_t ctl) {
		const auto ctl_for = [](uint32_t cus) { return std::min<uint32_t>((cus * 32 * 12 + 48 + 4095) & ~4095u, 0x7000); };
		constexpr uint32_t kWaveStatePerCu = 0x55000;
		if (cwsr > ctl && (cwsr - ctl) % kWaveStatePerCu == 0) {
			const uint32_t cus = (cwsr - ctl) / kWaveStatePerCu;
			if (cus != 0 && cus <= std::max(counted, physical) && ctl == ctl_for(cus)) {
				return cus;
			}
		}
		return physical > counted && ctl == ctl_for(physical) ? physical : counted;
	}

	// True when KFD never saves a queue's waves (amdgpu.cwsr_enable=0, a stock option): a preempted
	// queue drains its waves instead, so the save area's size does not matter.
	static bool WavesNeverSaved() {
		int on = 1;
		if (FILE* f = std::fopen("/sys/module/amdgpu/parameters/cwsr_enable", "re"); f != nullptr) {
			if (std::fscanf(f, "%d", &on) != 1) {
				on = 1;
			}
			std::fclose(f);
		}
		return on == 0;
	}

private:
	static constexpr uint32_t kRptrOffset  = 64;
	static constexpr uint32_t kFenceOffset = 128;

	struct Mem {
		uint64_t va     = 0;
		uint64_t size   = 0;
		uint64_t handle = 0;
		void*    cpu    = nullptr;
	};

	KfdQueue() = default;

	static double Now() {
		struct timespec ts;
		clock_gettime(CLOCK_MONOTONIC, &ts);
		return static_cast<double>(ts.tv_sec) + static_cast<double>(ts.tv_nsec) * 1e-9;
	}
	// PM4 type 3 for a compute queue (shader type bit set).
	static uint32_t Pkt3(uint32_t op, uint32_t body) { return 0xc0000000u | ((body - 1u) << 16u) | (op << 8u) | 2u; }

	[[nodiscard]] uint64_t FenceVa() const { return m_ptrs.va + kFenceOffset; }
	[[nodiscard]] uint64_t Rptr() const {
		// The CP reports the read pointer in dwords, modulo the ring size.
		const uint64_t r = *reinterpret_cast<volatile const uint64_t*>(static_cast<uint8_t*>(m_ptrs.cpu) + kRptrOffset) % m_ring_dwords;
		const uint64_t w = m_wptr % m_ring_dwords;
		return m_wptr - ((w + m_ring_dwords - r) % m_ring_dwords);
	}
	void Push(uint32_t v) { static_cast<uint32_t*>(m_ring.cpu)[(m_wptr++) % m_ring_dwords] = v; }

	int KfdIoctl(unsigned long request, void* arg) const {
		int r = -1;
		do {
			r = ::ioctl(m_kfd, request, arg);
		} while (r == -1 && (errno == EINTR || errno == EAGAIN));
		return r == -1 ? -errno : 0;
	}

	bool Alloc(Mem* m, uint64_t va, uint64_t size, uint32_t flags) {
		struct kfd_ioctl_alloc_memory_of_gpu_args a {};
		a.va_addr = va;
		a.size    = size;
		a.gpu_id  = m_gpu;
		a.flags   = flags;
		if (KfdIoctl(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &a) != 0) {
			return false;
		}
		m->va     = va;
		m->size   = size;
		m->handle = a.handle;
		struct kfd_ioctl_map_memory_to_gpu_args mp {};
		mp.handle               = a.handle;
		mp.device_ids_array_ptr = reinterpret_cast<uintptr_t>(&m_gpu);
		mp.n_devices            = 1;
		if (KfdIoctl(AMDKFD_IOC_MAP_MEMORY_TO_GPU, &mp) != 0) {
			return false;
		}
		if ((flags & KFD_IOC_ALLOC_MEM_FLAGS_GTT) != 0) {
			void* p = ::mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_SHARED, m_drm, static_cast<off_t>(a.mmap_offset));
			if (p == MAP_FAILED) {
				return false;
			}
			m->cpu = p;
		}
		return true;
	}

	void Free(Mem* m) {
		if (m->cpu != nullptr) {
			::munmap(m->cpu, m->size);
		}
		if (m->handle != 0) {
			struct kfd_ioctl_unmap_memory_from_gpu_args um {};
			um.handle               = m->handle;
			um.device_ids_array_ptr = reinterpret_cast<uintptr_t>(&m_gpu);
			um.n_devices            = 1;
			KfdIoctl(AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU, &um);
			struct kfd_ioctl_free_memory_of_gpu_args fr {};
			fr.handle = m->handle;
			KfdIoctl(AMDKFD_IOC_FREE_MEMORY_OF_GPU, &fr);
		}
		*m = Mem {};
	}

	static void ReadTopology(uint32_t gpu_id, uint32_t* cu, uint32_t* cwsr, uint32_t* ctl, uint32_t* counted_out = nullptr) {
		for (int n = 0; n < 16; n++) {
			char path[128];
			std::snprintf(path, sizeof(path), "/sys/class/kfd/kfd/topology/nodes/%d/gpu_id", n);
			FILE*    f  = std::fopen(path, "re");
			unsigned id = 0;
			if (f == nullptr) {
				continue;
			}
			const bool ok = std::fscanf(f, "%u", &id) == 1 && id == gpu_id;
			std::fclose(f);
			if (!ok) {
				continue;
			}
			std::snprintf(path, sizeof(path), "/sys/class/kfd/kfd/topology/nodes/%d/properties", n);
			if ((f = std::fopen(path, "re")) == nullptr) {
				return;
			}
			char     line[128];
			unsigned simd = 0, per_cu = 1, arrays = 0, cu_per_array = 0;
			while (std::fgets(line, sizeof(line), f) != nullptr) {
				std::sscanf(line, "simd_count %u", &simd);
				std::sscanf(line, "simd_per_cu %u", &per_cu);
				std::sscanf(line, "array_count %u", &arrays);
				std::sscanf(line, "cu_per_simd_array %u", &cu_per_array);
				std::sscanf(line, "cwsr_size %u", cwsr);
				std::sscanf(line, "ctl_stack_size %u", ctl);
			}
			std::fclose(f);
			// The CUs KFD sized the save area for (SaveAreaCus): the ones amdgpu counted at init, or every
			// CU the chip has (the BC-250's patched amdgpu: 40, of which bc250-cu-live-manager enables 16
			// after init); the debug area the queue's buffer also holds follows from it.
			const uint32_t counted  = per_cu != 0 ? simd / per_cu : 0;
			const uint32_t physical = arrays * cu_per_array;
			*cu                     = SaveAreaCus(counted, physical, *cwsr, *ctl);
			if (counted_out != nullptr) {
				*counted_out = counted;
			}
			return;
		}
	}

	int               m_kfd = -1;
	int               m_drm = -1;
	uint32_t          m_gpu = 0;
	uint32_t          m_ring_dwords = kRingBytes / 4;
	Mem               m_ring, m_ptrs, m_eop, m_save;
	uint32_t          m_queue_id  = 0;
	bool              m_has_queue = false;
	void*             m_db_page   = nullptr;
	volatile uint64_t* m_doorbell = nullptr;
	uint64_t          m_wptr      = 0;
	uint64_t          m_seq       = 0;
};

// The end-of-pipe interrupt of the tracker's releases: a KFD signal event whose id they carry as
// their context id (INT_SEL 2), so the tracker sleeps until the GPU passes a point, woken by the
// interrupt the way the PS5 kernel takes a title's EOP interrupts. Stock KFD drops EOP interrupts of
// render-node submissions (their VMIDs are not KFD's); the patched amdgpu (tools/bc250-amdgpu,
// bc250_gfx_eop_events=1 or 2) signals the event its context id names, from gfx rings, amdgpu compute
// rings and KFD queues alike. The event resets as a wait takes it, so interrupts that land while
// nobody waits leave it set for the next wait and none is lost.
//
// Stock KFD (Stock) signals it only from KFD queues' interrupts, and only while the event's mailbox
// slot in the signal page is written: it takes the slot back as it signals the event, and an
// interrupt that finds the slot taken signals nothing. The GPU does not write the slot here; the
// tracker does (Arm), after each wait and before it looks at its points, so an interrupt that comes
// before it looks is one whose point it sees, and one that comes after leaves the event set.
class KfdEopEvent {
public:
	KfdEopEvent() = default;
	~KfdEopEvent() { Reset(); }
	KfdEopEvent(const KfdEopEvent&)            = delete;
	KfdEopEvent& operator=(const KfdEopEvent&) = delete;

	void Reset() {
		if (m_kfd_fd >= 0 && m_event_id != 0) {
			struct kfd_ioctl_destroy_event_args d {};
			d.event_id = m_event_id;
			int r      = -1;
			do {
				r = ::ioctl(m_kfd_fd, AMDKFD_IOC_DESTROY_EVENT, &d);
			} while (r == -1 && (errno == EINTR || errno == EAGAIN));
		}
		if (m_page != nullptr) {
			::munmap(const_cast<uint64_t*>(m_page), kPageBytes);
		}
		// Do not FREE_MEMORY_OF_GPU on a bound signal page handle: kfd_ioctl_free_memory_of_gpu
		// rejects freeing p->signal_handle (-EBUSY) while the KFD process fd remains open.
		m_kfd_fd   = -1;
		m_event_id = 0;
		m_page     = nullptr;
		m_mailbox  = nullptr;
	}

	// True when amdgpu is the BC-250 build that signals it from every ring (bc250_gfx_eop_events 1,
	// or 2: context id 0 from an IB goes to the EOP log too).
	static bool FromEveryRing() {
		int on = 0;
		if (FILE* f = std::fopen("/sys/module/amdgpu/parameters/bc250_gfx_eop_events", "re"); f != nullptr) {
			if (std::fscanf(f, "%d", &on) != 1) {
				on = 0;
			}
			std::fclose(f);
		}
		return on >= 1;
	}

	// The event's id, 0 when the kernel would not deliver it (stock amdgpu, or no KFD process).
	static uint32_t Create(int kfd_fd) { return FromEveryRing() ? CreateEvent(kfd_fd, 0, nullptr, nullptr) : 0; }

	// Creates a signal event for the patched amdgpu without arming its mailbox slot, while still
	// providing the user-allocated 32 KiB GTT signal page required by Linux 7.3+ (kfd_kmap_event_page).
	uint32_t OpenPatched(int kfd_fd, uint32_t gpu_id = 0, int drm_fd = -1, uint64_t signal_va = 0) {
		return FromEveryRing() ? Init(kfd_fd, gpu_id, drm_fd, signal_va, false) : 0;
	}

	// The event on any amdgpu, signaled from KFD queues only unless FromEveryRing; `Arm` its mailbox
	// before every wait. 0 without KFD. Allocates a 32 KiB KFD GTT BO when `gpu_id`, `drm_fd` and
	// `signal_va` are supplied so Linux 7.3+ (which removed legacy allocate_signal_page) succeeds
	// via kfd_kmap_event_page, falling back to legacy event_page_offset == 0 when unavailable.
	uint32_t Stock(int kfd_fd, uint32_t gpu_id = 0, int drm_fd = -1, uint64_t signal_va = 0) {
		return Init(kfd_fd, gpu_id, drm_fd, signal_va, true);
	}

	// CPU mapping of the KFD signal page (4096 uint64_t slots) when user-allocated, else nullptr.
	[[nodiscard]] volatile uint64_t* SignalPage() const { return m_page; }

	// Writes the mailbox slot (anything but KFD's unsignaled value), so the next interrupt signals the event.
	void Arm() {
		if (m_mailbox != nullptr) {
			*m_mailbox = 1;
			__sync_synchronize();
		}
	}

	// True when the event fired within `timeout_ms` (or had fired since the last wait).
	static bool Wait(int kfd_fd, uint32_t id, uint32_t timeout_ms) {
		struct kfd_event_data             ev {};
		struct kfd_ioctl_wait_events_args w {};
		ev.event_id  = id;
		w.events_ptr = reinterpret_cast<uintptr_t>(&ev);
		w.num_events = 1;
		w.timeout    = timeout_ms;
		int r        = 0;
		do {
			r = ::ioctl(kfd_fd, AMDKFD_IOC_WAIT_EVENTS, &w);
		} while (r == -1 && errno == EINTR);
		return r == 0 && w.wait_result == KFD_IOC_WAIT_RESULT_COMPLETE;
	}

private:
	static constexpr uint32_t kSlots     = 4096; // KFD_SIGNAL_EVENT_LIMIT
	static constexpr size_t   kPageBytes = static_cast<size_t>(kSlots) * sizeof(uint64_t);

	static int KfdIoctl(int kfd_fd, unsigned long request, void* arg) {
		int r = -1;
		do {
			r = ::ioctl(kfd_fd, request, arg);
		} while (r == -1 && (errno == EINTR || errno == EAGAIN));
		return r == -1 ? -errno : 0;
	}

	static void FreeKfdBo(int kfd_fd, uint64_t handle) {
		if (handle == 0) {
			return;
		}
		struct kfd_ioctl_free_memory_of_gpu_args f {};
		f.handle = handle;
		KfdIoctl(kfd_fd, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &f);
	}

	static void DestroyEvent(int kfd_fd, uint32_t id) {
		if (id == 0) {
			return;
		}
		struct kfd_ioctl_destroy_event_args d {};
		d.event_id = id;
		KfdIoctl(kfd_fd, AMDKFD_IOC_DESTROY_EVENT, &d);
	}

	static uint32_t CreateEvent(int kfd_fd, uint64_t in_page_offset, uint64_t* page_offset, uint32_t* slot_index,
	                            bool log_error = true) {
		if (kfd_fd < 0) {
			return 0;
		}
		struct kfd_ioctl_create_event_args a {};
		a.event_page_offset = in_page_offset;
		a.event_type        = KFD_IOC_EVENT_SIGNAL;
		a.auto_reset        = 1;
		const int r         = KfdIoctl(kfd_fd, AMDKFD_IOC_CREATE_EVENT, &a);
		if (r != 0) {
			if (log_error) {
				std::fprintf(stderr, "KfdEopEvent: CREATE_EVENT failed: %s\n", std::strerror(-r));
			}
			return 0;
		}
		if (page_offset != nullptr) {
			*page_offset = a.event_page_offset;
		}
		if (slot_index != nullptr) {
			*slot_index = a.event_slot_index;
		}
		return a.event_id;
	}

	uint32_t Init(int kfd_fd, uint32_t gpu_id, int drm_fd, uint64_t signal_va, bool arm_mailbox) {
		Reset();
		if (kfd_fd < 0) {
			return 0;
		}
		// Modern KFD ABI (since Linux 4.18, mandatory on Linux 7.3+): allocate a 32 KiB coherent GTT
		// buffer via AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, pass its handle in event_page_offset for
		// kfd_kmap_event_page(), and mmap the buffer through the DRM render node.
		if (gpu_id != 0 && drm_fd >= 0 && signal_va != 0) {
			struct kfd_ioctl_alloc_memory_of_gpu_args alloc {};
			alloc.va_addr = signal_va;
			alloc.size    = kPageBytes;
			alloc.gpu_id  = gpu_id;
			alloc.flags   = KFD_IOC_ALLOC_MEM_FLAGS_GTT | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE |
			                KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE | KFD_IOC_ALLOC_MEM_FLAGS_COHERENT;
			const int ar = KfdIoctl(kfd_fd, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &alloc);
			if (ar == 0 && alloc.handle != 0) {
				uint32_t       slot = 0;
				const uint32_t id   = CreateEvent(kfd_fd, alloc.handle, nullptr, &slot, /*log_error=*/false);
				if (id != 0) {
					const uint32_t idx = (slot != 0 && slot < kSlots) ? slot : id;
					if (idx >= kSlots) {
						DestroyEvent(kfd_fd, id);
						return 0;
					}
					void* page = ::mmap(nullptr, kPageBytes, PROT_READ | PROT_WRITE, MAP_SHARED, drm_fd,
					                    static_cast<off_t>(alloc.mmap_offset));
					if (page == MAP_FAILED) {
						std::fprintf(stderr, "KfdEopEvent: user signal page mmap failed: %s\n", std::strerror(errno));
						if (arm_mailbox) {
							DestroyEvent(kfd_fd, id);
							return 0;
						}
						m_kfd_fd   = kfd_fd;
						m_event_id = id;
						return id;
					}
					m_kfd_fd   = kfd_fd;
					m_event_id = id;
					m_page     = static_cast<volatile uint64_t*>(page);
					if (arm_mailbox) {
						m_mailbox = m_page + idx;
						Arm();
					}
					return id;
				}
				// CREATE_EVENT rejected the BO before binding p->signal_page; free it before fallback.
				FreeKfdBo(kfd_fd, alloc.handle);
			} else if (ar != 0) {
				std::fprintf(stderr, "KfdEopEvent: signal page alloc failed: %s\n", std::strerror(-ar));
			}
		}
		// Legacy fallback for older kernels with kernel-allocated KFD_MMAP_TYPE_EVENTS signal page.
		uint64_t       offset = 0;
		uint32_t       slot   = 0;
		const uint32_t id     = CreateEvent(kfd_fd, 0, &offset, &slot);
		if (id == 0) {
			return 0;
		}
		if (!arm_mailbox) {
			m_kfd_fd   = kfd_fd;
			m_event_id = id;
			return id;
		}
		const uint32_t idx = (slot != 0 && slot < kSlots) ? slot : id;
		if (offset == 0 || idx >= kSlots) {
			DestroyEvent(kfd_fd, id);
			return 0;
		}
		void* page = ::mmap(nullptr, kPageBytes, PROT_READ | PROT_WRITE, MAP_SHARED, kfd_fd, static_cast<off_t>(offset));
		if (page == MAP_FAILED) {
			std::fprintf(stderr, "KfdEopEvent: signal page mmap failed: %s\n", std::strerror(errno));
			DestroyEvent(kfd_fd, id);
			return 0;
		}
		m_kfd_fd   = kfd_fd;
		m_event_id = id;
		m_page     = static_cast<volatile uint64_t*>(page);
		m_mailbox  = m_page + idx;
		Arm();
		return id;
	}

	int                m_kfd_fd   = -1;
	uint32_t           m_event_id = 0;
	volatile uint64_t* m_page     = nullptr;
	volatile uint64_t* m_mailbox  = nullptr;
};

// The patched amdgpu's EOP log (kfd_bc250_eop_log): every end-of-pipe interrupt of this VM whose
// context id is a title's (not 0, bit 27 clear) lands in a ring in the upper half of the KFD signal
// page, with the ring it came from, and signals one event. This is how a title's interrupts reach its
// event queue with their context ids, as the PS5 kernel hands them over. Context ids with bit 27 set
// name a KFD event instead (KfdEopEvent, shifted by kEventBit once the log is open).
class KfdEopLog {
public:
	static constexpr uint32_t kEventBit = 1u << 27u;

	// True once the log is registered; false on a kernel without it (ENOTTY) or without KFD.
	// When `shared_page` is supplied (from KfdEopEvent::SignalPage on Linux 7.3+), reuse that CPU
	// mapping instead of mmapping /dev/kfd.
	bool Open(int kfd_fd, volatile uint64_t* shared_page = nullptr) {
		struct kfd_ioctl_create_event_args a {};
		a.event_type = KFD_IOC_EVENT_SIGNAL;
		a.auto_reset = 1;
		if (kfd_fd < 0 || ::ioctl(kfd_fd, AMDKFD_IOC_CREATE_EVENT, &a) != 0) {
			return false;
		}
		volatile uint64_t* slots     = shared_page;
		void*              mapped    = nullptr;
		if (slots == nullptr) {
			if (a.event_page_offset == 0) {
				return false;
			}
			mapped = ::mmap(nullptr, kPageBytes, PROT_READ | PROT_WRITE, MAP_SHARED, kfd_fd,
			                static_cast<off_t>(a.event_page_offset));
			if (mapped == MAP_FAILED) {
				std::fprintf(stderr, "KfdEopLog: signal page mmap failed: %s\n", std::strerror(errno));
				return false;
			}
			slots = static_cast<volatile uint64_t*>(mapped);
		}
		struct {
			uint32_t event_id;
			uint32_t pad;
		} reg {a.event_id, 0};
		if (::ioctl(kfd_fd, _IOW('K', 0x80, reg), &reg) != 0) {
			if (errno != ENOTTY) {
				std::fprintf(stderr, "KfdEopLog: registering the log failed: %s\n", std::strerror(errno));
			}
			if (mapped != nullptr) {
				::munmap(mapped, kPageBytes);
			}
			return false;
		}
		m_fd    = kfd_fd;
		m_event = a.event_id;
		m_slots = slots;
		return true;
	}

	// Sleeps until the kernel signals the log or `timeout_ms` passes, then hands each new entry to
	// `f(context id, source)` in arrival order; source is VMID << 8 | the IV ring id (me bits 3:2,
	// pipe 1:0, queue 6:4). Returns how many it handed over.
	template <class F>
	uint32_t Drain(uint32_t timeout_ms, F f) {
		KfdEopEvent::Wait(m_fd, m_event, timeout_ms);
		const uint64_t head = m_slots[kHead];
		__atomic_thread_fence(__ATOMIC_ACQUIRE);
		uint64_t tail = m_slots[kTail];
		uint32_t n    = 0;
		for (; tail != head; tail++, n++) {
			const uint64_t e = m_slots[kFirst + tail % kSize];
			f(static_cast<uint32_t>(e), static_cast<uint32_t>(e >> 32u));
		}
		m_slots[kTail] = tail;
		return n;
	}

	[[nodiscard]] uint64_t Dropped() const { return m_slots == nullptr ? 0 : m_slots[kDropped]; }

private:
	static constexpr size_t   kPageBytes = 4096 * 8; // KFD_SIGNAL_EVENT_LIMIT slots
	static constexpr uint32_t kHead      = 2048;
	static constexpr uint32_t kTail      = 2049;
	static constexpr uint32_t kDropped   = 2050;
	static constexpr uint32_t kFirst     = 3072;
	static constexpr uint32_t kSize      = 1024;

	int                m_fd    = -1;
	uint32_t           m_event = 0;
	volatile uint64_t* m_slots = nullptr;
};

} // namespace Libs::Graphics::NativeGpu

#endif // KYTY_GEM_BACKING_SUPPORTED

#endif // EMULATOR_SRC_GRAPHICS_NATIVE_GPU_NATIVEKFD_H_
