#include "graphics/native_gpu/gemBacking.h"
#include "graphics/native_gpu/nativeKfd.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#if !KYTY_GEM_BACKING_SUPPORTED

int main() {
	std::puts("NativeGpuGemBackingTests: skipped (platform without amdgpu GEM backing)");
	return 0;
}

#else

#include <algorithm>
#include <cerrno>
#include <ctime>
#include <initializer_list>

#include <fcntl.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

using Libs::Graphics::NativeGpu::GemBacking;
using Libs::Graphics::NativeGpu::KfdQueue;

namespace {

void Check(bool value, const char* message) {
	if (!value) {
		std::fprintf(stderr, "NativeGpuGemBackingTests: failed: %s\n", message);
		std::abort();
	}
}

// A guest-style placeholder the backing can replace with MAP_FIXED, mirroring the reserved
// address space the emulator hands to MapView.
void* ReserveGuest(uint64_t size) {
	void* p = ::mmap(nullptr, size, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
	Check(p != MAP_FAILED, "guest placeholder reservation failed");
	return p;
}


int Ioctl(int fd, unsigned long request, void* arg) {
	int r = -1;
	do {
		r = ::ioctl(fd, request, arg);
	} while (r == -1 && (errno == EINTR || errno == EAGAIN));
	return r == -1 ? -errno : 0;
}

// A write-combined GTT buffer mapped for the CPU and at `gpu_va` in the backing's GPU VM.
struct Buffer {
	uint32_t  handle = 0;
	uint32_t* cpu    = nullptr;
	uint64_t  va     = 0;
};

Buffer CreateBuffer(int fd, uint64_t size, uint64_t gpu_va) {
	Buffer b;
	union drm_amdgpu_gem_create c;
	std::memset(&c, 0, sizeof(c));
	c.in.bo_size      = size;
	c.in.alignment    = 4096;
	c.in.domains      = AMDGPU_GEM_DOMAIN_GTT;
	c.in.domain_flags = AMDGPU_GEM_CREATE_CPU_GTT_USWC;
	Check(Ioctl(fd, DRM_IOCTL_AMDGPU_GEM_CREATE, &c) == 0, "GEM_CREATE of a command buffer failed");
	b.handle = c.out.handle;
	union drm_amdgpu_gem_mmap m;
	std::memset(&m, 0, sizeof(m));
	m.in.handle = b.handle;
	Check(Ioctl(fd, DRM_IOCTL_AMDGPU_GEM_MMAP, &m) == 0, "GEM_MMAP failed");
	void* p = ::mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, static_cast<off_t>(m.out.addr_ptr));
	Check(p != MAP_FAILED, "mmap of a command buffer failed");
	b.cpu = static_cast<uint32_t*>(p);
	struct drm_amdgpu_gem_va v;
	std::memset(&v, 0, sizeof(v));
	v.handle     = b.handle;
	v.operation  = AMDGPU_VA_OP_MAP;
	v.flags      = AMDGPU_VM_PAGE_READABLE | AMDGPU_VM_PAGE_WRITEABLE | AMDGPU_VM_PAGE_EXECUTABLE;
	v.va_address = gpu_va;
	v.map_size   = size;
	Check(Ioctl(fd, DRM_IOCTL_AMDGPU_GEM_VA, &v) == 0, "GEM_VA of a command buffer failed");
	b.va = gpu_va;
	return b;
}

uint32_t Pkt3(uint32_t op, uint32_t body_dw) {
	return (3u << 30) | ((body_dw - 1u) << 16) | (op << 8) | (1u << 1);
}

// store.s from tools/bc250-native-probe for gfx1013 wave64: s[0:1] = destination, s2 = base,
// s3 = workgroup id; lane i of group g writes base + g * 64 + i to destination + (g * 64 + i) * 4.
constexpr uint32_t kStoreShader[] = {0x34020082u, 0x8f048803u, 0x4a020204u, 0x8f058603u, 0x80050205u,
                                     0x4a040005u, 0xdc708000u, 0x00000201u, 0xbf810000u};

// Runs kStoreShader over [dst_va, dst_va + groups * 256) on the compute ring, with `extra` GEM
// handles resident, and returns once the job signaled without a context reset.
void RunStore(int fd, uint32_t ctx, const Buffer& ib, const Buffer& code, uint64_t dst_va, uint32_t base,
              uint32_t groups, const uint32_t* extra, uint32_t extra_count) {
	uint32_t n   = 0;
	auto     set = [&](uint32_t reg, std::initializer_list<uint32_t> values) {
		ib.cpu[n++] = Pkt3(0x76u, static_cast<uint32_t>(values.size()) + 1); // SET_SH_REG
		ib.cpu[n++] = (reg - 0xb000u) / 4;
		for (auto v: values) {
			ib.cpu[n++] = v;
		}
	};
	set(0xb830u, {static_cast<uint32_t>(code.va >> 8), static_cast<uint32_t>(code.va >> 40)}); // PGM_LO/HI
	set(0xb848u, {1u | (0xc0u << 12) | (1u << 21) | (1u << 30), (3u << 1) | (1u << 7)});        // RSRC1/2
	set(0xb8a0u, {0});                                                                           // RSRC3
	set(0xb854u, {0});                                                                           // RESOURCE_LIMITS
	set(0xb860u, {0});                                                                           // TMPRING_SIZE
	set(0xb858u, {0xffffffffu, 0xffffffffu});                                                    // THREAD_MGMT_SE0/1
	set(0xb864u, {0xffffffffu, 0xffffffffu});                                                    // THREAD_MGMT_SE2/3
	set(0xb810u, {0, 0, 0});                                                                     // START_X/Y/Z
	set(0xb81cu, {64, 1, 1});                                                                    // NUM_THREAD_X/Y/Z
	set(0xb900u, {static_cast<uint32_t>(dst_va), static_cast<uint32_t>(dst_va >> 32), base});   // USER_DATA_0..2
	ib.cpu[n++] = Pkt3(0x15u, 4); // DISPATCH_DIRECT
	ib.cpu[n++] = groups;
	ib.cpu[n++] = 1;
	ib.cpu[n++] = 1;
	ib.cpu[n++] = 1u | 4u | (1u << 6); // COMPUTE_SHADER_EN | FORCE_START_AT_000 | ORDER_MODE
	while ((n & 7u) != 0) {
		ib.cpu[n++] = 0xffff1000u;
	}
	__sync_synchronize();

	struct drm_amdgpu_bo_list_entry entries[32];
	uint32_t                        count = 0;
	entries[count++]                      = {ib.handle, 0};
	if (code.handle != 0) { // 0 => the code lives in an external BO passed via `extra`
		entries[count++] = {code.handle, 0};
	}
	for (uint32_t i = 0; i < extra_count; i++) {
		entries[count++] = {extra[i], 0};
	}
	struct drm_amdgpu_bo_list_in list;
	std::memset(&list, 0, sizeof(list));
	list.operation    = ~0u;
	list.list_handle  = ~0u;
	list.bo_number    = count;
	list.bo_info_size = sizeof(entries[0]);
	list.bo_info_ptr  = reinterpret_cast<uintptr_t>(entries);
	struct drm_amdgpu_cs_chunk_ib ib_info;
	std::memset(&ib_info, 0, sizeof(ib_info));
	ib_info.va_start = ib.va;
	ib_info.ib_bytes = n * 4;
	ib_info.ip_type  = AMDGPU_HW_IP_COMPUTE;
	struct drm_amdgpu_cs_chunk chunks[2];
	chunks[0]               = {AMDGPU_CHUNK_ID_IB, sizeof(ib_info) / 4, reinterpret_cast<uintptr_t>(&ib_info)};
	chunks[1]               = {AMDGPU_CHUNK_ID_BO_HANDLES, sizeof(list) / 4, reinterpret_cast<uintptr_t>(&list)};
	uint64_t           ptrs[2] = {reinterpret_cast<uintptr_t>(&chunks[0]), reinterpret_cast<uintptr_t>(&chunks[1])};
	union drm_amdgpu_cs cs;
	std::memset(&cs, 0, sizeof(cs));
	cs.in.ctx_id     = ctx;
	cs.in.num_chunks = 2;
	cs.in.chunks     = reinterpret_cast<uintptr_t>(ptrs);
	Check(Ioctl(fd, DRM_IOCTL_AMDGPU_CS, &cs) == 0, "command submission failed");

	struct timespec ts;
	clock_gettime(CLOCK_MONOTONIC, &ts);
	union drm_amdgpu_wait_cs w;
	std::memset(&w, 0, sizeof(w));
	w.in.handle  = cs.out.handle;
	w.in.timeout = static_cast<uint64_t>(ts.tv_sec + 5) * 1000000000ull + static_cast<uint64_t>(ts.tv_nsec);
	w.in.ip_type = AMDGPU_HW_IP_COMPUTE;
	w.in.ctx_id  = ctx;
	Check(Ioctl(fd, DRM_IOCTL_AMDGPU_WAIT_CS, &w) == 0 && w.out.status == 0, "GPU job did not signal");

	union drm_amdgpu_ctx q;
	std::memset(&q, 0, sizeof(q));
	q.in.op     = AMDGPU_CTX_OP_QUERY_STATE2;
	q.in.ctx_id = ctx;
	Check(Ioctl(fd, DRM_IOCTL_AMDGPU_CTX, &q) == 0 && q.out.state.flags == 0, "GPU context was reset");
}

} // namespace

int main() {
	// The CUs of a KFD queue's save area, from the topology's cwsr_size (no device needed): the stock amdgpu sizes it
	// for the 24 CUs it counted at init (the BC-250's own numbers), a patched one for 36, 38 or 40, whose control
	// stacks are all 16 KiB.
	{
		auto cwsr_for = [](uint32_t cus, uint32_t ctl) { return cus * 0x55000u + ctl; };
		Check(KfdQueue::SaveAreaCus(24, 40, 8368128, 12288) == 24, "stock amdgpu: the save area is for the 24 counted CUs");
		Check(KfdQueue::SaveAreaCus(36, 40, cwsr_for(36, 0x4000), 0x4000) == 36, "a 36-CU board: not 40 from the control stack");
		Check(KfdQueue::SaveAreaCus(38, 40, cwsr_for(38, 0x4000), 0x4000) == 38, "a 38-CU board: not 40 from the control stack");
		Check(KfdQueue::SaveAreaCus(24, 40, cwsr_for(40, 0x4000), 0x4000) == 40, "a patched amdgpu sizing for every CU: 40");
		Check(KfdQueue::SaveAreaCus(24, 40, 12345678, 12288) == 24, "no formula match: the control stack decides");
	}

	const char* device = "/dev/dri/renderD128";
	int         probe  = ::open(device, O_RDWR | O_CLOEXEC);
	if (probe < 0) {
		std::printf("NativeGpuGemBackingTests: skipped (%s unavailable: %s)\n", device,
		            std::strerror(errno));
		return 0;
	}
	::close(probe);

	const uint64_t chunk = GemBacking::BlockSize();
	// 2.5 blocks: two full blocks plus a half-size tail block, so the last block is partial.
	const uint64_t size = chunk * 2 + chunk / 2;

	GemBacking* gem = GemBacking::Create(size);
	Check(gem != nullptr, "Create returned null on a board with the device present");
	Check(gem->AliasBase() != nullptr, "alias base is null");
	Check(gem->Size() == size, "size mismatch");

	auto* alias = gem->AliasBase();

	// Case 1: a view wholly inside chunk 0. Write through the view, read through the alias.
	{
		const uint64_t off = 0x40000;  // 256 KiB in
		const uint64_t len = 0x20000;  // 128 KiB
		auto*          view = static_cast<uint32_t*>(ReserveGuest(len));
		Check(gem->MapView(reinterpret_cast<uint64_t>(view), len, off, PROT_READ | PROT_WRITE),
		      "MapView of in-chunk range failed");
		for (uint32_t i = 0; i < len / 4; i++) {
			view[i] = 0xa5000000u + i;
		}
		const auto* a = reinterpret_cast<const uint32_t*>(alias + off);
		for (uint32_t i = 0; i < len / 4; i++) {
			Check(a[i] == 0xa5000000u + i, "alias did not see view write (in-chunk)");
		}
	}

	// Case 1b: a view replaced in part. View A [a, a + 0x30000) of backing 0x100000, then view B over its middle
	// [a + 0x10000, a + 0x20000) of backing 0x200000: A's outer parts stay as two views. Case 2's promotion of block 0
	// must move all three onto the buffer (checked there).
	auto* split = static_cast<uint32_t*>(ReserveGuest(0x30000));
	{
		const uint64_t a = reinterpret_cast<uint64_t>(split);
		Check(gem->MapView(a, 0x30000, 0x100000, PROT_READ | PROT_WRITE), "MapView of view A failed");
		Check(gem->MapView(a + 0x10000, 0x10000, 0x200000, PROT_READ | PROT_WRITE), "MapView of view B failed");
		split[0]           = 0x11110000u; // A's first part, backing 0x100000
		split[0x10000 / 4] = 0x22220000u; // B, backing 0x200000
		split[0x20000 / 4] = 0x33330000u; // A's last part, backing 0x120000
		Check(reinterpret_cast<const uint32_t*>(alias + 0x120000)[0] == 0x33330000u, "A's last part must keep its backing");
		Check(reinterpret_cast<const uint32_t*>(alias + 0x200000)[0] == 0x22220000u, "B must map its own backing");
	}

	// Case 2: a view straddling the block 0 / block 1 boundary. Writes through it make both blocks
	// touched; PromoteTouched must then move them (and the case 1 range in block 0) into two GEM
	// buffers without losing data, with view and alias still coherent. Lookup resolves across the seam.
	{
		const uint64_t len = 0x40000;        // 256 KiB
		const uint64_t off = chunk - len / 2; // half in chunk 0, half in chunk 1
		auto*          view = static_cast<uint32_t*>(ReserveGuest(len));
		Check(gem->MapView(reinterpret_cast<uint64_t>(view), len, off, PROT_READ | PROT_WRITE),
		      "MapView across a chunk boundary failed");

		for (uint32_t i = 0; i < len / 4; i++) {
			view[i] = 0x5a000000u + i;
		}
		const auto* a = reinterpret_cast<const uint32_t*>(alias + off);
		for (uint32_t i = 0; i < len / 4; i++) {
			Check(a[i] == 0x5a000000u + i, "alias did not see view write (crossing)");
		}

		Check(!gem->Lookup(off, nullptr, nullptr), "a block must not be resident before promotion");
		Check(gem->PromoteTouched() == 2, "PromoteTouched must promote exactly the two touched blocks");
		Check(gem->PromoteTouched() == 0, "promoted blocks must not be found touched again");
		for (uint32_t i = 0; i < len / 4; i++) {
			Check(view[i] == 0x5a000000u + i, "promotion lost data written before it");
		}
		Check(reinterpret_cast<const uint32_t*>(alias + 0x40000)[0] == 0xa5000000u,
		      "promotion lost the case 1 data in block 0");

		// Alias write must be visible through the view: same GEM pages, two mappings.
		reinterpret_cast<uint32_t*>(alias + off)[0] = 0xdeadbeefu;
		Check(view[0] == 0xdeadbeefu, "view did not see alias write");

		// Case 1b after the promotion: every part of the split views kept its data and maps the buffer.
		Check(split[0] == 0x11110000u && split[0x10000 / 4] == 0x22220000u && split[0x20000 / 4] == 0x33330000u,
		      "promotion lost data of the split views");
		reinterpret_cast<uint32_t*>(alias + 0x100004)[0] = 0x44440001u;
		reinterpret_cast<uint32_t*>(alias + 0x200004)[0] = 0x44440002u;
		reinterpret_cast<uint32_t*>(alias + 0x120004)[0] = 0x44440003u;
		Check(split[1] == 0x44440001u, "A's first part does not map the buffer after promotion");
		Check(split[0x10000 / 4 + 1] == 0x44440002u, "B does not map the buffer after promotion");
		Check(split[0x20000 / 4 + 1] == 0x44440003u, "A's last part does not map the buffer after promotion");

		uint32_t low_handle  = 0;
		uint32_t high_handle = 0;
		uint64_t low_inner   = ~0ull;
		uint64_t high_inner  = ~0ull;
		Check(gem->Lookup(off, &low_handle, &low_inner), "lookup of low side failed");
		Check(gem->Lookup(chunk, &high_handle, &high_inner), "lookup of high side failed");
		Check(low_handle != 0 && high_handle != 0, "lookup returned a null handle");
		Check(low_handle != high_handle, "straddling offsets must resolve to different chunks");
		Check(low_inner == off, "chunk 0 inner offset wrong");
		Check(high_inner == 0, "chunk 1 inner offset must be 0 at the chunk start");
	}

	// Case 3: the half-size tail block was never touched, so it is not resident and does not resolve.
	{
		uint32_t handle = 0;
		uint64_t inner  = 0;
		Check(!gem->Lookup(chunk * 2 + 0x1000, &handle, &inner),
		      "an untouched block must not resolve (lazy residency)");
	}


	// Case 4: the GPU writes through a guest view at the view's own address. The view straddles the
	// chunk 0 / chunk 1 seam, so BindView must create one GPU mapping per chunk; the result is read
	// back through both the view and the alias. Then unbind, rebind and write again.
	{
		const uint64_t len    = 0x40000;        // 256 KiB = 1024 groups of 64 dwords
		const uint64_t off    = chunk - len / 2; // half in chunk 0, half in chunk 1
		const uint32_t groups = static_cast<uint32_t>(len / 256);
		auto*          view   = static_cast<uint32_t*>(ReserveGuest(len));
		const uint64_t va     = reinterpret_cast<uint64_t>(view);
		Check(gem->MapView(va, len, off, PROT_READ | PROT_WRITE), "MapView for the GPU case failed");
		Check(gem->BindView(va, len, off), "BindView across a chunk boundary failed");
		std::memset(view, 0, len);

		const int fd = gem->DrmFd();
		union drm_amdgpu_ctx c;
		std::memset(&c, 0, sizeof(c));
		c.in.op = AMDGPU_CTX_OP_ALLOC_CTX;
		Check(Ioctl(fd, DRM_IOCTL_AMDGPU_CTX, &c) == 0, "context allocation failed");
		const uint32_t ctx = c.out.alloc.ctx_id;

		// Command and code buffers far below any host address the guest views use.
		const Buffer ib   = CreateBuffer(fd, 64 * 1024, 0x0080000000ull);
		const Buffer code = CreateBuffer(fd, 64 * 1024, 0x0081000000ull);
		std::memcpy(code.cpu, kStoreShader, sizeof(kStoreShader));

		gem->PromoteGuestRange(va, len);
		uint32_t chunks[2] = {};
		Check(gem->Lookup(off, &chunks[0], nullptr) && gem->Lookup(off + len - 1, &chunks[1], nullptr),
		      "chunk lookup for the GPU case failed");

		for (const uint32_t base: {0x11000000u, 0x22000000u}) {
			RunStore(fd, ctx, ib, code, va, base, groups, chunks, 2);
			const auto* a = reinterpret_cast<const uint32_t*>(alias + off);
			for (uint32_t i = 0; i < len / 4; i++) {
				Check(view[i] == base + i, "GPU write through the guest VA not visible in the view");
				Check(a[i] == base + i, "GPU write through the guest VA not visible in the alias");
			}
			// Second round goes through a fresh mapping: clear the range, then bind it again.
			Check(gem->UnbindView(va, len), "UnbindView failed");
			Check(gem->BindView(va, len, off), "BindView after UnbindView failed");
		}
		std::printf("NativeGpuGemBackingTests: GPU wrote %llu KiB through guest VA 0x%llx across chunks\n",
		            static_cast<unsigned long long>(len / 1024), static_cast<unsigned long long>(va));

		// Case 4b: a GPU write to a view of the untouched tail block lands in the dummy (no fault),
		// is reported by DummyWritten, and after PromoteGuestRange the same write reaches the view.
		const uint64_t tail_off = chunk * 2 + 0x10000;
		auto*          tail     = static_cast<uint32_t*>(ReserveGuest(0x10000));
		const uint64_t tail_va  = reinterpret_cast<uint64_t>(tail);
		Check(gem->MapView(tail_va, 0x10000, tail_off, PROT_READ | PROT_WRITE), "MapView of the tail failed");
		Check(gem->BindView(tail_va, 0x10000, tail_off), "BindView of the tail failed");
		Check(!gem->DummyWritten(), "dummy must start clean");
		std::vector<uint32_t> all = gem->CreatedHandles();
		RunStore(fd, ctx, ib, code, tail_va, 0x66000000u, 0x10000 / 256, all.data(),
		         static_cast<uint32_t>(all.size()));
		Check(tail[0] == 0, "a GPU write to a non-resident block must not reach the view");
		Check(gem->DummyWritten(), "DummyWritten must report the stray GPU write");
		Check(gem->PromoteGuestRange(tail_va, 0x10000) == 1, "PromoteGuestRange must promote the tail block");
		all = gem->CreatedHandles();
		RunStore(fd, ctx, ib, code, tail_va, 0x77000000u, 0x10000 / 256, all.data(),
		         static_cast<uint32_t>(all.size()));
		for (uint32_t i = 0; i < 0x10000 / 4; i++) {
			Check(tail[i] == 0x77000000u + i, "GPU write after promotion not visible in the view");
		}
		Check(gem->ResidentBytes() == chunk * 2 + chunk / 2, "all three blocks must now be resident");
	}

	// Case 5: a guest range that is NOT part of the memfd backing — flexible/program/runtime/stack
	// memory in the emulator: committed anonymous host pages at guest VA == host VA. BindExternal
	// registers them as their own userptr buffer and maps them into the GPU VM at that VA; the GPU
	// writes through it, and a partial unbind in the middle must leave both survivors usable while
	// clearing only the hole.
	{
		const int fd = gem->DrmFd();
		union drm_amdgpu_ctx c;
		std::memset(&c, 0, sizeof(c));
		c.in.op = AMDGPU_CTX_OP_ALLOC_CTX;
		Check(Ioctl(fd, DRM_IOCTL_AMDGPU_CTX, &c) == 0, "external-case context allocation failed");
		const uint32_t ctx = c.out.alloc.ctx_id;

		const Buffer ib   = CreateBuffer(fd, 64 * 1024, 0x0082000000ull);
		const Buffer code = CreateBuffer(fd, 64 * 1024, 0x0083000000ull);
		std::memcpy(code.cpu, kStoreShader, sizeof(kStoreShader));

		// Three 64 KiB thirds: an anonymous host mapping standing in for non-direct guest memory.
		const uint64_t third = 0x10000;
		const uint64_t len   = third * 3;
		void*          host  = ::mmap(nullptr, len, PROT_READ | PROT_WRITE,
		                              MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
		Check(host != MAP_FAILED, "external host mapping failed");
		const uint64_t va = reinterpret_cast<uint64_t>(host);
		auto*          words = static_cast<uint32_t*>(host);

		const size_t handles_before = gem->CreatedHandles().size();
		Check(gem->BindExternal(va, len, true), "BindExternal of a non-backed range failed");
		Check(gem->CreatedHandles().size() == handles_before + 1,
		      "BindExternal must add exactly one resident buffer");

		std::memset(host, 0, len);
		{
			const std::vector<uint32_t> extra = gem->CreatedHandles();
			RunStore(fd, ctx, ib, code, va, 0x30000000u, static_cast<uint32_t>(len / 256), extra.data(),
			         static_cast<uint32_t>(extra.size()));
			for (uint32_t i = 0; i < len / 4; i++) {
				Check(words[i] == 0x30000000u + i, "GPU write through an external guest VA not visible");
			}
		}

		// Unbind the middle third: the hole is cleared, the two survivors get their own buffers.
		Check(gem->UnbindExternal(va + third, third), "partial UnbindExternal failed");
		Check(gem->CreatedHandles().size() == handles_before + 2,
		      "a straddling unbind must leave two survivor buffers");

		std::memset(host, 0, third); // first survivor only
		{
			const std::vector<uint32_t> extra = gem->CreatedHandles();
			RunStore(fd, ctx, ib, code, va, 0x40000000u, static_cast<uint32_t>(third / 256),
			         extra.data(), static_cast<uint32_t>(extra.size()));
			for (uint32_t i = 0; i < third / 4; i++) {
				Check(words[i] == 0x40000000u + i, "GPU write to the surviving third not visible");
			}
		}

		Check(gem->UnbindExternal(va, len), "full UnbindExternal failed");
		Check(gem->CreatedHandles().size() == handles_before,
		      "UnbindExternal must release every external buffer it added");

		// Read-only external range: shaders sit in read-only program data, and amdgpu rejects a
		// writable userptr whose host pages are not writable (the submission fails with EPERM), so the
		// read-only registration path must work on its own. Put the shader in the range, drop host
		// write permission, bind it read-only, and have the GPU fetch and execute it to write a
		// separate read-write output. (Executable slices are CPU code: BindExternal leaves them out.)
		{
			std::memcpy(host, kStoreShader, sizeof(kStoreShader));
			Check(::mprotect(host, third, PROT_READ) == 0, "mprotect of the shader to read-only failed");
			Check(gem->BindExternal(va, third, false), "read-only BindExternal failed");

			auto*          rw    = static_cast<uint32_t*>(ReserveGuest(third));
			const uint64_t rw_va = reinterpret_cast<uint64_t>(rw);
			Check(gem->MapView(rw_va, third, 0x80000, PROT_READ | PROT_WRITE),
			      "MapView for the read-only shader's output failed");
			Check(gem->BindView(rw_va, third, 0x80000), "BindView for the output failed");
			gem->PromoteGuestRange(rw_va, third);
			std::memset(rw, 0, third);

			// The read-only code BO and the output chunk are both resident via CreatedHandles(); the
			// code is fetched from its guest VA, so RunStore takes a handle-less code buffer at `va`.
			const std::vector<uint32_t> all = gem->CreatedHandles();
			const Buffer                code_ro {0, nullptr, va};
			RunStore(fd, ctx, ib, code_ro, rw_va, 0x50000000u, static_cast<uint32_t>(third / 256),
			         all.data(), static_cast<uint32_t>(all.size()));
			for (uint32_t i = 0; i < third / 4; i++) {
				Check(rw[i] == 0x50000000u + i, "GPU did not execute code from a read-only userptr");
			}
			Check(gem->UnbindExternal(va, third), "read-only UnbindExternal failed");
			Check(gem->UnbindView(rw_va, third), "output UnbindView failed");
		}
		::munmap(host, len);
		std::printf("NativeGpuGemBackingTests: GPU wrote through an external (non-backed) guest VA "
		            "and survived a straddling unbind\n");
	}

	// Case 6: a non-backed range with an unreadable hole in the middle, as program memory has (the
	// shader is a readable slice with an execute-only tail). BindExternal must skip the hole — a
	// userptr over it cannot be faulted in and would fail the whole submission — and bind the two
	// readable slices, which the GPU then uses.
	{
		const int fd = gem->DrmFd();
		union drm_amdgpu_ctx c;
		std::memset(&c, 0, sizeof(c));
		c.in.op = AMDGPU_CTX_OP_ALLOC_CTX;
		Check(Ioctl(fd, DRM_IOCTL_AMDGPU_CTX, &c) == 0, "hole-case context allocation failed");
		const uint32_t ctx = c.out.alloc.ctx_id;

		const Buffer ib   = CreateBuffer(fd, 64 * 1024, 0x0084000000ull);
		const Buffer code = CreateBuffer(fd, 64 * 1024, 0x0085000000ull);
		std::memcpy(code.cpu, kStoreShader, sizeof(kStoreShader));

		const uint64_t page = 0x10000;
		const uint64_t len  = page * 3;
		void* host = ::mmap(nullptr, len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
		Check(host != MAP_FAILED, "hole-case host mapping failed");
		const uint64_t va = reinterpret_cast<uint64_t>(host);
		Check(::mprotect(reinterpret_cast<void*>(va + page), page, PROT_NONE) == 0,
		      "punching the hole failed");

		const size_t before = gem->CreatedHandles().size();
		Check(gem->BindExternal(va, len, true), "BindExternal over a holed range failed");
		Check(gem->CreatedHandles().size() == before + 2,
		      "a middle hole must leave two readable slices bound");

		auto* w0 = static_cast<uint32_t*>(host); // first readable slice
		std::memset(w0, 0, page);
		const std::vector<uint32_t> extra = gem->CreatedHandles();
		RunStore(fd, ctx, ib, code, va, 0x60000000u, static_cast<uint32_t>(page / 256), extra.data(),
		         static_cast<uint32_t>(extra.size()));
		for (uint32_t i = 0; i < page / 4; i++) {
			Check(w0[i] == 0x60000000u + i, "GPU write to the first readable slice failed");
		}
		Check(gem->UnbindExternal(va, len), "hole-case UnbindExternal failed");
		Check(gem->CreatedHandles().size() == before, "unbind must release both readable slices");
		::munmap(host, len);
		std::printf("NativeGpuGemBackingTests: BindExternal split a holed range into readable slices "
		            "the GPU used\n");
	}

	// Case 7: a display buffer across the block 0 / block 1 seam is carved into one VRAM scan-out buffer
	// (KYTY_DIRECT_PRESENT). Its data survives through every view of those bytes and the alias, which stay
	// one memory; it is one dma-buf piece; both blocks' offsets resolve into the carve; a new view and a
	// view straddling the carve's edge map it; the GPU writes into it through the guest address; exporting
	// the rest of block 1 leaves it alone; the buffer is VRAM. Cases 2 and 4 mapped views
	// of the same bytes, which must follow too. Skipped without enough CPU-visible VRAM (CI).
	{
		uint64_t usable = 0;
		uint64_t used   = 0;
		if (!gem->VramHeap(&usable, &used) || usable < (64ull << 20u)) {
			std::printf("NativeGpuGemBackingTests: carve case skipped (%llu MiB of CPU-visible VRAM)\n",
			            static_cast<unsigned long long>(usable >> 20u));
		} else {
			const uint64_t len  = 0x40000;
			const uint64_t off  = chunk - len / 2;
			auto*          view = static_cast<uint32_t*>(ReserveGuest(len));
			const uint64_t va   = reinterpret_cast<uint64_t>(view);
			Check(gem->MapView(va, len, off, PROT_READ | PROT_WRITE), "MapView for the carve case failed");
			Check(gem->BindView(va, len, off), "BindView for the carve case failed");
			for (uint32_t i = 0; i < len / 4; i++) {
				view[i] = 0x70000000u + i;
			}
			const auto* a = reinterpret_cast<const uint32_t*>(alias + off);

			GemBacking::CarveInfo info;
			Check(gem->CarveGuestRange(va, len, &info), "CarveGuestRange across the seam failed");
			Check(info.dmabuf_fd >= 0 && info.handle != 0 && info.bo_size == len && info.bo_offset == 0, "carve info wrong");
			Check(gem->IsCarved(va, len) && gem->IsCarved(va + 0x1000, 0x1000) && gem->CarvedBytes() == len, "carve not recorded");
			for (uint32_t i = 0; i < len / 4; i++) {
				Check(view[i] == 0x70000000u + i, "carve lost data (view)");
				Check(a[i] == 0x70000000u + i, "carve lost data (alias)");
			}
			view[0] = 0x71000000u;
			Check(a[0] == 0x71000000u, "view write not in the alias after the carve");
			reinterpret_cast<uint32_t*>(alias + off)[1] = 0x72000000u;
			Check(view[1] == 0x72000000u, "alias write not in the view after the carve");

			struct drm_amdgpu_gem_create_in created;
			std::memset(&created, 0, sizeof(created));
			struct drm_amdgpu_gem_op op;
			std::memset(&op, 0, sizeof(op));
			op.handle = info.handle;
			op.op     = AMDGPU_GEM_OP_GET_GEM_CREATE_INFO;
			op.value  = reinterpret_cast<uintptr_t>(&created);
			Check(Ioctl(gem->DrmFd(), DRM_IOCTL_AMDGPU_GEM_OP, &op) == 0, "GEM_OP GET_GEM_CREATE_INFO failed");
			Check((created.domains & AMDGPU_GEM_DOMAIN_VRAM) != 0, "the carve is not VRAM");
			Check((created.domain_flags & AMDGPU_GEM_CREATE_EXPLICIT_SYNC) != 0, "the carve is not explicit sync");

			std::vector<GemBacking::DmabufPiece> pieces;
			Check(gem->DmabufPieces(va, len, pieces) && pieces.size() == 1, "a carved range must be one dma-buf piece");
			Check(pieces[0].fd == info.dmabuf_fd && pieces[0].bo_offset == 0 && pieces[0].len == len && pieces[0].bo_size == len,
			      "carved piece at the wrong place");
			uint32_t h0 = 0;
			uint32_t h1 = 0;
			uint64_t i0 = ~0ull;
			uint64_t i1 = ~0ull;
			Check(gem->Lookup(off, &h0, &i0) && gem->Lookup(chunk, &h1, &i1), "lookup after the carve failed");
			Check(h0 == info.handle && h1 == info.handle && i0 == 0 && i1 == len / 2, "both blocks must resolve into the carve");

			// A new view of the same bytes maps the carve; registering it again returns the same carve.
			auto*          again    = static_cast<uint32_t*>(ReserveGuest(len));
			const uint64_t again_va = reinterpret_cast<uint64_t>(again);
			Check(gem->MapView(again_va, len, off, PROT_READ | PROT_WRITE), "MapView of carved bytes failed");
			Check(again[5] == 0x70000005u, "a new view does not see the carve");
			again[6] = 0x73000000u;
			Check(view[6] == 0x73000000u, "a new view is not the carve");
			GemBacking::CarveInfo same;
			Check(gem->CarveGuestRange(again_va, len, &same) && same.handle == info.handle && same.bo_offset == 0, "a second carve of the range must reuse it");
			Check(gem->CarveGuestRange(va + 0x10000, 0x10000, &same) && same.handle == info.handle && same.bo_offset == 0x10000,
			      "a range inside a carve must return it with its offset");
			Check(gem->CarvedBytes() == len, "reusing a carve must not carve again");
			gem->SetCarveRegistered(va, len, false);
			Check(gem->IsCarved(va, len), "an unregistered carve stays");

			// A view straddling the carve's start maps block 0's buffer, then the carve; carving it is refused.
			auto*          edge    = static_cast<uint32_t*>(ReserveGuest(0x20000));
			const uint64_t edge_va = reinterpret_cast<uint64_t>(edge);
			Check(gem->MapView(edge_va, 0x20000, off - 0x10000, PROT_READ | PROT_WRITE), "MapView over the carve's edge failed");
			Check(edge[0x10000 / 4 + 7] == 0x70000007u, "a view over the carve's edge does not see the carve");
			edge[0] = 0x74000000u;
			Check(reinterpret_cast<const uint32_t*>(alias + off - 0x10000)[0] == 0x74000000u, "a view over the carve's edge lost block 0");
			Check(!gem->CarveGuestRange(edge_va, 0x20000, &same), "a range overlapping a carve in part must be refused");
			Check(gem->CarvedBytes() == len, "a refused carve changed something");

			// The GPU writes through the guest address into the carve, which every submission lists.
			const int fd = gem->DrmFd();
			union drm_amdgpu_ctx c;
			std::memset(&c, 0, sizeof(c));
			c.in.op = AMDGPU_CTX_OP_ALLOC_CTX;
			Check(Ioctl(fd, DRM_IOCTL_AMDGPU_CTX, &c) == 0, "carve-case context allocation failed");
			const Buffer ib   = CreateBuffer(fd, 64 * 1024, 0x0086000000ull);
			const Buffer code = CreateBuffer(fd, 64 * 1024, 0x0087000000ull);
			std::memcpy(code.cpu, kStoreShader, sizeof(kStoreShader));
			const std::vector<uint32_t> all = gem->CreatedHandles();
			Check(std::find(all.begin(), all.end(), info.handle) != all.end(), "submissions must list the carve");
			RunStore(fd, c.out.alloc.ctx_id, ib, code, va, 0x75000000u, static_cast<uint32_t>(len / 256), all.data(),
			         static_cast<uint32_t>(all.size()));
			for (uint32_t i = 0; i < len / 4; i++) {
				Check(view[i] == 0x75000000u + i, "GPU write into the carve not visible in the view");
				Check(a[i] == 0x75000000u + i, "GPU write into the carve not visible in the alias");
			}

			// Exporting the rest of block 1 (always valid by default) moves that block, not the carve.
			auto*          rest    = static_cast<uint32_t*>(ReserveGuest(0x10000));
			const uint64_t rest_va = reinterpret_cast<uint64_t>(rest);
			Check(gem->MapView(rest_va, 0x10000, off + len, PROT_READ | PROT_WRITE), "MapView of the rest of block 1 failed");
			rest[0] = 0x76000000u;
			int idles = 0;
			Check(gem->ExportGuestRange(va, len, [&] { idles++; }) == 0 && idles == 0, "exporting a carved range must move nothing");
			const uint32_t moved = gem->ExportGuestRange(rest_va, 0x10000, [&] { idles++; });
			Check(moved <= 1, "exporting the rest of block 1 moved more than block 1");
			Check(rest[0] == 0x76000000u, "export lost the rest of block 1");
			for (uint32_t i = 0; i < len / 4; i++) {
				Check(view[i] == 0x75000000u + i, "export of block 1 changed the carve (view)");
				Check(a[i] == 0x75000000u + i, "export of block 1 changed the carve (alias)");
			}
			Check(gem->Lookup(chunk, &h1, &i1) && h1 == info.handle && i1 == len / 2, "export of block 1 took its carved bytes");
			Check(gem->Lookup(off + len, &h1, nullptr) && h1 != info.handle, "the rest of block 1 resolves into the carve");
			view[2] = 0x77000000u;
			Check(a[2] == 0x77000000u && again[2] == 0x77000000u, "views of the carve split after the export");
			std::printf("NativeGpuGemBackingTests: a display buffer across blocks was carved into VRAM BO %u (%u block(s) exported "
			            "beside it)\n",
			            info.handle, moved);
		}
	}

	delete gem;

	// Case 8: the PRT net (KYTY_NATIVE_GPU_PRT_NET). For each mode, a fresh backing (its own GPU VM) gets a net over
	// two windows of reserved host address space (the guest's own windows are fixed addresses a test cannot reserve)
	// and runs one scripted map/unmap sequence inside the second window, recording its GEM_VAs. Off issues exactly what
	// the backing issued before the net existed; with a net, the windows go PRT at once, a bind into a hole is
	// pre-split, unmaps leave PRT instead of clearing, an aperture inside the net maps and clears nothing, and a GPU
	// store through a view bound inside the net lands.
	{
		using Op               = GemBacking::VaTraceOp;
		const uint64_t gib     = 1ull << 30u;
		auto*          res_lo  = static_cast<uint8_t*>(ReserveGuest(68ull << 20u));
		auto*          res_hi  = static_cast<uint8_t*>(ReserveGuest(2 * gib));
		const uint64_t win_lo  = (reinterpret_cast<uint64_t>(res_lo) + (2ull << 20u) - 1) & ~((2ull << 20u) - 1);
		const uint64_t win_hi  = (reinterpret_cast<uint64_t>(res_hi) + gib - 1) & ~(gib - 1);
		const std::array<std::pair<uint64_t, uint64_t>, 2> windows {{{win_lo, 64ull << 20u}, {win_hi, gib}}};
		const uint64_t view    = win_hi + 0x200000; // a view of backing bytes 0x100000 +128 KiB
		const uint64_t vlen    = 0x20000;
		const uint64_t voff    = 0x100000;
		const uint64_t ext     = win_hi + 0x400000; // an external (non-backed) range of 64 KiB
		const uint64_t elen    = 0x10000;
		const uint64_t aper    = win_hi + 0x800000; // a PRT aperture of 2 MiB
		const uint64_t alen    = 0x200000;
		const uint32_t prt     = AMDGPU_VM_PAGE_PRT;
		bool           net_ran = false;
		for (const int mode: {2, 1, 0}) {
			GemBacking* g = GemBacking::Create(chunk);
			Check(g != nullptr, "Create for the PRT net case failed");
			std::vector<Op> ops;
			g->TraceVaOps(&ops);
			const bool net = g->InstallPrtNet(windows, mode);
			Check(net == g->PrtNetOn(), "PrtNetOn disagrees with InstallPrtNet");
			Check(mode != 0 || !net, "mode off installed a net");
			if (mode != 0 && !net) {
				std::printf("NativeGpuGemBackingTests: PRT net case, mode %d skipped (forced off: no explicit sync here)\n", mode);
				g->TraceVaOps(nullptr);
				delete g;
				continue;
			}
			net_ran = net_ran || net;
			Check(!net || g->InPrtNet(view, vlen), "the view must lie in the net");
			Check(!net || (mode == 2) == g->InPrtNet(win_lo, 0x1000), "the low window is netted with \"all\" only");

			Check(g->MapView(view, vlen, voff, PROT_READ | PROT_WRITE), "MapView in the net failed");
			Check(g->BindView(view, vlen, voff), "BindView in the net failed");
			Check(g->UnbindView(view, vlen), "UnbindView in the net failed");
			void* host = ::mmap(reinterpret_cast<void*>(ext), elen, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0);
			Check(host == reinterpret_cast<void*>(ext), "external host mapping in the window failed");
			Check(g->BindExternal(ext, elen, true), "BindExternal in the net failed");
			Check(g->UnbindExternal(ext, elen), "UnbindExternal in the net failed");
			g->SetPrtAperture(0, aper, alen);
			g->SetPrtAperture(0, 0, 0);
			g->TraceVaOps(nullptr);

			// What every case issues; `explicit_sync` is whether unmaps leave PRT (with a net it must be on).
			const bool explicit_sync = net || std::any_of(ops.begin(), ops.end(), [&](const Op& o) {
				                           return o.op == AMDGPU_VA_OP_REPLACE && o.handle == 0 && o.vaddr == view;
			                           });
			std::vector<Op> want;
			auto add = [&](uint32_t op, bool bo, uint64_t va, uint64_t size, bool is_prt) {
				want.push_back({op, bo ? 1u : 0u, va, size, is_prt ? prt : 0u});
			};
			if (net) {
				if (mode == 2) {
					add(AMDGPU_VA_OP_REPLACE, false, win_lo, 64ull << 20u, true);
				}
				add(AMDGPU_VA_OP_REPLACE, false, win_hi, gib, true);
				add(AMDGPU_VA_OP_REPLACE, false, view, vlen, true); // pre-split
			}
			add(AMDGPU_VA_OP_REPLACE, true, view, vlen, false); // the dummy (the block is not resident)
			if (explicit_sync) {
				add(AMDGPU_VA_OP_REPLACE, false, view, vlen, true);
			} else {
				add(AMDGPU_VA_OP_CLEAR, false, view, vlen, false);
			}
			if (net) {
				add(AMDGPU_VA_OP_REPLACE, false, ext, elen, true); // pre-split
			}
			add(AMDGPU_VA_OP_REPLACE, true, ext, elen, false);
			add(net ? AMDGPU_VA_OP_REPLACE : AMDGPU_VA_OP_CLEAR, false, ext, elen, net);
			if (!net) { // the aperture's hole goes PRT, then is cleared; inside the net it is PRT already and stays
				add(AMDGPU_VA_OP_REPLACE, false, aper, alen, true);
				add(AMDGPU_VA_OP_CLEAR, false, aper, alen, false);
			}
			bool same = ops.size() == want.size();
			for (size_t i = 0; same && i < ops.size(); i++) {
				same = ops[i].op == want[i].op && (ops[i].handle != 0) == (want[i].handle != 0) && ops[i].vaddr == want[i].vaddr &&
				       ops[i].size == want[i].size && (ops[i].flags & prt) == want[i].flags;
			}
			if (!same) {
				for (const auto& o: ops) {
					std::fprintf(stderr, "  GEM_VA op %u %s 0x%llx +0x%llx%s\n", o.op, o.handle != 0 ? "bo" : "--",
					             static_cast<unsigned long long>(o.vaddr), static_cast<unsigned long long>(o.size),
					             (o.flags & prt) != 0 ? " PRT" : "");
				}
			}
			Check(same, mode == 0 ? "KYTY_NATIVE_GPU_PRT_NET=off changed the GEM_VA sequence"
			                      : "the PRT net's GEM_VA sequence is not the expected one");
			Check(!net || (g->NetPresplits() == 2 && g->NetUnmaps() == 2), "PRT net statistics wrong");

			if (net) {
				// A view bound again inside the net and made resident: the GPU writes through it (the pre-split and the
				// huge PRT entries around it leave its own mapping whole).
				Check(g->MapView(view, vlen, voff, PROT_READ | PROT_WRITE), "MapView in the net (GPU) failed");
				Check(g->BindView(view, vlen, voff), "BindView in the net (GPU) failed");
				Check(g->PromoteGuestRange(view, vlen) == 1, "PromoteGuestRange in the net must promote one block");
				auto* words = reinterpret_cast<uint32_t*>(view);
				std::memset(words, 0, vlen);
				const int fd = g->DrmFd();
				union drm_amdgpu_ctx c;
				std::memset(&c, 0, sizeof(c));
				c.in.op = AMDGPU_CTX_OP_ALLOC_CTX;
				Check(Ioctl(fd, DRM_IOCTL_AMDGPU_CTX, &c) == 0, "PRT net case context allocation failed");
				const Buffer ib   = CreateBuffer(fd, 64 * 1024, 0x0080000000ull);
				const Buffer code = CreateBuffer(fd, 64 * 1024, 0x0081000000ull);
				std::memcpy(code.cpu, kStoreShader, sizeof(kStoreShader));
				const std::vector<uint32_t> all = g->CreatedHandles();
				RunStore(fd, c.out.alloc.ctx_id, ib, code, view, 0x7a000000u, static_cast<uint32_t>(vlen / 256), all.data(),
				         static_cast<uint32_t>(all.size()));
				for (uint32_t i = 0; i < vlen / 4; i++) {
					Check(words[i] == 0x7a000000u + i, "GPU write through a view bound inside the PRT net not visible");
				}
				Check(g->UnbindView(view, vlen), "UnbindView in the net (GPU) failed");
			}
			::munmap(reinterpret_cast<void*>(ext), elen);
			delete g;
			std::printf("NativeGpuGemBackingTests: PRT net mode %d: %zu GEM_VAs as expected\n", mode, ops.size());
		}
		::munmap(res_lo, 68ull << 20u);
		::munmap(res_hi, 2 * gib);
		if (!net_ran) {
			std::puts("NativeGpuGemBackingTests: the PRT net never went on here; only its off sequence was checked");
		}
	}

	std::puts("NativeGpuGemBackingTests: all cases passed");
	return 0;
}

#endif // KYTY_GEM_BACKING_SUPPORTED
