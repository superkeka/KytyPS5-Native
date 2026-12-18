#include "kernel/memory.h"

#include "common/assert.h"
#include "common/logging/log.h"
#include "common/stringUtils.h"
#include "common/threads.h"
#include "common/virtualMemory.h"
#include "graphics/guest_gpu/graphicsRun.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "graphics/native_gpu/gemBacking.h"
#include "libs/dialog.h"
#include "libs/errno.h"
#include "libs/libs.h"
#include "loader/systemContent.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <magic_enum.hpp>
#include <map>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <vector>

#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
#include <windows.h> // IWYU pragma: keep
#ifndef MEM_RESERVE_PLACEHOLDER
#define MEM_RESERVE_PLACEHOLDER 0x00040000
#endif
#ifndef MEM_REPLACE_PLACEHOLDER
#define MEM_REPLACE_PLACEHOLDER 0x00004000
#endif
#ifndef MEM_PRESERVE_PLACEHOLDER
#define MEM_PRESERVE_PLACEHOLDER 0x00000002
#endif
#ifndef MEM_COALESCE_PLACEHOLDERS
#define MEM_COALESCE_PLACEHOLDERS 0x00000001
#endif
#elif KYTY_PLATFORM == KYTY_PLATFORM_LINUX
#include <cerrno>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace Libs::LibKernel::Memory {

namespace VirtualMemory = Common::VirtualMemory;

LIB_NAME("libkernel", "libkernel");

constexpr int PROT_CPU_READ  = 0x01;
constexpr int PROT_CPU_WRITE = 0x02;
constexpr int PROT_CPU_EXEC  = 0x04;
constexpr int PROT_GPU_READ  = 0x10;
constexpr int PROT_GPU_WRITE = 0x20;

constexpr uint64_t PAGE_TABLE_GRANULARITY       = 2ull * 1024ull * 1024ull;
constexpr uint64_t DEFAULT_FLEXIBLE_MEMORY_SIZE = 448ull * 1024ull * 1024ull;
// A game gets 12.5 GiB. A fixed 64 MiB cache and mapping table memory past the 64 MiB included
// for each of the CPU, GPU and AMM tables come off the top; flexible and direct memory share what
// is left. One 4 KiB table maps 2 MiB.
constexpr uint64_t GUEST_MEMORY_BUDGET   = 12800ull * 1024ull * 1024ull;
constexpr uint64_t RESERVED_CACHE_SIZE   = 64ull * 1024ull * 1024ull;
constexpr uint64_t INCLUDED_TABLE_MEMORY = 64ull * 1024ull * 1024ull;
constexpr uint64_t MAPPING_TABLE_SIZE    = 4ull * 1024ull;

static uint64_t                 g_guest_memory_size    = GUEST_MEMORY_BUDGET - RESERVED_CACHE_SIZE;
static uint64_t                 g_flexible_memory_size = DEFAULT_FLEXIBLE_MEMORY_SIZE;
static uint64_t                 g_cpu_table_memory     = INCLUDED_TABLE_MEMORY;
static uint64_t                 g_gpu_table_memory     = INCLUDED_TABLE_MEMORY;
static Graphics::RenderContext* g_gpu_resources        = nullptr;
#if defined(KYTY_VIRTUAL_MEMORY_ALLOCATION_TESTS)
static void (*g_test_gpu_range)(bool, uint64_t, size_t) = nullptr;
static uint64_t g_test_automatic_block_size             = 0;
static bool (*g_test_automatic_block_resident)(uint64_t) = nullptr;
#endif

static Graphics::RenderContext& GetGpuResources() {
	EXIT_IF(g_gpu_resources == nullptr);
	return *g_gpu_resources;
}

static bool IsGpuAddressRange(uint64_t vaddr, uint64_t size) {
	return Graphics::GuestRange {vaddr, size}.Valid();
}

#if KYTY_GEM_BACKING_SUPPORTED
// Defined below, once g_guest_address_space and GetGemBacking() exist: the BC-250 native backend
// mirrors every GPU-visible guest range into the amdgpu GPU VM. No-op unless the GEM switch is on.
static void NativeGpuBindGpuRange(uint64_t vaddr, uint64_t size);
static void NativeGpuUnbindGpuRange(uint64_t vaddr, uint64_t size);
static void NativeGpuRebindGpuRange(uint64_t vaddr, uint64_t size);
#endif

static void MapGpuRange(uint64_t vaddr, uint64_t size) {
#if defined(KYTY_VIRTUAL_MEMORY_ALLOCATION_TESTS)
	if (g_test_gpu_range != nullptr) g_test_gpu_range(true, vaddr, size);
#endif
	if (g_gpu_resources == nullptr || !IsGpuAddressRange(vaddr, size)) {
		return;
	}
	GetGpuResources().MapMemory(vaddr, size);
#if KYTY_GEM_BACKING_SUPPORTED
	NativeGpuBindGpuRange(vaddr, size);
#endif
}

static void UnmapGpuRange(uint64_t vaddr, uint64_t size) {
#if defined(KYTY_VIRTUAL_MEMORY_ALLOCATION_TESTS)
	if (g_test_gpu_range != nullptr) g_test_gpu_range(false, vaddr, size);
#endif
	if (g_gpu_resources == nullptr || !IsGpuAddressRange(vaddr, size)) {
		return;
	}
#if KYTY_GEM_BACKING_SUPPORTED
	NativeGpuUnbindGpuRange(vaddr, size);
#endif
	GetGpuResources().UnmapMemory(vaddr, size);
}

static bool DecodeMemoryProtection(int prot, VirtualMemory::Mode* mode) {
	EXIT_IF(mode == nullptr);

	bool cpu_read  = (prot & PROT_CPU_READ) != 0;
	bool cpu_write = (prot & PROT_CPU_WRITE) != 0;
	bool cpu_exec  = (prot & PROT_CPU_EXEC) != 0;
	bool gpu_read  = (prot & PROT_GPU_READ) != 0;
	bool gpu_write = (prot & PROT_GPU_WRITE) != 0;

	if ((prot &
	     (PROT_CPU_READ | PROT_CPU_WRITE | PROT_CPU_EXEC | PROT_GPU_READ | PROT_GPU_WRITE)) == 0 &&
	    prot != 0) {
		return false;
	}

	bool host_read  = cpu_read || gpu_read;
	bool host_write = cpu_write || gpu_write;

	if (host_write) {
		host_read = true;
	}

	*mode = VirtualMemory::Mode::NoAccess;
	if (cpu_exec) {
		*mode = (host_write ? VirtualMemory::Mode::ExecuteReadWrite
		                    : (host_read ? VirtualMemory::Mode::ExecuteRead
		                                 : VirtualMemory::Mode::Execute));
	} else if (host_write) {
		*mode = VirtualMemory::Mode::ReadWrite;
	} else if (host_read) {
		*mode = VirtualMemory::Mode::Read;
	}

	return true;
}

static void CopyVirtualRangeName(char* dst, const char* name) {
	EXIT_IF(dst == nullptr);

	std::memset(dst, 0, KERNEL_MAXIMUM_NAME_LENGTH);

	if (name != nullptr) {
		std::strncpy(dst, name, KERNEL_MAXIMUM_NAME_LENGTH - 1);
	}
}

static bool VirtualRangesOverlap(uint64_t left_start, uint64_t left_size, uint64_t right_start,
                                 uint64_t right_size) {
	if (left_size == 0 || right_size == 0) {
		return false;
	}

	auto left_end = (UINT64_MAX - left_start < left_size ? UINT64_MAX : left_start + left_size);
	auto right_end =
	    (UINT64_MAX - right_start < right_size ? UINT64_MAX : right_start + right_size);

	return left_start < right_end && right_start < left_end;
}

#if defined(KYTY_VIRTUAL_MEMORY_ALLOCATION_TESTS)
static callback_func_t       g_test_before_backing_map   = nullptr;
static callback_func_t       g_test_backing_read         = nullptr;
static uint64_t              g_test_backing_bytes_zeroed = 0;
static std::atomic<uint64_t> g_test_free_range_visits {0};
#endif

// A memory operation holds g_memory_operation_mutex throughout and reads state under it; it takes
// g_memory_state_mutex exclusively only while it changes state, never across a graphics call, a
// callback or a guest memory access. Readers outside an operation take the state lock shared.
static std::recursive_mutex g_memory_operation_mutex;
static std::shared_mutex    g_memory_state_mutex;

#include "memoryAddressSpace.inc"

enum class VirtualRangeType {
	Reserved,
	PoolReserved,
	Direct,
	Flexible,
	Pooled,
	Stack,
	Code,
	Runtime,
};

static bool IsReservedRangeType(VirtualRangeType type) {
	return type == VirtualRangeType::Reserved || type == VirtualRangeType::PoolReserved;
}

static bool IsPooledRangeType(VirtualRangeType type) {
	return type == VirtualRangeType::Pooled || type == VirtualRangeType::PoolReserved;
}

static bool IsCommittedRangeType(VirtualRangeType type) {
	return !IsReservedRangeType(type);
}

class VirtualRanges {
public:
	struct Range {
		uint64_t         start          = 0;
		uint64_t         size           = 0;
		uint64_t         offset         = 0;
		int              protection     = 0;
		int              memory_type    = 0;
		VirtualRangeType type           = VirtualRangeType::Reserved;
		bool             disallow_merge = false;
		char             name[KERNEL_MAXIMUM_NAME_LENGTH];
	};

	bool Add(uint64_t start, uint64_t size, uint64_t offset, int protection, int memory_type,
	         VirtualRangeType type, const char* name, bool disallow_merge = false) {
		if (start == 0 || size == 0 || size > UINT64_MAX - start) {
			return false;
		}
		auto position = LowerBound(start);
		if ((position != m_ranges.end() &&
		     VirtualRangesOverlap(start, size, position->second.start, position->second.size)) ||
		    (position != m_ranges.begin() &&
		     VirtualRangesOverlap(start, size, std::prev(position)->second.start,
		                          std::prev(position)->second.size))) {
			return false;
		}

		Range r {};
		r.start          = start;
		r.size           = size;
		r.offset         = offset;
		r.protection     = protection;
		r.memory_type    = memory_type;
		r.type           = type;
		r.disallow_merge = disallow_merge;
		CopyVirtualRangeName(r.name, name);
		auto inserted = m_ranges.emplace_hint(position, start, r);
		UpdatePageTableEntries(inserted->second, true);
		MergeAroundUnlocked(inserted);
		return true;
	}

	bool Remove(uint64_t start, uint64_t size) {
		auto position = m_ranges.find(start);
		if (position != m_ranges.end() && position->second.size == size) {
			EraseUnlocked(position);
			return true;
		}
		return RemoveUnlocked(start, size);
	}

	bool HasOverlap(uint64_t start, uint64_t size) {
		return FindOverlap(start, size) != nullptr;
	}

	bool QueryOverlap(uint64_t start, uint64_t size, Range* out) {
		EXIT_IF(out == nullptr);
		const auto* overlap = FindOverlap(start, size);
		if (overlap == nullptr) {
			return false;
		}
		*out = *overlap;
		return true;
	}

	bool ReleaseReserved(uint64_t start, uint64_t size) {
		auto position = m_ranges.find(start);
		if (position != m_ranges.end() && position->second.size == size &&
		    IsReservedRangeType(position->second.type)) {
			EraseUnlocked(position);
		}
		return true;
	}

	bool ReplaceSpan(uint64_t start, uint64_t size, VirtualRangeType expected_type, uint64_t offset,
	                 int protection, int memory_type, VirtualRangeType type, const char* name,
	                 bool disallow_merge = false) {
		if (start == 0 || size == 0 || size > UINT64_MAX - start) {
			return false;
		}

		auto       current = start;
		const auto end     = start + size;
		for (auto candidate = FindContaining(start); current < end; ++candidate) {
			if (candidate == m_ranges.end() || candidate->second.start > current ||
			    candidate->second.type != expected_type) {
				return false;
			}
			current = std::min(end, End(candidate->second.start, candidate->second.size));
		}

		Range replacement {};
		replacement.start          = start;
		replacement.size           = size;
		replacement.offset         = offset;
		replacement.protection     = protection;
		replacement.memory_type    = memory_type;
		replacement.type           = type;
		replacement.disallow_merge = disallow_merge;
		CopyVirtualRangeName(replacement.name, name);
		// Validation precedes all mutations. Keep the first node for the replacement so
		// replacing an existing arena does not allocate another tree node.
		auto first = SplitAtUnlocked(start);
		auto last  = SplitAtUnlocked(end);
		for (auto it = std::next(first); it != last;) {
			it = EraseUnlocked(it);
		}
		UpdatePageTableEntries(first->second, false);
		first->second = replacement;
		UpdatePageTableEntries(first->second, true);
		MergeAroundUnlocked(first);
		return true;
	}

	void Rename(uint64_t start, uint64_t size, const char* name) {
		auto position = m_ranges.find(start);
		if (position != m_ranges.end() && position->second.size == size) {
			CopyVirtualRangeName(position->second.name, name);
			MergeAroundUnlocked(position);
			return;
		}
		EditUnlocked(start, size, [name](Range* r) { CopyVirtualRangeName(r->name, name); });
	}

	void Protect(uint64_t start, uint64_t size, int protection) {
		EditUnlocked(start, size, [protection](Range* r) { r->protection = protection; });
	}

	void SetMemoryType(uint64_t start, uint64_t size, int memory_type) {
		EditUnlocked(start, size, [memory_type](Range* r) { r->memory_type = memory_type; });
	}

	bool Query(uint64_t addr, int flags, Range* out) {
		EXIT_IF(out == nullptr);

		auto next = m_ranges.upper_bound(addr);
		if (next != m_ranges.begin()) {
			auto current = std::prev(next);
			if (addr < End(current->second.start, current->second.size)) {
				*out = current->second;
				return true;
			}
		}
		if (flags != 1 || next == m_ranges.end()) {
			return false;
		}

		*out = next->second;
		return true;
	}

	// Ranges overlapping the span, clipped to it; holes are skipped. Returns the bytes covered.
	uint64_t QueryFragments(uint64_t start, uint64_t size, std::vector<Range>* out) {
		EXIT_IF(out == nullptr);

		out->clear();
		const auto end     = End(start, size);
		uint64_t   covered = 0;
		auto       it      = FindContaining(start);
		if (it == m_ranges.end()) {
			it = m_ranges.upper_bound(start);
		}
		for (; it != m_ranges.end() && it->second.start < end; ++it) {
			const auto& range = it->second;
			Range       part  = range;
			part.start        = std::max(start, range.start);
			part.size         = std::min(end, End(range.start, range.size)) - part.start;
			if (part.type == VirtualRangeType::Direct) {
				part.offset += part.start - range.start;
			}
			covered += part.size;
			out->push_back(part);
		}
		return covered;
	}

	// Fragments of a span with no holes.
	bool QuerySpan(uint64_t start, uint64_t size, std::vector<Range>* out) {
		if (start == 0 || size == 0 || size > UINT64_MAX - start ||
		    QueryFragments(start, size, out) != size) {
			out->clear();
			return false;
		}
		return true;
	}

	uint64_t ClampRangeSize(uint64_t virtual_addr, uint64_t size) {
		if (virtual_addr == 0 || size == 0 || size > UINT64_MAX - virtual_addr) {
			return 0;
		}

		auto vma = FindContaining(virtual_addr);
		if (vma == m_ranges.end() || !IsCommittedRangeType(vma->second.type)) {
			return 0;
		}
		const auto vma_end = End(vma->second.start, vma->second.size);

		uint64_t clamped_size = std::min(size, vma_end - virtual_addr);
		uint64_t expected     = virtual_addr + clamped_size;
		++vma;

		while (vma != m_ranges.end() && vma->second.start == expected &&
		       IsCommittedRangeType(vma->second.type) && clamped_size < size) {
			const auto chunk = std::min(size - clamped_size, vma->second.size);
			clamped_size += chunk;
			expected += chunk;
			++vma;
		}

		return clamped_size;
	}

	uint64_t CountPageTableEntries(bool gpu) {
		return gpu ? m_gpu_page_table_entries : m_cpu_page_table_entries;
	}

private:
	static uint64_t End(uint64_t start, uint64_t size) {
		return (UINT64_MAX - start < size ? UINT64_MAX : start + size);
	}

	static bool SameMergeKey(const Range& left, const Range& right) {
		if (left.disallow_merge || right.disallow_merge || left.type == VirtualRangeType::Direct ||
		    right.type == VirtualRangeType::Direct) {
			return false;
		}

		return left.type == right.type && left.protection == right.protection &&
		       left.memory_type == right.memory_type &&
		       std::strncmp(left.name, right.name, KERNEL_MAXIMUM_NAME_LENGTH) == 0;
	}

	// Keys are range starts; ranges are nonempty, non-overlapping and locally coalesced.
	// A tree avoids shifting unrelated ranges when streaming edits split or remove an arena.
	using RangeMap = std::map<uint64_t, Range>;
	using Iterator = RangeMap::iterator;

	Iterator LowerBound(uint64_t start) { return m_ranges.lower_bound(start); }

	Iterator FindContaining(uint64_t address) {
		auto next = m_ranges.upper_bound(address);
		if (next == m_ranges.begin()) {
			return m_ranges.end();
		}
		auto current = std::prev(next);
		return address < End(current->second.start, current->second.size) ? current
		                                                                  : m_ranges.end();
	}

	static bool CanMerge(const Range& left, const Range& right) {
		return End(left.start, left.size) == right.start && SameMergeKey(left, right);
	}

	void UpdatePageTableEntries(const Range& range, bool add) {
		if (!IsCommittedRangeType(range.type)) {
			return;
		}
		// Preserve the statistics API's per-range accounting: splitting within a page-table
		// entry counts it for each fragment, and merging removes that duplicate contribution.
		const auto entries = (End(range.start, range.size) - 1) / PAGE_TABLE_GRANULARITY -
		                     range.start / PAGE_TABLE_GRANULARITY + 1;
		if ((range.protection & (PROT_CPU_READ | PROT_CPU_WRITE | PROT_CPU_EXEC)) != 0) {
			m_cpu_page_table_entries =
			    add ? m_cpu_page_table_entries + entries : m_cpu_page_table_entries - entries;
		}
		if ((range.protection & (PROT_GPU_READ | PROT_GPU_WRITE)) != 0) {
			m_gpu_page_table_entries =
			    add ? m_gpu_page_table_entries + entries : m_gpu_page_table_entries - entries;
		}
		// KYTY_MEM_GPU_STATS=1: bytes mapped for the GPU by kind (direct/pooled vs the rest) and
		// access (GPU write vs GPU read only), each time a total crosses another 256 MiB.
		static const bool gpu_stats = std::getenv("KYTY_MEM_GPU_STATS") != nullptr;
		if (gpu_stats && (range.protection & (PROT_GPU_READ | PROT_GPU_WRITE)) != 0) {
			const bool direct = range.type == VirtualRangeType::Direct || range.type == VirtualRangeType::Pooled;
			const bool write  = (range.protection & PROT_GPU_WRITE) != 0;
			int64_t&   total  = m_gpu_bytes[(direct ? 0 : 2) + (write ? 0 : 1)];
			const auto before = total >> 28u;
			total += add ? static_cast<int64_t>(range.size) : -static_cast<int64_t>(range.size);
			if ((total >> 28u) != before) {
				std::fprintf(stderr,
				             "mem gpu: direct %lld MiB GPU-write, %lld MiB GPU-read only; other %lld MiB GPU-write, %lld MiB GPU-read only\n",
				             static_cast<long long>(m_gpu_bytes[0] >> 20u), static_cast<long long>(m_gpu_bytes[1] >> 20u),
				             static_cast<long long>(m_gpu_bytes[2] >> 20u), static_cast<long long>(m_gpu_bytes[3] >> 20u));
			}
		}
	}

	Iterator EraseUnlocked(Iterator position) {
		UpdatePageTableEntries(position->second, false);
		return m_ranges.erase(position);
	}

	Iterator MergeNextUnlocked(Iterator left, Iterator right) {
		UpdatePageTableEntries(left->second, false);
		left->second.size += right->second.size;
		auto next = EraseUnlocked(right);
		UpdatePageTableEntries(left->second, true);
		return next;
	}

	void MergeAroundUnlocked(Iterator current) {
		if (current != m_ranges.begin()) {
			auto previous = std::prev(current);
			if (CanMerge(previous->second, current->second)) {
				MergeNextUnlocked(previous, current);
				current = previous;
			}
		}
		for (auto next = std::next(current); next != m_ranges.end();) {
			if (!CanMerge(current->second, next->second)) {
				break;
			}
			next = MergeNextUnlocked(current, next);
		}
	}

	Iterator SplitAtUnlocked(uint64_t address) {
		auto position = LowerBound(address);
		if (position != m_ranges.begin()) {
			auto&      previous     = std::prev(position)->second;
			const auto previous_end = End(previous.start, previous.size);
			if (previous.start < address && address < previous_end) {
				Range right = previous;
				right.start = address;
				right.size  = previous_end - address;
				if (right.type == VirtualRangeType::Direct) {
					right.offset += address - previous.start;
				}
				position = m_ranges.emplace_hint(position, address, right);
				UpdatePageTableEntries(previous, false);
				previous.size = address - previous.start;
				UpdatePageTableEntries(previous, true);
				UpdatePageTableEntries(right, true);
			}
		}
		return position;
	}

	void MergeSpanUnlocked(Iterator first, Iterator last) {
		if (first == last) {
			return;
		}
		// Include both neighbors. The right neighbor itself can be erased by a merge,
		// so the sentinel must be the node after it, which this loop never touches.
		const auto stop = last == m_ranges.end() ? last : std::next(last);
		if (first != m_ranges.begin()) {
			--first;
		}
		for (auto next = std::next(first); next != stop;) {
			if (CanMerge(first->second, next->second)) {
				next = MergeNextUnlocked(first, next);
			} else {
				first = next++;
			}
		}
	}

	template <typename EditFunc>
	void EditUnlocked(uint64_t start, uint64_t size, EditFunc edit) {
		if (size == 0) {
			return;
		}
		auto first = SplitAtUnlocked(start);
		auto last  = SplitAtUnlocked(End(start, size));
		for (auto it = first; it != last; ++it) {
			UpdatePageTableEntries(it->second, false);
			edit(&it->second);
			UpdatePageTableEntries(it->second, true);
		}
		MergeSpanUnlocked(first, last);
	}

	bool RemoveUnlocked(uint64_t start, uint64_t size) {
		if (size == 0) {
			return false;
		}
		auto first = SplitAtUnlocked(start);
		auto last  = SplitAtUnlocked(End(start, size));
		if (first == last) {
			return false;
		}
		while (first != last) {
			first = EraseUnlocked(first);
		}
		// Removal leaves an address gap, so it cannot make surviving ranges mergeable.
		return true;
	}

	Range* FindOverlap(uint64_t start, uint64_t size) {
		auto position = LowerBound(start);
		if (position != m_ranges.end() &&
		    VirtualRangesOverlap(start, size, position->second.start, position->second.size)) {
			return &position->second;
		}
		if (position != m_ranges.begin()) {
			auto previous = std::prev(position);
			if (VirtualRangesOverlap(start, size, previous->second.start, previous->second.size)) {
				return &previous->second;
			}
		}
		return nullptr;
	}

	RangeMap m_ranges;
	uint64_t m_cpu_page_table_entries = 0;
	uint64_t m_gpu_page_table_entries = 0;
	int64_t  m_gpu_bytes[4]           = {}; // KYTY_MEM_GPU_STATS: direct write/read-only, other write/read-only
};

static void RemoveFreeRange(std::map<uint64_t, uint64_t>& ranges, uint64_t start, uint64_t size) {
	const auto end   = start + size;
	auto       range = ranges.upper_bound(start);
	if (range != ranges.begin()) {
		--range;
	}
	while (range != ranges.end() && range->first < end) {
		const auto range_start = range->first;
		const auto range_end   = range_start + range->second;
		if (range_end <= start) {
			++range;
			continue;
		}
		range = ranges.erase(range);
		if (range_start < start) {
			ranges.emplace(range_start, start - range_start);
		}
		if (end < range_end) {
			ranges.emplace(end, range_end - end);
		}
	}
}

static void AddFreeRange(std::map<uint64_t, uint64_t>& ranges, uint64_t start, uint64_t size) {
	auto end  = start + size;
	auto next = ranges.lower_bound(start);
	if (next != ranges.begin()) {
		auto previous = std::prev(next);
		if (previous->first + previous->second >= start) {
			start = previous->first;
			end   = std::max(end, previous->first + previous->second);
			next  = ranges.erase(previous);
		}
	}
	while (next != ranges.end() && next->first <= end) {
		end  = std::max(end, next->first + next->second);
		next = ranges.erase(next);
	}
	ranges.emplace(start, end - start);
}

// KYTY_LOG_DIRECT_MEMORY=1 prints what a title does with its direct memory. Read once: the maps of a stream ask too.
static bool DirectMemoryLogged() {
	static const bool on = [] {
		const char* v = std::getenv("KYTY_LOG_DIRECT_MEMORY");
		return v != nullptr && v[0] == '1';
	}();
	return on;
}

class PhysicalMemory {
public:
	enum class AllocationKind { Direct, Pooled, Automatic };
	using PhysicalRanges = std::vector<std::pair<uint64_t, uint64_t>>;

	struct AllocatedBlock {
		uint64_t       start_addr;
		uint64_t       size;
		int            memory_type;
		AllocationKind kind;
	};

	struct Mapping {
		uint64_t start_addr;
		uint64_t size;
	};

	PhysicalMemory() {
		EXIT_NOT_IMPLEMENTED(!Common::Thread::IsMainThread());
		m_free.emplace(0, Size());
		m_mapped_refs.emplace(0, 0);
	}

	KYTY_CLASS_NO_COPY(PhysicalMemory);

	static uint64_t TotalSize() { return g_guest_memory_size; }
	static uint64_t Size() { return TotalSize() - g_flexible_memory_size; }

	bool Alloc(uint64_t search_start, uint64_t search_end, size_t len, size_t alignment,
	           uint64_t* phys_addr_out, int memory_type,
	           AllocationKind kind = AllocationKind::Direct);
	bool ReserveAutomatic(uint64_t size, PhysicalRanges* ranges);
	void RestoreAutomatic(const PhysicalRanges& ranges);
	void CollectDemotableAutomaticBlocks(uint64_t block_size, bool (*is_resident)(uint64_t),
	                                     uint64_t now_ms, uint64_t cooldown_ms, size_t keep_spare,
	                                     size_t max_demote, std::vector<uint64_t>* out_blocks);
	bool Available(uint64_t search_start, uint64_t search_end, size_t alignment,
	               uint64_t* phys_addr_out, uint64_t* size_out);
	bool Release(uint64_t start, size_t len);
	bool Map(uint64_t vaddr, uint64_t phys_addr, size_t len);
	bool Unmap(uint64_t vaddr, uint64_t size);
	bool Find(uint64_t phys_addr, PhysicalMemory::AllocatedBlock* out);
	bool CanMapDirect(uint64_t phys_addr, size_t len);
	bool ReleasePoolExpansion(uint64_t phys_addr, size_t len);
	bool GetAllocatedSpan(uint64_t phys_addr, size_t len, bool skip_gaps,
	                      std::vector<AllocatedBlock>* blocks);
	std::vector<VirtualRanges::Range> FindMappings(uint64_t phys_addr, size_t len);

	[[nodiscard]] const std::map<uint64_t, AllocatedBlock>& GetPhysicalBlocks() const {
		return m_physical;
	}
	[[nodiscard]] const std::map<uint64_t, Mapping>& GetMappings() const { return m_mappings; }

private:
	void                                  ClearEmptyBlockMarks(uint64_t start, uint64_t size);
	void                                  ReclaimAutomatic(uint64_t start, uint64_t size);
	void                                  AddAutomaticFree(uint64_t start, uint64_t size);
	void                                  RemoveAutomaticFree(uint64_t start, uint64_t size);
	void                                  ForgetBlockFreeRuns(uint64_t start, uint64_t size);
	bool                                  FindInResidentBlock(uint64_t size, uint64_t block_size, uint64_t* at);
	std::map<uint64_t, Mapping>::iterator SplitMapping(uint64_t vaddr);
	std::map<uint64_t, uint32_t>::iterator SplitMappedRefs(uint64_t phys_addr);
	void                                  AddMappedRefs(uint64_t phys_addr, uint64_t size, int delta);

	std::map<uint64_t, AllocatedBlock> m_physical;
	std::map<uint64_t, uint64_t>       m_free;
	std::map<uint64_t, uint64_t>       m_automatic_free; // changed only by AddAutomaticFree and RemoveAutomaticFree
	// The longest free run inside each block, so a search passes the blocks that cannot hold a map without walking
	// the free list: streaming leaves it thousands of small holes long. kFreeRunUnknown: the block changed since.
	static constexpr uint64_t kFreeRunUnknown = UINT64_MAX;
	std::vector<uint64_t>     m_block_free_run;
	uint64_t                  m_block_free_run_block = 0; // the block size it is for
	// Per-block timestamp (monotonic ms) when a whole GEM block first became 100% free in m_automatic_free.
	std::vector<uint64_t>              m_empty_block_since_ms;
	uint64_t                           m_empty_block_size = 0;
	// Track backing ownership while a transaction changes views before publishing VirtualRanges.
	// Names, protections and memory types live only in VirtualRanges. Physical offsets may alias.
	std::map<uint64_t, Mapping> m_mappings;
	// How many of m_mappings cover each physical byte: the count of [key, next key). An unmap gives the automatic
	// pool back what no other mapping covers without walking every mapping (the title's mapper maps and unmaps
	// hundreds of ranges a second among tens of thousands).
	std::map<uint64_t, uint32_t> m_mapped_refs;
};

class FlexibleMemory {
public:
	struct Mapping {
		uint64_t vaddr;
		uint64_t size;
		uint64_t backing_offset;
	};

	FlexibleMemory() {
		EXIT_NOT_IMPLEMENTED(!Common::Thread::IsMainThread());
		m_free.emplace(PhysicalMemory::Size(), Size());
	}

	KYTY_CLASS_NO_COPY(FlexibleMemory);

	static uint64_t Size() { return g_flexible_memory_size; }
	uint64_t        Available();
	void            Charge(uint64_t size);
	void            Release(uint64_t size);

	// Picks the backing and zeroes its reused part, which no view maps, so only the operation lock
	// is needed; Map then commits the blocks.
	std::vector<Mapping> PrepareMap(uint64_t vaddr, size_t len);
	void                 Map(const std::vector<Mapping>& blocks, VirtualMemory::Mode mode);
	bool Unmap(uint64_t vaddr, uint64_t size);

	[[nodiscard]] const std::map<uint64_t, Mapping>& GetMappings() const { return m_mappings; }
#if defined(KYTY_VIRTUAL_MEMORY_ALLOCATION_TESTS)
	uint64_t TestBackingHighWater() const { return m_backing_high_water; }
#endif

private:
	std::map<uint64_t, Mapping>  m_mappings;
	std::map<uint64_t, uint64_t> m_free;
	uint64_t                     m_allocated_total = 0;
	// Only never-issued backing is guaranteed to retain its initial zero contents.
	uint64_t m_backing_high_water = PhysicalMemory::Size();
};

class PooledMemory {
public:
	struct Mapping {
		uint64_t vaddr;
		uint64_t size;
		uint64_t phys_addr;
	};

	void                   Expand(uint64_t phys_addr, uint64_t size);
	bool                   ReleaseExpansion(uint64_t phys_addr, uint64_t size);
	bool                   Allocate(uint64_t vaddr, uint64_t size, std::vector<Mapping>* mappings);
	bool                   Release(uint64_t vaddr, uint64_t size);
	[[nodiscard]] uint64_t Available();
	[[nodiscard]] const std::map<uint64_t, Mapping>& GetMappings() const { return m_mappings; }

private:
	std::map<uint64_t, uint64_t> m_free;
	std::map<uint64_t, Mapping>  m_mappings;
};

static std::unique_ptr<PhysicalMemory>    g_physical_memory;
static std::unique_ptr<FlexibleMemory>    g_flexible_memory;
static std::unique_ptr<PooledMemory>      g_pooled_memory;
static std::unique_ptr<VirtualRanges>     g_virtual_ranges;
static std::unique_ptr<GuestAddressSpace> g_guest_address_space;
static callback_func_t                    g_alloc_callback        = nullptr;
static callback_func_t                    g_free_callback         = nullptr;
static std::atomic<uint64_t>              g_memory_pool_committed = 0;
static void                               MemoryPoolSubtractCommitted(uint64_t len);

// The base address the PS5 kernel hands out for hint-less user mappings. Guest code can
// assume mappings it did not place explicitly are at or above this (Sony's libc rejects a
// heap below it), so hint-less searches must not fall back to the low system-managed range.
static constexpr uint64_t GUEST_DEFAULT_MAP_BASE = 0x200000000ull;

static uint64_t FindGuestFreeRange(uint64_t search_addr, uint64_t size, uint64_t alignment) {
	auto find_in = [&](uint64_t begin, uint64_t end) {
		auto current = begin;
		while (current < end && size <= end - current) {
			const auto candidate =
			    g_guest_address_space->FindFreeAligned(current, end, size, alignment);
			if (candidate == 0) {
				return uint64_t {0};
			}
			VirtualRanges::Range overlap {};
			if (!g_virtual_ranges->QueryOverlap(candidate, size, &overlap)) {
				return candidate;
			}
			current = overlap.start + overlap.size;
		}
		return uint64_t {0};
	};

	if (search_addr != 0) {
		return find_in(search_addr, HOST_USER_MAX + 1u);
	}
	auto addr = find_in(GUEST_DEFAULT_MAP_BASE, HOST_SYSTEM_MANAGED_MAX + 1u);
	if (addr == 0) {
		addr = find_in(HOST_USER_MIN, HOST_USER_MAX + 1u);
	}
	return addr;
}

bool TryWriteBacking(uint64_t vaddr, const void* data, uint64_t size) {
	return g_guest_address_space->TryWriteBacking(vaddr, data, size);
}

bool TryReadBacking(uint64_t vaddr, void* data, uint64_t size) {
	return g_guest_address_space->TryReadBacking(vaddr, data, size);
}

bool TryReadBufferBacking(uint64_t vaddr, void* data, uint64_t size) {
	if (g_gpu_resources != nullptr && IsGpuAddressRange(vaddr, size)) {
		if (!Graphics::GuestGpu::IsGpuThread()) {
			return false;
		}
		auto& buffers = GetGpuResources().GetBufferCache();
		if (buffers.HasGpuDirtyBytes(vaddr, size)) {
			buffers.ReadMemory(vaddr, size);
		}
	}
	return TryReadBacking(vaddr, data, size);
}

void* BeginDeviceWrite(uint64_t vaddr, uint64_t size, uint64_t* length) {
	auto* at = g_guest_address_space != nullptr ? g_guest_address_space->AliasRun(vaddr, size, length) : nullptr;
	if (at != nullptr && g_gpu_resources != nullptr && g_gpu_resources->IsWatched(vaddr, *length)) {
		return nullptr;
	}
	return at;
}

void EndDeviceWrite(uint64_t vaddr, uint64_t size) {
	// A copy made while the write ran may hold the bytes from before it.
	if (g_gpu_resources != nullptr && g_gpu_resources->IsWatched(vaddr, size)) {
		InvalidateMemory(vaddr, size);
	}
}

uint64_t ClampRangeSize(uint64_t vaddr, uint64_t size) {
	// Backed pages lie in committed ranges, so a fully backed buffer needs no range walk. Up to
	// 16 MiB (1024 pages) the page walk costs about as much as the locked range walk.
	if (size <= (uint64_t {1} << 24u) && g_guest_address_space->IsBacked(vaddr, size)) {
		return size;
	}

	std::shared_lock state(g_memory_state_mutex);
	const auto       clamped_size = g_virtual_ranges->ClampRangeSize(vaddr, size);
	state.unlock();
	if (clamped_size == 0) {
		EXIT("Memory: attempted to access invalid address 0x%016" PRIx64 " with size 0x%016" PRIx64
		     "\n",
		     vaddr, size);
	}
	if (clamped_size != size) {
		LOGF("Memory: clamped buffer range addr=0x%016" PRIx64 " size=0x%016" PRIx64
		     " to 0x%016" PRIx64 "\n",
		     vaddr, size, clamped_size);
	}
	return clamped_size;
}

void WriteBacking(uint64_t vaddr, const void* data, uint64_t size) noexcept {
	if (!TryWriteBacking(vaddr, data, size)) {
		EXIT("Memory: required direct-backing write failed, addr=0x%016" PRIx64
		     " size=0x%016" PRIx64 "\n",
		     vaddr, size);
	}
}

void InvalidateMemory(uint64_t vaddr, uint64_t size) {
	if (size == 0) {
		return;
	}
	(void)GetGpuResources().InvalidateMemory(vaddr, size);
}

void InstallGpuResources(Graphics::RenderContext* resources) noexcept {
	EXIT_IF(resources != nullptr && g_gpu_resources != nullptr);
	g_gpu_resources = resources;
}

bool HandleGpuFault(Graphics::PageFaultAccess access, uint64_t fault_vaddr) noexcept {
#if KYTY_GEM_BACKING_SUPPORTED
	// The native GPU backend write-protects a block of direct memory while it moves the block into a
	// GPU buffer; a write that hit it is retried once the move is done.
	if (access == Graphics::PageFaultAccess::Write && Libs::Graphics::NativeGpu::GemBacking::WaitIfPromoting()) {
		return true;
	}
#endif
	return g_gpu_resources != nullptr && g_gpu_resources->HandleFault(access, fault_vaddr);
}

Libs::Graphics::NativeGpu::GemBacking* GetGemBacking() {
#if KYTY_GEM_BACKING_SUPPORTED
	return g_guest_address_space != nullptr ? g_guest_address_space->Gem() : nullptr;
#else
	return nullptr;
#endif
}

// With the GEM backing, runtime memory (not code or stacks) lives in a region of the backing past
// the physical memory, mapped like direct memory. The GPU then reaches them through ordinary
// blocks: as anonymous pages they needed userptr buffers, whose pages every submission revalidates
// (92 buffers, 268 MiB, about a quarter of a millisecond per CS).
class ProgramBacking {
public:
	static constexpr uint64_t kSize = 1024ull * 1024 * 1024;

	struct Piece {
		uint64_t vaddr;
		uint64_t size;
		uint64_t offset;
	};

	void Init(uint64_t base) {
		m_free.clear();
		m_free[base] = kSize;
		m_maps.clear();
		m_fresh = base;
		m_on    = true;
	}
	// The backing past every offset handed out so far is still the untouched (zero) memfd.
	[[nodiscard]] bool WasFresh(uint64_t offset) const { return offset >= m_fresh_before; }
	[[nodiscard]] bool On() const { return m_on; }

	// First fit; 0 when the region is full.
	uint64_t Alloc(uint64_t size) {
		for (auto it = m_free.begin(); it != m_free.end(); ++it) {
			if (it->second < size) {
				continue;
			}
			const uint64_t offset = it->first;
			const uint64_t left   = it->second - size;
			m_free.erase(it);
			if (left != 0) {
				m_free[offset + size] = left;
			}
			m_fresh_before = m_fresh;
			m_fresh        = std::max(m_fresh, offset + size);
			return offset;
		}
		return 0;
	}
	void Free(uint64_t offset, uint64_t size) {
		auto [it, inserted] = m_free.emplace(offset, size);
		EXIT_IF(!inserted);
		if (auto next = std::next(it); next != m_free.end() && it->first + it->second == next->first) {
			it->second += next->second;
			m_free.erase(next);
		}
		if (it != m_free.begin()) {
			auto prev = std::prev(it);
			if (prev->first + prev->second == it->first) {
				prev->second += it->second;
				m_free.erase(it);
			}
		}
	}

	void Record(uint64_t vaddr, uint64_t size, uint64_t offset) { m_maps[vaddr] = {size, offset}; }

	// The recorded pieces of [vaddr, vaddr + size), splitting records at the edges, and forgets them.
	// False (nothing changed) unless the whole range is recorded.
	bool Take(uint64_t vaddr, uint64_t size, std::vector<Piece>* out) {
		const uint64_t end     = vaddr + size;
		uint64_t       covered = 0;
		for (auto it = FirstAt(vaddr); it != m_maps.end() && it->first < end; ++it) {
			covered += std::min(end, it->first + it->second.first) - std::max(vaddr, it->first);
		}
		if (covered != size) {
			return false;
		}
		for (auto it = FirstAt(vaddr); it != m_maps.end() && it->first < end;) {
			const uint64_t s = it->first;
			const uint64_t e = s + it->second.first;
			const uint64_t o = it->second.second;
			it               = m_maps.erase(it);
			if (s < vaddr) {
				m_maps[s] = {vaddr - s, o};
			}
			if (end < e) {
				m_maps[end] = {e - end, o + (end - s)};
			}
			const uint64_t ps = std::max(vaddr, s);
			out->push_back(Piece {ps, std::min(end, e) - ps, o + (ps - s)});
		}
		return true;
	}

private:
	std::map<uint64_t, std::pair<uint64_t, uint64_t>>::iterator FirstAt(uint64_t vaddr) {
		auto it = m_maps.upper_bound(vaddr);
		if (it != m_maps.begin() && std::prev(it)->first + std::prev(it)->second.first > vaddr) {
			--it;
		}
		return it;
	}

	bool                                              m_on           = false;
	uint64_t                                          m_fresh        = 0; // offsets from here on were never handed out
	uint64_t                                          m_fresh_before = 0; // m_fresh before the last Alloc
	std::map<uint64_t, uint64_t>                      m_free; // backing offset -> size
	std::map<uint64_t, std::pair<uint64_t, uint64_t>> m_maps; // guest address -> (size, backing offset)
};

static ProgramBacking g_program_backing;

// Unmaps committed program, runtime or stack memory, whichever way it is mapped. Pieces mapped from
// the backing go to `pieces` (their backing freed) so a failed transaction can put them back.
static bool ReleaseRuntimeMemory(uint64_t vaddr, uint64_t size, std::vector<ProgramBacking::Piece>* pieces) {
	std::vector<ProgramBacking::Piece> taken;
	if (g_program_backing.On() && g_program_backing.Take(vaddr, size, &taken)) {
		std::sort(taken.begin(), taken.end(), [](const auto& a, const auto& b) { return a.vaddr < b.vaddr; });
		bool     ok  = true;
		uint64_t cur = vaddr;
		for (const auto& p: taken) {
			EXIT_IF(!g_guest_address_space->UnmapBacking(p.vaddr, p.size));
			g_program_backing.Free(p.offset, p.size);
			// A module keeps its code in committed memory next to data segments in the backing.
			if (p.vaddr > cur) {
				ok = g_guest_address_space->ReleaseCommitted(cur, p.vaddr - cur) && ok;
			}
			cur = std::max(cur, p.vaddr + p.size);
		}
		if (cur < vaddr + size) {
			ok = g_guest_address_space->ReleaseCommitted(cur, vaddr + size - cur) && ok;
		}
		if (pieces != nullptr) {
			pieces->insert(pieces->end(), taken.begin(), taken.end());
		}
		return ok;
	}
	return g_guest_address_space->ReleaseCommitted(vaddr, size);
}

#if KYTY_GEM_BACKING_SUPPORTED
// Bind a GPU-visible guest range into the native GPU VM. Direct and pooled memory are backed by the
// GemBacking chunks and already bound into that VM by GuestBackingStore::BindView, so only the anon-committed ranges
// the GPU can also read — flexible, program (code), runtime and stack memory, where guest shader
// code lives — need a userptr binding here.
static void NativeGpuBindGpuRange(uint64_t vaddr, uint64_t size) {
	auto* gem = GetGemBacking();
	if (gem == nullptr) {
		return;
	}
	if (g_guest_address_space != nullptr && g_guest_address_space->IsBacked(vaddr, size)) {
		// PS5 residency: the GPU page tables of a mapping with GPU access are written at map time.
		VirtualRanges::Range range {};
		if (Libs::Graphics::NativeGpu::GemBacking::ResidencyAtMap() && g_virtual_ranges != nullptr &&
		    g_virtual_ranges->Query(vaddr, 0, &range) && (range.protection & (PROT_GPU_READ | PROT_GPU_WRITE)) != 0) {
			gem->PromoteAtMap(vaddr, size);
		}
		return;
	}
	// The caller publishes the range before mapping it to the GPU, so its protection tells us whether
	// the GPU writes it (a read-only range such as shader code registers a read-only userptr). CPU
	// stacks are never read by the GPU and are constantly written, which only churns userptr
	// revalidation, so they are not bound. If the range is unknown, bind writable — a misread there
	// costs at worst a clean submit refusal, never a GPU write fault on the board.
	bool                 gpu_write = true;
	VirtualRanges::Range range {};
	if (g_virtual_ranges != nullptr && g_virtual_ranges->Query(vaddr, 0, &range)) {
		if (range.type == VirtualRangeType::Stack) {
			return;
		}
		gpu_write = (range.protection & PROT_GPU_WRITE) != 0;
	}
	if (DirectMemoryLogged()) {
		std::fprintf(stderr, "external range: 0x%llx +0x%llx (%llu KiB), type %d, %s, gpu %s\n", static_cast<unsigned long long>(vaddr),
		             static_cast<unsigned long long>(size), static_cast<unsigned long long>(size >> 10u), static_cast<int>(range.type),
		             range.name, gpu_write ? "rw" : "ro");
	}
	gem->BindExternal(vaddr, size, gpu_write);
}

static void NativeGpuUnbindGpuRange(uint64_t vaddr, uint64_t size) {
	if (auto* gem = GetGemBacking(); gem != nullptr) {
		gem->UnbindExternal(vaddr, size); // no-op on chunk-backed ranges (never bound here)
	}
}

// A guest protection change (mprotect, program-memory protection) does not pass through
// MapGpuRange, but it can turn a page read-only or execute-only after its external userptr was
// registered, which then fails the submission's validation. Re-bind each affected non-stack,
// non-direct range so its readable userptr slices track the new protection.
static void NativeGpuRebindGpuRange(uint64_t vaddr, uint64_t size) {
	auto* gem = GetGemBacking();
	if (gem == nullptr || !IsGpuAddressRange(vaddr, size) || g_virtual_ranges == nullptr) {
		return;
	}
	std::vector<VirtualRanges::Range> ranges;
	// Holes have nothing to rebind.
	g_virtual_ranges->QueryFragments(vaddr, size, &ranges);
	for (const auto& r: ranges) {
		// PS5 residency: an mprotect that gives direct memory GPU access maps it for the GPU now.
		if (Libs::Graphics::NativeGpu::GemBacking::ResidencyAtMap() && IsCommittedRangeType(r.type) &&
		    (r.protection & (PROT_GPU_READ | PROT_GPU_WRITE)) != 0 && g_guest_address_space != nullptr &&
		    g_guest_address_space->IsBacked(r.start, r.size)) {
			gem->PromoteAtMap(r.start, r.size);
			continue;
		}
		if (r.type == VirtualRangeType::Stack || !IsCommittedRangeType(r.type) ||
		    !IsGpuAddressRange(r.start, r.size) ||
		    (g_guest_address_space != nullptr &&
		     g_guest_address_space->IsBacked(r.start, r.size))) {
			continue;
		}
		gem->UnbindExternal(r.start, r.size);
		gem->BindExternal(r.start, r.size, (r.protection & PROT_GPU_WRITE) != 0);
	}
}
#endif

struct PrtAperture {
	uint64_t address = 0;
	uint64_t size    = 0;
};

constexpr int      PRT_APERTURE_MAX_INDEX = 2;
constexpr uint64_t PRT_PAGE_SIZE          = 0x4000;
constexpr uint64_t PRT_APERTURE_START     = 0x0f00000000ull;
constexpr uint64_t PRT_APERTURE_END       = 0xfc00000000ull;

static std::array<PrtAperture, PRT_APERTURE_MAX_INDEX + 1> g_prt_apertures {};

static bool IsInPrtAperture(uint64_t address, uint64_t size = 1) {
	if (size == 0 || UINT64_MAX - address < size) {
		return false;
	}
	for (const auto& aperture: g_prt_apertures) {
		if (address >= aperture.address) {
			const auto offset = address - aperture.address;
			if (offset < aperture.size && size <= aperture.size - offset) {
				return true;
			}
		}
	}

	return false;
}

bool TryReadSparseBacking(uint64_t vaddr, void* data, uint64_t size) {
	return g_guest_address_space->CopySparseMemory<false>(vaddr, data, size);
}

bool CopySparseMemory(uint64_t vaddr, void* data, uint64_t size) {
	return g_guest_address_space->CopySparseMemory<true>(vaddr, data, size);
}

static bool SelfTestSub64SharedPlaceholderAlias() {
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	constexpr uint64_t PageSize    = 0x4000;
	const auto         granularity = g_guest_address_space->GetGranularity();
	if (granularity < PageSize * 2u) {
		LOGF_COLOR(
		    Log::Color::Yellow,
		    "\t direct-memory sub-64K placeholder self-test skipped: granularity too small\n");
		return true;
	}

	const auto base = FindGuestFreeRange(0, granularity, granularity);
	if (base == 0) {
		LOGF_COLOR(Log::Color::Red,
		           "\t direct-memory sub-64K placeholder self-test: reserve unavailable\n");
		return false;
	}

	const auto alias          = base + PageSize;
	bool       ok             = false;
	auto       failure_reason = GuestBackingStore::FailureReason::None;
	if (g_guest_address_space->MapBacking(alias, PageSize, PageSize, VirtualMemory::Mode::ReadWrite,
	                                      &failure_reason)) {
		auto* ptr = reinterpret_cast<uint64_t*>(alias);
		*ptr      = 0x4b59545953553634ull; // "KYTYSU64"
		ok        = (*ptr == 0x4b59545953553634ull);
		std::memset(ptr, 0, PageSize);

		ok = g_guest_address_space->UnmapBacking(alias, PageSize) && ok;
	}

	LOGF_COLOR(
	    ok ? Log::Color::Green : Log::Color::Red,
	    "\t direct-memory sub-64K placeholder self-test: %s%s%s\n", ok ? "ok" : "failed",
	    ok ? "" : ", reason = ", ok ? "" : GuestBackingStore::GetFailureReasonName(failure_reason));
	return ok;
#else
	return true;
#endif
}

static int ReplaceFixedRangeWithReserved(uint64_t start, uint64_t size);

void Initialize() {
	const auto params = Loader::SystemContentGetMemoryParams();
	if (params.flexible_size != 0) {
		g_flexible_memory_size = params.flexible_size;
	}
	g_cpu_table_memory = std::max(params.cpu_table_memory, INCLUDED_TABLE_MEMORY);
	g_gpu_table_memory = std::max(params.gpu_table_memory, INCLUDED_TABLE_MEMORY);

	const auto table_overhead = g_cpu_table_memory + g_gpu_table_memory +
	                            std::max(params.amm_table_memory, INCLUDED_TABLE_MEMORY) -
	                            3 * INCLUDED_TABLE_MEMORY;
	const auto memory_budget = GUEST_MEMORY_BUDGET +
	                           (Loader::SystemContentIsTrinityMode() ? 1216ull * 1024ull * 1024ull : 0);
	EXIT_IF(g_flexible_memory_size + table_overhead >= memory_budget - RESERVED_CACHE_SIZE);
	g_guest_memory_size = memory_budget - RESERVED_CACHE_SIZE - table_overhead;
	LOGF("\t flexible memory size = %" PRIu64 " MiB, direct memory size = %" PRIu64 " MiB\n",
	     g_flexible_memory_size / (1024ull * 1024ull),
	     (g_guest_memory_size - g_flexible_memory_size) / (1024ull * 1024ull));

	// The GEM backing also holds program and runtime memory, past the physical memory (ProgramBacking).
	const char* gem_env = std::getenv("KYTY_NATIVE_GPU_GEM");
	const bool  gem     = KYTY_GEM_BACKING_SUPPORTED && gem_env != nullptr && gem_env[0] != '\0' && gem_env[0] != '0';
	g_guest_address_space = std::make_unique<GuestAddressSpace>(PhysicalMemory::TotalSize() + (gem ? ProgramBacking::kSize : 0));
	if (gem && GetGemBacking() != nullptr) {
		g_program_backing.Init(PhysicalMemory::TotalSize());
	}
	g_physical_memory     = std::make_unique<PhysicalMemory>();
	g_flexible_memory     = std::make_unique<FlexibleMemory>();
	g_pooled_memory       = std::make_unique<PooledMemory>();
	g_virtual_ranges      = std::make_unique<VirtualRanges>();
	EXIT_IF(!g_guest_address_space->SelfTest());
	EXIT_IF(!SelfTestSub64SharedPlaceholderAlias());
}

void Shutdown() {
	g_pooled_memory.reset();
	g_flexible_memory.reset();
	g_physical_memory.reset();
	g_virtual_ranges.reset();
	g_guest_address_space.reset();
}

struct AlignedPos {
	uint64_t value = 0;
	bool     valid = false;
};

static constexpr AlignedPos GetAlignedPos(uint64_t pos, size_t alignment) {
	if (alignment == 0) {
		return {pos, true};
	}

	const auto remainder = pos % alignment;
	const auto increment = (remainder != 0 ? alignment - remainder : 0);
	if (increment > UINT64_MAX - pos) {
		return {};
	}

	return {pos + increment, true};
}

static_assert(!GetAlignedPos(UINT64_MAX - 1, 4).valid);

void RegisterCallbacks(callback_func_t alloc_func, callback_func_t free_func) {
	EXIT_IF(g_alloc_callback != nullptr || g_free_callback != nullptr);
	EXIT_IF(alloc_func == nullptr || free_func == nullptr);

	std::lock_guard<std::recursive_mutex> memory_operation_lock(g_memory_operation_mutex);

	g_alloc_callback = alloc_func;
	g_free_callback  = free_func;

	for (const auto& [vaddr, mapping]: g_physical_memory->GetMappings()) {
		g_alloc_callback(vaddr, mapping.size);
	}
	for (const auto& [_, block]: g_flexible_memory->GetMappings()) {
		g_alloc_callback(block.vaddr, block.size);
	}

	for (const auto& [_, mapping]: g_pooled_memory->GetMappings()) {
		g_alloc_callback(mapping.vaddr, mapping.size);
	}
}

bool PhysicalMemory::Alloc(uint64_t search_start, uint64_t search_end, size_t len, size_t alignment,
                           uint64_t* phys_addr_out, int memory_type, AllocationKind kind) {
	if (phys_addr_out == nullptr) {
		return false;
	}

	search_end = std::min<uint64_t>(search_end, Size());
	if (search_start >= search_end) {
		return false;
	}

	auto range = m_free.upper_bound(search_start);
	if (range != m_free.begin()) {
		range--;
	}
	for (; range != m_free.end() && range->first < search_end; ++range) {
		const auto range_end   = std::min<uint64_t>(range->first + range->second, search_end);
		const auto lower_bound = std::max(range->first, search_start);
		const auto aligned     = GetAlignedPos(lower_bound, alignment);
		const auto free_pos    = aligned.value;
		if (!aligned.valid || free_pos < lower_bound || free_pos > range_end ||
		    len > range_end - free_pos) {
			continue;
		}

		AllocatedBlock b {};
		b.size           = len;
		b.start_addr     = free_pos;
		b.memory_type    = memory_type;
		b.kind           = kind;

		RemoveFreeRange(m_free, free_pos, len);
		EXIT_IF(!m_physical.emplace(b.start_addr, b).second);
		if (kind == AllocationKind::Automatic) {
			AddAutomaticFree(free_pos, len);
		}

		*phys_addr_out = free_pos;
		return true;
	}

	return false;
}

bool PhysicalMemory::Available(uint64_t search_start, uint64_t search_end, size_t alignment,
                               uint64_t* phys_addr_out, uint64_t* size_out) {
	if (phys_addr_out == nullptr || size_out == nullptr) {
		return false;
	}

	search_end = std::min<uint64_t>(search_end, Size());
	if (search_start >= search_end) {
		return false;
	}

	uint64_t best_addr = 0;
	uint64_t best_size = 0;

	auto range = m_free.upper_bound(search_start);
	if (range != m_free.begin()) --range;
	for (; range != m_free.end(); ++range) {
		const auto [range_start, range_size] = *range;
		if (range_start >= search_end) {
			break;
		}
		const auto range_end   = std::min<uint64_t>(range_start + range_size, search_end);
		const auto lower_bound = std::max(range_start, search_start);
		const auto aligned     = GetAlignedPos(lower_bound, alignment);
		const auto free_pos    = aligned.value;
		if (aligned.valid && free_pos >= lower_bound && free_pos < range_end &&
		    range_end - free_pos > best_size) {
			best_addr = free_pos;
			best_size = range_end - free_pos;
		}
	}

	if (best_size == 0) {
		return false;
	}

	*phys_addr_out = best_addr;
	*size_out      = best_size;
	return true;
}

static uint64_t AmmNowMs() {
	const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
	                    std::chrono::steady_clock::now().time_since_epoch())
	                    .count();
	return ms > 0 ? static_cast<uint64_t>(ms) : 1u;
}

static uint64_t ReadHostMemAvailableBytesCached() {
#if KYTY_PLATFORM == KYTY_PLATFORM_LINUX
	static std::atomic<uint64_t> last_ms {0};
	static std::atomic<uint64_t> cached_bytes {UINT64_MAX};
	const uint64_t               now  = AmmNowMs();
	const uint64_t               prev = last_ms.load(std::memory_order_relaxed);
	if (prev != 0 && now >= prev && now - prev < 500) {
		return cached_bytes.load(std::memory_order_relaxed);
	}
	uint64_t avail_bytes = UINT64_MAX;
	if (FILE* f = std::fopen("/proc/meminfo", "re"); f != nullptr) {
		char               line[128];
		unsigned long long kb = 0;
		while (std::fgets(line, sizeof(line), f) != nullptr) {
			if (std::sscanf(line, "MemAvailable: %llu kB", &kb) == 1) {
				avail_bytes = static_cast<uint64_t>(kb) << 10u;
				break;
			}
		}
		std::fclose(f);
	}
	cached_bytes.store(avail_bytes, std::memory_order_relaxed);
	last_ms.store(now, std::memory_order_relaxed);
	return avail_bytes;
#else
	return UINT64_MAX;
#endif
}

static uint64_t AutomaticBlockSize() {
#if defined(KYTY_VIRTUAL_MEMORY_ALLOCATION_TESTS)
	if (g_test_automatic_block_size != 0) {
		return g_test_automatic_block_size;
	}
#endif
#if KYTY_GEM_BACKING_SUPPORTED
	return Libs::Graphics::NativeGpu::GemBacking::BlockSize();
#else
	return uint64_t {16} << 20u;
#endif
}

static bool IsAutomaticBlockResident(uint64_t block_idx) {
#if defined(KYTY_VIRTUAL_MEMORY_ALLOCATION_TESTS)
	if (g_test_automatic_block_resident != nullptr) {
		return g_test_automatic_block_resident(block_idx);
	}
#endif
#if KYTY_GEM_BACKING_SUPPORTED
	if (auto* gem = GetGemBacking(); gem != nullptr) {
		return gem->IsBlockResident(block_idx);
	}
#endif
	(void)block_idx;
	return false;
}

static bool AutomaticHasResidencyTracking() {
#if defined(KYTY_VIRTUAL_MEMORY_ALLOCATION_TESTS)
	if (g_test_automatic_block_resident != nullptr) {
		return true;
	}
#endif
#if KYTY_GEM_BACKING_SUPPORTED
	if (GetGemBacking() != nullptr) {
		return true;
	}
#endif
	return false;
}

void PhysicalMemory::ClearEmptyBlockMarks(uint64_t start, uint64_t size) {
	if (size == 0 || m_empty_block_size == 0 || m_empty_block_since_ms.empty()) {
		return;
	}
	const uint64_t first = start / m_empty_block_size;
	const uint64_t last  = (start + size - 1) / m_empty_block_size;
	for (uint64_t b = first; b <= last && b < m_empty_block_since_ms.size(); ++b) {
		m_empty_block_since_ms[b] = 0;
	}
}

void PhysicalMemory::AddAutomaticFree(uint64_t start, uint64_t size) {
	AddFreeRange(m_automatic_free, start, size);
	ForgetBlockFreeRuns(start, size);
}

void PhysicalMemory::RemoveAutomaticFree(uint64_t start, uint64_t size) {
	RemoveFreeRange(m_automatic_free, start, size);
	ForgetBlockFreeRuns(start, size);
}

void PhysicalMemory::ForgetBlockFreeRuns(uint64_t start, uint64_t size) {
	if (size == 0 || m_block_free_run.empty()) {
		return;
	}
	const uint64_t last = (start + size - 1) / m_block_free_run_block;
	for (uint64_t b = start / m_block_free_run_block; b <= last && b < m_block_free_run.size(); ++b) {
		m_block_free_run[b] = kFreeRunUnknown;
	}
}

// The lowest free address where `size` bytes fit inside one resident block.
bool PhysicalMemory::FindInResidentBlock(uint64_t size, uint64_t block_size, uint64_t* at) {
	if (m_block_free_run_block != block_size) {
		m_block_free_run_block = block_size;
		m_block_free_run.assign(static_cast<size_t>((Size() + block_size - 1) / block_size), kFreeRunUnknown);
	}
	for (uint64_t b = 0; b < m_block_free_run.size(); ++b) {
		if (m_block_free_run[b] < size || !IsAutomaticBlockResident(b)) {
			continue;
		}
		const uint64_t begin = b * block_size;
		const uint64_t end   = begin + block_size;
		auto           range = m_automatic_free.upper_bound(begin);
		if (range != m_automatic_free.begin()) {
			--range;
		}
		uint64_t longest = 0;
		for (; range != m_automatic_free.end() && range->first < end; ++range) {
			const uint64_t lo = std::max(range->first, begin);
			const uint64_t hi = std::min(range->first + range->second, end);
			if (hi <= lo) {
				continue;
			}
			if (hi - lo >= size) {
				*at = lo;
				return true;
			}
			longest = std::max(longest, hi - lo);
		}
		m_block_free_run[b] = longest;
	}
	return false;
}

// The pool's pages for one AMM map, in as few contiguous pieces as the free list allows: each piece is a host mapping
// and a GPU page-table update of its own (the PS5 maps any pages with one page-table write, so its pieces cost nothing).
// With GEM backing, strongly prefers already-resident blocks at the lowest block indices (single resident block ->
// contiguous resident blocks -> bounded scatter across largest resident holes -> lowest unpromoted block) so upper
// AMM blocks drain completely empty for GTT reclamation instead of marching high-water monotonically upward.
// KYTY_AMM_FIRST_FIT=1: always lowest free addresses first. KYTY_AMM_RESIDENT_PACK=0: legacy best-fit.
bool PhysicalMemory::ReserveAutomatic(uint64_t size, PhysicalRanges* ranges) {
	static const bool first_fit = [] {
		const char* v = std::getenv("KYTY_AMM_FIRST_FIT");
		return v != nullptr && v[0] == '1';
	}();
	static const bool resident_pack = [] {
		const char* v = std::getenv("KYTY_AMM_RESIDENT_PACK");
		return v == nullptr || v[0] != '0';
	}();
	static const size_t max_resident_pieces_cfg = [] {
		const char* v = std::getenv("KYTY_AMM_MAX_RESIDENT_PIECES");
		if (v != nullptr && v[0] != '\0') {
			const auto n = std::strtoull(v, nullptr, 0);
			if (n > 0) {
				return static_cast<size_t>(n);
			}
		}
		return size_t {16};
	}();
	auto take = [&] {
		for (const auto& [offset, length]: *ranges) {
			RemoveAutomaticFree(offset, length);
			ClearEmptyBlockMarks(offset, length);
		}
		return true;
	};
	if (first_fit) {
		for (const auto& [start, available]: m_automatic_free) {
			const auto length = std::min(size, available);
			ranges->emplace_back(start, length);
			size -= length;
			if (size == 0) {
				return take();
			}
		}
		ranges->clear();
		return false;
	}
	const uint64_t kBlock = AutomaticBlockSize();
	if (resident_pack && AutomaticHasResidencyTracking()) {
		// Pass 1: lowest-address contiguous placement inside ONE already-resident block.
		if (uint64_t at = 0; size <= kBlock && FindInResidentBlock(size, kBlock, &at)) {
			ranges->emplace_back(at, size);
			return take();
		}
		uint64_t       total         = 0;
		uint64_t       resident_sum  = 0;
		uint64_t       pass2_at      = UINT64_MAX;
		uint64_t       pass4_in_at   = UINT64_MAX;
		uint64_t       pass4_any_at  = UINT64_MAX;
		PhysicalRanges resident_runs;

		for (const auto& [start, available]: m_automatic_free) {
			total += available;
			const uint64_t range_end = start + available;
			if (available >= size) {
				if (pass4_any_at == UINT64_MAX) {
					pass4_any_at = start;
				}
				if (pass4_in_at == UINT64_MAX && size <= kBlock) {
					if (start / kBlock == (start + size - 1) / kBlock) {
						pass4_in_at = start;
					} else if (const uint64_t aligned = (start / kBlock + 1) * kBlock;
					           aligned + size <= range_end) {
						pass4_in_at = aligned;
					}
				}
			}

			uint64_t cur = start;
			while (cur < range_end) {
				const uint64_t b   = cur / kBlock;
				const bool     res = IsAutomaticBlockResident(b);
				uint64_t       run_end = std::min(range_end, (b + 1) * kBlock);
				while (run_end < range_end && IsAutomaticBlockResident(run_end / kBlock) == res) {
					const uint64_t nb = run_end / kBlock;
					run_end           = std::min(range_end, (nb + 1) * kBlock);
				}
				if (res) {
					const uint64_t run_len = run_end - cur;
					// Pass 2: lowest-address contiguous placement spanning 2+ already-resident blocks.
					if (pass2_at == UINT64_MAX && run_len >= size) {
						pass2_at = cur;
					}
					resident_sum += run_len;
					resident_runs.emplace_back(cur, run_len);
				}
				cur = run_end;
			}
		}

		if (total < size) {
			return false;
		}
		if (pass2_at != UINT64_MAX) {
			ranges->emplace_back(pass2_at, size);
			return take();
		}
		// Pass 3: bounded scatter-gather across already-resident holes before promoting any new block.
		if (resident_sum >= size && !resident_runs.empty()) {
			size_t max_pieces = max_resident_pieces_cfg;
			if (ReadHostMemAvailableBytesCached() < (uint64_t {2048} << 20u)) {
				max_pieces = std::max<size_t>(max_pieces, 64);
			}
			const size_t k = std::min(resident_runs.size(), max_pieces);
			auto         by_size_then_addr = [](const auto& a, const auto& b) {
                return a.second != b.second ? a.second > b.second : a.first < b.first;
            };
			if (k < resident_runs.size()) {
				std::partial_sort(resident_runs.begin(),
				                  resident_runs.begin() + static_cast<std::ptrdiff_t>(k),
				                  resident_runs.end(), by_size_then_addr);
			} else {
				std::sort(resident_runs.begin(), resident_runs.end(), by_size_then_addr);
			}
			uint64_t top_sum = 0;
			for (size_t i = 0; i < k; ++i) {
				top_sum += resident_runs[i].second;
			}
			if (top_sum >= size) {
				uint64_t remaining = size;
				for (size_t i = 0; i < k && remaining != 0; ++i) {
					const uint64_t length = std::min(remaining, resident_runs[i].second);
					ranges->emplace_back(resident_runs[i].first, length);
					remaining -= length;
				}
				std::sort(ranges->begin(), ranges->end());
				return take();
			}
		}
		// Pass 4: lowest-address contiguous range (preferring single-block fit to minimize promotions).
		if (pass4_in_at != UINT64_MAX) {
			ranges->emplace_back(pass4_in_at, size);
			return take();
		}
		if (pass4_any_at != UINT64_MAX) {
			ranges->emplace_back(pass4_any_at, size);
			return take();
		}
		// Pass 5: mixed scatter fallback (largest resident holes first, then lowest non-resident).
		std::sort(resident_runs.begin(), resident_runs.end(), [](const auto& a, const auto& b) {
			return a.second != b.second ? a.second > b.second : a.first < b.first;
		});
		uint64_t remaining = size;
		for (const auto& [rs, rlen]: resident_runs) {
			if (remaining == 0) {
				break;
			}
			const uint64_t length = std::min(remaining, rlen);
			ranges->emplace_back(rs, length);
			remaining -= length;
		}
		if (remaining > 0) {
			for (const auto& [start, available]: m_automatic_free) {
				uint64_t       cur       = start;
				const uint64_t range_end = start + available;
				while (cur < range_end && remaining > 0) {
					const uint64_t b       = cur / kBlock;
					const uint64_t blk_end = std::min(range_end, (b + 1) * kBlock);
					if (!IsAutomaticBlockResident(b)) {
						const uint64_t length = std::min(remaining, blk_end - cur);
						ranges->emplace_back(cur, length);
						remaining -= length;
					}
					cur = blk_end;
				}
				if (remaining == 0) {
					break;
				}
			}
		}
		if (remaining == 0) {
			std::sort(ranges->begin(), ranges->end());
			PhysicalRanges merged;
			merged.reserve(ranges->size());
			for (const auto& [off, len]: *ranges) {
				if (!merged.empty() && merged.back().first + merged.back().second == off) {
					merged.back().second += len;
				} else {
					merged.emplace_back(off, len);
				}
			}
			*ranges = std::move(merged);
			return take();
		}
		ranges->clear();
		return false;
	}

	uint64_t best      = 0;
	uint64_t best_size = UINT64_MAX;
	bool     best_in   = false; // fits inside one block
	uint64_t total     = 0;
	for (const auto& [start, available]: m_automatic_free) {
		total += available;
		if (available < size) {
			continue;
		}
		// Inside one block: at the range's start, or from the next block boundary in it.
		uint64_t   at = start;
		const bool in = (start / kBlock == (start + size - 1) / kBlock) ||
		                ((at = (start / kBlock + 1) * kBlock) + size <= start + available && size <= kBlock);
		if (!in) {
			at = start;
		}
		if ((in && !best_in) || (in == best_in && available < best_size)) {
			best      = at;
			best_size = available;
			best_in   = in;
		}
	}
	if (best_size != UINT64_MAX) {
		ranges->emplace_back(best, size);
		return take();
	}
	if (total < size) {
		return false;
	}
	for (const auto& [start, available]: m_automatic_free) {
		const auto length = std::min(size, available);
		ranges->emplace_back(start, length);
		size -= length;
		if (size == 0) {
			return take();
		}
	}
	ranges->clear();
	return false;
}

void PhysicalMemory::CollectDemotableAutomaticBlocks(uint64_t block_size,
                                                     bool (*is_resident)(uint64_t),
                                                     uint64_t now_ms, uint64_t cooldown_ms,
                                                     size_t keep_spare, size_t max_demote,
                                                     std::vector<uint64_t>* out_blocks) {
	out_blocks->clear();
	if (block_size == 0 || is_resident == nullptr || max_demote == 0) {
		return;
	}
	const uint64_t stamp = now_ms == 0 ? 1u : now_ms;
	const size_t   count = static_cast<size_t>((Size() + block_size - 1) / block_size);
	if (m_empty_block_size != block_size || m_empty_block_since_ms.size() != count) {
		m_empty_block_size = block_size;
		m_empty_block_since_ms.assign(count, 0);
	}
	std::vector<uint64_t> empty_resident;
	for (const auto& [start, available]: m_automatic_free) {
		const uint64_t end           = start + available;
		const uint64_t first_aligned = ((start + block_size - 1) / block_size) * block_size;
		for (uint64_t off = first_aligned; off + block_size <= end; off += block_size) {
			const uint64_t b = off / block_size;
			if (b < count && is_resident(b)) {
				empty_resident.push_back(b);
			}
		}
	}
	// Reset cooldown stamps for any block no longer wholly free & resident; initialize newly empty ones.
	size_t er_idx = 0;
	for (size_t b = 0; b < count; ++b) {
		if (er_idx < empty_resident.size() && empty_resident[er_idx] == b) {
			if (m_empty_block_since_ms[b] == 0) {
				m_empty_block_since_ms[b] = stamp;
			}
			++er_idx;
		} else if (m_empty_block_since_ms[b] != 0) {
			m_empty_block_since_ms[b] = 0;
		}
	}
	if (empty_resident.size() <= keep_spare) {
		return;
	}
	// Demote from the highest block index downward, keeping the lowest `keep_spare` blocks warm.
	for (size_t i = empty_resident.size(); i-- > keep_spare && out_blocks->size() < max_demote;) {
		const uint64_t b     = empty_resident[i];
		const uint64_t since = m_empty_block_since_ms[b];
		if (since != 0 && stamp >= since && stamp - since >= cooldown_ms) {
			out_blocks->push_back(b);
			m_empty_block_since_ms[b] = 0;
		}
	}
}

void PhysicalMemory::RestoreAutomatic(const PhysicalRanges& ranges) {
	for (const auto& [start, size]: ranges) {
		AddAutomaticFree(start, size);
	}
}

void PhysicalMemory::ReclaimAutomatic(uint64_t start, uint64_t size) {
	const auto end   = start + size;
	auto       owner = m_physical.upper_bound(start);
	if (owner != m_physical.begin()) {
		--owner;
	}
	bool automatic = false;
	for (; owner != m_physical.end() && owner->first < end; ++owner) {
		const auto& block = owner->second;
		if (block.kind != AllocationKind::Automatic || block.start_addr + block.size <= start) {
			continue;
		}
		const auto first = std::max(start, block.start_addr);
		const auto last  = std::min(end, block.start_addr + block.size);
		AddAutomaticFree(first, last - first);
		automatic = true;
	}
	if (automatic) {
		// What a mapping still covers stays out of the pool.
		auto segment = m_mapped_refs.upper_bound(start);
		--segment; // the first key is 0
		for (; segment != m_mapped_refs.end() && segment->first < end; ++segment) {
			const auto next  = std::next(segment);
			const auto first = std::max(start, segment->first);
			const auto last  = std::min(end, next != m_mapped_refs.end() ? next->first : end);
			if (segment->second != 0 && first < last) {
				RemoveAutomaticFree(first, last - first);
			}
		}
	}
}

// The segment of m_mapped_refs that begins at `phys_addr`, splitting the one containing it.
std::map<uint64_t, uint32_t>::iterator PhysicalMemory::SplitMappedRefs(uint64_t phys_addr) {
	auto next = m_mapped_refs.upper_bound(phys_addr);
	auto prev = std::prev(next); // the first key is 0
	if (prev->first == phys_addr) {
		return prev;
	}
	return m_mapped_refs.emplace_hint(next, phys_addr, prev->second);
}

void PhysicalMemory::AddMappedRefs(uint64_t phys_addr, uint64_t size, int delta) {
	if (size == 0) {
		return;
	}
	const auto end   = phys_addr + size;
	auto       first = SplitMappedRefs(phys_addr);
	const auto last  = SplitMappedRefs(end);
	for (auto it = first; it != last; ++it) {
		EXIT_IF(delta < 0 && it->second < static_cast<uint32_t>(-delta));
		it->second = static_cast<uint32_t>(static_cast<int64_t>(it->second) + delta);
	}
	// Neighbours with the same count merge, so the map stays as small as the distinct coverage.
	if (last != m_mapped_refs.end() && std::prev(last)->second == last->second) {
		m_mapped_refs.erase(last);
	}
	if (first != m_mapped_refs.begin() && std::prev(first)->second == first->second) {
		m_mapped_refs.erase(first);
	}
}

bool PhysicalMemory::Release(uint64_t start, size_t len) {
	auto next = m_physical.upper_bound(start);
	if (next == m_physical.begin()) {
		return false;
	}
	auto       it    = std::prev(next);
	const auto block = it->second;
	if (len == 0 || block.kind == AllocationKind::Pooled || start < block.start_addr ||
	    start >= block.start_addr + block.size || len > block.start_addr + block.size - start) {
		return false;
	}

	if (block.kind == AllocationKind::Automatic) {
		RemoveAutomaticFree(start, len);
		ClearEmptyBlockMarks(start, len);
	}
	if (block.start_addr < start) {
		it->second.size = start - block.start_addr;
	} else {
		m_physical.erase(it);
	}
	if (start + len < block.start_addr + block.size) {
		auto right       = block;
		right.start_addr = start + len;
		right.size       = block.start_addr + block.size - right.start_addr;
		m_physical.emplace(right.start_addr, right);
	}
	AddFreeRange(m_free, start, len);
	return true;
}

bool PhysicalMemory::Map(uint64_t vaddr, uint64_t phys_addr, size_t len) {
	if (vaddr == 0 || len == 0 || UINT64_MAX - vaddr < len || !CanMapDirect(phys_addr, len)) {
		return false;
	}
	auto next = m_mappings.lower_bound(vaddr);
	if ((next != m_mappings.end() && next->first < vaddr + len) ||
	    (next != m_mappings.begin() &&
	     std::prev(next)->first + std::prev(next)->second.size > vaddr)) {
		return false;
	}

	m_mappings.emplace_hint(next, vaddr, Mapping {phys_addr, len});
	AddMappedRefs(phys_addr, len, 1);
	RemoveAutomaticFree(phys_addr, len);
	ClearEmptyBlockMarks(phys_addr, len);
	return true;
}

bool PhysicalMemory::CanMapDirect(uint64_t phys_addr, size_t len) {
	return GetAllocatedSpan(phys_addr, len, false, nullptr);
}

bool PhysicalMemory::ReleasePoolExpansion(uint64_t phys_addr, size_t len) {
	const auto        it = m_physical.find(phys_addr);
	if (it == m_physical.end() || it->second.kind != AllocationKind::Pooled ||
	    it->second.size != len) {
		return false;
	}
	m_physical.erase(it);
	AddFreeRange(m_free, phys_addr, len);
	return true;
}

bool PhysicalMemory::GetAllocatedSpan(uint64_t phys_addr, size_t len, bool skip_gaps,
                                      std::vector<AllocatedBlock>* blocks) {
	if (blocks != nullptr) {
		blocks->clear();
	}
	if (len == 0 || UINT64_MAX - phys_addr < len) {
		return false;
	}

	const auto        end     = phys_addr + len;
	auto              current = phys_addr;
	auto              block   = m_physical.upper_bound(phys_addr);
	if (block != m_physical.begin()) {
		--block;
	}
	for (; block != m_physical.end() && block->second.start_addr < end; ++block) {
		const auto block_end = block->second.start_addr + block->second.size;
		if (block_end <= current) {
			continue;
		}
		if (block->second.kind == AllocationKind::Pooled ||
		    (!skip_gaps && current < block->second.start_addr)) {
			return false;
		}
		auto part       = block->second;
		part.start_addr = std::max(current, part.start_addr);
		current         = std::min(end, block_end);
		part.size       = current - part.start_addr;
		if (blocks != nullptr) {
			blocks->push_back(part);
		}
	}
	return skip_gaps || current == end;
}

// Return the first mapping beginning at or after vaddr, splitting a containing interval.
std::map<uint64_t, PhysicalMemory::Mapping>::iterator PhysicalMemory::SplitMapping(uint64_t vaddr) {
	auto next = m_mappings.lower_bound(vaddr);
	if (next != m_mappings.end() && next->first == vaddr) {
		return next;
	}
	if (next != m_mappings.begin()) {
		auto       previous = std::prev(next);
		const auto offset   = vaddr - previous->first;
		if (offset < previous->second.size) {
			const Mapping right {previous->second.start_addr + offset,
			                     previous->second.size - offset};
			next                  = m_mappings.emplace_hint(next, vaddr, right);
			previous->second.size = offset;
		}
	}
	return next;
}

bool PhysicalMemory::Unmap(uint64_t vaddr, uint64_t size) {
	if (size == 0 || UINT64_MAX - vaddr < size) {
		return false;
	}
	const auto end   = vaddr + size;
	auto       first = m_mappings.upper_bound(vaddr);
	if (first != m_mappings.begin()) {
		--first;
	}
	// Validate the complete span before changing any ownership records.
	auto current = vaddr;
	for (auto it = first; current < end; ++it) {
		if (it == m_mappings.end() || it->first > current ||
		    current >= it->first + it->second.size) {
			return false;
		}
		current = std::min(end, it->first + it->second.size);
	}
	const auto last = SplitMapping(end);
	first           = SplitMapping(vaddr);
	while (first != last) {
		const auto removed = first->second;
		first              = m_mappings.erase(first);
		AddMappedRefs(removed.start_addr, removed.size, -1);
		ReclaimAutomatic(removed.start_addr, removed.size);
	}
	return true;
}

bool PhysicalMemory::Find(uint64_t phys_addr, AllocatedBlock* out) {
	EXIT_IF(out == nullptr);

	auto following = m_physical.upper_bound(phys_addr);
	if (following != m_physical.begin()) {
		const auto& block = std::prev(following)->second;
		if (phys_addr < block.start_addr + block.size) {
			*out = block;
			return true;
		}
	}

	return false;
}

std::vector<VirtualRanges::Range> PhysicalMemory::FindMappings(uint64_t phys_addr, size_t len) {
	std::vector<VirtualRanges::Range> mappings;
	std::vector<VirtualRanges::Range> parts;
	for (const auto& [vaddr, mapping]: m_mappings) {
		if (!VirtualRangesOverlap(phys_addr, len, mapping.start_addr, mapping.size)) {
			continue;
		}
		const auto overlap_start = std::max(phys_addr, mapping.start_addr);
		const auto overlap_end   = std::min(phys_addr + len, mapping.start_addr + mapping.size);
		EXIT_IF(!g_virtual_ranges->QuerySpan(vaddr + overlap_start - mapping.start_addr,
		                                     overlap_end - overlap_start, &parts));
		for (const auto& part: parts) {
			EXIT_IF(part.type != VirtualRangeType::Direct);
			mappings.push_back(part);
		}
	}
	return mappings;
}

std::vector<FlexibleMemory::Mapping> FlexibleMemory::PrepareMap(uint64_t vaddr, size_t len) {
	std::vector<Mapping> blocks;
	auto                 current   = vaddr;
	auto                 remaining = static_cast<uint64_t>(len);
	for (const auto& [backing_offset, free_size]: m_free) {
		if (remaining == 0) break;
		const auto chunk  = std::min(remaining, free_size);
		const auto reused = backing_offset < m_backing_high_water
		                        ? std::min(chunk, m_backing_high_water - backing_offset)
		                        : 0;
		EXIT_IF(reused != 0 && !g_guest_address_space->ZeroBacking(backing_offset, reused));
		m_backing_high_water = std::max(m_backing_high_water, backing_offset + chunk);
		blocks.push_back({current, chunk, backing_offset});
		current += chunk;
		remaining -= chunk;
	}
	// The caller checked the budget, and free backing always covers it.
	EXIT_IF(remaining != 0);
	return blocks;
}

void FlexibleMemory::Map(const std::vector<Mapping>& blocks, VirtualMemory::Mode mode) {
	for (const auto& block: blocks) {
		// The caller validated the target; failing here is an emulator fault.
		EXIT_IF(!g_guest_address_space->MapBacking(block.vaddr, block.size, block.backing_offset,
		                                           mode));
		RemoveFreeRange(m_free, block.backing_offset, block.size);
		EXIT_IF(!m_mappings.emplace(block.vaddr, block).second);
		m_allocated_total += block.size;
	}
}

bool FlexibleMemory::Unmap(uint64_t vaddr, uint64_t size) {
	if (size == 0 || UINT64_MAX - vaddr < size) return false;

	const auto end   = vaddr + size;
	auto       first = m_mappings.upper_bound(vaddr);
	if (first == m_mappings.begin()) return false;
	--first;
	auto current = vaddr;
	for (auto it = first; it != m_mappings.end() && current < end; ++it) {
		const auto& block = it->second;
		if (block.vaddr > current || current >= block.vaddr + block.size) return false;
		current = std::min(end, block.vaddr + block.size);
	}
	if (current != end || !g_guest_address_space->UnmapBacking(vaddr, size)) return false;

	for (auto it = first; it != m_mappings.end() && it->first < end;) {
		const auto block     = it->second;
		const auto block_end = block.vaddr + block.size;
		const auto cut_start = std::max(vaddr, block.vaddr);
		const auto cut_end   = std::min(end, block_end);
		it                   = m_mappings.erase(it);
		AddFreeRange(m_free, block.backing_offset + cut_start - block.vaddr, cut_end - cut_start);
		if (block.vaddr < cut_start) {
			m_mappings.emplace(
			    block.vaddr, Mapping {block.vaddr, cut_start - block.vaddr, block.backing_offset});
		}
		if (cut_end < block_end) {
			m_mappings.emplace(cut_end, Mapping {cut_end, block_end - cut_end,
			                                     block.backing_offset + cut_end - block.vaddr});
		}
	}
	EXIT_IF(size > m_allocated_total);
	m_allocated_total -= size;
	return true;
}

uint64_t FlexibleMemory::Available() {
	return (Size() >= m_allocated_total ? Size() - m_allocated_total : 0);
}

void FlexibleMemory::Charge(uint64_t size) {
	m_allocated_total += size;
}

void FlexibleMemory::Release(uint64_t size) {
	EXIT_IF(size > m_allocated_total);
	m_allocated_total -= size;
}

void PooledMemory::Expand(uint64_t phys_addr, uint64_t size) {
	AddFreeRange(m_free, phys_addr, size);
}

bool PooledMemory::ReleaseExpansion(uint64_t phys_addr, uint64_t size) {
	auto next = m_free.upper_bound(phys_addr);
	if (next == m_free.begin()) return false;
	const auto range = std::prev(next);
	if (!GuestFreeRangeContains(range->first, range->second, phys_addr, size)) return false;
	RemoveFreeRange(m_free, phys_addr, size);
	return true;
}

bool PooledMemory::Allocate(uint64_t vaddr, uint64_t size, std::vector<Mapping>* mappings) {
	EXIT_IF(mappings == nullptr);
	mappings->clear();
	if (vaddr == 0 || size == 0 || UINT64_MAX - vaddr < size) return false;

	auto current   = vaddr;
	auto remaining = size;
	for (const auto& [start, free_size]: m_free) {
		if (remaining == 0) break;
		const auto part_size = std::min(free_size, remaining);
		mappings->push_back({current, part_size, start});
		current += part_size;
		remaining -= part_size;
	}
	if (remaining != 0) {
		mappings->clear();
		return false;
	}
	for (const auto& mapping: *mappings) {
		RemoveFreeRange(m_free, mapping.phys_addr, mapping.size);
		EXIT_IF(!m_mappings.emplace(mapping.vaddr, mapping).second);
	}
	return true;
}

bool PooledMemory::Release(uint64_t vaddr, uint64_t size) {
	if (vaddr == 0 || size == 0 || UINT64_MAX - vaddr < size) return false;

	const auto end   = vaddr + size;
	auto       first = m_mappings.upper_bound(vaddr);
	if (first == m_mappings.begin()) return false;
	--first;
	auto current = vaddr;
	for (auto it = first; it != m_mappings.end() && current < end; ++it) {
		const auto& mapping = it->second;
		if (mapping.vaddr > current || current >= mapping.vaddr + mapping.size) return false;
		current = std::min(end, mapping.vaddr + mapping.size);
	}
	if (current != end) return false;

	for (auto it = first; it != m_mappings.end() && it->first < end;) {
		const auto mapping     = it->second;
		const auto mapping_end = mapping.vaddr + mapping.size;
		const auto cut_start   = std::max(vaddr, mapping.vaddr);
		const auto cut_end     = std::min(end, mapping_end);
		it                     = m_mappings.erase(it);
		AddFreeRange(m_free, mapping.phys_addr + cut_start - mapping.vaddr, cut_end - cut_start);
		if (mapping.vaddr < vaddr) {
			m_mappings.emplace(mapping.vaddr,
			                   Mapping {mapping.vaddr, vaddr - mapping.vaddr, mapping.phys_addr});
		}
		if (end < mapping_end) {
			m_mappings.emplace(
			    end, Mapping {end, mapping_end - end, mapping.phys_addr + end - mapping.vaddr});
		}
	}
	return true;
}

uint64_t PooledMemory::Available() {
	uint64_t available = 0;
	for (const auto& [_, size]: m_free)
		available += size;
	return available;
}

// The ABI entry points and batch operations hold g_memory_operation_mutex.
static bool IsReservedSpan(uint64_t start, uint64_t size) {
	std::vector<VirtualRanges::Range> ranges;
	return g_virtual_ranges->QuerySpan(start, size, &ranges) &&
	       std::all_of(ranges.begin(), ranges.end(),
	                   [](const auto& range) { return range.type == VirtualRangeType::Reserved; });
}

static int MapFlexibleMemory(void** addr_in_out, size_t len, int prot, int flags,
                             const char* name) {
	EXIT_NOT_IMPLEMENTED(addr_in_out == nullptr);

	constexpr size_t   PAGE_SIZE                = 0x4000;
	constexpr size_t   MAXIMUM_NAME_SIZE        = 32;
	constexpr uint64_t DEFAULT_PS5_BASE         = 0x200000000;
	constexpr uint32_t GUEST_MAP_FIXED          = 0x10;
	constexpr uint32_t GUEST_MAP_NO_OVERWRITE   = 0x80;
	constexpr uint32_t GUEST_MAP_DMEM_COMPAT    = 0x400;
	constexpr uint32_t GUEST_MAP_UNKNOWN_8000   = 0x8000;
	constexpr uint32_t GUEST_MAP_NO_COALESCE    = 0x400000;
	constexpr uint32_t GUEST_MAP_ALIGNMENT_MASK = 0xff000000;
	constexpr uint32_t SUPPORTED_MAP_BITS       = GUEST_MAP_FIXED | GUEST_MAP_NO_OVERWRITE |
	                                              GUEST_MAP_DMEM_COMPAT | GUEST_MAP_UNKNOWN_8000 |
	                                              GUEST_MAP_NO_COALESCE | GUEST_MAP_ALIGNMENT_MASK;

	if (len == 0 || (len & (PAGE_SIZE - 1)) != 0) {
		return KERNEL_ERROR_EINVAL;
	}
	if (len > g_flexible_memory->Available()) {
		return KERNEL_ERROR_ENOMEM;
	}

	if (name == nullptr) {
		return KERNEL_ERROR_EFAULT;
	}

	if (std::strlen(name) >= MAXIMUM_NAME_SIZE) {
		return KERNEL_ERROR_ENAMETOOLONG;
	}

	const auto map_flags       = static_cast<uint32_t>(flags);
	const auto alignment_shift = (map_flags & GUEST_MAP_ALIGNMENT_MASK) >> 24u;
	if ((map_flags & ~SUPPORTED_MAP_BITS) != 0 ||
	    (alignment_shift != 0 && (alignment_shift < 14 || alignment_shift > 31))) {
		LOGF_COLOR(Log::Color::Red, "\t unsupported flags = 0x%08" PRIx32 "\n", map_flags);
		return KERNEL_ERROR_EINVAL;
	}
	const uint64_t map_alignment =
	    alignment_shift != 0 ? uint64_t {1} << alignment_shift : PAGE_SIZE;

	VirtualMemory::Mode mode     = VirtualMemory::Mode::NoAccess;

	if (!DecodeMemoryProtection(prot, &mode)) {
		EXIT("unknown prot: %d\n", prot);
	}

	auto     in_addr         = reinterpret_cast<uint64_t>(*addr_in_out);
	uint64_t out_addr        = 0;
	bool     reserved_target = false;

	if ((flags & GUEST_MAP_FIXED) != 0) {
		if (in_addr == 0 || (in_addr & (PAGE_SIZE - 1)) != 0 ||
		    (in_addr & (map_alignment - 1u)) != 0) {
			return KERNEL_ERROR_EINVAL;
		}
		if ((flags & GUEST_MAP_NO_OVERWRITE) != 0 && g_virtual_ranges->HasOverlap(in_addr, len)) {
			return KERNEL_ERROR_ENOMEM;
		}
		if (!IsReservedSpan(in_addr, len)) {
			const int result = ReplaceFixedRangeWithReserved(in_addr, len);
			if (result != OK) {
				return result;
			}
		}
		UnmapGpuRange(in_addr, len);
		reserved_target = true;
		out_addr        = in_addr;
	} else {
		const auto search_addr = (in_addr != 0 ? in_addr : DEFAULT_PS5_BASE);
		out_addr               = FindGuestFreeRange(search_addr, len, map_alignment);
		if (out_addr != 0) {
			UnmapGpuRange(out_addr, len);
		}
	}

	*addr_in_out = reinterpret_cast<void*>(out_addr);

	if (out_addr == 0) {
		return KERNEL_ERROR_ENOMEM;
	}

	const auto blocks = g_flexible_memory->PrepareMap(out_addr, len);
	char       range_name[KERNEL_MAXIMUM_NAME_LENGTH];
	CopyVirtualRangeName(range_name, name);
	{
		std::lock_guard state(g_memory_state_mutex);
		g_flexible_memory->Map(blocks, mode);
		const bool published =
		    reserved_target
		        ? g_virtual_ranges->ReplaceSpan(out_addr, len, VirtualRangeType::Reserved, 0, prot,
		                                        0, VirtualRangeType::Flexible, range_name,
		                                        (map_flags & GUEST_MAP_NO_COALESCE) != 0)
		        : g_virtual_ranges->Add(out_addr, len, 0, prot, 0, VirtualRangeType::Flexible,
		                                range_name, (map_flags & GUEST_MAP_NO_COALESCE) != 0);
		EXIT_IF(!published);
	}

	LOGF("\t in_addr  = 0x%016" PRIx64 "\n"
	     "\t out_addr = 0x%016" PRIx64 "\n"
	     "\t size     = %" PRIu64 "\n"
	     "\t mode     = %s\n"
	     "\t flags    = 0x%08" PRIx32 "\n"
	     "\t name     = %s\n",
	     in_addr, out_addr, len, magic_enum::enum_name(mode), static_cast<uint32_t>(flags), name);

	MapGpuRange(out_addr, len);

	if (g_alloc_callback != nullptr) {
		g_alloc_callback(out_addr, len);
	}

	return OK;
}

int32_t KYTY_SYSV_ABI KernelMapNamedFlexibleMemory(void** addr_in_out, size_t len, int prot,
                                                   int flags, const char* name) {
	PRINT_NAME();
	std::lock_guard<std::recursive_mutex> memory_operation_lock(g_memory_operation_mutex);
	return MapFlexibleMemory(addr_in_out, len, prot, flags, name);
}

int KYTY_SYSV_ABI KernelMapFlexibleMemory(void** addr_in_out, size_t len, int prot, int flags) {
	PRINT_NAME();
	std::lock_guard<std::recursive_mutex> memory_operation_lock(g_memory_operation_mutex);
	return MapFlexibleMemory(addr_in_out, len, prot, flags, "");
}

int KYTY_SYSV_ABI KernelSetPrtAperture(int index, void* addr, size_t len) {
	PRINT_NAME();

	std::lock_guard<std::recursive_mutex> memory_operation_lock(g_memory_operation_mutex);

	const auto address = reinterpret_cast<uint64_t>(addr);

	LOGF("\t index = %d\n"
	     "\t addr  = 0x%016" PRIx64 "\n"
	     "\t len   = 0x%016" PRIx64 "\n",
	     index, address, static_cast<uint64_t>(len));

	if (index < 0 || index > PRT_APERTURE_MAX_INDEX) {
		return KERNEL_ERROR_EINVAL;
	}

	if (len != 0 && (address == 0 || (address & (PRT_PAGE_SIZE - 1u)) != 0 ||
	                 (len & (PRT_PAGE_SIZE - 1u)) != 0 || address < PRT_APERTURE_START ||
	                 len > PRT_APERTURE_END - address)) {
		return KERNEL_ERROR_EINVAL;
	}

	const auto old = g_prt_apertures[static_cast<size_t>(index)];
	if (old.size != 0) {
		UnmapGpuRange(old.address, old.size);
	}
	{
		std::lock_guard state(g_memory_state_mutex);
		g_prt_apertures[static_cast<size_t>(index)] =
		    len == 0 ? PrtAperture {} : PrtAperture {address, static_cast<uint64_t>(len)};
	}
	if (len != 0) {
		MapGpuRange(address, len);
	}
#if KYTY_GEM_BACKING_SUPPORTED
	// Native backend: the aperture's unmapped pages read zeros and drop writes on the GPU, as on PS5.
	if (auto* gem = GetGemBacking(); gem != nullptr) {
		std::fprintf(stderr, "memory: PRT aperture %d: 0x%llx +0x%llx\n", index, static_cast<unsigned long long>(address),
		             static_cast<unsigned long long>(len));
		gem->SetPrtAperture(index, address, len);
	}
#endif

	LOGF_COLOR(Log::Color::Green, "\t[Ok]\n");

	return OK;
}

int KYTY_SYSV_ABI KernelGetPrtAperture(int index, void** addr, size_t* len) {
	PRINT_NAME();

	LOGF("\t index = %d\n"
	     "\t addr  = %p\n"
	     "\t len   = %p\n",
	     index, static_cast<void*>(addr), static_cast<void*>(len));

	if (index < 0 || index > PRT_APERTURE_MAX_INDEX) {
		return KERNEL_ERROR_EINVAL;
	}

	if (addr == nullptr || len == nullptr) {
		return KERNEL_ERROR_EFAULT;
	}

	std::shared_lock state(g_memory_state_mutex);
	const auto       aperture = g_prt_apertures[static_cast<size_t>(index)];
	state.unlock();

	*addr = reinterpret_cast<void*>(aperture.address);
	*len  = static_cast<size_t>(aperture.size);

	LOGF_COLOR(Log::Color::Green,
	           "\t *addr = 0x%016" PRIx64 "\n"
	           "\t *len  = 0x%016" PRIx64 "\n"
	           "\t[Ok]\n",
	           aperture.address, aperture.size);

	return OK;
}

// Names change in whole 16 KiB pages, like protections.
static int RenameVirtualRange(uint64_t vaddr, uint64_t len, const char* name) {
	constexpr uint64_t page_size   = 0x4000;
	const auto         start       = vaddr & ~(page_size - 1);
	const auto         page_offset = vaddr - start;
	if (len > UINT64_MAX - (page_size - 1) - page_offset) {
		return KERNEL_ERROR_EINVAL;
	}
	if (len != 0) {
		char range_name[KERNEL_MAXIMUM_NAME_LENGTH];
		CopyVirtualRangeName(range_name, name);
		std::lock_guard state(g_memory_state_mutex);
		g_virtual_ranges->Rename(start, (page_offset + len + page_size - 1) & ~(page_size - 1),
		                         range_name);
	}
	return OK;
}

int KYTY_SYSV_ABI KernelSetVirtualRangeName(const void* addr, uint64_t len, const char* name) {
	PRINT_NAME();

	std::lock_guard<std::recursive_mutex> memory_operation_lock(g_memory_operation_mutex);

	auto vaddr = reinterpret_cast<uint64_t>(addr);

	LOGF("\t addr = 0x%016" PRIx64 "\n"
	     "\t len  = 0x%016" PRIx64 "\n"
	     "\t name = %s\n",
	     vaddr, len, name != nullptr ? name : "(null)");

	if (name == nullptr) {
		return KERNEL_ERROR_EFAULT;
	}

	if (std::strlen(name) >= KERNEL_MAXIMUM_NAME_LENGTH) {
		return KERNEL_ERROR_ENAMETOOLONG;
	}

	return RenameVirtualRange(vaddr, len, name);
}

int KYTY_SYSV_ABI KernelClearVirtualRangeName(const void* addr, uint64_t len) {
	PRINT_NAME();

	std::lock_guard<std::recursive_mutex> memory_operation_lock(g_memory_operation_mutex);

	auto vaddr = reinterpret_cast<uint64_t>(addr);

	LOGF("\t addr = 0x%016" PRIx64 "\n"
	     "\t len  = 0x%016" PRIx64 "\n",
	     vaddr, len);

	return RenameVirtualRange(vaddr, len, "");
}

// The caller validated the span, unmapped it from the GPU and holds the state lock exclusively;
// failing here is an emulator fault.
static void UnmapMemoryOwner(const VirtualRanges::Range& range, bool keep_pool_reserved = false) {
	const auto vaddr    = range.start;
	const auto len      = range.size;
	bool       unmapped = false;
	switch (range.type) {
		case VirtualRangeType::Reserved:
		case VirtualRangeType::PoolReserved:
			unmapped = g_guest_address_space->ContainsFree(vaddr, len);
			break;
		case VirtualRangeType::Direct:
			unmapped = g_guest_address_space->UnmapBacking(vaddr, len) &&
			           g_physical_memory->Unmap(vaddr, len);
			break;
		case VirtualRangeType::Flexible: unmapped = g_flexible_memory->Unmap(vaddr, len); break;
		case VirtualRangeType::Pooled:
			unmapped = g_guest_address_space->UnmapBacking(vaddr, len) &&
			           g_pooled_memory->Release(vaddr, len);
			break;
		case VirtualRangeType::Stack:
		case VirtualRangeType::Code:
		case VirtualRangeType::Runtime:
			unmapped = ReleaseRuntimeMemory(vaddr, len, nullptr);
			break;
	}
	if (!unmapped) {
		EXIT("failed to unmap guest memory: addr=0x%016" PRIx64 " size=0x%016" PRIx64 "\n", vaddr,
		     len);
	}

	g_virtual_ranges->Remove(vaddr, len);
	if (range.type == VirtualRangeType::Code || range.type == VirtualRangeType::Runtime) {
		return;
	}
	if (keep_pool_reserved) {
		EXIT_IF(!g_virtual_ranges->Add(vaddr, len, 0, 0, 0, VirtualRangeType::PoolReserved,
		                               range.name));
	}
	if (range.type == VirtualRangeType::Pooled) {
		MemoryPoolSubtractCommitted(len);
	}
}

// Runs after the state change that released the ranges' owners.
static void FreeCallbacks(const std::vector<VirtualRanges::Range>& ranges) {
	if (g_free_callback == nullptr) {
		return;
	}
	for (const auto& range: ranges) {
		if (IsCommittedRangeType(range.type) && range.type != VirtualRangeType::Code &&
		    range.type != VirtualRangeType::Runtime) {
			g_free_callback(range.start, range.size);
		}
	}
}

// Reserved fragments and holes hold nothing the GPU can cache, so each run of adjacent committed
// fragments is unmapped from the GPU with one call.
static void UnmapGpuRanges(const std::vector<VirtualRanges::Range>& ranges) {
	for (size_t i = 0; i < ranges.size(); i++) {
		if (IsReservedRangeType(ranges[i].type)) continue;
		const auto start = ranges[i].start;
		auto       end   = start + ranges[i].size;
		while (i + 1 < ranges.size() && ranges[i + 1].start == end &&
		       !IsReservedRangeType(ranges[i + 1].type)) {
			end += ranges[++i].size;
		}
		UnmapGpuRange(start, end - start);
	}
}

// Demotes unused whole AMM GEM blocks after a cooldown to prevent monotonic GTT growth.
// Caller holds g_memory_operation_mutex (and must NOT hold g_memory_state_mutex).
static void MaybeDemoteUnusedAutomaticBlocks(bool urgent = false) {
#if KYTY_GEM_BACKING_SUPPORTED
	static const bool enabled = [] {
		const char* v = std::getenv("KYTY_AMM_DEMOTE");
		return v == nullptr || v[0] != '0';
	}();
	if (!enabled || g_physical_memory == nullptr) {
		return;
	}
	auto* gem = GetGemBacking();
	if (gem == nullptr) {
		return;
	}
	static uint64_t last_check_ms = 0;
	const uint64_t  now_ms        = AmmNowMs();
	if (!urgent && last_check_ms != 0 && now_ms >= last_check_ms && now_ms - last_check_ms < 500) {
		return;
	}
	last_check_ms = now_ms;

	static const uint64_t default_cooldown_ms = [] {
		const char* v = std::getenv("KYTY_AMM_DEMOTE_COOLDOWN_MS");
		if (v != nullptr && v[0] != '\0') {
			return static_cast<uint64_t>(std::strtoull(v, nullptr, 0));
		}
		return uint64_t {3000};
	}();
	static const size_t default_keep_spare = [] {
		const char* v = std::getenv("KYTY_AMM_DEMOTE_KEEP_BLOCKS");
		if (v != nullptr && v[0] != '\0') {
			return static_cast<size_t>(std::strtoull(v, nullptr, 0));
		}
		return size_t {4};
	}();

	const uint64_t avail_bytes = ReadHostMemAvailableBytesCached();
	uint64_t       cooldown_ms = default_cooldown_ms;
	size_t         keep_spare  = default_keep_spare;
	size_t         max_demote  = 4;
	if (urgent || avail_bytes < (uint64_t {2048} << 20u)) {
		cooldown_ms = std::min<uint64_t>(cooldown_ms, 500);
		keep_spare  = 0;
		max_demote  = 16;
	} else if (avail_bytes < (uint64_t {3072} << 20u)) {
		cooldown_ms = std::min<uint64_t>(cooldown_ms, 1500);
		keep_spare  = std::min<size_t>(keep_spare, 1);
		max_demote  = 8;
	}

	std::vector<uint64_t> demote_blocks;
	{
		std::lock_guard state(g_memory_state_mutex);
		g_physical_memory->CollectDemotableAutomaticBlocks(
		    Libs::Graphics::NativeGpu::GemBacking::BlockSize(),
		    [](uint64_t idx) {
			    auto* g = GetGemBacking();
			    return g != nullptr && g->IsBlockResident(idx);
		    },
		    now_ms, cooldown_ms, keep_spare, max_demote, &demote_blocks);
	}
	for (const uint64_t block_idx: demote_blocks) {
		(void)gem->DemoteBlockIfUnused(block_idx);
	}
#else
	(void)urgent;
#endif
}

// Unmaps the ranges from the GPU, releases their owners and applies the caller's commit in one
// state change, then runs the free callbacks.
template <typename Commit>
static void UnmapMemoryOwners(const std::vector<VirtualRanges::Range>& ranges, Commit&& commit) {
	UnmapGpuRanges(ranges);
	bool any_direct = false;
	{
		std::lock_guard state(g_memory_state_mutex);
		for (const auto& range: ranges) {
			if (range.type == VirtualRangeType::Direct) {
				any_direct = true;
			}
			UnmapMemoryOwner(range);
		}
		commit();
	}
	FreeCallbacks(ranges);
	if (any_direct) {
		MaybeDemoteUnusedAutomaticBlocks(false);
	}
}

// The ABI entry point and batch operations hold g_memory_operation_mutex.
static int UnmapMemory(uint64_t vaddr, size_t len) {
	LOGF("\t start = 0x%016" PRIx64 "\n"
	     "\t len   = 0x%016" PRIx64 "\n",
	     vaddr, len);

	constexpr uint64_t page_size = 0x4000;
	if (len == 0 || (vaddr & (page_size - 1)) != 0 || len > UINT64_MAX - vaddr - (page_size - 1)) {
		return KERNEL_ERROR_EINVAL;
	}
	len = (len + page_size - 1) & ~(page_size - 1);
	std::vector<VirtualRanges::Range> ranges;
	if (!g_virtual_ranges->QuerySpan(vaddr, len, &ranges)) {
		return KERNEL_ERROR_EACCES;
	}
	UnmapMemoryOwners(ranges, [] {});
	return OK;
}

int KYTY_SYSV_ABI KernelMunmap(uint64_t vaddr, size_t len) {
	PRINT_NAME();
	std::lock_guard<std::recursive_mutex> memory_operation_lock(g_memory_operation_mutex);
	return UnmapMemory(vaddr, len);
}

static bool IsAmmMemoryRange(uint64_t vaddr, size_t size) {
	constexpr uint64_t page_size = 0x4000;
	return size != 0 && ((vaddr | size) & (page_size - 1)) == 0 &&
	       vaddr >= kExtendedMemoryBase && vaddr < kExtendedMemoryBase + kExtendedMemorySize &&
	       size <= kExtendedMemoryBase + kExtendedMemorySize - vaddr;
}

int UnmapAmmMemory(uint64_t vaddr, size_t size) {
	std::lock_guard<std::recursive_mutex> memory_operation_lock(g_memory_operation_mutex);
	if (!IsAmmMemoryRange(vaddr, size)) return KERNEL_ERROR_EINVAL;

	// AMM unmap accepts holes, including a completely unmapped range.
	std::vector<VirtualRanges::Range> ranges;
	g_virtual_ranges->QueryFragments(vaddr, size, &ranges);
	UnmapMemoryOwners(ranges, [] {});
	return OK;
}

size_t KYTY_SYSV_ABI KernelGetDirectMemorySize() {
	PRINT_NAME();

	return PhysicalMemory::Size();
}

int KYTY_SYSV_ABI KernelAvailableDirectMemorySize(int64_t search_start, int64_t search_end,
                                                  size_t alignment, int64_t* phys_addr_out,
                                                  size_t* size_out) {
	PRINT_NAME();

	LOGF("\t search_start = 0x%016" PRIx64 "\n"
	     "\t search_end   = 0x%016" PRIx64 "\n"
	     "\t alignment    = 0x%016" PRIx64 "\n",
	     search_start, search_end, static_cast<uint64_t>(alignment));

	if (phys_addr_out == nullptr || size_out == nullptr) {
		return KERNEL_ERROR_EINVAL;
	}

	*phys_addr_out = 0;
	*size_out      = 0;

	if (search_start < 0 || search_end < 0) {
		return KERNEL_ERROR_EINVAL;
	}

	if (search_end <= search_start) {
		LOGF_COLOR(Log::Color::Red, "\t[Fail]\n");
		return KERNEL_ERROR_ENOMEM;
	}

	uint64_t         phys_addr = 0;
	uint64_t         size      = 0;
	std::shared_lock state(g_memory_state_mutex);
	const bool       available = g_physical_memory->Available(static_cast<uint64_t>(search_start),
	                                                          static_cast<uint64_t>(search_end),
	                                                          alignment, &phys_addr, &size);
	state.unlock();
	if (!available) {
		LOGF_COLOR(Log::Color::Red, "\t[Fail]\n");
		return KERNEL_ERROR_ENOMEM;
	}

	*phys_addr_out = static_cast<int64_t>(phys_addr);
	*size_out      = static_cast<size_t>(size);

	LOGF_COLOR(Log::Color::Green,
	           "\t phys_addr = 0x%016" PRIx64 "\n"
	           "\t size      = 0x%016" PRIx64 "\n"
	           "\t[Ok]\n",
	           phys_addr, size);

	return OK;
}

int KYTY_SYSV_ABI KernelGetPageTableStats(int* cpu_total, int* cpu_available, int* gpu_total,
                                          int* gpu_available) {
	PRINT_NAME();

	if (cpu_total == nullptr || cpu_available == nullptr || gpu_total == nullptr ||
	    gpu_available == nullptr) {
		return KERNEL_ERROR_EFAULT;
	}

	std::shared_lock state(g_memory_state_mutex);
	const auto       cpu_used = g_virtual_ranges->CountPageTableEntries(false);
	const auto       gpu_used = g_virtual_ranges->CountPageTableEntries(true);
	state.unlock();

	const auto cpu_tables = g_cpu_table_memory / MAPPING_TABLE_SIZE;
	const auto gpu_tables = g_gpu_table_memory / MAPPING_TABLE_SIZE;
	*cpu_total            = static_cast<int>(cpu_tables);
	*gpu_total            = static_cast<int>(gpu_tables);
	*cpu_available        = static_cast<int>(cpu_tables - std::min(cpu_used, cpu_tables));
	*gpu_available        = static_cast<int>(gpu_tables - std::min(gpu_used, gpu_tables));

	LOGF_COLOR(Log::Color::Green,
	           "\t cpu_total     = %d\n"
	           "\t cpu_available = %d\n"
	           "\t gpu_total     = %d\n"
	           "\t gpu_available = %d\n"
	           "\t[Ok]\n",
	           *cpu_total, *cpu_available, *gpu_total, *gpu_available);

	return OK;
}

int KYTY_SYSV_ABI KernelDirectMemoryQuery(int64_t offset, int flags, void* info, size_t info_size) {
	PRINT_NAME();

	LOGF("\t offset    = 0x%016" PRIx64 "\n"
	     "\t flags     = 0x%08" PRIx32 "\n"
	     "\t info_size = 0x%016" PRIx64 "\n",
	     offset, flags, info_size);

	struct QueryInfo {
		int64_t start;
		int64_t end;
		int     memory_type;
	};

	if (offset < 0 || (flags != 0 && flags != 1) || info_size != sizeof(QueryInfo) ||
	    info == nullptr) {
		return KERNEL_ERROR_EINVAL;
	}

	auto* query_info = static_cast<QueryInfo*>(info);

	PhysicalMemory::AllocatedBlock block {};
	std::shared_lock               state(g_memory_state_mutex);
	const auto&                    blocks  = g_physical_memory->GetPhysicalBlocks();
	auto                           current = blocks.upper_bound(static_cast<uint64_t>(offset));
	if (current != blocks.begin()) {
		auto previous = std::prev(current);
		if (static_cast<uint64_t>(offset) < previous->second.start_addr + previous->second.size) {
			current = previous;
		}
	}
	// current contains offset unless it is the first block past it.
	const bool found = current != blocks.end() &&
	                   (flags != 0 || static_cast<uint64_t>(offset) >= current->second.start_addr);
	if (found) {
		block        = current->second;
		uint64_t end = block.start_addr + block.size;
		for (auto following = std::next(current);
		     following != blocks.end() && following->second.start_addr == end &&
		     following->second.memory_type == block.memory_type;
		     ++following) {
			end += following->second.size;
		}
		block.size = end - block.start_addr;
	}
	state.unlock();
	if (!found) {
		if (flags == 1 && static_cast<uint64_t>(offset) < PhysicalMemory::Size()) {
			query_info->start       = static_cast<int64_t>(PhysicalMemory::Size());
			query_info->end         = static_cast<int64_t>(PhysicalMemory::Size());
			query_info->memory_type = 0;
			LOGF_COLOR(Log::Color::Green, "\t terminal    = true\n\t[Ok]\n");
			return OK;
		}

		LOGF_COLOR(Log::Color::Red, "\t[Fail]\n");
		return KERNEL_ERROR_EACCES;
	}

	query_info->start       = static_cast<int64_t>(block.start_addr);
	query_info->end         = static_cast<int64_t>(block.start_addr + block.size);
	query_info->memory_type = block.memory_type;

	LOGF_COLOR(Log::Color::Green,
	           "\t start       = %016" PRIx64 "\n"
	           "\t end         = %016" PRIx64 "\n"
	           "\t memory_type = %d\n"
	           "\t[Ok]\n",
	           query_info->start, query_info->end, query_info->memory_type);

	return OK;
}

// KYTY_LOG_DIRECT_MEMORY=1: every direct-memory allocation and release with the running total, to
// size what a title really takes (the native backend gives each allocation its own GPU memory).
static void LogDirectMemory(const char* what, uint64_t addr, uint64_t len, int memory_type, int64_t delta) {
	static std::atomic<int64_t> total {0};
	const int64_t now = total.fetch_add(delta) + delta;
	if (DirectMemoryLogged()) {
		std::fprintf(stderr, "direct memory: %s 0x%llx +0x%llx (%llu MiB, type %d), %lld MiB allocated\n", what,
		             static_cast<unsigned long long>(addr), static_cast<unsigned long long>(len),
		             static_cast<unsigned long long>(len >> 20u), memory_type, static_cast<long long>(now >> 20));
	}
}

#if KYTY_GEM_BACKING_SUPPORTED
// Allocation-time residency (GemBacking::ResidencyAtAlloc) for direct memory [addr, addr + len).
static void PromoteDirectMemory(Libs::Graphics::NativeGpu::GemBacking* gem, uint64_t addr, uint64_t len) {
	if (!gem->PromoteBackingAtAlloc(addr, len) && gem->AllocFailed()) {
		static std::atomic<bool> told {false};
		if (!told.exchange(true)) {
			Libs::Dialog::SystemDialog::HostNotice(
			    "Not enough memory",
			    "The game's memory could not be reserved: expect stutter and lower performance.\n"
			    "Close other apps and launch the game without --keep-steam.");
		}
	}
}

// The memory of the automatic pool (AMM) gets its pages when AMM maps them (MapAutomaticMemory), not when the pool is
// given: the pool is a budget the title hands to AMM, much of it never mapped, and which pages back it is not
// observable. KYTY_AMM_POOL_EAGER=1 makes the whole pool resident at once, as other direct memory.
static bool AutomaticPoolEager() {
	static const bool on = [] {
		const char* v = std::getenv("KYTY_AMM_POOL_EAGER");
		return v != nullptr && v[0] == '1';
	}();
	return on;
}
#endif

int AllocateDirectMemory(int64_t search_start, int64_t search_end, size_t len, size_t alignment,
                         int memory_type, int64_t* phys_addr_out, bool automatic) {

	std::lock_guard<std::recursive_mutex> memory_operation_lock(g_memory_operation_mutex);

	LOGF("\t search_start = 0x%016" PRIx64 "\n"
	     "\t search_end   = 0x%016" PRIx64 "\n"
	     "\t len          = 0x%016" PRIx64 "\n"
	     "\t alignment    = 0x%016" PRIx64 "\n"
	     "\t memory_type  = %d\n",
	     search_start, search_end, len, alignment, memory_type);

	constexpr uint64_t PAGE_SIZE = 0x4000;
	if (search_start < 0 || search_end <= search_start || len == 0 ||
	    (len & (PAGE_SIZE - 1u)) != 0 || (alignment != 0 && (alignment & (PAGE_SIZE - 1u)) != 0) ||
	    phys_addr_out == nullptr) {
		return KERNEL_ERROR_EINVAL;
	}

	uint64_t addr = 0;
	const auto kind = automatic ? PhysicalMemory::AllocationKind::Automatic
	                            : PhysicalMemory::AllocationKind::Direct;
	std::unique_lock state(g_memory_state_mutex);
	const bool allocated = g_physical_memory->Alloc(search_start, search_end, len, alignment, &addr,
	                                                memory_type, kind);
	state.unlock();
	if (!allocated) {
		LOGF_COLOR(Log::Color::Red, "\t[Fail]\n");
		return KERNEL_ERROR_EAGAIN;
	}

	*phys_addr_out = static_cast<int64_t>(addr);
	LogDirectMemory(automatic ? "automatic" : "allocate", addr, len, memory_type, static_cast<int64_t>(len));
#if KYTY_GEM_BACKING_SUPPORTED
	if (auto* gem = GetGemBacking(); gem != nullptr) {
		gem->SetMemoryType(addr, len, memory_type);
		// PS5 residency: direct memory is the GPU's from its allocation (KYTY_NATIVE_GPU_RESIDENCY=alloc).
		if (Libs::Graphics::NativeGpu::GemBacking::ResidencyAtAlloc() && (!automatic || AutomaticPoolEager())) {
			PromoteDirectMemory(gem, addr, len);
		}
	}
#endif

	LOGF_COLOR(Log::Color::Green, "\tphys_addr    = %016" PRIx64 "\n\t[Ok]\n", addr);

	return OK;
}

int KYTY_SYSV_ABI KernelAllocateDirectMemory(int64_t search_start, int64_t search_end, size_t len,
                                             size_t alignment, int memory_type,
                                             int64_t* phys_addr_out) {
	PRINT_NAME();
	return AllocateDirectMemory(search_start, search_end, len, alignment, memory_type,
	                            phys_addr_out);
}

int KYTY_SYSV_ABI KernelAllocateMainDirectMemory(size_t len, size_t alignment, int memory_type,
                                                 int64_t* phys_addr_out) {
	PRINT_NAME();

	std::lock_guard<std::recursive_mutex> memory_operation_lock(g_memory_operation_mutex);

	LOGF("\t len          = 0x%016" PRIx64 "\n"
	     "\t alignment    = 0x%016" PRIx64 "\n"
	     "\t memory_type  = %d\n",
	     len, alignment, memory_type);

	return KernelAllocateDirectMemory(0, static_cast<int64_t>(PhysicalMemory::Size()), len,
	                                  alignment, memory_type, phys_addr_out);
}

static int ReleaseDirectMemoryInternal(int64_t start, size_t len, bool skip_gaps) {
	std::lock_guard<std::recursive_mutex> memory_operation_lock(g_memory_operation_mutex);

	PhysicalMemory::AllocatedBlock allocation {};
	if (g_physical_memory->Find(static_cast<uint64_t>(start), &allocation) &&
	    allocation.start_addr == static_cast<uint64_t>(start) && allocation.size == len &&
	    allocation.kind == PhysicalMemory::AllocationKind::Pooled) {
		std::lock_guard state(g_memory_state_mutex);
		if (!g_pooled_memory->ReleaseExpansion(static_cast<uint64_t>(start), len)) {
			return KERNEL_ERROR_EACCES;
		}
		if (!g_physical_memory->ReleasePoolExpansion(static_cast<uint64_t>(start), len)) {
			EXIT("failed to release physical pool expansion\n");
		}
		return OK;
	}

	std::vector<PhysicalMemory::AllocatedBlock> allocated_span;
	if (!g_physical_memory->GetAllocatedSpan(static_cast<uint64_t>(start), len, skip_gaps,
	                                         &allocated_span)) {
		return KERNEL_ERROR_EACCES;
	}

	// Validation precedes the first unmap; failing after it is an emulator fault.
	UnmapMemoryOwners(g_physical_memory->FindMappings(start, len), [&] {
		for (const auto& block: allocated_span) {
			EXIT_IF(!g_physical_memory->Release(block.start_addr, block.size));
		}
	});
	for (const auto& block: allocated_span) {
		LogDirectMemory("release", block.start_addr, block.size, block.memory_type, -static_cast<int64_t>(block.size));
	}
	return OK;
}

static int ValidateDirectReleaseRange(int64_t start, size_t len) {
	constexpr uint64_t PAGE_SIZE = 0x4000;
	return start < 0 || (static_cast<uint64_t>(start) & (PAGE_SIZE - 1u)) != 0 ||
	               (len & (PAGE_SIZE - 1u)) != 0
	           ? KERNEL_ERROR_EINVAL
	           : OK;
}

int KYTY_SYSV_ABI KernelReleaseDirectMemory(int64_t start, size_t len) {
	PRINT_NAME();

	LOGF("\t start = 0x%016" PRIx64 "\n"
	     "\t len   = 0x%016" PRIx64 "\n",
	     start, len);

	const int validation = ValidateDirectReleaseRange(start, len);
	if (validation != OK) {
		return validation;
	}
	if (len != 0) {
		// An unchecked release frees the allocated parts and skips the unallocated ones.
		(void)ReleaseDirectMemoryInternal(start, len, true);
	}
	return OK;
}

int KYTY_SYSV_ABI KernelCheckedReleaseDirectMemory(int64_t start, size_t len) {
	PRINT_NAME();

	LOGF("\t start = 0x%016" PRIx64 "\n"
	     "\t len   = 0x%016" PRIx64 "\n",
	     start, len);

	const int validation = ValidateDirectReleaseRange(start, len);
	if (validation != OK || len == 0) {
		return validation;
	}

	const int result = ReleaseDirectMemoryInternal(start, len, false);
	return result == KERNEL_ERROR_EACCES ? KERNEL_ERROR_ENOENT : result;
}

// The ABI entry points and batch operations hold g_memory_operation_mutex.
static int MapDirectMemory(void** addr, size_t len, int prot, int flags,
                           int64_t direct_memory_start, size_t alignment, const char* name,
                           int type = -1) {
	if (addr == nullptr) {
		return KERNEL_ERROR_EFAULT;
	}
	constexpr uint64_t PAGE_SIZE              = 0x4000;
	constexpr int      GUEST_MAP_FIXED        = 0x10;
	constexpr int      GUEST_MAP_NO_OVERWRITE = 0x80;

	if (len == 0 || (len & (PAGE_SIZE - 1u)) != 0 || direct_memory_start < 0 ||
	    (static_cast<uint64_t>(direct_memory_start) & (PAGE_SIZE - 1u)) != 0 ||
	    (alignment != 0 && (alignment & (alignment - 1u)) != 0 &&
	     (alignment & (PAGE_SIZE - 1u)) != 0)) {
		return KERNEL_ERROR_EINVAL;
	}
	if ((prot & PROT_CPU_EXEC) != 0) {
		return KERNEL_ERROR_EACCES;
	}

	bool fixed        = ((flags & GUEST_MAP_FIXED) != 0);
	bool no_overwrite = ((flags & GUEST_MAP_NO_OVERWRITE) != 0);

	VirtualMemory::Mode mode     = VirtualMemory::Mode::NoAccess;

	if (!DecodeMemoryProtection(prot, &mode)) {
		return KERNEL_ERROR_EINVAL;
	}
	if (!g_physical_memory->CanMapDirect(static_cast<uint64_t>(direct_memory_start), len)) {
		return KERNEL_ERROR_ENOMEM;
	}

	auto                              in_addr        = reinterpret_cast<uint64_t>(*addr);
	uint64_t                          target         = 0;
	bool                              replace_target = false;
	auto                              replaced_type  = VirtualRangeType::Reserved;
	auto                              shared_failure = GuestBackingStore::FailureReason::None;
	std::vector<VirtualRanges::Range> replaced;
#if KYTY_GEM_BACKING_SUPPORTED
	// PS5 residency: the blocks of a mapping with GPU access become resident before its view is bound, so the GPU
	// mapping goes straight onto their buffers (GemBacking::PromoteBackingAtMap).
	if (auto* gem = GetGemBacking(); gem != nullptr && Libs::Graphics::NativeGpu::GemBacking::ResidencyAtMap() &&
	                                 (prot & (PROT_GPU_READ | PROT_GPU_WRITE)) != 0) {
		gem->PromoteBackingAtMap(static_cast<uint64_t>(direct_memory_start), len);
	}
#endif
	if (fixed) {
		if (in_addr == 0 || (in_addr & (PAGE_SIZE - 1u)) != 0 ||
		    (alignment != 0 && in_addr % alignment != 0)) {
			return KERNEL_ERROR_EINVAL;
		}
		if (no_overwrite && g_virtual_ranges->HasOverlap(in_addr, len)) {
			return KERNEL_ERROR_ENOMEM;
		}

#if KYTY_PLATFORM == KYTY_PLATFORM_LINUX
		// Keep the old views accessible until mmap atomically replaces them. In particular, do not
		// publish a temporary reserved/PROT_NONE range between two direct views.
		if (g_virtual_ranges->QuerySpan(in_addr, len, &replaced) &&
		    std::all_of(replaced.begin(), replaced.end(),
		                [](const auto& range) { return range.type == VirtualRangeType::Direct; })) {
			replaced_type = VirtualRangeType::Direct;
		} else
#endif
		{
			if (!IsReservedSpan(in_addr, len)) {
				const int result = ReplaceFixedRangeWithReserved(in_addr, len);
				if (result != OK) {
					return result;
				}
			}
		}
		target         = in_addr;
		replace_target = true;
	} else {
		constexpr size_t DEFAULT_ALIGNMENT = 0x4000;
		alignment                          = (alignment != 0 ? alignment : DEFAULT_ALIGNMENT);
		replace_target                     = in_addr != 0 && IsReservedSpan(in_addr, len);
		target = replace_target ? in_addr : FindGuestFreeRange(in_addr, len, alignment);
	}

	PhysicalMemory::AllocatedBlock mapped_block {};
	g_physical_memory->Find(direct_memory_start, &mapped_block);
	const int memory_type = type == -1 ? mapped_block.memory_type : type;
#if KYTY_GEM_BACKING_SUPPORTED
	// A map with a type re-types the direct memory it maps, as the PS5 keeps the type with the memory: its GPU
	// mapping takes that type's MTYPE (one without a type keeps what the memory has).
	if (type != -1) {
		if (auto* gem = GetGemBacking(); gem != nullptr) {
			gem->SetMemoryType(static_cast<uint64_t>(direct_memory_start), len, memory_type);
		}
	}
#endif
	if (memory_type != mapped_block.memory_type) {
		if (DirectMemoryLogged()) {
			std::fprintf(stderr, "direct memory: map 0x%llx +0x%llx dmem 0x%llx as type %d, allocated as %d\n",
			             static_cast<unsigned long long>(reinterpret_cast<uint64_t>(*addr)), static_cast<unsigned long long>(len),
			             static_cast<unsigned long long>(direct_memory_start), memory_type, mapped_block.memory_type);
		}
	}
	char      range_name[KERNEL_MAXIMUM_NAME_LENGTH];
	CopyVirtualRangeName(range_name, name);
	uint64_t out_addr = 0;
	if (target != 0) {
		UnmapGpuRange(target, len);
		std::lock_guard state(g_memory_state_mutex);
		if (replaced_type == VirtualRangeType::Direct) {
			for (const auto& old: replaced) {
				EXIT_IF(!g_physical_memory->Unmap(old.start, old.size));
			}
		}
		// Direct mappings must remain views of the single backing object. Anonymous fallbacks
		// break aliasing and lose direct-memory contents when a range is unmapped and mapped again.
		if (g_guest_address_space->MapBacking(target, len, direct_memory_start, mode,
		                                      &shared_failure)) {
			out_addr = target;
			// CanMapDirect and the target were validated under the operation lock.
			EXIT_IF(!g_physical_memory->Map(out_addr, direct_memory_start, len));
			const bool published =
			    replace_target
			        ? g_virtual_ranges->ReplaceSpan(out_addr, len, replaced_type,
			                                        direct_memory_start, prot, memory_type,
			                                        VirtualRangeType::Direct, range_name)
			        : g_virtual_ranges->Add(out_addr, len, direct_memory_start, prot, memory_type,
			                                VirtualRangeType::Direct, range_name);
			EXIT_IF(!published);
		}
		// Failing to replace direct views after releasing their physical records is an emulator
		// fault.
		EXIT_IF(out_addr == 0 && replaced_type == VirtualRangeType::Direct);
	}

	*addr = reinterpret_cast<void*>(out_addr);

	LOGF("\t in_addr  = 0x%016" PRIx64 "\n"
	     "\t out_addr = 0x%016" PRIx64 "\n"
	     "\t dmem     = 0x%016" PRIx64 "\n"
	     "\t size     = 0x%016" PRIx64 "\n"
	     "\t mode     = %s\n"
	     "\t flags    = 0x%08" PRIx32 "\n"
	     "\t align    = 0x%016" PRIx64 "\n"
	     "\t reason   = %s\n",
	     in_addr, out_addr, static_cast<uint64_t>(direct_memory_start), len,
	     magic_enum::enum_name(mode), static_cast<uint32_t>(flags), alignment,
	     GuestBackingStore::GetFailureReasonName(shared_failure));

	if (out_addr == 0) {
		return KERNEL_ERROR_ENOMEM;
	}

	MapGpuRange(out_addr, len);

	if (g_alloc_callback != nullptr) {
		g_alloc_callback(out_addr, len);
	}
	// The replaced views stay accessible until here, so their callbacks follow the new one.
	if (g_free_callback != nullptr && replaced_type == VirtualRangeType::Direct) {
		for (const auto& old: replaced) {
			g_free_callback(old.start, old.size);
		}
	}

	LOGF_COLOR(Log::Color::Green, "\t [Ok]\n");

	return OK;
}

int KYTY_SYSV_ABI KernelMapDirectMemory(void** addr, size_t len, int prot, int flags,
                                        int64_t direct_memory_start, size_t alignment) {
	PRINT_NAME();
	std::lock_guard<std::recursive_mutex> memory_operation_lock(g_memory_operation_mutex);
	return MapDirectMemory(addr, len, prot, flags, direct_memory_start, alignment, "");
}

int KYTY_SYSV_ABI KernelMapDirectMemory2(void** addr, size_t len, int type, int prot, int flags,
                                         int64_t direct_memory_start, size_t alignment) {
	PRINT_NAME();
	std::lock_guard<std::recursive_mutex> memory_operation_lock(g_memory_operation_mutex);
	return MapDirectMemory(addr, len, prot, flags, direct_memory_start, alignment, "", type);
}

int MapAutomaticMemory(uint64_t vaddr, size_t size, int type, int prot) {
	std::lock_guard<std::recursive_mutex> memory_operation_lock(g_memory_operation_mutex);
	constexpr uint64_t                    page_size = 0x4000;
	if (!IsAmmMemoryRange(vaddr, size)) return KERNEL_ERROR_EINVAL;

	VirtualMemory::Mode mode = VirtualMemory::Mode::NoAccess;
	if (!DecodeMemoryProtection(prot, &mode)) {
		return KERNEL_ERROR_EINVAL;
	}
	if ((prot & PROT_CPU_EXEC) != 0) {
		return KERNEL_ERROR_EACCES;
	}
	PhysicalMemory::PhysicalRanges ranges;
	{
		std::lock_guard state(g_memory_state_mutex);
		if (!g_physical_memory->ReserveAutomatic(size, &ranges)) {
			return KERNEL_ERROR_EAGAIN;
		}
	}
	const int result = ReplaceFixedRangeWithReserved(vaddr, size);
	if (result != OK) {
		std::lock_guard state(g_memory_state_mutex);
		g_physical_memory->RestoreAutomatic(ranges);
		return result;
	}
	// The pieces map into the validated reservation.
#if KYTY_GEM_BACKING_SUPPORTED
	Libs::Graphics::NativeGpu::GemBacking::DeferVaSync defer_va(GetGemBacking());
#endif
	uint64_t mapped = 0;
	for (const auto& [offset, length]: ranges) {
		void* address = reinterpret_cast<void*>(vaddr + mapped);
#if KYTY_GEM_BACKING_SUPPORTED
		// The pool's pages become resident as AMM first maps them, with the allocation's residency (no map budget).
		if (auto* gem = GetGemBacking(); gem != nullptr && Libs::Graphics::NativeGpu::GemBacking::ResidencyAtAlloc() &&
		                                 !AutomaticPoolEager()) {
			const uint64_t block_size = Libs::Graphics::NativeGpu::GemBacking::BlockSize();
			bool           needs_promote = false;
			for (uint64_t b = offset / block_size; b <= (offset + length - 1) / block_size; ++b) {
				if (!gem->IsBlockResident(b)) {
					needs_promote = true;
					break;
				}
			}
			if (needs_promote) {
				MaybeDemoteUnusedAutomaticBlocks(ReadHostMemAvailableBytesCached() < (uint64_t {2048} << 20u));
			}
			PromoteDirectMemory(gem, offset, length);
		}
#endif
		EXIT_IF(MapDirectMemory(&address, length, prot, 0x10, static_cast<int64_t>(offset),
		                        page_size, "", type) != OK);
		mapped += length;
	}
	return OK;
}

int KYTY_SYSV_ABI KernelMapNamedDirectMemory(void** addr, size_t len, int prot, int flags,
                                             int64_t direct_memory_start, size_t alignment,
                                             const char* name) {
	PRINT_NAME();

	std::lock_guard<std::recursive_mutex> memory_operation_lock(g_memory_operation_mutex);

	LOGF("\t name = %s\n", name != nullptr ? name : "(null)");

	if (name == nullptr) {
		return KERNEL_ERROR_EFAULT;
	}

	if (std::strlen(name) >= KERNEL_MAXIMUM_NAME_LENGTH) {
		return KERNEL_ERROR_ENAMETOOLONG;
	}

	return MapDirectMemory(addr, len, prot, flags, direct_memory_start, alignment, name);
}

int KYTY_SYSV_ABI KernelIsAddressSanitizerEnabled() {
	PRINT_NAME();

	return 0;
}

int KYTY_SYSV_ABI KernelQueryMemoryProtection(void* addr, void** start, void** end, int* prot) {
	PRINT_NAME();

	EXIT_NOT_IMPLEMENTED(addr == nullptr);

	VirtualRanges::Range range {};
	{
		std::shared_lock state(g_memory_state_mutex);
		if (!g_virtual_ranges->Query(reinterpret_cast<uint64_t>(addr), 0, &range)) {
			return KERNEL_ERROR_EACCES;
		}
	}

	if (start != nullptr) {
		*start = reinterpret_cast<void*>(range.start);
	}
	if (end != nullptr) {
		*end = reinterpret_cast<void*>(range.start + range.size);
	}
	if (prot != nullptr) {
		*prot = range.protection;
	}

	return OK;
}

// Validation precedes the first unmap; failing after it is an emulator fault.
static int ReplaceFixedRangeWithReserved(uint64_t start, uint64_t size) {
	std::vector<VirtualRanges::Range> ranges;
	g_virtual_ranges->QueryFragments(start, size, &ranges);
	if (!g_guest_address_space->Owns(start, size) ||
	    std::any_of(ranges.begin(), ranges.end(),
	                [](const auto& range) { return range.type == VirtualRangeType::Pooled; })) {
		return KERNEL_ERROR_EINVAL;
	}
	UnmapMemoryOwners(ranges, [&] {
		EXIT_IF(!g_virtual_ranges->Add(start, size, 0, 0, 0, VirtualRangeType::Reserved, "anon"));
	});
	return OK;
}

int KYTY_SYSV_ABI KernelReserveVirtualRange(void** addr, size_t len, int flags, size_t alignment) {
	PRINT_NAME();

	std::lock_guard<std::recursive_mutex> memory_operation_lock(g_memory_operation_mutex);

	const auto in_addr = (addr != nullptr ? reinterpret_cast<uint64_t>(*addr) : 0);

	LOGF("\t in_addr   = 0x%016" PRIx64 "\n"
	     "\t len       = 0x%016" PRIx64 "\n"
	     "\t flags     = 0x%08" PRIx32 "\n"
	     "\t alignment = 0x%016" PRIx64 "\n",
	     in_addr, len, flags, alignment);

	constexpr size_t PAGE_SIZE              = 0x4000;
	constexpr int    GUEST_MAP_FIXED        = 0x10;
	constexpr int    GUEST_MAP_NO_OVERWRITE = 0x80;

	if (addr == nullptr || len == 0 || (len & (PAGE_SIZE - 1)) != 0) {
		return KERNEL_ERROR_EINVAL;
	}
	if (alignment != 0 && (alignment & (alignment - 1)) != 0 &&
	    (alignment & (PAGE_SIZE - 1)) != 0) {
		return KERNEL_ERROR_EINVAL;
	}

	uint64_t out_addr            = 0;
	bool     range_already_added = false;
	if ((flags & GUEST_MAP_FIXED) != 0) {
		if (in_addr == 0 || (in_addr & (PAGE_SIZE - 1)) != 0) {
			return KERNEL_ERROR_EINVAL;
		}
		if ((flags & GUEST_MAP_NO_OVERWRITE) != 0 && g_virtual_ranges->HasOverlap(in_addr, len)) {
			return KERNEL_ERROR_ENOMEM;
		}
		const int result = ReplaceFixedRangeWithReserved(in_addr, len);
		if (result != OK) {
			return result;
		}
		out_addr            = in_addr;
		range_already_added = true;
	} else {
		alignment = (alignment != 0 ? alignment : PAGE_SIZE);
		out_addr  = FindGuestFreeRange(in_addr, len, alignment);
		if (out_addr != 0) {
			UnmapGpuRange(out_addr, len);
		}
	}

	if (out_addr == 0) {
		return KERNEL_ERROR_ENOMEM;
	}

	if (!range_already_added) {
		std::lock_guard state(g_memory_state_mutex);
		if (!g_virtual_ranges->Add(out_addr, len, 0, 0, 0, VirtualRangeType::Reserved, "anon")) {
			return KERNEL_ERROR_EBUSY;
		}
	}

	*addr = reinterpret_cast<void*>(out_addr);

	LOGF("\t out_addr  = 0x%016" PRIx64 "\n", out_addr);

	return OK;
}

#if defined(KYTY_VIRTUAL_MEMORY_ALLOCATION_TESTS)
void TestSetGpuRangeCallback(void (*callback)(bool, uint64_t, size_t)) {
	g_test_gpu_range = callback;
}

void TestBeforeNextBackingMap(callback_func_t callback) {
	g_test_before_backing_map = callback;
}

void TestSetBackingReadCallback(callback_func_t callback) {
	g_test_backing_read = callback;
}

bool TestPlaceholderRangeIsFree(uint64_t vaddr, uint64_t size) {
	std::shared_lock state(g_memory_state_mutex);
	return g_guest_address_space->ContainsFree(vaddr, size);
}

bool TestGuestAddressRangeIsOwned(uint64_t vaddr, uint64_t size) {
	return g_guest_address_space->Owns(vaddr, size);
}

bool TestGuestBackingOutsideAddressSpace() {
	return !g_guest_address_space->OverlapsOwned(g_guest_address_space->GetBackingBase(),
	                                             g_guest_address_space->GetBackingSize());
}

uint64_t TestGuestFreeRangeVisits() {
	return g_test_free_range_visits.load(std::memory_order_relaxed);
}

uint64_t TestDirectMappingCount() {
	std::lock_guard lock(g_memory_operation_mutex);
	return g_physical_memory->GetMappings().size();
}

uint64_t TestFlexibleMappingCount() {
	std::lock_guard lock(g_memory_operation_mutex);
	return g_flexible_memory->GetMappings().size();
}

uint64_t TestFlexibleBackingHighWater() {
	std::lock_guard lock(g_memory_operation_mutex);
	return g_flexible_memory->TestBackingHighWater();
}

uint64_t TestBackingBytesZeroed() {
	std::lock_guard lock(g_memory_operation_mutex);
	return g_test_backing_bytes_zeroed;
}

uint64_t TestGuestBackingSize() {
	return g_guest_address_space->GetBackingSize();
}

#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
bool TestWindowsBackingViewModes() {
	constexpr uint64_t size = 0x10000;
	GuestBackingStore backing(size);
	void* placeholder = VirtualAlloc2(GetCurrentProcess(), nullptr, size,
	                                  MEM_RESERVE | MEM_RESERVE_PLACEHOLDER, PAGE_NOACCESS,
	                                  nullptr, 0);
	if (placeholder == nullptr) {
		return false;
	}
	const auto address = reinterpret_cast<uint64_t>(placeholder);
	bool valid = true;
	for (auto [mode, protection]: std::array {
	         std::pair {VirtualMemory::Mode::NoAccess, DWORD {PAGE_NOACCESS}},
	         std::pair {VirtualMemory::Mode::Read, DWORD {PAGE_READONLY}},
	         std::pair {VirtualMemory::Mode::ReadWrite, DWORD {PAGE_READWRITE}},
	         std::pair {VirtualMemory::Mode::ExecuteReadWrite, DWORD {PAGE_EXECUTE_READWRITE}}}) {
		if (!backing.MapFixed(address, size, 0, mode)) {
			valid = false;
			break;
		}
		MEMORY_BASIC_INFORMATION info {};
		// A no-access view is mapped read-write and then protected.
		const DWORD map_protection =
		    protection == PAGE_NOACCESS ? DWORD {PAGE_READWRITE} : protection;
		valid = VirtualQuery(placeholder, &info, sizeof(info)) != 0 && info.Type == MEM_MAPPED &&
		        info.Protect == protection && info.AllocationProtect == map_protection && valid;
		backing.Unmap(address, size);
	}
	return VirtualFree(placeholder, 0, MEM_RELEASE) != 0 && valid;
}
#endif

bool TestGuestFreeRangeBounds() {
	return GuestFreeRangeContains(0x10000, 0x20000, 0x18000, 0x4000) &&
	       !GuestFreeRangeContains(0x10000, 0x20000, 0x40000, 0x4000);
}

void TestSetAutomaticResidencyHook(uint64_t block_size, bool (*is_resident)(uint64_t)) {
	std::lock_guard lock(g_memory_operation_mutex);
	g_test_automatic_block_size     = block_size;
	g_test_automatic_block_resident = is_resident;
}

void TestCollectDemotableAutomaticBlocks(uint64_t now_ms, uint64_t cooldown_ms, size_t keep_spare,
                                         size_t max_demote, std::vector<uint64_t>* out_blocks) {
	std::lock_guard lock(g_memory_operation_mutex);
	std::lock_guard state(g_memory_state_mutex);
	g_physical_memory->CollectDemotableAutomaticBlocks(AutomaticBlockSize(), IsAutomaticBlockResident,
	                                                   now_ms, cooldown_ms, keep_spare, max_demote,
	                                                   out_blocks);
}
#endif

int KYTY_SYSV_ABI KernelVirtualQuery(const void* addr, int flags, VirtualQueryInfo* info,
                                     uint64_t info_size) {
	PRINT_NAME();

	auto vaddr = reinterpret_cast<uint64_t>(addr);

	LOGF("\t addr      = 0x%016" PRIx64 "\n"
	     "\t flags     = 0x%08" PRIx32 "\n"
	     "\t info_size = 0x%016" PRIx64 "\n",
	     vaddr, flags, info_size);

	if (info == nullptr || info_size != sizeof(VirtualQueryInfo) || (flags != 0 && flags != 1)) {
		return KERNEL_ERROR_EINVAL;
	}

	VirtualRanges::Range candidate {};
	std::shared_lock     state(g_memory_state_mutex);
	if (!g_virtual_ranges->Query(vaddr, flags, &candidate)) {
		return KERNEL_ERROR_EACCES;
	}
	const bool prt = IsInPrtAperture(vaddr);
	state.unlock();

	std::memset(info, 0, sizeof(VirtualQueryInfo));
	info->start        = candidate.start;
	info->end          = candidate.start + candidate.size;
	info->offset       = candidate.offset;
	info->protection   = candidate.protection;
	info->memory_type  = candidate.memory_type;
	info->is_flexible  = (candidate.type == VirtualRangeType::Flexible ? 1 : 0);
	info->is_direct    = (candidate.type == VirtualRangeType::Direct ? 1 : 0);
	info->is_stack     = (candidate.type == VirtualRangeType::Stack ? 1 : 0);
	info->is_pooled    = (IsPooledRangeType(candidate.type) ? 1 : 0);
	info->is_committed = (IsCommittedRangeType(candidate.type) ? 1 : 0);
	info->is_gpu_prt   = prt;
	CopyVirtualRangeName(info->name, candidate.name);

	static std::atomic<uint32_t> log_count {0};
	if (log_count.fetch_add(1) < 64) {
		LOGF("\t start       = 0x%016" PRIx64 "\n"
		     "\t end         = 0x%016" PRIx64 "\n"
		     "\t offset      = 0x%016" PRIx64 "\n"
		     "\t protection  = 0x%08" PRIx32 "\n"
		     "\t memory_type = %d\n"
		     "\t flexible    = %d\n"
		     "\t direct      = %d\n"
		     "\t name        = %s\n",
		     static_cast<uint64_t>(info->start), static_cast<uint64_t>(info->end), info->offset,
		     info->protection, info->memory_type, static_cast<int>(info->is_flexible),
		     static_cast<int>(info->is_direct), info->name);
	}

	return OK;
}

int KYTY_SYSV_ABI KernelIsStack(void* addr, void** start, void** end) {
	PRINT_NAME();

	auto vaddr = reinterpret_cast<uint64_t>(addr);

	LOGF("\t addr = 0x%016" PRIx64 "\n", vaddr);

	VirtualRanges::Range candidate {};
	{
		std::shared_lock state(g_memory_state_mutex);
		if (!g_virtual_ranges->Query(vaddr, 0, &candidate)) {
			return KERNEL_ERROR_EACCES;
		}
	}

	uint64_t stack_start = 0;
	uint64_t stack_end   = 0;
	if (candidate.type == VirtualRangeType::Stack) {
		stack_start = candidate.start;
		stack_end   = candidate.start + candidate.size;
	}

	if (start != nullptr) {
		*start = reinterpret_cast<void*>(stack_start);
	}

	if (end != nullptr) {
		*end = reinterpret_cast<void*>(stack_end);
	}

	LOGF("\t start = 0x%016" PRIx64 "\n"
	     "\t end   = 0x%016" PRIx64 "\n",
	     stack_start, stack_end);

	return OK;
}

int KYTY_SYSV_ABI KernelAvailableFlexibleMemorySize(size_t* size) {
	PRINT_NAME();

	if (size == nullptr) {
		return KERNEL_ERROR_EINVAL;
	}

	std::shared_lock state(g_memory_state_mutex);
	const auto       available = g_flexible_memory->Available();
	state.unlock();
	*size = available;

	LOGF("\t *size = 0x%016" PRIx64 "\n", *size);

	return OK;
}

int KYTY_SYSV_ABI KernelConfiguredFlexibleMemorySize(size_t* size) {
	PRINT_NAME();

	if (size == nullptr) {
		return KERNEL_ERROR_EINVAL;
	}

	*size = FlexibleMemory::Size();

	LOGF("\t *size = 0x%016" PRIx64 "\n", *size);

	return OK;
}

static int ProgramProtection(VirtualMemory::Mode mode) {
	const auto protection = static_cast<int>(mode);
	if ((protection & ~(PROT_CPU_READ | PROT_CPU_WRITE | PROT_CPU_EXEC)) != 0) {
		EXIT("unsupported program-memory protection: 0x%08x\n", protection);
	}
	return protection;
}

static std::vector<VirtualRanges::Range> RequireGuestRuntimeMemory(uint64_t vaddr, uint64_t size) {
	std::vector<VirtualRanges::Range> ranges;
	if (g_virtual_ranges == nullptr || !g_virtual_ranges->QuerySpan(vaddr, size, &ranges) ||
	    std::any_of(ranges.begin(), ranges.end(), [](const auto& range) {
		    return range.type != VirtualRangeType::Code && range.type != VirtualRangeType::Runtime;
	    })) {
		EXIT("guest runtime range is not fully mapped: addr=0x%016" PRIx64 " size=0x%016" PRIx64
		     "\n",
		     vaddr, size);
	}
	return ranges;
}

static uint64_t AllocateGuestRuntimeMemory(uint64_t search_addr, uint64_t size,
                                           VirtualMemory::Mode mode, const char* name,
                                           VirtualRangeType type, bool fixed) {
	std::lock_guard<std::recursive_mutex> memory_operation_lock(g_memory_operation_mutex);

	constexpr uint64_t GuestPageSize = 0x4000;
	if (size == 0 || size > UINT64_MAX - (GuestPageSize - 1u) || name == nullptr ||
	    (fixed && (search_addr == 0 || (search_addr & (GuestPageSize - 1u)) != 0))) {
		return 0;
	}
	const auto mapped_size = (size + GuestPageSize - 1u) & ~(GuestPageSize - 1u);
	const auto vaddr =
	    fixed ? search_addr : FindGuestFreeRange(search_addr, mapped_size, GuestPageSize);
	if (vaddr == 0 || g_virtual_ranges->HasOverlap(vaddr, mapped_size)) {
		return 0;
	}
	UnmapGpuRange(vaddr, mapped_size);
	// Only runtime data: the GPU buffer a block moves into can be mapped for the CPU through its
	// dma-buf only, and dma-buf mappings cannot be executable, so code stays in anonymous memory.
	uint64_t backing_offset = 0;
	if (g_program_backing.On() && type == VirtualRangeType::Runtime && !VirtualMemory::IsExecute(mode)) {
		backing_offset = g_program_backing.Alloc(mapped_size);
		// Freed program memory keeps its old bytes in the backing; committed memory starts zeroed.
		// Never-used backing is still zero, and zeroing it would commit every page of a large
		// sparse reservation. No view maps the piece yet, so the operation lock is enough.
		if (backing_offset != 0 && !g_program_backing.WasFresh(backing_offset) &&
		    !g_guest_address_space->ZeroBacking(backing_offset, mapped_size)) {
			g_program_backing.Free(backing_offset, mapped_size);
			backing_offset = 0;
		}
	}
	{
		std::lock_guard state(g_memory_state_mutex);
		if (backing_offset != 0 && g_guest_address_space->MapBacking(vaddr, mapped_size, backing_offset, mode)) {
			g_program_backing.Record(vaddr, mapped_size, backing_offset);
		} else {
			if (backing_offset != 0) {
				g_program_backing.Free(backing_offset, mapped_size);
			}
			if (!g_guest_address_space->Commit(vaddr, mapped_size, mode)) {
				return 0;
			}
		}
		if (!g_virtual_ranges->Add(vaddr, mapped_size, 0, ProgramProtection(mode), 0, type, name)) {
			EXIT_IF(!ReleaseRuntimeMemory(vaddr, mapped_size, nullptr));
			return 0;
		}
	}
	MapGpuRange(vaddr, mapped_size);
	return vaddr;
}

uint64_t AllocateProgramMemory(uint64_t search_addr, uint64_t size, VirtualMemory::Mode mode,
                               const char* name) {
	return AllocateGuestRuntimeMemory(search_addr, size, mode, name, VirtualRangeType::Code, false);
}

// Moves a committed piece of a module's image into the program backing, keeping its bytes (the loader
// has already copied the segment in). Code stays in committed memory: a block that moves into a GPU
// buffer is mapped for the CPU through its dma-buf, which cannot be executable. False (nothing
// changed) without the backing, when it is full, or for a piece that is not whole guest pages (the
// backing maps those only). The caller holds the operation lock; the state lock is taken here, for
// the remapping alone.
static bool MoveProgramSegmentToBacking(uint64_t vaddr, uint64_t size) {
	constexpr uint64_t GuestPageSize = 0x4000;
	if (!g_program_backing.On() || size == 0 || ((vaddr | size) & (GuestPageSize - 1u)) != 0 ||
	    g_guest_address_space->IsBacked(vaddr, size)) {
		return false;
	}
	const uint64_t offset = g_program_backing.Alloc(size);
	if (offset == 0) {
		return false;
	}
	std::vector<uint8_t> bytes(size);
	std::memcpy(bytes.data(), reinterpret_cast<const void*>(vaddr), size);
#if KYTY_GEM_BACKING_SUPPORTED
	if (auto* gem = GetGemBacking(); gem != nullptr) {
		gem->UnbindExternal(vaddr, size);
	}
#endif
	bool moved = false;
	{
		std::lock_guard state(g_memory_state_mutex);
		if (!g_guest_address_space->ReleaseCommitted(vaddr, size)) {
			g_program_backing.Free(offset, size);
			return false;
		}
		moved = g_guest_address_space->MapBacking(vaddr, size, offset, VirtualMemory::Mode::ReadWrite);
		if (moved) {
			g_program_backing.Record(vaddr, size, offset);
		} else {
			EXIT_IF(!g_guest_address_space->Commit(vaddr, size, VirtualMemory::Mode::ExecuteReadWrite));
			g_program_backing.Free(offset, size);
		}
	}
	std::memcpy(reinterpret_cast<void*>(vaddr), bytes.data(), size);
	if (!moved) {
		return false;
	}
#if KYTY_GEM_BACKING_SUPPORTED
	// Resident at once, as the PS5 kernel writes the GPU page table entries of a module at load: the
	// GPU fetches shaders from here whether or not a command buffer names the address.
	if (auto* gem = GetGemBacking(); gem != nullptr) {
		gem->PromoteGuestRange(vaddr, size);
	}
#endif
	return true;
}

void ChargeFlexibleMemory(uint64_t size) {
	std::lock_guard<std::recursive_mutex> memory_operation_lock(g_memory_operation_mutex);
	std::lock_guard                       state(g_memory_state_mutex);
	g_flexible_memory->Charge(size);
}

void ReleaseFlexibleMemory(uint64_t size) {
	std::lock_guard<std::recursive_mutex> memory_operation_lock(g_memory_operation_mutex);
	std::lock_guard                       state(g_memory_state_mutex);
	g_flexible_memory->Release(size);
}

void SetProgramMemoryProtection(uint64_t vaddr, uint64_t size, VirtualMemory::Mode mode) {
	std::lock_guard<std::recursive_mutex> memory_operation_lock(g_memory_operation_mutex);

	const auto ranges = RequireGuestRuntimeMemory(vaddr, size);
	if (std::any_of(ranges.begin(), ranges.end(),
	                [](const auto& range) { return range.type != VirtualRangeType::Code; })) {
		EXIT("program-memory range is not fully mapped: addr=0x%016" PRIx64 " size=0x%016" PRIx64
		     "\n",
		     vaddr, size);
	}

	const auto host_mode = VirtualMemory::IsExecute(mode) ? VirtualMemory::Mode::ExecuteReadWrite
	                                                      : VirtualMemory::Mode::ReadWrite;
	// The native backend gives a module's data segments (shaders live there) real GPU memory: moved
	// into the backing, they are guest memory like any other instead of a userptr buffer.
	if (!VirtualMemory::IsExecute(mode) && mode != VirtualMemory::Mode::NoAccess) {
		MoveProgramSegmentToBacking(vaddr, size);
	}
	{
		std::lock_guard state(g_memory_state_mutex);
		EXIT_IF(!g_guest_address_space->Protect(vaddr, size, host_mode));
		g_virtual_ranges->Protect(vaddr, size, ProgramProtection(mode));
	}
#if KYTY_GEM_BACKING_SUPPORTED
	NativeGpuRebindGpuRange(vaddr, size);
#endif
}

uint64_t AllocateRuntimeMemory(uint64_t search_addr, uint64_t size, VirtualMemory::Mode mode,
                               const char* name, bool fixed) {
	return AllocateGuestRuntimeMemory(search_addr, size, mode, name, VirtualRangeType::Runtime,
	                                  fixed);
}

uint64_t AllocateGuestStackMemory(uint64_t search_addr, uint64_t size, VirtualMemory::Mode mode,
                                  const char* name) {
	const auto vaddr =
	    AllocateGuestRuntimeMemory(search_addr, size, mode, name, VirtualRangeType::Stack, false);
	if (vaddr != 0 && g_alloc_callback != nullptr) {
		g_alloc_callback(vaddr, size);
	}
	return vaddr;
}

bool ProtectGuestMemory(uint64_t vaddr, uint64_t size, VirtualMemory::Mode mode,
                        VirtualMemory::Mode* old_mode) {
	std::lock_guard<std::recursive_mutex> memory_operation_lock(g_memory_operation_mutex);
	constexpr uint64_t                    GuestPageSize = 0x4000;
	if (vaddr == 0 || size == 0 || size > UINT64_MAX - (vaddr & (GuestPageSize - 1u))) {
		return false;
	}
	const auto aligned_addr = vaddr & ~(GuestPageSize - 1u);
	const auto aligned_size =
	    (size + (vaddr - aligned_addr) + GuestPageSize - 1u) & ~(GuestPageSize - 1u);
	const auto ranges = RequireGuestRuntimeMemory(aligned_addr, aligned_size);
	if (old_mode != nullptr) {
		*old_mode = static_cast<VirtualMemory::Mode>(
		    ranges.front().protection & (PROT_CPU_READ | PROT_CPU_WRITE | PROT_CPU_EXEC));
	}
	{
		std::lock_guard state(g_memory_state_mutex);
		if (!g_guest_address_space->Protect(aligned_addr, aligned_size, mode)) {
			return false;
		}
		g_virtual_ranges->Protect(aligned_addr, aligned_size, ProgramProtection(mode));
	}
#if KYTY_GEM_BACKING_SUPPORTED
	NativeGpuRebindGpuRange(aligned_addr, aligned_size);
#endif
	return true;
}

bool ProtectGuestHostMemory(uint64_t vaddr, uint64_t size, VirtualMemory::Mode mode) {
	return g_guest_address_space->ProtectTransient(vaddr, size, mode);
}

bool FreeGuestMemory(uint64_t vaddr, uint64_t size) {
	std::lock_guard<std::recursive_mutex> memory_operation_lock(g_memory_operation_mutex);

	constexpr uint64_t GuestPageSize = 0x4000;
	if (vaddr == 0 || size == 0 || size > UINT64_MAX - (GuestPageSize - 1u)) {
		return false;
	}
	const auto mapped_size = (size + GuestPageSize - 1u) & ~(GuestPageSize - 1u);
	(void)RequireGuestRuntimeMemory(vaddr, mapped_size);
	UnmapGpuRange(vaddr, mapped_size);
	std::lock_guard state(g_memory_state_mutex);
	return ReleaseRuntimeMemory(vaddr, mapped_size, nullptr) &&
	       g_virtual_ranges->Remove(vaddr, mapped_size);
}

// The ABI entry points and batch operations hold g_memory_operation_mutex.
static int ProtectMemory(const void* addr, size_t len, int prot) {
	auto vaddr = reinterpret_cast<uint64_t>(addr);

	LOGF("\t addr = 0x%016" PRIx64 "\n"
	     "\t len  = 0x%016" PRIx64 "\n"
	     "\t prot = 0x%08" PRIx32 "\n",
	     vaddr, static_cast<uint64_t>(len), static_cast<uint32_t>(prot));

	constexpr uint64_t PAGE_SIZE    = 0x4000;
	auto               aligned_addr = vaddr & ~(PAGE_SIZE - 1);
	const auto         page_offset  = vaddr - aligned_addr;
	if (len > UINT64_MAX - (PAGE_SIZE - 1) - page_offset) {
		return KERNEL_ERROR_EINVAL;
	}
	auto aligned_len = (len + page_offset + PAGE_SIZE - 1) & ~(PAGE_SIZE - 1);

	if (aligned_len == 0) {
		return OK;
	}

	VirtualMemory::Mode mode     = VirtualMemory::Mode::NoAccess;

	if (!DecodeMemoryProtection(prot, &mode) ||
	    !g_guest_address_space->Owns(aligned_addr, aligned_len)) {
		return KERNEL_ERROR_EINVAL;
	}
	// Reserved ranges and holes have nothing to protect.
	std::vector<VirtualRanges::Range> ranges;
	g_virtual_ranges->QueryFragments(aligned_addr, aligned_len, &ranges);
	{
		std::lock_guard state(g_memory_state_mutex);
		for (const auto& range: ranges) {
			if (!IsCommittedRangeType(range.type)) continue;
			if (!g_guest_address_space->Protect(range.start, range.size, mode)) {
				EXIT("host memory-protection update failed: addr=0x%016" PRIx64
				     " size=0x%016" PRIx64 " prot=0x%08x\n",
				     range.start, range.size, prot);
			}
			g_virtual_ranges->Protect(range.start, range.size, prot);
		}
	}
#if KYTY_GEM_BACKING_SUPPORTED
	NativeGpuRebindGpuRange(aligned_addr, aligned_len);
#endif
	return OK;
}

int KYTY_SYSV_ABI KernelMprotect(const void* addr, size_t len, int prot) {
	PRINT_NAME();
	std::lock_guard<std::recursive_mutex> memory_operation_lock(g_memory_operation_mutex);
	return ProtectMemory(addr, len, prot);
}

// The direct memory of [vaddr, vaddr + size) takes `type`: its records and, for the GPU, its bytes (the MTYPE of its
// GPU mapping follows the type). Other committed memory keeps its type.
static void RetypeMemory(uint64_t vaddr, uint64_t size, int type) {
	std::vector<VirtualRanges::Range> ranges;
	{
		std::lock_guard state(g_memory_state_mutex);
		g_virtual_ranges->QueryFragments(vaddr, size, &ranges);
		for (const auto& r: ranges) {
			if (r.type == VirtualRangeType::Direct || r.type == VirtualRangeType::Pooled) {
				g_virtual_ranges->SetMemoryType(r.start, r.size, type);
			}
		}
	}
#if KYTY_GEM_BACKING_SUPPORTED
	if (auto* gem = GetGemBacking(); gem != nullptr) {
		for (const auto& r: ranges) {
			if (r.type == VirtualRangeType::Direct) {
				gem->RetypeView(r.start, r.size, r.offset, type);
			}
		}
	}
#endif
}

int KYTY_SYSV_ABI KernelMtypeprotect(const void* addr, size_t len, int type, int prot) {
	PRINT_NAME();
	std::lock_guard<std::recursive_mutex> memory_operation_lock(g_memory_operation_mutex);
	LOGF("\t type = %d\n", type);
	if (DirectMemoryLogged()) {
		const auto                        vaddr = reinterpret_cast<uint64_t>(addr);
		std::vector<VirtualRanges::Range> ranges;
		g_virtual_ranges->QueryFragments(vaddr & ~uint64_t {0x3fff}, (len + (vaddr & 0x3fffu) + 0x3fffu) & ~size_t {0x3fff}, &ranges);
		std::fprintf(stderr, "direct memory: mtypeprotect 0x%llx +0x%llx type %d prot 0x%x;", static_cast<unsigned long long>(vaddr),
		             static_cast<unsigned long long>(len), type, static_cast<unsigned>(prot));
		for (const auto& r: ranges) {
			PhysicalMemory::AllocatedBlock block {};
			const bool found = r.type == VirtualRangeType::Direct && g_physical_memory->Find(r.offset, &block);
			std::fprintf(stderr, " [0x%llx +0x%llx kind %d dmem 0x%llx type %d alloc %d]", static_cast<unsigned long long>(r.start),
			             static_cast<unsigned long long>(r.size), static_cast<int>(r.type), static_cast<unsigned long long>(r.offset),
			             r.memory_type, found ? block.memory_type : -2);
		}
		std::fprintf(stderr, "\n");
	}
	// The type and protection of direct memory in one call: types 0 to 20, no execute bit, type 10 only readable.
	const auto     vaddr = reinterpret_cast<uint64_t>(addr);
	const uint64_t last  = vaddr + len;
	if (last < vaddr || ((last + 0x3fffu) & ~uint64_t {0x3fff}) < last || static_cast<uint32_t>(type) >= 21u ||
	    (prot & 0xfc08) != 0) {
		return KERNEL_ERROR_EINVAL;
	}
	if (const uint32_t word = (static_cast<uint32_t>(prot) | ((static_cast<uint32_t>(prot) >> 1u) & 0x141u)) & 0xffffu;
	    type == 10 && (word & 0xfeaeu) != 0) {
		return KERNEL_ERROR_EACCES;
	}
	const uint64_t start = vaddr & ~uint64_t {0x3fff};
	const uint64_t end   = (last + 0x3fffu) & ~uint64_t {0x3fff};
	if (start == end) {
		return OK;
	}
	{
		std::vector<VirtualRanges::Range> ranges;
		std::lock_guard                   state(g_memory_state_mutex);
		g_virtual_ranges->QueryFragments(start, end - start, &ranges);
		for (const auto& r: ranges) {
			if (IsCommittedRangeType(r.type) && r.type != VirtualRangeType::Direct && r.type != VirtualRangeType::Pooled) {
				return KERNEL_ERROR_EOPNOTSUPP;
			}
		}
	}
	if (const int result = ProtectMemory(addr, len, prot); result != OK) {
		return result;
	}
	RetypeMemory(start, end - start, type);
	return OK;
}

// A PRT range has addresses but no pages: the GPU reads it as zeros and drops writes to it.
int ReserveAmmMemory(uint64_t vaddr, size_t size) {
	std::lock_guard<std::recursive_mutex> memory_operation_lock(g_memory_operation_mutex);
	if (!IsAmmMemoryRange(vaddr, size)) return KERNEL_ERROR_EINVAL;
	return ReplaceFixedRangeWithReserved(vaddr, size);
}

// The parts of the range without pages get them; the parts with pages keep their contents and
// take the new protection.
int CommitAmmMemory(uint64_t vaddr, size_t size, int type, int prot) {
	std::lock_guard<std::recursive_mutex> memory_operation_lock(g_memory_operation_mutex);
	if (!IsAmmMemoryRange(vaddr, size)) return KERNEL_ERROR_EINVAL;

	std::vector<VirtualRanges::Range> ranges;
	g_virtual_ranges->QueryFragments(vaddr, size, &ranges);
#if KYTY_GEM_BACKING_SUPPORTED
	Libs::Graphics::NativeGpu::GemBacking::DeferVaSync defer_va(GetGemBacking());
#endif
	auto commit = [&](uint64_t start, uint64_t length) {
		return length == 0 ? OK : MapAutomaticMemory(start, length, type, prot);
	};
	uint64_t cursor = vaddr;
	for (const auto& range: ranges) {
		if (!IsCommittedRangeType(range.type)) continue;
		if (int result = commit(cursor, range.start - cursor); result != OK) return result;
		if (int result = ProtectMemory(reinterpret_cast<const void*>(range.start), range.size, prot);
		    result != OK) {
			return result;
		}
		RetypeMemory(range.start, range.size, type);
		cursor = range.start + range.size;
	}
	return commit(cursor, vaddr + size - cursor);
}

int KYTY_SYSV_ABI KernelBatchMap2(KernelBatchMapEntry* entries, int num_entries,
                                  int* num_entries_out, int flags) {
	PRINT_NAME();

	std::lock_guard<std::recursive_mutex> memory_operation_lock(g_memory_operation_mutex);

	LOGF("\t entries         = %p\n"
	     "\t num_entries     = %d\n"
	     "\t num_entries_out = %p\n"
	     "\t flags           = 0x%08" PRIx32 "\n",
	     static_cast<void*>(entries), num_entries, static_cast<void*>(num_entries_out),
	     static_cast<uint32_t>(flags));

	enum MemoryOpTypes {
		MAP_OP_MAP_DIRECT   = 0,
		MAP_OP_UNMAP        = 1,
		MAP_OP_PROTECT      = 2,
		MAP_OP_MAP_FLEXIBLE = 3,
		MAP_OP_TYPE_PROTECT = 4,
	};

	if (entries == nullptr || num_entries < 0) {
		return KERNEL_ERROR_EINVAL;
	}

	int processed = 0;
#if KYTY_GEM_BACKING_SUPPORTED
	Libs::Graphics::NativeGpu::GemBacking::DeferVaSync defer_va(num_entries > 1 ? GetGemBacking() : nullptr);
#endif

	for (int i = 0; i < num_entries; i++, processed++) {
		auto* entry = &entries[i];

		LOGF("\t [%d] start = %p, offset = 0x%016" PRIx64 ", length = 0x%016" PRIx64
		     ", prot = 0x%02" PRIx32 ", type = 0x%02" PRIx32 ", op = %d\n",
		     i, entry->start, entry->offset, entry->length,
		     static_cast<uint32_t>(entry->protection), static_cast<uint32_t>(entry->type),
		     entry->operation);

		if (entry->length == 0 || entry->operation < MAP_OP_MAP_DIRECT ||
		    entry->operation > MAP_OP_TYPE_PROTECT) {
			break;
		}

		int result = OK;
		switch (entry->operation) {
			case MAP_OP_MAP_DIRECT:
				result = MapDirectMemory(&entry->start, entry->length, entry->protection, flags,
				                         static_cast<int64_t>(entry->offset), 0, "anon");
				break;
			case MAP_OP_UNMAP:
				result = UnmapMemory(reinterpret_cast<uint64_t>(entry->start), entry->length);
				break;
			case MAP_OP_PROTECT:
			case MAP_OP_TYPE_PROTECT:
				result = ProtectMemory(entry->start, entry->length, entry->protection);
				break;
			case MAP_OP_MAP_FLEXIBLE:
				result = MapFlexibleMemory(&entry->start, entry->length, entry->protection, flags,
				                           "anon");
				break;
			default: result = KERNEL_ERROR_EINVAL; break;
		}

		if (result != OK) {
			if (num_entries_out != nullptr) {
				*num_entries_out = processed;
			}
			return result;
		}
	}

	if (num_entries_out != nullptr) {
		*num_entries_out = processed;
	}

	return (processed == num_entries ? OK : KERNEL_ERROR_EINVAL);
}

int KYTY_SYSV_ABI KernelBatchMap(KernelBatchMapEntry* entries, int num_entries,
                                 int* num_entries_out) {
	constexpr int GUEST_MAP_FIXED = 0x10;
	return KernelBatchMap2(entries, num_entries, num_entries_out, GUEST_MAP_FIXED);
}

static bool IsAligned(uint64_t value, uint64_t alignment) {
	return alignment == 0 || (value & (alignment - 1u)) == 0;
}

static void MemoryPoolSubtractCommitted(uint64_t len) {
	// Writers are serialized by g_memory_operation_mutex; readers take no lock.
	const auto current = g_memory_pool_committed.load(std::memory_order_relaxed);
	EXIT_IF(len > current);
	g_memory_pool_committed.store(current - len, std::memory_order_relaxed);
}

int KYTY_SYSV_ABI KernelMemoryPoolExpand(int64_t search_start, int64_t search_end, size_t len,
                                         size_t alignment, int64_t* phys_addr_out) {
	PRINT_NAME();

	std::lock_guard<std::recursive_mutex> memory_operation_lock(g_memory_operation_mutex);

	constexpr uint64_t POOL_PAGE_SIZE = 0x10000;
	if (search_start < 0 || search_end <= search_start || len == 0 ||
	    (len & (POOL_PAGE_SIZE - 1u)) != 0 || phys_addr_out == nullptr ||
	    (alignment != 0 &&
	     (!std::has_single_bit(alignment) || (alignment & (POOL_PAGE_SIZE - 1u)) != 0))) {
		return KERNEL_ERROR_EINVAL;
	}
	if (static_cast<uint64_t>(search_end - search_start) < len) {
		return KERNEL_ERROR_ENOMEM;
	}

	const auto effective_alignment = (alignment != 0 ? alignment : POOL_PAGE_SIZE);
	uint64_t   phys_addr           = 0;
	{
		std::lock_guard state(g_memory_state_mutex);
		if (!g_physical_memory->Alloc(static_cast<uint64_t>(search_start),
		                              static_cast<uint64_t>(search_end), len, effective_alignment,
		                              &phys_addr, 0, PhysicalMemory::AllocationKind::Pooled)) {
			return KERNEL_ERROR_ENOMEM;
		}
		g_pooled_memory->Expand(phys_addr, len);
	}
	*phys_addr_out = static_cast<int64_t>(phys_addr);

	LOGF("\t search_start = 0x%016" PRIx64 "\n"
	     "\t search_end   = 0x%016" PRIx64 "\n"
	     "\t len          = 0x%016" PRIx64 "\n"
	     "\t alignment    = 0x%016" PRIx64 "\n"
	     "\t phys_addr    = 0x%016" PRIx64 "\n",
	     search_start, search_end, static_cast<uint64_t>(len), static_cast<uint64_t>(alignment),
	     phys_addr);
	return OK;
}

int KYTY_SYSV_ABI KernelMemoryPoolReserve(void* addr_in, size_t len, size_t alignment, int flags,
                                          void** addr_out) {
	PRINT_NAME();

	std::lock_guard<std::recursive_mutex> memory_operation_lock(g_memory_operation_mutex);

	LOGF("\t addr_in   = 0x%016" PRIx64 "\n"
	     "\t len       = 0x%016" PRIx64 "\n"
	     "\t alignment = 0x%016" PRIx64 "\n"
	     "\t flags     = 0x%08" PRIx32 "\n"
	     "\t addr_out  = %p\n",
	     reinterpret_cast<uint64_t>(addr_in), static_cast<uint64_t>(len),
	     static_cast<uint64_t>(alignment), static_cast<uint32_t>(flags),
	     static_cast<void*>(addr_out));

	constexpr uint64_t POOL_RESERVE_ALIGNMENT = 0x200000;

	if (addr_out == nullptr || len == 0 || !IsAligned(len, POOL_RESERVE_ALIGNMENT)) {
		return KERNEL_ERROR_EINVAL;
	}
	if (alignment != 0 &&
	    (!std::has_single_bit(alignment) || !IsAligned(alignment, POOL_RESERVE_ALIGNMENT))) {
		return KERNEL_ERROR_EINVAL;
	}

	void*      out_addr          = addr_in;
	const auto reserve_alignment = (alignment != 0 ? alignment : POOL_RESERVE_ALIGNMENT);
	const int  ret = KernelReserveVirtualRange(&out_addr, len, flags, reserve_alignment);
	if (ret == OK) {
		{
			// The reservation may merge with a neighboring one, so only its own span changes type.
			std::lock_guard state(g_memory_state_mutex);
			EXIT_IF(!g_virtual_ranges->ReplaceSpan(reinterpret_cast<uint64_t>(out_addr), len,
			                                       VirtualRangeType::Reserved, 0, 0, 0,
			                                       VirtualRangeType::PoolReserved, "anon"));
		}
		*addr_out = out_addr;
		LOGF("\t out_addr  = 0x%016" PRIx64 "\n", reinterpret_cast<uint64_t>(out_addr));
	}

	return ret;
}

int KYTY_SYSV_ABI KernelMemoryPoolCommit(void* addr, size_t len, int type, int prot, int flags) {
	PRINT_NAME();

	std::lock_guard<std::recursive_mutex> memory_operation_lock(g_memory_operation_mutex);

	LOGF("\t addr  = 0x%016" PRIx64 "\n"
	     "\t len   = 0x%016" PRIx64 "\n"
	     "\t type  = 0x%08" PRIx32 "\n"
	     "\t prot  = 0x%08" PRIx32 "\n"
	     "\t flags = 0x%08" PRIx32 "\n",
	     reinterpret_cast<uint64_t>(addr), static_cast<uint64_t>(len), static_cast<uint32_t>(type),
	     static_cast<uint32_t>(prot), static_cast<uint32_t>(flags));

	constexpr uint64_t POOL_COMMIT_ALIGNMENT = 0x10000;
	constexpr int      PROT_CPU_EXEC         = 0x04;

	const auto vaddr = reinterpret_cast<uint64_t>(addr);
	if (addr == nullptr || len == 0 || !IsAligned(len, POOL_COMMIT_ALIGNMENT) ||
	    !IsAligned(vaddr, POOL_COMMIT_ALIGNMENT) || (prot & PROT_CPU_EXEC) != 0) {
		return KERNEL_ERROR_EINVAL;
	}

	VirtualMemory::Mode mode     = VirtualMemory::Mode::NoAccess;

	if (!DecodeMemoryProtection(prot, &mode)) {
		return KERNEL_ERROR_EINVAL;
	}

	std::vector<VirtualRanges::Range> ranges;
	if (!g_virtual_ranges->QuerySpan(vaddr, len, &ranges) ||
	    std::any_of(ranges.begin(), ranges.end(),
	                [](const auto& range) { return !IsPooledRangeType(range.type); })) {
		return KERNEL_ERROR_EINVAL;
	}
	if (std::any_of(ranges.begin(), ranges.end(),
	                [](const auto& range) { return range.type == VirtualRangeType::Pooled; })) {
		return KERNEL_ERROR_EBUSY;
	}

	{
		std::lock_guard                    state(g_memory_state_mutex);
		std::vector<PooledMemory::Mapping> mappings;
		if (!g_pooled_memory->Allocate(vaddr, len, &mappings)) {
			return KERNEL_ERROR_ENOMEM;
		}
		// Validation precedes the first backing map; failing after it is an emulator fault.
		for (const auto& mapping: mappings) {
			auto failure_reason = GuestBackingStore::FailureReason::None;
#if KYTY_GEM_BACKING_SUPPORTED
			// The committed pages take the commit's type, for the GPU too (MapDirectMemory).
			if (auto* gem = GetGemBacking(); gem != nullptr) {
				gem->SetMemoryType(mapping.phys_addr, mapping.size, type);
			}
#endif
			if (!g_guest_address_space->MapBacking(mapping.vaddr, mapping.size, mapping.phys_addr,
			                                       mode, &failure_reason)) {
				EXIT("failed to map pooled memory: %s\n",
				     GuestBackingStore::GetFailureReasonName(failure_reason));
			}
		}
		for (const auto& range: ranges) {
			EXIT_IF(!g_virtual_ranges->ReplaceSpan(range.start, range.size,
			                                       VirtualRangeType::PoolReserved, 0, prot, type,
			                                       VirtualRangeType::Pooled, range.name));
		}
	}

	MapGpuRange(vaddr, len);

	if (g_alloc_callback != nullptr) {
		g_alloc_callback(vaddr, len);
	}

	g_memory_pool_committed.fetch_add(len, std::memory_order_relaxed);

	return OK;
}

int KYTY_SYSV_ABI KernelMemoryPoolDecommit(void* addr, size_t len, int flags) {
	PRINT_NAME();

	std::lock_guard<std::recursive_mutex> memory_operation_lock(g_memory_operation_mutex);

	LOGF("\t addr  = 0x%016" PRIx64 "\n"
	     "\t len   = 0x%016" PRIx64 "\n"
	     "\t flags = 0x%08" PRIx32 "\n",
	     reinterpret_cast<uint64_t>(addr), static_cast<uint64_t>(len),
	     static_cast<uint32_t>(flags));

	constexpr uint64_t POOL_COMMIT_ALIGNMENT = 0x10000;

	if (addr == nullptr || len == 0 || !IsAligned(len, POOL_COMMIT_ALIGNMENT)) {
		return KERNEL_ERROR_EINVAL;
	}

	const auto vaddr = reinterpret_cast<uint64_t>(addr);
	if (!IsAligned(vaddr, POOL_COMMIT_ALIGNMENT) || UINT64_MAX - vaddr < len) {
		return KERNEL_ERROR_EINVAL;
	}
	std::vector<VirtualRanges::Range> ranges;
	if (!g_virtual_ranges->QuerySpan(vaddr, len, &ranges) ||
	    std::any_of(ranges.begin(), ranges.end(),
	                [](const auto& range) { return !IsPooledRangeType(range.type); })) {
		return KERNEL_ERROR_EACCES;
	}

	UnmapGpuRanges(ranges);
	{
		std::lock_guard state(g_memory_state_mutex);
		for (const auto& range: ranges) {
			if (range.type == VirtualRangeType::Pooled) {
				UnmapMemoryOwner(range, true);
			}
		}
	}
	FreeCallbacks(ranges);
	return OK;
}

int KYTY_SYSV_ABI KernelMemoryPoolBatch(const KernelMemoryPoolBatchEntry* entries, int num_entries,
                                        int* num_entries_out, int flags) {
	PRINT_NAME();

	std::lock_guard<std::recursive_mutex> memory_operation_lock(g_memory_operation_mutex);

	if (entries == nullptr || num_entries < 0) {
		return KERNEL_ERROR_EINVAL;
	}

	enum MemoryPoolOp {
		POOL_OP_COMMIT       = 1,
		POOL_OP_DECOMMIT     = 2,
		POOL_OP_PROTECT      = 3,
		POOL_OP_TYPE_PROTECT = 4,
		POOL_OP_MOVE         = 5,
	};

	int processed = 0;
	int result    = OK;

	for (int i = 0; i < num_entries; i++, processed++) {
		const auto& entry = entries[i];
		switch (entry.op) {
			case POOL_OP_COMMIT:
				result = KernelMemoryPoolCommit(entry.commit.addr, entry.commit.len,
				                                entry.commit.type, entry.commit.prot, entry.flags);
				break;
			case POOL_OP_DECOMMIT:
				result =
				    KernelMemoryPoolDecommit(entry.decommit.addr, entry.decommit.len, entry.flags);
				break;
			case POOL_OP_PROTECT:
				result = KernelMprotect(entry.protect.addr, entry.protect.len, entry.protect.prot);
				break;
			case POOL_OP_TYPE_PROTECT:
				result = KernelMtypeprotect(entry.type_protect.addr, entry.type_protect.len,
				                            entry.type_protect.type, entry.type_protect.prot);
				break;
			case POOL_OP_MOVE:
			default: result = KERNEL_ERROR_EINVAL; break;
		}

		if (result != OK) {
			break;
		}
	}

	if (num_entries_out != nullptr) {
		*num_entries_out = processed;
	}

	(void)flags;
	return result;
}

int KYTY_SYSV_ABI KernelMemoryPoolGetBlockStats(KernelMemoryPoolBlockStats* output,
                                                size_t                      output_size) {
	PRINT_NAME();

	if (output == nullptr && output_size != 0) {
		return KERNEL_ERROR_EFAULT;
	}

	KernelMemoryPoolBlockStats stats {};
	constexpr uint64_t         BLOCK_SIZE = 0x10000;
	const uint64_t             committed  = g_memory_pool_committed.load(std::memory_order_relaxed);
	std::shared_lock           state(g_memory_state_mutex);
	const uint64_t             available = g_pooled_memory->Available();
	state.unlock();

	stats.available_flushed_blocks = static_cast<int32_t>(available / BLOCK_SIZE);
	stats.available_cached_blocks  = 0;
	stats.allocated_flushed_blocks = static_cast<int32_t>(committed / BLOCK_SIZE);
	stats.allocated_cached_blocks  = 0;

	const auto copy_size = std::min(output_size, sizeof(stats));
	if (copy_size != 0) {
		std::memcpy(output, &stats, copy_size);
	}

	return OK;
}

DebugStats GetDebugStats() {
	DebugStats stats;
	stats.direct_total       = PhysicalMemory::Size();
	stats.flexible_total     = FlexibleMemory::Size();
	stats.pool_committed     = g_memory_pool_committed.load(std::memory_order_relaxed);
	stats.cpu_page_entries_total = g_cpu_table_memory / MAPPING_TABLE_SIZE;
	stats.gpu_page_entries_total = g_gpu_table_memory / MAPPING_TABLE_SIZE;
	std::shared_lock state(g_memory_state_mutex);
	if (g_physical_memory != nullptr) {
		for (const auto& [start, block]: g_physical_memory->GetPhysicalBlocks()) {
			switch (block.kind) {
				case PhysicalMemory::AllocationKind::Direct:
					stats.direct_allocated += block.size;
					break;
				case PhysicalMemory::AllocationKind::Pooled:
					stats.pooled_allocated += block.size;
					break;
				case PhysicalMemory::AllocationKind::Automatic:
					stats.automatic_allocated += block.size;
					break;
			}
		}
		for (const auto& [vaddr, mapping]: g_physical_memory->GetMappings()) {
			stats.direct_mapped += mapping.size;
		}
	}
	if (g_flexible_memory != nullptr) {
		stats.flexible_used = stats.flexible_total - g_flexible_memory->Available();
	}
	if (g_virtual_ranges != nullptr) {
		stats.cpu_page_entries = g_virtual_ranges->CountPageTableEntries(false);
		stats.gpu_page_entries = g_virtual_ranges->CountPageTableEntries(true);
	}
	return stats;
}

} // namespace Libs::LibKernel::Memory
