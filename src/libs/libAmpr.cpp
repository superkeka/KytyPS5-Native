#include "common/abi.h"
#include "common/archive.h"
#include "common/assert.h"
#include "common/file.h"
#include "common/logging/log.h"
#include "common/stringUtils.h"
#include "kernel/eventQueue.h"
#include "kernel/fileSystem.h"
#include "kernel/memory.h"
#include "libs/errno.h"
#include "libs/libs.h"
#include "loader/symbolDatabase.h"

#if KYTY_PLATFORM == KYTY_PLATFORM_LINUX
#include "graphics/native_gpu/gemBacking.h"
#include "graphics/native_gpu/hostCallTimes.h"
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <functional>
#include <limits>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <atomic>
#include <cinttypes>
#include <iterator>
#include <variant>
#include <vector>

#if KYTY_PLATFORM != KYTY_PLATFORM_WINDOWS
#include <cerrno>
#include <fcntl.h>
#include <pthread.h>
#include <unistd.h>
#endif

namespace Libs {

namespace AprShared {

struct ResultBuffer {
	int32_t  result      = 0;
	uint32_t errorOffset = 0;
};

struct HostFile {
	std::filesystem::path path;
	uint64_t              size;
	bool                  is_dlc_pak = false;
};

struct ResolvedPathInfo {
	int         result    = OK;
	uint32_t    file_id   = 0xffffffffu;
	uint64_t    file_size = 0;
	bool        is_dir    = false;
	std::filesystem::path host_path;
};

static std::mutex                                        g_mutex;
static uint32_t                                          g_next_submission_id = 1;
static std::unordered_map<uint32_t, bool>                g_submissions;
static std::deque<uint32_t>                              g_completed_submissions;
static std::condition_variable                           g_submission_cv;
// Resolved files by ID - 1; IDs are never released. std::deque preserves stable pointers on push_back.
static std::deque<HostFile>                              g_files;
static std::unordered_map<std::string, ResolvedPathInfo> g_resolved_paths;

static bool IsValidGuestRange(uint64_t addr, uint64_t size, bool write = false) {
	(void)write;
	if (size == 0) {
		return true;
	}
	return addr != 0 && addr <= std::numeric_limits<uint64_t>::max() - size;
}

static bool ReadGuestBytes(uint64_t addr, void* out, uint64_t size) {
	if (out == nullptr || !IsValidGuestRange(addr, size)) {
		return false;
	}
	std::memcpy(out, reinterpret_cast<const void*>(addr), static_cast<size_t>(size));
	return true;
}

static bool WriteGuestBytes(uint64_t addr, const void* in, uint64_t size) {
	if (in == nullptr || !IsValidGuestRange(addr, size, true)) {
		return false;
	}
	std::memcpy(reinterpret_cast<void*>(addr), in, static_cast<size_t>(size));
	return true;
}

template <typename T>
static bool ReadGuest(uint64_t addr, T* value) {
	return ReadGuestBytes(addr, value, sizeof(T));
}

template <typename T>
static bool WriteGuest(uint64_t addr, const T& value) {
	return WriteGuestBytes(addr, &value, sizeof(T));
}

static int ReadGuestCString(uint64_t addr, char* out, size_t out_size) {
	if (addr == 0) {
		return LibKernel::KERNEL_ERROR_EFAULT;
	}

	const auto* src = reinterpret_cast<const char*>(addr);
	for (size_t pos = 0; pos < out_size; pos++) {
		if (addr > std::numeric_limits<uint64_t>::max() - pos) {
			return LibKernel::KERNEL_ERROR_EFAULT;
		}
		out[pos] = src[pos];
		if (out[pos] == '\0') {
			return OK;
		}
	}

	return LibKernel::KERNEL_ERROR_ENAMETOOLONG;
}

static const HostFile* TryGetHostFile(uint32_t file_id) {
	std::scoped_lock lock(g_mutex);
	if (file_id == 0 || file_id > g_files.size()) {
		return nullptr;
	}
	return &g_files[file_id - 1];
}

static bool TryGetHostPath(uint32_t file_id, std::filesystem::path* out) {
	std::scoped_lock lock(g_mutex);
	if (file_id == 0 || file_id > g_files.size()) {
		return false;
	}
	*out = g_files[file_id - 1].path;
	return true;
}

static bool TryGetHostFileSize(uint32_t file_id, uint64_t* out) {
	std::scoped_lock lock(g_mutex);
	if (file_id == 0 || file_id > g_files.size()) {
		return false;
	}
	*out = g_files[file_id - 1].size;
	return true;
}

// Mounts can appear after a failed lookup (e.g. additional content), so forget negative results.
void InvalidateFailedResolves() {
	std::scoped_lock lock(g_mutex);
	for (auto it = g_resolved_paths.begin(); it != g_resolved_paths.end();) {
		it = it->second.result != OK ? g_resolved_paths.erase(it) : std::next(it);
	}
}

static int ResolveOnePath(const char* guest_path, uint32_t* id, uint64_t* size) {
	if (guest_path == nullptr || guest_path[0] == '\0') {
		return LibKernel::KERNEL_ERROR_EINVAL;
	}

	ResolvedPathInfo  info {};
	const std::string path(guest_path);
	bool              found = false;
	{
		std::scoped_lock lock(g_mutex);
		const auto       it = g_resolved_paths.find(path);
		if (it != g_resolved_paths.end()) {
			info  = it->second;
			found = true;
		}
	}

	if (!found) {
		const auto real_path = LibKernel::FileSystem::GetRealFilename(path);
		info.host_path       = real_path;

		if (const auto host = Common::File::GetInfo(real_path); !host) {
			info.result = LibKernel::KERNEL_ERROR_ENOENT;
		} else if (host->is_file) {
			info.file_size = host->size;
		} else {
			info.is_dir    = true;
			info.file_size = 0x10000;
		}

		bool log_missing = false;
		{
			std::scoped_lock lock(g_mutex);
			auto [it, inserted] = g_resolved_paths.emplace(path, info);
			if (!inserted) {
				info = it->second;
			} else if (info.result == OK) {
				const bool is_dlc_pak = info.host_path.filename() == "re_dlc_000.pak";
				g_files.push_back({info.host_path, info.is_dir ? 0 : info.file_size, is_dlc_pak});
				info.file_id = it->second.file_id = static_cast<uint32_t>(g_files.size());
			} else if (info.result == LibKernel::KERNEL_ERROR_ENOENT) {
				log_missing = true;
			}
		}
		if (!log_missing && info.result == OK && path.starts_with("/addcont")) {
			LOGF("\tAPR resolve: %s -> %s (%" PRIu64 " bytes)\n", guest_path,
			     Common::PathToString(info.host_path).c_str(), info.file_size);
		}
		if (log_missing) {
			LOGF("\tAPR resolve missing path: %s -> %s\n", guest_path, Common::PathToString(info.host_path).c_str());
		}
		// KYTY_LOG_OPEN=1: APR reads never go through open(), so list their first resolve too.
		if (info.result == OK) {
			LibKernel::FileSystem::LogOpen("apr", guest_path, "-> id %u, %" PRIu64 " bytes%s",
			                               info.file_id, info.file_size,
			                               info.is_dir ? " (dir)" : "");
		} else if (info.host_path.empty()) {
			LibKernel::FileSystem::LogOpen("apr", guest_path, "-> ENOENT (no mount point)");
		} else {
			LibKernel::FileSystem::LogOpen("apr", guest_path, "-> ENOENT (missing on host: %s)",
			                               Common::PathToString(info.host_path).c_str());
		}
	}

	if (info.result != OK) {
		return info.result;
	}

	if (id != nullptr) {
		if (!AprShared::IsValidGuestRange(reinterpret_cast<uint64_t>(id), sizeof(*id), true)) {
			return LibKernel::KERNEL_ERROR_EFAULT;
		}
		*id = info.file_id;
	}

	if (size != nullptr) {
		if (!AprShared::IsValidGuestRange(reinterpret_cast<uint64_t>(size), sizeof(*size), true)) {
			return LibKernel::KERNEL_ERROR_EFAULT;
		}
		*size = info.file_size;
	}

	return OK;
}

static int ResolvePathsCommon(const char* const* path_list, uint32_t count, uint32_t* ids,
                              uint64_t* sizes, uint32_t* error_index, const char* prefix, int* results) {
	if (path_list == nullptr || count == 0 || count > 1024 ||
	    (ids == nullptr && sizes == nullptr && results == nullptr)) {
		return LibKernel::KERNEL_ERROR_EINVAL;
	}

	if (error_index != nullptr &&
	    !AprShared::IsValidGuestRange(reinterpret_cast<uint64_t>(error_index), sizeof(*error_index),
	                                  true)) {
		return LibKernel::KERNEL_ERROR_EFAULT;
	}
	if (ids != nullptr && !AprShared::IsValidGuestRange(reinterpret_cast<uint64_t>(ids),
	                                                    count * sizeof(*ids), true)) {
		return LibKernel::KERNEL_ERROR_EFAULT;
	}
	if (sizes != nullptr && !AprShared::IsValidGuestRange(reinterpret_cast<uint64_t>(sizes),
	                                                      count * sizeof(*sizes), true)) {
		return LibKernel::KERNEL_ERROR_EFAULT;
	}
	if (results != nullptr && !AprShared::IsValidGuestRange(reinterpret_cast<uint64_t>(results),
	                                                        count * sizeof(*results), true)) {
		return LibKernel::KERNEL_ERROR_EFAULT;
	}

	if (!IsValidGuestRange(reinterpret_cast<uint64_t>(path_list), count * sizeof(*path_list))) {
		return LibKernel::KERNEL_ERROR_EFAULT;
	}

	char prefix_buf[1024] {};
	if (prefix != nullptr) {
		const int result = ReadGuestCString(reinterpret_cast<uint64_t>(prefix), prefix_buf,
		                                   sizeof(prefix_buf));
		if (result != OK) {
			return result;
		}
	}
	const auto prefix_size   = std::strlen(prefix_buf);
	uint32_t   success_count = 0;
	for (uint32_t i = 0; i < count; i++) {
		char resolved_path[1024] {};
		// Concatenate the prefix literally, including an empty prefix.
		std::memcpy(resolved_path, prefix_buf, prefix_size);
		int result = ReadGuestCString(reinterpret_cast<uint64_t>(path_list[i]),
		                             resolved_path + prefix_size, sizeof(resolved_path) - prefix_size);
		if (result == OK) {
			result = ResolveOnePath(resolved_path, ids != nullptr ? &ids[i] : nullptr,
			                        sizes != nullptr ? &sizes[i] : nullptr);
		}

		if (results != nullptr) {
			results[i] = result;
		}
		if (result == OK) {
			success_count++;
		} else {
			if (ids != nullptr) {
				ids[i] = 0xffffffffu;
			}
			if (sizes != nullptr) {
				sizes[i] = 0;
			}
			if (error_index != nullptr) {
				*error_index = static_cast<uint32_t>(i);
			}
			if (results == nullptr) {
				return result;
			}
		}
	}

	return results != nullptr ? static_cast<int>(success_count) : OK;
}

static uint32_t AllocateSubmissionId() {
	std::scoped_lock lock(g_mutex);
	auto id = g_next_submission_id++;
	if (id == 0) {
		id = g_next_submission_id++;
	}
	g_submissions.emplace(id, false);
	return id;
}

static void SetSubmissionComplete(uint32_t submission_id) {
	if (submission_id == 0) {
		return;
	}
	std::scoped_lock lock(g_mutex);
	if (const auto it = g_submissions.find(submission_id); it != g_submissions.end()) {
		it->second = true;
		g_completed_submissions.push_back(submission_id);
		// Prune old completed submissions that were synchronized via counters instead of WaitCommandBuffer.
		constexpr size_t kMaxCompletedSubmissions = 16384;
		while (g_completed_submissions.size() > kMaxCompletedSubmissions) {
			const uint32_t old_id = g_completed_submissions.front();
			g_completed_submissions.pop_front();
			if (const auto old_it = g_submissions.find(old_id); old_it != g_submissions.end() && old_it->second) {
				g_submissions.erase(old_it);
			}
		}
	}
	g_submission_cv.notify_all();
}

static bool CompleteSubmission(uint32_t submission_id) {
	std::unique_lock lock(g_mutex);
	if (!g_submissions.contains(submission_id)) {
		return false;
	}
	g_submission_cv.wait(lock, [submission_id] {
		const auto it = g_submissions.find(submission_id);
		return it == g_submissions.end() || it->second;
	});
	return g_submissions.erase(submission_id) != 0;
}

static int WriteResult(void* result, int32_t execution_result = 0, uint32_t error_offset = 0) {
	if (result == nullptr) {
		return OK;
	}
	ResultBuffer res {};
	res.result      = execution_result;
	res.errorOffset = error_offset;
	if (!WriteGuest(reinterpret_cast<uint64_t>(result), res)) {
		return LibKernel::KERNEL_ERROR_EFAULT;
	}
	return OK;
}

} // namespace AprShared

namespace LibAmpr::Ampr {
enum class Engine { Apr, Amm };
static int QueueCommandBuffer(Engine engine, uint64_t command_buffer, uint32_t bytes,
                              uint32_t priority, void* result, uint32_t* out_submission_id);
}

namespace LibKernelApr {

LIB_VERSION("libkernel", 1, "libkernel", 1, 1);

namespace Apr {

// TODO: change helper name
static int KernelSyscallResult(int result) {
	if (result >= OK) {
		return result;
	}

	// TODO: actually __error() thread local
	*Posix::GetErrorAddr() = LibKernel::KernelToPosix(result);
	return -1;
}

static int KYTY_SYSV_ABI ResolveFilepathsToIds(const char* const* path_list, uint32_t count, uint32_t* ids,
                                               uint32_t* error_index) {
	PRINT_NAME();

	return KernelSyscallResult(AprShared::ResolvePathsCommon(path_list, count, ids, nullptr,
	                                                         error_index, nullptr, nullptr));
}

static int KYTY_SYSV_ABI GetFileStat(uint32_t file_id, LibKernel::FileSystem::FileStat* st) {
	PRINT_NAME();

	if (st == nullptr) {
		return KernelSyscallResult(LibKernel::KERNEL_ERROR_EINVAL);
	}

	std::filesystem::path host_path;
	if (!AprShared::TryGetHostPath(file_id, &host_path)) {
		LOGF("\tAPR stat failed for unknown file id: 0x%08" PRIx32 "\n", file_id);
		return KernelSyscallResult(LibKernel::KERNEL_ERROR_ENOENT);
	}
	if (!AprShared::IsValidGuestRange(reinterpret_cast<uint64_t>(st), sizeof(*st), true)) {
		return KernelSyscallResult(LibKernel::KERNEL_ERROR_EFAULT);
	}

	return KernelSyscallResult(LibKernel::FileSystem::StatHostPath(host_path, st));
}

static int KYTY_SYSV_ABI GetFileSize(uint32_t file_id, uint64_t* size) {
	PRINT_NAME();

	if (size == nullptr) {
		return KernelSyscallResult(LibKernel::KERNEL_ERROR_EINVAL);
	}
	if (!AprShared::IsValidGuestRange(reinterpret_cast<uint64_t>(size), sizeof(*size), true)) {
		return KernelSyscallResult(LibKernel::KERNEL_ERROR_EFAULT);
	}

	uint64_t cached_size = 0;
	if (!AprShared::TryGetHostFileSize(file_id, &cached_size)) {
		LOGF("\tAPR size failed for unknown file id: 0x%08" PRIx32 "\n", file_id);
		return KernelSyscallResult(LibKernel::KERNEL_ERROR_ENOENT);
	}
	*size = cached_size;
	return OK;
}

static int KYTY_SYSV_ABI ResolveFilepathsToIdsAndFileSizes(const char* const* path_list, uint32_t count,
                                                           uint32_t* ids, uint64_t* sizes,
                                                           uint32_t* error_index) {
	PRINT_NAME();

	return KernelSyscallResult(
	    AprShared::ResolvePathsCommon(path_list, count, ids, sizes, error_index, nullptr, nullptr));
}

static int KYTY_SYSV_ABI ResolveFilepathsWithPrefixToIds(const char* prefix, const char* const* path_list,
                                                         uint32_t count, uint32_t* ids,
                                                         uint32_t* error_index) {
	PRINT_NAME();

	return KernelSyscallResult(AprShared::ResolvePathsCommon(path_list, count, ids, nullptr,
	                                                         error_index, prefix, nullptr));
}

static int KYTY_SYSV_ABI ResolveFilepathsWithPrefixToIdsAndFileSizes(const char* prefix,
                                                                     const char* const* path_list,
                                                                     uint32_t count, uint32_t* ids,
                                                                     uint64_t* sizes,
                                                                     uint32_t* error_index) {
	PRINT_NAME();

	return KernelSyscallResult(AprShared::ResolvePathsCommon(path_list, count, ids, sizes,
	                                                         error_index, prefix, nullptr));
}

static int KYTY_SYSV_ABI ResolveFilepathsToIdsForEach(const char* const* path_list, uint32_t count,
                                                      uint32_t* ids, int* results) {
	PRINT_NAME();

	return KernelSyscallResult(
	    AprShared::ResolvePathsCommon(path_list, count, ids, nullptr, nullptr, nullptr, results));
}

static int KYTY_SYSV_ABI ResolveFilepathsToIdsAndFileSizesForEach(const char* const* path_list,
                                                                  uint32_t count, uint32_t* ids,
                                                                  uint64_t* sizes, int* results) {
	PRINT_NAME();

	return KernelSyscallResult(
	    AprShared::ResolvePathsCommon(path_list, count, ids, sizes, nullptr, nullptr, results));
}

static int KYTY_SYSV_ABI ResolveFilepathsWithPrefixToIdsForEach(const char* prefix,
                                                                const char* const* path_list,
                                                                uint32_t count, uint32_t* ids,
                                                                int* results) {
	PRINT_NAME();

	return KernelSyscallResult(AprShared::ResolvePathsCommon(path_list, count, ids, nullptr,
	                                                         nullptr, prefix, results));
}

static int KYTY_SYSV_ABI ResolveFilepathsWithPrefixToIdsAndFileSizesForEach(
    const char* prefix, const char* const* path_list, uint32_t count, uint32_t* ids, uint64_t* sizes,
    int* results) {
	PRINT_NAME();

	return KernelSyscallResult(
	    AprShared::ResolvePathsCommon(path_list, count, ids, sizes, nullptr, prefix, results));
}

static int KYTY_SYSV_ABI SubmitCommandBufferAndGetResult(void* command_buffer, uint32_t priority,
                                                         void*     result,
                                                         uint32_t* out_submission_id) {
	PRINT_NAME();
	return KernelSyscallResult(LibAmpr::Ampr::QueueCommandBuffer(
	    LibAmpr::Ampr::Engine::Apr, reinterpret_cast<uint64_t>(command_buffer), 0, priority, result,
	    out_submission_id));
}

static int KYTY_SYSV_ABI SubmitCommandBuffer(void* command_buffer, uint32_t priority) {
	PRINT_NAME();
	return KernelSyscallResult(LibAmpr::Ampr::QueueCommandBuffer(
	    LibAmpr::Ampr::Engine::Apr, reinterpret_cast<uint64_t>(command_buffer), 0, priority,
	    nullptr, nullptr));
}

static int KYTY_SYSV_ABI SubmitCommandBufferAndGetId(void* command_buffer, uint32_t priority,
                                                     uint32_t* out_submission_id) {
	PRINT_NAME();
	if (out_submission_id == nullptr) {
		return KernelSyscallResult(LibKernel::KERNEL_ERROR_EINVAL);
	}
	return KernelSyscallResult(LibAmpr::Ampr::QueueCommandBuffer(
	    LibAmpr::Ampr::Engine::Apr, reinterpret_cast<uint64_t>(command_buffer), 0, priority,
	    nullptr, out_submission_id));
}

static int KYTY_SYSV_ABI WaitCommandBuffer(uint32_t submission_id) {
	PRINT_NAME();
	return KernelSyscallResult(
	    AprShared::CompleteSubmission(submission_id) ? OK : LibKernel::KERNEL_ERROR_ESRCH);
}

} // namespace Apr

LIB_DEFINE(InitLibKernel_1_Apr) {
	LIB_FUNC("WT-5NKy42fw", Apr::ResolveFilepathsToIds);
	LIB_FUNC("ApkYaHb8Sek", Apr::GetFileStat);
	LIB_FUNC("WvEu7yl3Ivg", Apr::GetFileSize);
	LIB_FUNC("gEpBkcwxUjw", Apr::ResolveFilepathsToIdsAndFileSizes);
	LIB_FUNC("i3HWvW35jao", Apr::ResolveFilepathsWithPrefixToIds);
	LIB_FUNC("w5fcCG+t31g", Apr::ResolveFilepathsWithPrefixToIdsAndFileSizes);
	LIB_FUNC("eYAh2vlCY-U", Apr::ResolveFilepathsToIdsForEach);
	LIB_FUNC("QzB4O+bJQyA", Apr::ResolveFilepathsToIdsAndFileSizesForEach);
	LIB_FUNC("VB-BtuIW8Xc", Apr::ResolveFilepathsWithPrefixToIdsForEach);
	LIB_FUNC("C+Khtbbx2g8", Apr::ResolveFilepathsWithPrefixToIdsAndFileSizesForEach);
	LIB_FUNC("ASoW5WE-UPo", Apr::SubmitCommandBufferAndGetResult);
	LIB_FUNC("rqwFKI4PAiM", Apr::WaitCommandBuffer);
	LIB_FUNC("eE4Szl8sil8", Apr::SubmitCommandBuffer);
	LIB_FUNC("qvMUCyyaCSI", Apr::SubmitCommandBufferAndGetId);
}

} // namespace LibKernelApr

namespace LibAmpr {

LIB_VERSION("Ampr", 1, "Ampr", 1, 1);

namespace Ampr {

constexpr uint64_t COMMAND_BUFFER_TYPE_OFFSET    = 0x00;
constexpr uint64_t COMMAND_BUFFER_OFFSET_OFFSET  = 0x04;
constexpr uint64_t COMMAND_BUFFER_NUM_OFFSET     = 0x08;
constexpr uint64_t COMMAND_BUFFER_SIZE_OFFSET    = 0x0c;
constexpr uint64_t COMMAND_BUFFER_DATA_OFFSET    = 0x10;
constexpr uint64_t COMMAND_BUFFER_SIZE           = 0x18;
constexpr uint64_t APR_COMMAND_BUFFER_MAP_OFFSET = 0x18;
constexpr uint64_t APR_COMMAND_BUFFER_SG_OFFSET  = 0x20;
constexpr uint32_t COMMAND_BUFFER_SIZE_MAX       = 64 * 1024 * 1024;
constexpr uint64_t READ_FILE_RECORD_SIZE         = 0x14;
constexpr uint64_t READ_FILE_RECORD_SIZE_EXT     = 0x18;
constexpr uint64_t READ_GATHER_RECORD_SIZE       = 0x08;
constexpr uint64_t READ_GATHER_RECORD_SIZE_EXT   = 0x0c;
constexpr uint64_t READ_SCATTER_RECORD_SIZE      = 0x0c;
constexpr uint64_t READ_GATHER_SCATTER_SIZE      = 0x10;
constexpr uint64_t READ_GATHER_SCATTER_SIZE_EXT  = 0x14;
constexpr uint64_t RESET_GATHER_SCATTER_SIZE     = 0x04;
constexpr uint64_t KERNEL_EVENT_RECORD_SIZE      = 0x20;
constexpr uint64_t APR_MAP_BEGIN_RECORD_SIZE     = 0x0c;
constexpr uint64_t APR_MAP_DIRECT_BEGIN_SIZE     = 0x10;
constexpr uint64_t APR_MAP_END_RECORD_SIZE       = 0x04;
constexpr uint64_t AMM_MAP_RECORD_SIZE           = 0x20;
constexpr uint64_t AMM_MAP_DIRECT_RECORD_SIZE    = 0x30;
constexpr uint64_t AMM_UNMAP_RECORD_SIZE         = 0x20;
constexpr uint64_t AMM_MAP_PRT_RECORD_SIZE       = 0x0c;
constexpr uint64_t AMM_ALLOCATE_PRT_RECORD_SIZE  = 0x10;
constexpr uint64_t AMM_UNMAP_TO_PRT_RECORD_SIZE  = 0x0c;
constexpr int      AMM_PRT_PROT_MASK             = 0x3f3;
constexpr uint64_t AMM_PAGE_SIZE                 = 0x4000;
constexpr int      AMM_MAP_FIXED                 = 0x10;
constexpr int      AMM_USAGE_DIRECT              = 0;
constexpr int      AMM_USAGE_AUTO                = 1;
constexpr int      PROT_CPU_READ                 = 0x01;
constexpr int      PROT_CPU_WRITE                = 0x02;
constexpr int      PROT_CPU_EXEC                 = 0x04;
constexpr int      PROT_GPU_READ                 = 0x10;
constexpr int      PROT_GPU_WRITE                = 0x20;
constexpr int      PROT_AMPR_READ                = 0x40;
constexpr int      PROT_AMPR_WRITE               = 0x80;
constexpr int      PROT_ACP_READ                 = 0x100;
constexpr int      PROT_ACP_WRITE                = 0x200;
constexpr uint64_t APR_MAX_READ_LENGTH           = 0x0000000100000000ull;
constexpr uint64_t APR_MAX_FILE_OFFSET           = 0x0000010000000000ull;
constexpr uint64_t APR_MAX_APP_ADDRESS           = 0x0000f00000000000ull;
constexpr uint64_t APR_HOST_READ_CHUNK_SIZE      = 4 * 1024 * 1024;
constexpr uint32_t APR_TYPE_GATHER_SCATTER_VALID = 0x00010000;
constexpr uint32_t APR_TYPE_MAP_ACTIVE           = 0x00020000;

enum class AmmCommandKind : uint32_t {
	MapAuto,
	MapDirect,
	Unmap,
	MapPrt,      // addresses without pages
	AllocatePrt, // pages for a PRT range
	UnmapToPrt,  // pages released, the addresses stay PRT
};

struct CommandBufferState {
	uint64_t buffer           = 0;
	uint64_t size             = 0;
	uint64_t write_offset     = 0;
	bool     header_validated = false;
	bool     buffer_validated = false;
	struct ReadFileCommand {
		uint32_t file_id     = 0;
		uint64_t destination = 0;
		uint64_t size        = 0;
		uint64_t file_offset = 0;
	};
	struct KernelEventCommand {
		uint64_t eq   = 0;
		int32_t  id   = 0;
		uint64_t data = 0;
	};
	struct WriteAddressCommand {
		uint64_t address = 0;
		uint64_t value   = 0;
	};
	struct WaitCommand {
		uint64_t source;
		uint64_t value;
		uint8_t  compare;
		bool     is_counter;
	};
	struct WriteCounterCommand {
		uint8_t  index;
		uint32_t value;
	};
	struct AmmMapCommand {
		AmmCommandKind kind        = AmmCommandKind::MapAuto;
		uint64_t       va          = 0;
		uint64_t       dmem_offset = 0;
		uint64_t       size        = 0;
		int32_t        type        = 0;
		int32_t        prot        = 0;
		uint8_t        gpu_mask_id = 0;
	};
	using CommandData = std::variant<ReadFileCommand, KernelEventCommand, WriteAddressCommand,
	                                 AmmMapCommand, WaitCommand, WriteCounterCommand>;
	struct Command {
		uint64_t record_offset;
		CommandData data;
	};
	std::vector<Command> commands;
	bool                 gather_scatter_valid       = false;
	uint32_t             gather_scatter_file_id     = 0;
	uint64_t             gather_scatter_destination = 0;
	uint64_t             gather_scatter_file_offset = 0;
};

struct AmmUsageStatsData {
	uint64_t size_in_bytes                                    = 0;
	uint16_t num_page_table_pool_entries                      = 0;
	uint16_t snapshot_page_table_pool_allocated_entries       = 0;
	uint16_t high_watermark_allocated_page_table_pool_entries = 0;
	uint16_t reserved1                                        = 0;
	uint32_t ring_idle_flags                                  = 0;
};
static_assert(sizeof(AmmUsageStatsData) == 0x18);

static std::mutex                                       g_command_buffer_mutex;
static std::unordered_map<uint64_t, CommandBufferState> g_command_buffers;
static std::unordered_map<uint64_t, uint64_t>           g_command_buffer_aliases;
// AMM and APR share 256 32-bit counters; only the first 128 are application-writable.
static std::array<std::atomic<uint32_t>, 256> g_counters {};
using CommandBufferIterator = std::unordered_map<uint64_t, CommandBufferState>::iterator;

static void RegisterCommandBufferAliasLocked(uint64_t command_buffer, uint64_t buffer) {
	for (auto it = g_command_buffer_aliases.begin(); it != g_command_buffer_aliases.end();) {
		if (it->second == command_buffer) {
			it = g_command_buffer_aliases.erase(it);
		} else {
			++it;
		}
	}

	if (buffer != 0 && buffer != command_buffer) {
		g_command_buffer_aliases[buffer] = command_buffer;
	}
}

static void EraseCommandBufferStateLocked(uint64_t command_buffer) {
	g_command_buffers.erase(command_buffer);
	for (auto it = g_command_buffer_aliases.begin(); it != g_command_buffer_aliases.end();) {
		if (it->first == command_buffer || it->second == command_buffer) {
			it = g_command_buffer_aliases.erase(it);
		} else {
			++it;
		}
	}
}

static bool AddU64(uint64_t a, uint64_t b, uint64_t* out) {
	if (out == nullptr || std::numeric_limits<uint64_t>::max() - a < b) {
		return false;
	}

	*out = a + b;
	return true;
}

static bool IsValidAprFileOffset(uint64_t file_offset) {
	return file_offset < APR_MAX_FILE_OFFSET;
}

static bool IsValidAprReadSize(uint64_t size) {
	return size != 0 && size <= APR_MAX_READ_LENGTH;
}

static bool IsValidAprReadRange(uint64_t destination, uint64_t size) {
	return IsValidAprReadSize(size) && destination <= APR_MAX_APP_ADDRESS &&
	       APR_MAX_APP_ADDRESS - destination >= size;
}

static uint64_t KernelErrorU64(int error) {
	return static_cast<uint32_t>(error);
}

template <typename T>
static T ReadCommandBufferUnchecked(uint64_t addr) {
	T value {};
	std::memcpy(&value, reinterpret_cast<const void*>(addr), sizeof(value));
	return value;
}

template <typename T>
static void WriteCommandBufferUnchecked(uint64_t addr, const T& value) {
	std::memcpy(reinterpret_cast<void*>(addr), &value, sizeof(value));
}

static bool ValidateCommandBufferHeader(uint64_t            command_buffer,
                                        CommandBufferState* state = nullptr) {
	if (state != nullptr && state->header_validated) {
		return true;
	}
	if (!AprShared::IsValidGuestRange(command_buffer, COMMAND_BUFFER_SIZE, true)) {
		return false;
	}
	if (state != nullptr) {
		state->header_validated = true;
	}
	return true;
}

static bool ValidateCommandBufferBacking(CommandBufferState* state) {
	if (state == nullptr || state->buffer == 0 || state->size == 0) {
		return false;
	}
	if (state->buffer_validated) {
		return true;
	}
	if (!AprShared::IsValidGuestRange(state->buffer, state->size, true)) {
		return false;
	}
	state->buffer_validated = true;
	return true;
}

static bool LoadCommandBufferStateFromGuest(uint64_t command_buffer, CommandBufferState* state) {
	if (state == nullptr || !ValidateCommandBufferHeader(command_buffer)) {
		return false;
	}

	CommandBufferState loaded {};
	loaded.buffer =
	    ReadCommandBufferUnchecked<uint64_t>(command_buffer + COMMAND_BUFFER_DATA_OFFSET);
	loaded.size = ReadCommandBufferUnchecked<uint32_t>(command_buffer + COMMAND_BUFFER_SIZE_OFFSET);
	loaded.write_offset =
	    ReadCommandBufferUnchecked<uint32_t>(command_buffer + COMMAND_BUFFER_OFFSET_OFFSET);
	loaded.header_validated = true;
	*state                  = loaded;
	return true;
}

static bool GetOrCreateCommandBufferStateLocked(uint64_t               command_buffer,
                                                CommandBufferIterator* out) {
	if (out == nullptr) {
		return false;
	}

	auto it = g_command_buffers.find(command_buffer);
	if (it == g_command_buffers.end()) {
		CommandBufferState state {};
		if (!LoadCommandBufferStateFromGuest(command_buffer, &state)) {
			return false;
		}
		it = g_command_buffers.emplace(command_buffer, state).first;
	}

	*out = it;
	return true;
}

// A refused append is fatal to a title that checks it (it stops on int 0x41), so each one says why: what Kyty keeps for
// the buffer next to what the title's header holds.
static void LogRefusedAppend(const char* why, uint64_t command_buffer, const CommandBufferState* state, uint64_t record_size) {
	static std::atomic<uint32_t> told {0};
	if (told.fetch_add(1, std::memory_order_relaxed) >= 32) {
		return;
	}
	const bool header = AprShared::IsValidGuestRange(command_buffer, COMMAND_BUFFER_SIZE, true);
	std::fprintf(stderr,
	             "ampr: append of %llu bytes to command buffer 0x%llx refused (%s): kept buffer 0x%llx size %llu offset %llu; "
	             "header buffer 0x%llx size %u offset %u count %d type 0x%x\n",
	             static_cast<unsigned long long>(record_size), static_cast<unsigned long long>(command_buffer), why,
	             static_cast<unsigned long long>(state != nullptr ? state->buffer : 0),
	             static_cast<unsigned long long>(state != nullptr ? state->size : 0),
	             static_cast<unsigned long long>(state != nullptr ? state->write_offset : 0),
	             static_cast<unsigned long long>(header ? ReadCommandBufferUnchecked<uint64_t>(command_buffer + COMMAND_BUFFER_DATA_OFFSET) : 0),
	             header ? ReadCommandBufferUnchecked<uint32_t>(command_buffer + COMMAND_BUFFER_SIZE_OFFSET) : 0u,
	             header ? ReadCommandBufferUnchecked<uint32_t>(command_buffer + COMMAND_BUFFER_OFFSET_OFFSET) : 0u,
	             header ? ReadCommandBufferUnchecked<int32_t>(command_buffer + COMMAND_BUFFER_NUM_OFFSET) : 0,
	             header ? ReadCommandBufferUnchecked<uint32_t>(command_buffer + COMMAND_BUFFER_TYPE_OFFSET) : 0u);
}

static bool EnsureCommandBufferRecordSpace(uint64_t command_buffer, CommandBufferState* state,
                                           uint64_t record_size) {
	const char* why = nullptr;
	if (state == nullptr || record_size == 0) {
		why = "no state or empty record";
	} else if (!ValidateCommandBufferHeader(command_buffer, state)) {
		why = "header not in guest memory";
	} else if (state->buffer == 0) {
		why = "no buffer";
	} else if (record_size > state->size || state->write_offset > state->size - record_size) {
		why = "full";
	} else if (!ValidateCommandBufferBacking(state)) {
		why = "buffer not in guest memory";
	}
	if (why != nullptr) {
		LogRefusedAppend(why, command_buffer, state, record_size);
		return false;
	}
	return true;
}

static bool CommitCommandBufferRecord(uint64_t command_buffer, CommandBufferState* state,
                                      uint64_t record_size) {
	if (state == nullptr) {
		return false;
	}

	state->write_offset += record_size;
	if (state->write_offset > std::numeric_limits<uint32_t>::max()) {
		return false;
	}

	WriteCommandBufferUnchecked(command_buffer + COMMAND_BUFFER_OFFSET_OFFSET,
	                            static_cast<uint32_t>(state->write_offset));
	const auto num =
	    ReadCommandBufferUnchecked<int32_t>(command_buffer + COMMAND_BUFFER_NUM_OFFSET);
	WriteCommandBufferUnchecked(command_buffer + COMMAND_BUFFER_NUM_OFFSET, num + 1);
	return true;
}

static void UpdateCommandBufferTypeFlagsUnchecked(uint64_t command_buffer, uint32_t set_bits,
                                                  uint32_t clear_bits) {
	auto type = ReadCommandBufferUnchecked<uint32_t>(command_buffer + COMMAND_BUFFER_TYPE_OFFSET);
	type |= set_bits;
	type &= ~clear_bits;
	WriteCommandBufferUnchecked(command_buffer + COMMAND_BUFFER_TYPE_OFFSET, type);
}

static uint64_t AprReadFileRecordSize(uint64_t file_offset) {
	return (file_offset >> 32u) != 0 ? READ_FILE_RECORD_SIZE_EXT : READ_FILE_RECORD_SIZE;
}

static uint64_t WriteAddressRecordSize(uint64_t value) {
	return value <= 3 ? 8 : value < (uint64_t {1} << 34) ? 12 : 16;
}

// A counter write on completion: one dword, the value's low 12 bits in it; a second dword for the rest.
static uint64_t WriteCounterOnCompletionRecordSize(uint32_t value) {
	return value < 0x1000u ? 4 : 8;
}

// The other commands are 1 to 5 dwords as libSceAmpr encodes them, small operands riding in the header. A title computes
// how many fit in its buffer from these sizes and submits before it is full; a record of ours longer than the console's
// fills the buffer first and the append is refused, which the title takes as fatal.

// A wait on an address: 8 bytes for 0, 12 for a 32-bit value, 16 for a 64-bit one.
static uint64_t WaitOnAddressRecordSize(uint64_t value) {
	return (value >> 32u) != 0 ? 16 : value != 0 ? 12 : 8;
}

// A wait on a counter: one dword for a plain 32-bit compare with an 8-bit value; 8 bytes while the value and, with a mask,
// the mask fit 16 bits; 12 or 20 for wider ones.
static uint64_t WaitOnCounterRecordSize(uint8_t access, uint64_t value, uint8_t mask_op, uint64_t mask) {
	if (access == 1 && mask_op == 0 && value < 0x100u) {
		return 4;
	}
	if (value <= 0xffffu) {
		if (mask_op == 0 || mask < 0x10000u) {
			return 8;
		}
		return (mask >> 32u) == 0 ? 12 : 20;
	}
	if ((value >> 32u) != 0) {
		return mask_op != 0 ? 20 : 12;
	}
	if (mask_op == 0) {
		return 8;
	}
	return (mask >> 32u) == 0 ? 12 : 20;
}

// A counter write: the value cut to the access width (0: 64 bits, 1: 32, 2-3: 16, 4+: 8); one dword for a plain 32-bit
// store under 0x1000, else 8 bytes, 12 with a value past 32 bits.
static uint64_t WriteCounterRecordSize(uint8_t access, uint64_t value, uint8_t operation) {
	const uint32_t width = access == 0 ? 64u : access == 1 ? 32u : access < 4 ? 16u : 8u;
	const uint64_t v     = width == 64u ? value : value & ((uint64_t {1} << width) - 1u);
	if (access == 1 && operation == 0 && v < 0x1000u) {
		return 4;
	}
	return (v >> 32u) != 0 ? 12 : 8;
}

// An address written from a counter (or a counter pair): counters 0-3 fit the header.
static uint64_t WriteAddressFromCounterRecordSize(uint8_t index) {
	return index >= 4 ? 12 : 8;
}
constexpr uint64_t WRITE_ADDRESS_FROM_TIME_COUNTER_SIZE = 8;

// Application counters are the first 128.
static bool IsApplicationCounter(uint8_t index) {
	return index < 0x80u;
}

static uint64_t AprReadGatherRecordSize(uint64_t file_offset) {
	return file_offset > 0x3ffffu ? READ_GATHER_RECORD_SIZE_EXT : READ_GATHER_RECORD_SIZE;
}

static uint64_t AprReadGatherScatterRecordSize(uint64_t file_offset) {
	return (file_offset >> 32u) != 0 ? READ_GATHER_SCATTER_SIZE_EXT : READ_GATHER_SCATTER_SIZE;
}

static bool UpdateCommandBufferTypeFlags(uint64_t command_buffer, uint32_t set_bits,
                                         uint32_t clear_bits) {
	if (!ValidateCommandBufferHeader(command_buffer)) {
		return false;
	}
	UpdateCommandBufferTypeFlagsUnchecked(command_buffer, set_bits, clear_bits);
	return true;
}

static std::unordered_map<uint64_t, CommandBufferState>::iterator
ResolveCommandBufferStateLocked(uint64_t command_buffer) {
	auto it = g_command_buffers.find(command_buffer);
	if (it != g_command_buffers.end() && !it->second.commands.empty()) {
		return it;
	}

	const auto alias = g_command_buffer_aliases.find(command_buffer);
	if (alias != g_command_buffer_aliases.end()) {
		const auto alias_it = g_command_buffers.find(alias->second);
		if (alias_it != g_command_buffers.end()) {
			return alias_it;
		}
	}

	return it;
}

static bool WriteVisibleCommandBufferPointers(uint64_t command_buffer, uint64_t buffer,
                                              uint64_t size) {
	if (size > std::numeric_limits<uint32_t>::max() ||
	    !ValidateCommandBufferHeader(command_buffer)) {
		return false;
	}

	WriteCommandBufferUnchecked(command_buffer + COMMAND_BUFFER_DATA_OFFSET, buffer);
	WriteCommandBufferUnchecked(command_buffer + COMMAND_BUFFER_SIZE_OFFSET,
	                            static_cast<uint32_t>(size));
	return true;
}

static bool WriteCommandBufferPointers(uint64_t command_buffer, uint64_t buffer, uint64_t size,
                                       uint64_t write_offset = 0) {
	if (write_offset > std::numeric_limits<uint32_t>::max() ||
	    size > std::numeric_limits<uint32_t>::max() ||
	    !ValidateCommandBufferHeader(command_buffer)) {
		return false;
	}

	WriteCommandBufferUnchecked(command_buffer + COMMAND_BUFFER_DATA_OFFSET, buffer);
	WriteCommandBufferUnchecked(command_buffer + COMMAND_BUFFER_SIZE_OFFSET,
	                            static_cast<uint32_t>(size));
	WriteCommandBufferUnchecked(command_buffer + COMMAND_BUFFER_OFFSET_OFFSET,
	                            static_cast<uint32_t>(write_offset));

	std::scoped_lock lock(g_command_buffer_mutex);
	auto&            state = g_command_buffers[command_buffer];
	state.buffer           = buffer;
	state.size             = size;
	state.write_offset     = write_offset;
	state.header_validated = true;
	state.buffer_validated = false;
	state.commands.clear();
	state.gather_scatter_valid       = false;
	state.gather_scatter_file_id     = 0;
	state.gather_scatter_destination = 0;
	state.gather_scatter_file_offset = 0;
	RegisterCommandBufferAliasLocked(command_buffer, buffer);
	return true;
}

static bool TryGetCommandBufferState(uint64_t command_buffer, CommandBufferState* out) {
	if (out == nullptr) {
		return false;
	}

	{
		std::scoped_lock lock(g_command_buffer_mutex);
		const auto       it = ResolveCommandBufferStateLocked(command_buffer);
		if (it != g_command_buffers.end()) {
			*out = it->second;
			return true;
		}
	}

	CommandBufferState state {};
	if (!LoadCommandBufferStateFromGuest(command_buffer, &state)) {
		return false;
	}

	std::scoped_lock lock(g_command_buffer_mutex);
	g_command_buffers[command_buffer] = state;
	*out                              = state;
	return true;
}

static bool InitializeBaseCommandBuffer(uint64_t command_buffer) {
	if (!AprShared::IsValidGuestRange(command_buffer, COMMAND_BUFFER_SIZE, true)) {
		return false;
	}

	std::memset(reinterpret_cast<void*>(command_buffer), 0, COMMAND_BUFFER_SIZE);

	std::scoped_lock lock(g_command_buffer_mutex);
	EraseCommandBufferStateLocked(command_buffer);
	return true;
}

static bool WriteGuestZero64Validated(uint64_t addr) {
	if (!AprShared::IsValidGuestRange(addr, sizeof(uint64_t), true)) {
		return false;
	}
	WriteCommandBufferUnchecked(addr, uint64_t {0});
	return true;
}

static bool InitializeAprReservedState(uint64_t command_buffer, uint64_t reserved_state0,
                                       uint64_t reserved_state1) {
	if (reserved_state0 == 0) {
		reserved_state0 = command_buffer + APR_COMMAND_BUFFER_MAP_OFFSET;
	}
	if (reserved_state1 == 0) {
		reserved_state1 = command_buffer + APR_COMMAND_BUFFER_SG_OFFSET;
	}

	if (reserved_state0 == reserved_state1) {
		return WriteGuestZero64Validated(reserved_state0);
	}

	const auto word_size = static_cast<uint64_t>(sizeof(uint64_t));
	const auto span_size = word_size * 2u;
	const bool adjacent  = (reserved_state0 <= std::numeric_limits<uint64_t>::max() - word_size &&
	                        reserved_state0 + word_size == reserved_state1) ||
	                       (reserved_state1 <= std::numeric_limits<uint64_t>::max() - word_size &&
	                        reserved_state1 + word_size == reserved_state0);
	if (adjacent) {
		const auto first = std::min(reserved_state0, reserved_state1);
		if (first > std::numeric_limits<uint64_t>::max() - span_size ||
		    !AprShared::IsValidGuestRange(first, span_size, true)) {
			return false;
		}
		WriteCommandBufferUnchecked(reserved_state0, uint64_t {0});
		WriteCommandBufferUnchecked(reserved_state1, uint64_t {0});
		return true;
	}

	return WriteGuestZero64Validated(reserved_state0) && WriteGuestZero64Validated(reserved_state1);
}

static bool AppendReadFileRecord(uint64_t command_buffer, uint8_t opcode, uint32_t file_id,
                                 uint64_t destination, uint64_t size, uint64_t file_offset,
                                 uint64_t record_size) {
	std::scoped_lock      lock(g_command_buffer_mutex);
	CommandBufferIterator it;
	if (!GetOrCreateCommandBufferStateLocked(command_buffer, &it)) {
		return false;
	}

	auto& state = it->second;
	if (!EnsureCommandBufferRecordSpace(command_buffer, &state, record_size)) {
		return false;
	}

	const auto record_offset = state.write_offset;
	std::memset(reinterpret_cast<void*>(state.buffer + record_offset), 0,
	            static_cast<size_t>(record_size));
	std::memcpy(reinterpret_cast<void*>(state.buffer + record_offset), &opcode, sizeof(opcode));
	state.commands.push_back({record_offset, CommandBufferState::ReadFileCommand {
	                                             file_id, destination, size, file_offset}});
	if (!CommitCommandBufferRecord(command_buffer, &state, record_size)) {
		return false;
	}
	state.gather_scatter_valid   = true;
	state.gather_scatter_file_id = file_id;
	if (!AddU64(destination, size, &state.gather_scatter_destination) ||
	    !AddU64(file_offset, size, &state.gather_scatter_file_offset)) {
		state.gather_scatter_valid = false;
		return false;
	}
	UpdateCommandBufferTypeFlagsUnchecked(command_buffer, APR_TYPE_GATHER_SCATTER_VALID, 0);
	return true;
}

static bool AppendKernelEventRecord(uint64_t command_buffer, uint64_t eq, int32_t id,
                                    uint64_t data) {
	std::array<uint8_t, KERNEL_EVENT_RECORD_SIZE> record {};
	const uint32_t                                type = 2;
	std::memcpy(&record[0x00], &type, sizeof(type));
	std::memcpy(&record[0x08], &eq, sizeof(eq));
	std::memcpy(&record[0x10], &id, sizeof(id));
	std::memcpy(&record[0x18], &data, sizeof(data));

	std::scoped_lock      lock(g_command_buffer_mutex);
	CommandBufferIterator it;
	if (!GetOrCreateCommandBufferStateLocked(command_buffer, &it)) {
		return false;
	}

	auto& state = it->second;
	if (!EnsureCommandBufferRecordSpace(command_buffer, &state, KERNEL_EVENT_RECORD_SIZE)) {
		return false;
	}

	const auto record_offset = state.write_offset;
	std::memcpy(reinterpret_cast<void*>(state.buffer + record_offset), record.data(),
	            record.size());
	state.commands.push_back(
	    {record_offset, CommandBufferState::KernelEventCommand {eq, id, data}});
	return CommitCommandBufferRecord(command_buffer, &state, KERNEL_EVENT_RECORD_SIZE);
}

static bool ValidateAmmMapArgs(uint64_t va, uint64_t size) {
	return va != 0 && size != 0 && (va & (AMM_PAGE_SIZE - 1u)) == 0 &&
	       (size & (AMM_PAGE_SIZE - 1u)) == 0 && va + size >= va;
}

static int KYTY_SYSV_ABI AmmCommandBufferConstructor(void* command_buffer) {
	PRINT_NAME();

	(void)command_buffer;
	return OK;
}

static int KYTY_SYSV_ABI AmmCommandBufferDestructor(void* command_buffer) {
	PRINT_NAME();

	if (command_buffer == nullptr) {
		return OK;
	}

	const auto       command_buffer_addr = reinterpret_cast<uint64_t>(command_buffer);
	std::scoped_lock lock(g_command_buffer_mutex);
	EraseCommandBufferStateLocked(command_buffer_addr);
	return OK;
}

static int NormalizeAmmProtection(int prot) {
	constexpr int cpu_gpu_bits =
	    PROT_CPU_READ | PROT_CPU_WRITE | PROT_CPU_EXEC | PROT_GPU_READ | PROT_GPU_WRITE;

	int normalized = prot & cpu_gpu_bits;

	if ((prot & PROT_AMPR_READ) != 0) {
		normalized |= PROT_CPU_READ;
	}
	if ((prot & PROT_AMPR_WRITE) != 0) {
		normalized |= PROT_CPU_READ | PROT_CPU_WRITE;
	}
	if ((prot & PROT_ACP_READ) != 0) {
		normalized |= PROT_CPU_READ;
	}
	if ((prot & PROT_ACP_WRITE) != 0) {
		normalized |= PROT_CPU_READ | PROT_CPU_WRITE;
	}

	return normalized;
}

static int ExecuteAmmMapCommandTimed(const CommandBufferState::AmmMapCommand& command);

// KYTY_AMM_STATS=1: every 10 s, the AMM map commands run by kind: how many, how much memory and the CPU time.
static int ExecuteAmmMapCommand(const CommandBufferState::AmmMapCommand& command) {
	static const bool stats = [] {
		const char* v = std::getenv("KYTY_AMM_STATS");
		return v != nullptr && v[0] == '1';
	}();
	if (!stats) {
		return ExecuteAmmMapCommandTimed(command);
	}
	struct Kind {
		uint64_t n = 0, bytes = 0, small = 0;
		double   s = 0;
		double   host_s[8] {};
		uint64_t host_n[8] {};
	};
	static Kind   kinds[8];
	static double since = 0;
	static const char* const names[8] = {"map", "map-direct", "unmap", "map-prt", "allocate-prt", "unmap-to-prt", "?", "?"};
#if KYTY_PLATFORM == KYTY_PLATFORM_LINUX
	const auto host0 = Libs::Graphics::NativeGpu::t_host_calls;
#endif
	const auto   t0  = std::chrono::steady_clock::now();
	const int    r   = ExecuteAmmMapCommandTimed(command);
	const double dt  = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
	Kind&        k   = kinds[static_cast<uint32_t>(command.kind) & 7u];
	k.n++;
	k.bytes += command.size;
	k.small += command.size <= 0x10000 ? 1 : 0;
	k.s += dt;
#if KYTY_PLATFORM == KYTY_PLATFORM_LINUX
	for (int h = 0; h < Libs::Graphics::NativeGpu::HostCallTimes::Count; h++) {
		k.host_s[h] += Libs::Graphics::NativeGpu::t_host_calls.s[h] - host0.s[h];
		k.host_n[h] += Libs::Graphics::NativeGpu::t_host_calls.n[h] - host0.n[h];
	}
#endif
	const double now = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
	if (since == 0) {
		since = now;
	} else if (now - since >= 10.0) {
		const double span = now - since;
		std::string  line;
		for (uint32_t i = 0; i < 8; i++) {
			if (kinds[i].n == 0) {
				continue;
			}
			char buf[200];
			std::snprintf(buf, sizeof(buf), " %s %.0f/s (%.0f%% <=64K) %.1f MiB/s %.2f ms/s (%.1f us each);", names[i],
			              static_cast<double>(kinds[i].n) / span, 100.0 * static_cast<double>(kinds[i].small) / static_cast<double>(kinds[i].n),
			              static_cast<double>(kinds[i].bytes) / span / 1048576.0, kinds[i].s * 1e3 / span,
			              kinds[i].s * 1e6 / static_cast<double>(kinds[i].n));
			line += buf;
			static const char* const host_names[6] = {"gem_va", "va_wait", "ioctl", "mmap", "mremap", "munmap"};
			for (int h = 0; h < 6; h++) {
				if (kinds[i].host_n[h] != 0) {
					std::snprintf(buf, sizeof(buf), " %s %.2f x %.0f us", host_names[h],
					              static_cast<double>(kinds[i].host_n[h]) / static_cast<double>(kinds[i].n),
					              kinds[i].host_s[h] * 1e6 / static_cast<double>(kinds[i].host_n[h]));
					line += buf;
				}
			}
			line += " |";
			kinds[i] = {};
		}
		std::fprintf(stderr, "amm stats:%s\n", line.c_str());
		since = now;
	}
	return r;
}

static int ExecuteAmmMapCommandTimed(const CommandBufferState::AmmMapCommand& command) {
	if (!ValidateAmmMapArgs(command.va, command.size)) {
		return LibKernel::KERNEL_ERROR_EINVAL;
	}

	switch (command.kind) {
		case AmmCommandKind::MapAuto:
			return LibKernel::Memory::MapAutomaticMemory(command.va, command.size, command.type,
			                                             NormalizeAmmProtection(command.prot));
		case AmmCommandKind::Unmap: return LibKernel::Memory::UnmapAmmMemory(command.va, command.size);
		case AmmCommandKind::MapPrt:
		case AmmCommandKind::UnmapToPrt:
			return LibKernel::Memory::ReserveAmmMemory(command.va, command.size);
		case AmmCommandKind::AllocatePrt:
			return LibKernel::Memory::CommitAmmMemory(command.va, command.size, command.type,
			                                          NormalizeAmmProtection(command.prot));
		case AmmCommandKind::MapDirect: break;
	}

	void* addr = reinterpret_cast<void*>(command.va);
	return LibKernel::Memory::KernelMapDirectMemory2(
	    &addr, command.size, command.type, NormalizeAmmProtection(command.prot), AMM_MAP_FIXED,
	    static_cast<int64_t>(command.dmem_offset), AMM_PAGE_SIZE);
}

static bool AppendCommandRecord(uint64_t command_buffer, CommandBufferState::CommandData command,
                                uint64_t record_size) {
	std::scoped_lock      lock(g_command_buffer_mutex);
	CommandBufferIterator it;
	if (!GetOrCreateCommandBufferStateLocked(command_buffer, &it)) {
		return false;
	}

	auto& state = it->second;
	if (!EnsureCommandBufferRecordSpace(command_buffer, &state, record_size)) {
		return false;
	}

	auto* record_addr    = reinterpret_cast<void*>(state.buffer + state.write_offset);
	std::memset(record_addr, 0, static_cast<size_t>(record_size));
	state.commands.push_back({state.write_offset, std::move(command)});
	return CommitCommandBufferRecord(command_buffer, &state, record_size);
}

static int ReadHostFileToGuest(uint32_t file_id, const std::filesystem::path& host_path, uint64_t file_offset,
                               uint64_t destination, uint64_t size, uint64_t* bytes_read);

static int ExecuteCommand(const CommandBufferState::Command& entry) {
	// Reads: CommandEngine issues them in pieces.
	if (const auto* payload =
	               std::get_if<CommandBufferState::KernelEventCommand>(&entry.data)) {
		const auto& command = *payload;
		const auto  eq      = static_cast<LibKernel::EventQueue::KernelEqueue>(command.eq);
		auto        result  = LibKernel::EventQueue::KernelTriggerEvent(
		    eq, static_cast<uintptr_t>(command.id), LibKernel::EventQueue::KERNEL_EVFILT_AMPR,
		    reinterpret_cast<void*>(command.data));
		if (result != OK) {
			LOGF("\tAPR submit event failed: eq=0x%016" PRIx64 ", id=%" PRId32
			     ", result=0x%08" PRIx32 "\n",
			     command.eq, command.id, static_cast<uint32_t>(result));
			return result;
		}
	} else if (const auto* payload =
	               std::get_if<CommandBufferState::WriteAddressCommand>(&entry.data)) {
		const auto& command = *payload;
		std::atomic_ref(*reinterpret_cast<uint64_t*>(command.address))
		    .store(command.value, std::memory_order_release);
	} else if (const auto* command =
	               std::get_if<CommandBufferState::WriteCounterCommand>(&entry.data)) {
		g_counters[command->index].store(command->value, std::memory_order_release);
	} else if (const auto* payload = std::get_if<CommandBufferState::AmmMapCommand>(&entry.data)) {
		const auto& command = *payload;
		const int   result  = ExecuteAmmMapCommand(command);

		if (result != OK) {
			LOGF("\tAMM submit command failed: kind=%u va=0x%016" PRIx64 " dmem=0x%016" PRIx64
			     " size=0x%016" PRIx64 " type=%" PRId32 " prot=0x%08" PRIx32 " result=0x%08" PRIx32
			     "\n",
			     static_cast<uint32_t>(command.kind), command.va, command.dmem_offset, command.size,
			     command.type, static_cast<uint32_t>(command.prot), static_cast<uint32_t>(result));
			return result;
		}
	}
	return OK;
}

struct Submission {
	std::vector<CommandBufferState::Command> commands;
	size_t                                   cursor    = 0; // the next command not yet issued (a read) or run
	void*                                    result    = nullptr;
	uint32_t                                 id        = 0;
	double                                   submitted = 0;
	uint32_t                                 priority  = 0;

	// Reads issued ahead of the cursor's position and not yet done, by command index.
	struct ReadState {
		const AprShared::HostFile* host_file   = nullptr;
		uint32_t                   pieces_left = 0;
		int                        result      = OK;
		uint64_t                   bytes_read  = 0;
	};
	std::vector<ReadState> reads;         // sized to commands on the first read
	std::vector<size_t>    in_flight;     // indices of the reads not done
	uint64_t               pending_bytes = 0;
	size_t                 error_index   = std::numeric_limits<size_t>::max(); // the first command that failed
	int                    error         = 0;
	bool                   busy          = false; // a worker runs the command at the cursor
	uint64_t               seq           = 0;     // the submit order across the AMM and APR queues
	double                 held          = 0;     // when the order between the queues first held the command at the cursor
	bool                   warned        = false;
	bool                   landed        = false; // at its end: the maps made by then are in the GPU's page tables
};

// The mapper's page-table updates land some 100 us after the call that made them. The mapper does not stand behind each:
// it goes on with its next command, and what may follow a map waits for the maps made by then: a read, before its bytes
// go into the pages, and whatever the title can see (an address or an event written, the end of a submission).
static std::atomic<uint64_t> g_maps_made {0}; // GemBacking's timeline point, written by the mapper's one worker

static bool MapsLanded(uint64_t maps) {
#if KYTY_PLATFORM == KYTY_PLATFORM_LINUX && KYTY_GEM_BACKING_SUPPORTED
	const auto* gem = maps != 0 ? LibKernel::Memory::GetGemBacking() : nullptr;
	return gem == nullptr || gem->VaLanded(maps);
#else
	(void)maps;
	return true;
#endif
}

static void WaitMapsLanded(uint64_t maps) {
#if KYTY_PLATFORM == KYTY_PLATFORM_LINUX && KYTY_GEM_BACKING_SUPPORTED
	if (const auto* gem = maps != 0 ? LibKernel::Memory::GetGemBacking() : nullptr; gem != nullptr) {
		(void)gem->WaitVaUpdates(50, maps);
	}
#else
	(void)maps;
#endif
}

// The AMM and APR queues as one consumer in submit order: a submit takes a number from one sequence for both.
// - A read of an APR stream is not issued while a mapper submit numbered below the stream still has a record to run
//   that changes the mapping or protection of the read's destination: the read lands where the map submitted first put
//   it.
// - A mapper record that changes a range does not run while an APR stream numbered below the mapper submit has a read
//   into an overlapping range not done (pending from its submit): a later map never pulls the memory from under an
//   earlier read.
// Only overlapping ranges wait. KYTY_AMM_APR_ORDER=0 turns both off.
static bool QueueOrderOn() {
	static const bool on = [] {
		const char* v = std::getenv("KYTY_AMM_APR_ORDER");
		return v == nullptr || v[0] != '0';
	}();
	return on;
}

class QueueOrder {
public:
	// Takes the submit's number and publishes its ranges: the map records of a mapper submit, the reads of a stream.
	uint64_t Register(bool mapper, const std::vector<CommandBufferState::Command>& commands) {
		Entry e;
		if (QueueOrderOn()) {
			for (size_t i = 0; i < commands.size(); i++) {
				uint64_t start = 0;
				uint64_t size  = 0;
				if (const auto* m = std::get_if<CommandBufferState::AmmMapCommand>(&commands[i].data); mapper && m != nullptr) {
					start = m->va;
					size  = m->size;
				} else if (const auto* r = std::get_if<CommandBufferState::ReadFileCommand>(&commands[i].data); !mapper && r != nullptr) {
					start = r->destination;
					size  = r->size;
				}
				if (size == 0) {
					continue;
				}
				const uint64_t end = start + size < start ? UINT64_MAX : start + size;
				e.ranges.push_back({i, start, end, false});
				e.lo = std::min(e.lo, start);
				e.hi = std::max(e.hi, end);
			}
		}
		std::scoped_lock lock(m_mutex);
		const uint64_t   seq = ++m_seq;
		if (!e.ranges.empty()) {
			(mapper ? m_mappers : m_streams).emplace(seq, std::move(e));
		}
		return seq;
	}

	// The mapper submit `seq` has run its commands before `cursor`.
	void MapperRan(uint64_t seq, size_t cursor) {
		std::scoped_lock lock(m_mutex);
		if (auto it = m_mappers.find(seq); it != m_mappers.end()) {
			auto& e = it->second;
			while (e.next < e.ranges.size() && e.ranges[e.next].index < cursor) {
				e.next++;
			}
			if (e.next == e.ranges.size()) {
				m_mappers.erase(it);
			}
		}
	}

	// The read at command `index` of the stream `seq` is done.
	void ReadDone(uint64_t seq, size_t index) {
		std::scoped_lock lock(m_mutex);
		if (auto it = m_streams.find(seq); it != m_streams.end()) {
			auto& e = it->second;
			for (auto& r: e.ranges) {
				if (r.index == index && !r.done) {
					r.done = true;
					e.next++; // here: the count of reads done
					break;
				}
			}
			if (e.next == e.ranges.size()) {
				m_streams.erase(it);
			}
		}
	}

	// A submit that ended, also by a failed command, holds nothing.
	void Done(bool mapper, uint64_t seq) {
		std::scoped_lock lock(m_mutex);
		(mapper ? m_mappers : m_streams).erase(seq);
	}

	// The mapper submit numbered below `before` with a record left to run that changes [start, end), 0 for none.
	uint64_t MapperHolds(uint64_t before, uint64_t start, uint64_t end) {
		std::scoped_lock lock(m_mutex);
		for (auto it = m_mappers.begin(); it != m_mappers.end() && it->first < before; ++it) {
			const auto& e = it->second;
			if (e.hi <= start || e.lo >= end) {
				continue;
			}
			for (size_t i = e.next; i < e.ranges.size(); i++) {
				if (e.ranges[i].start < end && start < e.ranges[i].end) {
					return it->first;
				}
			}
		}
		return 0;
	}

	// The APR stream numbered below `before` with a read into [start, end) not done, 0 for none.
	uint64_t ReadHolds(uint64_t before, uint64_t start, uint64_t end) {
		std::scoped_lock lock(m_mutex);
		for (auto it = m_streams.begin(); it != m_streams.end() && it->first < before; ++it) {
			const auto& e = it->second;
			if (e.hi <= start || e.lo >= end) {
				continue;
			}
			for (const auto& r: e.ranges) {
				if (!r.done && r.start < end && start < r.end) {
					return it->first;
				}
			}
		}
		return 0;
	}

private:
	struct Range {
		size_t   index;
		uint64_t start;
		uint64_t end;
		bool     done;
	};
	struct Entry {
		std::vector<Range> ranges;
		size_t             next = 0; // a mapper: the first record not run; a stream: the count of reads done
		uint64_t           lo   = UINT64_MAX;
		uint64_t           hi   = 0;
	};
	std::mutex                m_mutex;
	uint64_t                  m_seq = 0;
	std::map<uint64_t, Entry> m_mappers;
	std::map<uint64_t, Entry> m_streams;
};

static QueueOrder g_queue_order;

// KYTY_LOG_AMM=1: every command as the engine runs it, with the CLOCK_MONOTONIC time.
static bool LogAmm() {
	static const bool on = [] {
		const char* v = std::getenv("KYTY_LOG_AMM");
		return v != nullptr && v[0] == '1';
	}();
	return on;
}

static double NowSeconds() {
	return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static bool IsWaitSatisfied(const CommandBufferState::WaitCommand& wait) {
	const uint64_t value = wait.is_counter
	                           ? g_counters[wait.source].load(std::memory_order_acquire)
	                           : std::atomic_ref(*reinterpret_cast<uint64_t*>(wait.source))
	                                 .load(std::memory_order_acquire);
	// The compare modes of WaitOnCounter and WaitOnAddress, on 64-bit values (a counter reads as its 32 bits).
	switch (wait.compare) {
		case 0: return value == wait.value;
		case 1: return value > wait.value;
		case 2: return value < wait.value;
		case 3: return value != wait.value;
		case 4: return ((value - wait.value) >> 63u) == 0;
		case 5: return static_cast<int64_t>(value) > static_cast<int64_t>(wait.value);
		case 6: return static_cast<int64_t>(value) < static_cast<int64_t>(wait.value);
		default: return false;
	}
}

// The engine of a queue kind (APR, AMM): a ring of submissions per priority, each with its own cursor, so a wait or a
// barrier in one priority holds up no other. Submissions of one priority run in order: the next starts once the one
// before has completed.
//
// Within a submission the cursor issues file reads without waiting for them, up to kMaxPendingReads reads or
// kMaxPendingBytes bytes not done, as the I/O hardware keeps many in flight. A read whose destination overlaps a read
// of the submission not yet done waits for it, so the later bytes land last. A command that is not a read, and the end
// of the submission, wait for every read before them. The first command that fails ends the submission with its offset
// (reads already issued finish first).
//
// Reads go to the workers in pieces of up to kPiece bytes cut at kPiece boundaries of the file. A free worker takes a
// command that is not a read when one is ready, otherwise the next piece of the most urgent priority with pieces
// queued (the lower number), in order within a priority: an urgent read waits for one piece, not for the gigabytes of
// a less urgent stream.
class CommandEngine {
public:
	static constexpr uint64_t kPiece           = 256 * 1024;
	static constexpr size_t   kMaxPendingReads = 64;
	static constexpr uint64_t kMaxPendingBytes = 64ull * 1024 * 1024;

	CommandEngine(size_t priorities, uint32_t workers, const char* name, bool mapper)
	    : m_mapper(mapper), m_queues(priorities), m_pieces(priorities) {
		s_engines[mapper ? 1 : 0] = this;
		for (uint32_t i = 0; i < workers; i++) {
			m_workers.emplace_back([this, name](std::stop_token stop) {
#if KYTY_PLATFORM == KYTY_PLATFORM_LINUX && !defined(__APPLE__)
				pthread_setname_np(pthread_self(), name);
#else
				(void)name;
#endif
				Run(stop);
			});
		}
	}

	~CommandEngine() {
		{
			std::scoped_lock lock(m_mutex);
			for (auto& w: m_workers) {
				w.request_stop();
			}
		}
		m_cv.notify_all();
	}

	void Submit(uint32_t priority, Submission submission) {
		std::scoped_lock lock(m_mutex);
		submission.priority = priority;
		m_queues[priority].push_back(std::move(submission));
		m_events.fetch_add(1, std::memory_order_release);
		m_cv.notify_one();
	}

	// Something this engine may wait on moved in the other one: a counter written, a read done, a map run, a submit
	// complete. Lock-free (the other engine calls it under its own mutex): the event count makes a worker that is about to
	// sleep see it. Nobody is woken when nothing here waits: the pokes come with every read and every map.
	void Poke() {
		m_events.fetch_add(1);
		if (m_watchers.load() != 0) {
			m_cv.notify_one();
		}
	}

private:
	static constexpr size_t kNone = std::numeric_limits<size_t>::max();

	inline static CommandEngine* s_engines[2] = {}; // APR, AMM
	std::atomic<uint64_t>        m_events {0};      // submits and the other engine's pokes, for sleeping workers
	std::atomic<uint32_t>        m_watchers {0};    // workers asleep with a timer because a submission waits
	bool                         m_polling = false; // under m_mutex: one of them polls an address

	struct Piece {
		Submission* s;
		size_t      read; // command index
		uint64_t    offset;
		uint64_t    size;
		uint64_t    maps; // g_maps_made as the read was issued
	};

	static bool IsRead(const Submission& s, size_t index) {
		return std::holds_alternative<CommandBufferState::ReadFileCommand>(s.commands[index].data);
	}
	static const CommandBufferState::ReadFileCommand& Read(const Submission& s, size_t index) {
		return std::get<CommandBufferState::ReadFileCommand>(s.commands[index].data);
	}

	void Complete(const Submission& submission, int result, uint32_t error_offset) {
		g_queue_order.Done(m_mapper, submission.seq);
		PokeOther();
		AprShared::WriteResult(submission.result, result, error_offset);
		AprShared::SetSubmissionComplete(submission.id);
		if (LogAmm()) {
			const double t = NowSeconds();
			std::fprintf(stderr, "amm %.6f %llu ms %p done %zu commands prio %u %.3f ms after submit\n", t,
			             static_cast<unsigned long long>(Loader::Timer::GetTimeMs()), static_cast<const void*>(this),
			             submission.commands.size(), submission.priority, (t - submission.submitted) * 1000.0);
		}
	}

	// Nothing left to issue or run: the last command is past, or one failed.
	static bool Ended(const Submission& s) { return s.error_index != kNone || s.cursor == s.commands.size(); }

	static void Fail(Submission& s, size_t index, int result) {
		if (index < s.error_index) {
			s.error_index = index;
			s.error       = result;
		}
	}

	// Under m_mutex: issues the reads at the cursor that may go, as pieces. False when the read at the cursor waits
	// (the pending limits, an overlap) or failed.
	bool IssueReads(Submission& s, std::deque<Piece>& pieces, bool* waiting) {
		while (s.cursor < s.commands.size() && IsRead(s, s.cursor)) {
			const auto& r = Read(s, s.cursor);
			if (s.in_flight.size() >= kMaxPendingReads || (s.pending_bytes != 0 && s.pending_bytes + r.size > kMaxPendingBytes)) {
				return false;
			}
			if (r.size != 0 && QueueOrderOn() &&
			    Held(s, g_queue_order.MapperHolds(s.seq, r.destination, r.destination + r.size), r.destination, r.size)) {
				*waiting = true;
				return false;
			}
			for (size_t k: s.in_flight) {
				const auto& o = Read(s, k);
				if (r.size != 0 && o.size != 0 && r.destination < o.destination + o.size && o.destination < r.destination + r.size) {
					return false;
				}
			}
			if (s.reads.empty()) {
				s.reads.resize(s.commands.size());
			}
			auto& state = s.reads[s.cursor];
			int   bad   = OK;
			state.host_file = AprShared::TryGetHostFile(r.file_id);
			if (state.host_file == nullptr) {
				LOGF("\tAPR submit failed for unknown file id: 0x%08" PRIx32 "\n", r.file_id);
				bad = LibKernel::KERNEL_ERROR_ENOENT;
			} else if (r.size != 0 && !AprShared::IsValidGuestRange(r.destination, r.size, true)) {
				bad = LibKernel::KERNEL_ERROR_EFAULT;
			}
			if (bad != OK) {
				LogCommand(s.commands[s.cursor], bad, s.priority);
				Fail(s, s.cursor, bad);
				return false;
			}
			if (r.size == 0) {
				LogCommand(s.commands[s.cursor], OK, s.priority);
				s.cursor++;
				continue;
			}
			const uint64_t maps = g_maps_made.load(std::memory_order_acquire);
			for (uint64_t at = 0; at < r.size;) {
				const uint64_t next = std::min(r.size, (r.file_offset + at) / kPiece * kPiece + kPiece - r.file_offset);
				pieces.push_back({&s, s.cursor, at, next - at, maps});
				state.pieces_left++;
				at = next;
			}
			s.in_flight.push_back(s.cursor);
			s.pending_bytes += r.size;
			s.cursor++;
		}
		return true;
	}

	// Under m_mutex: moves the priority's submissions on as far as they go without a worker; returns the submission
	// whose command at the cursor (not a read) is ready to run, or whose end waits for maps to land (Ended), or nullptr.
	// Sets `waiting` when one waits on a value (CPU and GPU fence writes do not notify the engine).
	Submission* Advance(std::deque<Submission>& q, std::deque<Piece>& pieces, bool* waiting, bool* poll) {
		while (!q.empty()) {
			Submission& s = q.front();
			if (s.busy) {
				return nullptr;
			}
			if (s.error_index == kNone) {
				IssueReads(s, pieces, waiting);
			}
			if (!s.in_flight.empty()) {
				return nullptr; // a barrier, the end or a failure waits for the reads before it
			}
			if (Ended(s) && !s.landed && !MapsLanded(g_maps_made.load(std::memory_order_acquire))) {
				s.busy = true;
				return &s; // Run waits for them without the lock
			}
			if (s.error_index != kNone) {
				Complete(s, s.error, static_cast<uint32_t>(s.commands[s.error_index].record_offset));
				q.pop_front();
				continue;
			}
			if (s.cursor == s.commands.size()) {
				Complete(s, OK, 0);
				q.pop_front();
				continue;
			}
			if (IsRead(s, s.cursor)) {
				return nullptr;
			}
			if (const auto* wait = std::get_if<CommandBufferState::WaitCommand>(&s.commands[s.cursor].data);
			    wait != nullptr && !IsWaitSatisfied(*wait)) {
				*waiting = true;
				// A counter only the engines write: its writer pokes. An address the CPU or the GPU writes: polled.
				*poll = *poll || !wait->is_counter;
				return nullptr;
			}
			if (const auto* m = std::get_if<CommandBufferState::AmmMapCommand>(&s.commands[s.cursor].data);
			    m_mapper && m != nullptr && m->size != 0 && QueueOrderOn() &&
			    Held(s, g_queue_order.ReadHolds(s.seq, m->va, m->va + m->size), m->va, m->size)) {
				*waiting = true;
				return nullptr;
			}
			s.busy = true;
			return &s;
		}
		return nullptr;
	}

	// Under m_mutex: a piece is done.
	void PieceDone(const Piece& piece, int result, uint64_t bytes_read) {
		Submission& s     = *piece.s;
		auto&       state = s.reads[piece.read];
		if (result != OK && state.result == OK) {
			state.result = result;
		}
		state.bytes_read += bytes_read;
		if (--state.pieces_left != 0) {
			return;
		}
		const auto& r = Read(s, piece.read);
		std::erase(s.in_flight, piece.read);
		g_queue_order.ReadDone(s.seq, piece.read);
		s.pending_bytes -= r.size;
		LogCommand(s.commands[piece.read], state.result, s.priority);
		static std::atomic<uint32_t> s_logged_dlc_reads {0};
		if (state.host_file != nullptr && state.host_file->is_dlc_pak && s_logged_dlc_reads.fetch_add(1) < 32) {
			LOGF("\tAPR read dlc: id=0x%08" PRIx32 ", offset=0x%016" PRIx64 ", size=0x%016" PRIx64 ", read=0x%016" PRIx64
			     ", result=0x%08" PRIx32 "\n",
			     r.file_id, r.file_offset, r.size, state.bytes_read, static_cast<uint32_t>(state.result));
		}
		if (state.result != OK) {
			LOGF("\tAPR submit read failed: id=0x%08" PRIx32 ", result=0x%08" PRIx32 ", path=%s\n", r.file_id,
			     static_cast<uint32_t>(state.result),
			     state.host_file != nullptr ? Common::PathToString(state.host_file->path).c_str() : "");
			Fail(s, piece.read, state.result);
		}
		state.host_file = nullptr;
	}

	// The other engine, poked when this one moves on something it may wait for.
	void PokeOther() const {
		if (CommandEngine* other = s_engines[m_mapper ? 0 : 1]; other != nullptr) {
			other->Poke();
		}
	}

	// Under m_mutex: the caller is about to leave it for a while; with pieces queued the next worker wakes.
	void WakeForPieces() {
		if (std::any_of(m_pieces.begin(), m_pieces.end(), [](const auto& pieces) { return !pieces.empty(); })) {
			m_events.fetch_add(1, std::memory_order_release); // a sleeper's predicate sees work
			m_cv.notify_one();
		}
	}

	// Workers wake one at a time: the one that finishes a piece or a command goes on itself, and one that takes a piece
	// with more queued wakes the next. A submission waiting on a counter or on the other queue sleeps until the other
	// engine pokes; only a wait on an address (written by the CPU or the GPU) is polled, every 100 us. One sleeper
	// watches for that, and without a poll still looks every 2 ms; the others sleep until there is work.
	void Run(const std::stop_token& stop) {
		std::unique_lock lock(m_mutex);
		while (!stop.stop_requested()) {
			const uint64_t seen    = m_events.load(std::memory_order_acquire);
			bool           waiting = false;
			bool           poll    = false;
			Submission*    barrier = nullptr;
			for (size_t p = 0; p < m_queues.size() && barrier == nullptr; p++) {
				barrier = Advance(m_queues[p], m_pieces[p], &waiting, &poll);
			}
			if (barrier != nullptr) {
				if (Ended(*barrier)) {
					WakeForPieces();
					lock.unlock();
					WaitMapsLanded(g_maps_made.load(std::memory_order_acquire));
					lock.lock();
					barrier->busy   = false;
					barrier->landed = true;
					continue;
				}
				if (m_mapper && std::holds_alternative<CommandBufferState::AmmMapCommand>(barrier->commands[barrier->cursor].data)) {
					constexpr size_t kMaxAmmBatch = 64;
					const size_t     start        = barrier->cursor;
					size_t           end          = start + 1;
					while (end < barrier->commands.size() && end - start < kMaxAmmBatch) {
						const auto* next = std::get_if<CommandBufferState::AmmMapCommand>(&barrier->commands[end].data);
						if (next == nullptr) {
							break;
						}
						if (next->size != 0 && QueueOrderOn() &&
						    g_queue_order.ReadHolds(barrier->seq, next->va, next->va + next->size) != 0) {
							break;
						}
						end++;
					}
					lock.unlock();
					size_t failed_at = kNone;
					int    failed_rc = OK;
					size_t ran       = 0;
					{
#if KYTY_PLATFORM == KYTY_PLATFORM_LINUX && KYTY_GEM_BACKING_SUPPORTED
						Libs::Graphics::NativeGpu::GemBacking::DeferVaSync defer_va(LibKernel::Memory::GetGemBacking());
#endif
						for (size_t i = start; i < end; i++) {
							const auto& cmd = barrier->commands[i];
							const int   rc  = ExecuteCommand(cmd);
							LogCommand(cmd, rc, barrier->priority);
							ran++;
							if (rc != OK) {
								failed_at = i;
								failed_rc = rc;
								break;
							}
						}
#if KYTY_PLATFORM == KYTY_PLATFORM_LINUX && KYTY_GEM_BACKING_SUPPORTED
						if (const uint64_t maps = defer_va.Take(); maps != 0) {
							g_maps_made.store(maps, std::memory_order_release);
						}
#endif
					}
					lock.lock();
					barrier->busy = false;
					if (failed_at != kNone) {
						Fail(*barrier, failed_at, failed_rc);
					}
					barrier->cursor += ran;
					g_queue_order.MapperRan(barrier->seq, barrier->cursor);
					PokeOther();
					continue;
				}
				const auto& command = barrier->commands[barrier->cursor];
				const bool  counter = std::holds_alternative<CommandBufferState::WriteCounterCommand>(command.data);
				const bool  seen    = std::holds_alternative<CommandBufferState::WriteAddressCommand>(command.data) ||
				                  std::holds_alternative<CommandBufferState::KernelEventCommand>(command.data);
				if (seen) {
					WakeForPieces();
				}
				lock.unlock();
				if (seen) {
					WaitMapsLanded(g_maps_made.load(std::memory_order_acquire));
				}
				const int result = ExecuteCommand(command);
				LogCommand(command, result, barrier->priority);
				lock.lock();
				barrier->busy = false;
				if (result != OK) {
					Fail(*barrier, barrier->cursor, result);
				}
				barrier->cursor++;
				if (m_mapper) {
					g_queue_order.MapperRan(barrier->seq, barrier->cursor);
				}
				if (counter || m_mapper) {
					PokeOther();
				}
				continue;
			}
			auto queue = std::find_if(m_pieces.begin(), m_pieces.end(), [](const auto& pieces) { return !pieces.empty(); });
			if (queue == m_pieces.end()) {
				const auto moved = [&] { return stop.stop_requested() || m_events.load() != seen; };
				if (waiting && (m_watchers.load() == 0 || (poll && !m_polling))) {
					m_watchers.fetch_add(1);
					m_polling = m_polling || poll;
					m_cv.wait_for(lock, poll ? std::chrono::microseconds(100) : std::chrono::microseconds(2000), moved);
					m_polling = m_polling && !poll;
					m_watchers.fetch_sub(1);
				} else {
					m_cv.wait(lock, moved);
				}
				continue;
			}
			const Piece piece = queue->front();
			queue->pop_front();
			if (poll && !m_polling) { // an address nobody watches meanwhile
				m_events.fetch_add(1, std::memory_order_release); // a sleeper's predicate sees work
				m_cv.notify_one();
			} else {
				WakeForPieces(); // more to read
			}
			const auto& r         = Read(*piece.s, piece.read);
			const auto* host_file = piece.s->reads[piece.read].host_file;
			lock.unlock();
			WaitMapsLanded(piece.maps);
			uint64_t  bytes_read = 0;
			const int result     = host_file != nullptr
			                           ? ReadHostFileToGuest(r.file_id, host_file->path, r.file_offset + piece.offset,
			                                                 r.destination + piece.offset, piece.size, &bytes_read)
			                           : LibKernel::KERNEL_ERROR_ENOENT;
			lock.lock();
			PieceDone(piece, result, bytes_read);
			if (!m_mapper) {
				PokeOther(); // a map may wait for this read (QueueOrder)
			}
		}
	}

	// Under m_mutex: whether the command at the cursor of `s` (on [va, va + size)) waits for the submit `holder` of the
	// other queue (0: none). Logs the hold and its end with KYTY_LOG_AMM=1, and always a hold over 1 s.
	bool Held(Submission& s, uint64_t holder, uint64_t va, uint64_t size) const {
		if (holder == 0 && s.held == 0) {
			return false;
		}
		const double now = NowSeconds();
		if (holder == 0) {
			if (LogAmm()) {
				std::fprintf(stderr, "amq %.6f %s seq %llu va 0x%llx released after %.3f ms\n", now, m_mapper ? "map" : "read",
				             static_cast<unsigned long long>(s.seq), static_cast<unsigned long long>(va), (now - s.held) * 1000.0);
			}
			s.held   = 0;
			s.warned = false;
			return false;
		}
		if (s.held == 0) {
			s.held = now;
			if (LogAmm()) {
				std::fprintf(stderr, "amq %.6f %s seq %llu va 0x%llx size 0x%llx held by %s seq %llu\n", now, m_mapper ? "map" : "read",
				             static_cast<unsigned long long>(s.seq), static_cast<unsigned long long>(va),
				             static_cast<unsigned long long>(size), m_mapper ? "read" : "map", static_cast<unsigned long long>(holder));
			}
		} else if (!s.warned && now - s.held > 1.0) {
			s.warned = true;
			std::fprintf(stderr, "amm: %s of submit %llu at 0x%llx (+0x%llx) held over 1 s by %s submit %llu\n",
			             m_mapper ? "mapper record" : "APR read", static_cast<unsigned long long>(s.seq),
			             static_cast<unsigned long long>(va), static_cast<unsigned long long>(size), m_mapper ? "APR" : "mapper",
			             static_cast<unsigned long long>(holder));
		}
		return true;
	}

	void LogCommand(const CommandBufferState::Command& entry, int result, uint32_t priority) const {
		if (!LogAmm()) {
			return;
		}
		const double t = NowSeconds();
		if (const auto* m = std::get_if<CommandBufferState::AmmMapCommand>(&entry.data)) {
			std::fprintf(stderr, "amm %.6f %p map kind %u va 0x%llx size 0x%llx dmem 0x%llx type %d prot 0x%x -> 0x%x\n", t,
			             static_cast<const void*>(this), static_cast<unsigned>(m->kind), static_cast<unsigned long long>(m->va),
			             static_cast<unsigned long long>(m->size), static_cast<unsigned long long>(m->dmem_offset), m->type,
			             static_cast<unsigned>(m->prot), static_cast<unsigned>(result));
		} else if (const auto* w = std::get_if<CommandBufferState::WaitCommand>(&entry.data)) {
			std::fprintf(stderr, "amm %.6f %p wait %s 0x%llx cmp %u value 0x%llx\n", t, static_cast<const void*>(this),
			             w->is_counter ? "counter" : "address", static_cast<unsigned long long>(w->source), static_cast<unsigned>(w->compare),
			             static_cast<unsigned long long>(w->value));
		} else if (const auto* a = std::get_if<CommandBufferState::WriteAddressCommand>(&entry.data)) {
			std::fprintf(stderr, "amm %.6f %p write 0x%llx = 0x%llx\n", t, static_cast<const void*>(this),
			             static_cast<unsigned long long>(a->address), static_cast<unsigned long long>(a->value));
		} else if (const auto* c = std::get_if<CommandBufferState::WriteCounterCommand>(&entry.data)) {
			std::fprintf(stderr, "amm %.6f %p counter %u = 0x%x\n", t, static_cast<const void*>(this), static_cast<unsigned>(c->index),
			             c->value);
		} else if (const auto* r = std::get_if<CommandBufferState::ReadFileCommand>(&entry.data)) {
			std::filesystem::path host_path;
			AprShared::TryGetHostPath(r->file_id, &host_path);
			std::fprintf(stderr, "amm %.6f %llu ms %p read file 0x%x dst 0x%llx size 0x%llx -> 0x%x off 0x%llx prio %u %s\n", t,
			             static_cast<unsigned long long>(Loader::Timer::GetTimeMs()), static_cast<const void*>(this), r->file_id, static_cast<unsigned long long>(r->destination),
			             static_cast<unsigned long long>(r->size), static_cast<unsigned>(result),
			             static_cast<unsigned long long>(r->file_offset), priority, host_path.filename().string().c_str());
		}
	}

	const bool                          m_mapper;
	std::mutex                          m_mutex;
	std::condition_variable             m_cv;
	std::vector<std::deque<Submission>> m_queues;
	std::vector<std::deque<Piece>>      m_pieces; // the pieces of each priority's reads, in order
	std::vector<std::jthread>           m_workers;
};

static int QueueCommandBuffer(Engine engine, uint64_t command_buffer, uint32_t bytes,
                              uint32_t priority, void* result, uint32_t* out_submission_id) {
	const bool amm = engine == Engine::Amm;
	if (command_buffer == 0 || priority > (amm ? 2u : 6u)) {
		return LibKernel::KERNEL_ERROR_EINVAL;
	}
	if ((result != nullptr &&
	     !AprShared::IsValidGuestRange(reinterpret_cast<uint64_t>(result),
	                                   sizeof(AprShared::ResultBuffer), true)) ||
	    (out_submission_id != nullptr &&
	     !AprShared::IsValidGuestRange(reinterpret_cast<uint64_t>(out_submission_id),
	                                   sizeof(uint32_t), true))) {
		return LibKernel::KERNEL_ERROR_EFAULT;
	}
	CommandBufferState state {};
	if (!TryGetCommandBufferState(command_buffer, &state)) {
		return LibKernel::KERNEL_ERROR_EFAULT;
	}
	const uint64_t end = amm ? bytes : state.write_offset;
	if (end == 0 || end > state.write_offset) {
		return LibKernel::KERNEL_ERROR_EINVAL;
	}
	state.commands.erase(std::lower_bound(state.commands.begin(), state.commands.end(), end,
	                                      [](const auto& command, uint64_t offset) {
		                                      return command.record_offset < offset;
	                                      }),
	                     state.commands.end());
	const uint32_t id = out_submission_id != nullptr ? AprShared::AllocateSubmissionId() : 0;
	if (out_submission_id != nullptr) {
		AprShared::WriteGuest(reinterpret_cast<uint64_t>(out_submission_id), id);
	}
	// KYTY_APR_WORKERS=N: N threads run the APR engine's reads (8 by default).
	static const uint32_t apr_workers = [] {
		const char*         v = std::getenv("KYTY_APR_WORKERS");
		const unsigned long n = v != nullptr ? std::strtoul(v, nullptr, 0) : 0ul;
		return n >= 1 && n <= 32 ? static_cast<uint32_t>(n) : 8u;
	}();
	static CommandEngine apr_engine(7, apr_workers, "kyty-apr", false);
	static CommandEngine amm_engine(3, 1, "kyty-amm", true);
	Submission submission;
	submission.seq = g_queue_order.Register(amm, state.commands);
	if (LogAmm()) {
		std::fprintf(stderr, "amq %.6f %s seq %llu prio %u %zu commands\n", NowSeconds(), amm ? "submit-amm" : "submit-apr",
		             static_cast<unsigned long long>(submission.seq), priority, state.commands.size());
	}
	submission.commands  = std::move(state.commands);
	submission.result    = result;
	submission.id        = id;
	submission.submitted = LogAmm() ? NowSeconds() : 0.0;
	(amm ? amm_engine : apr_engine).Submit(priority, std::move(submission));
	return OK;
}

static bool AdvanceCommandBuffer(uint64_t command_buffer, uint64_t record_size) {
	std::scoped_lock      lock(g_command_buffer_mutex);
	CommandBufferIterator it;
	if (!GetOrCreateCommandBufferStateLocked(command_buffer, &it)) {
		return false;
	}

	auto& state = it->second;
	if (!EnsureCommandBufferRecordSpace(command_buffer, &state, record_size)) {
		return false;
	}

	std::memset(reinterpret_cast<void*>(state.buffer + state.write_offset), 0,
	            static_cast<size_t>(record_size));
	return CommitCommandBufferRecord(command_buffer, &state, record_size);
}

#if KYTY_PLATFORM != KYTY_PLATFORM_WINDOWS
// KYTY_APR_DIRECT=1: APR reads go from the disk to the title's buffer without the page cache, as the PS5's
// APR does (its reads are device to title memory; the console has no host cache). On the BC-250 a big title keeps
// ~12 GiB resident and leaves the host ~3 GB, so a buffered read path kept refilling and evicting a page cache that
// could not hold the title's re-reads anyway. O_DIRECT cannot read into the title's buffers (GPU buffer mappings
// cannot be pinned), so each APR thread reads into an aligned buffer of its own and copies.
static bool AprDirect() {
	static const bool on = [] {
		const char* v = std::getenv("KYTY_APR_DIRECT");
		return v != nullptr && v[0] == '1';
	}();
	return on;
}

// The host files of APR reads, opened at their first read and kept open: a title's reads come by the thousand a second
// from a few hundred files, and pread serves them from any thread. fd -1: an archive member or a file that did not open
// (read the old way, which reports it). `direct`: opened with O_DIRECT (AprDirect, where the file system takes it).
struct AprFile {
	int  fd     = -1;
	bool direct = false;
};
static AprFile AprHostFd(uint32_t file_id, const std::filesystem::path& host_path) {
	static std::mutex                            mutex;
	static std::unordered_map<uint32_t, AprFile> fds;
	std::scoped_lock                             lock(mutex);
	if (auto it = fds.find(file_id); it != fds.end()) {
		return it->second;
	}
	if (fds.size() >= 512 || Common::IsArchivePath(host_path)) {
		return {};
	}
	AprFile f;
	if (AprDirect()) {
		f.fd     = ::open(host_path.c_str(), O_RDONLY | O_CLOEXEC | O_DIRECT);
		f.direct = f.fd >= 0;
	}
	if (f.fd < 0) {
		f.fd = ::open(host_path.c_str(), O_RDONLY | O_CLOEXEC);
		// KYTY_APR_FADVISE=random (default) | normal | sequential: the access hint for a buffered file. The title's
		// streamer reads small pieces spread over huge files, and the page cache's read-ahead (read_ahead_kb) then
		// read data nobody asked for, where the PS5's APR reads only what is asked, from the device to memory.
		static const int advice = [] {
			const char* v = std::getenv("KYTY_APR_FADVISE");
			if (v != nullptr && std::strcmp(v, "normal") == 0) {
				return POSIX_FADV_NORMAL;
			}
			if (v != nullptr && std::strcmp(v, "sequential") == 0) {
				return POSIX_FADV_SEQUENTIAL;
			}
			return POSIX_FADV_RANDOM;
		}();
		if (f.fd >= 0 && advice != POSIX_FADV_NORMAL) {
			::posix_fadvise(f.fd, 0, 0, advice);
		}
	}
	if (f.fd >= 0) {
		fds.emplace(file_id, f);
	}
	return f;
}

// O_DIRECT reads of [file_offset, file_offset + size) into the title's memory: whole 4 KiB blocks into this thread's
// aligned buffer, the asked bytes copied out (a copy takes a fault on a page Kyty keeps protected the way a CPU store
// does). False: the file system refused the direct read (EINVAL) before anything was read; the caller reads buffered.
static bool PreadDirectToGuest(int fd, uint64_t file_offset, uint64_t destination, uint64_t size, uint64_t* bytes_read) {
	constexpr uint64_t kAlign = 4096;
	constexpr uint64_t kSpan  = 4ull << 20u;
	struct Aligned {
		uint8_t* p = nullptr;
		~Aligned() { std::free(p); }
	};
	static thread_local Aligned buffer;
	if (buffer.p == nullptr) {
		buffer.p = static_cast<uint8_t*>(std::aligned_alloc(kAlign, kSpan));
		if (buffer.p == nullptr) {
			return false;
		}
	}
	while (*bytes_read < size) {
		const uint64_t at   = file_offset + *bytes_read;
		const uint64_t from = at & ~(kAlign - 1u);
		const uint64_t head = at - from;
		const uint64_t want = std::min<uint64_t>(kSpan, (head + (size - *bytes_read) + kAlign - 1u) & ~(kAlign - 1u));
		const ssize_t  n    = ::pread(fd, buffer.p, static_cast<size_t>(want), static_cast<off_t>(from));
		if (n < 0 && errno == EINTR) {
			continue;
		}
		if (n < 0) {
			return !(errno == EINVAL && *bytes_read == 0);
		}
		if (static_cast<uint64_t>(n) <= head) {
			return true; // end of file
		}
		const uint64_t take = std::min<uint64_t>(static_cast<uint64_t>(n) - head, size - *bytes_read);
		std::memcpy(reinterpret_cast<void*>(destination + *bytes_read), buffer.p + head, static_cast<size_t>(take));
		*bytes_read += take;
		if (static_cast<uint64_t>(n) < want) {
			return true; // a short read: end of file
		}
	}
	return true;
}

// KYTY_APR_ALIAS=0: reads go to the title's own CPU mapping. By default they go to the backing's permanent alias: the
// title's mapping of a streamed range lives for one read, and filling it cost a page fault for every few pages. Only with
// the order between the AMM and APR queues (QueueOrder), which keeps the range mapped until its reads are done.
static bool AprAlias() {
	static const bool on = [] {
		const char* v = std::getenv("KYTY_APR_ALIAS");
		return (v == nullptr || v[0] != '0') && QueueOrderOn();
	}();
	return on;
}

// Reads into guest memory; a destination the kernel cannot write (EFAULT: a page Kyty keeps protected) goes
// through a buffer, so the copy takes the fault the way a CPU store does.
static void PreadToGuest(int fd, uint64_t file_offset, uint64_t destination, uint64_t size, uint64_t* bytes_read) {
	static thread_local std::vector<uint8_t> buffer;
	while (*bytes_read < size) {
		const uint64_t left = size - *bytes_read;
		const auto     at   = static_cast<off_t>(file_offset + *bytes_read);
		const uint64_t to   = destination + *bytes_read;
		uint64_t       run  = 0;
		void*          host = AprAlias() ? LibKernel::Memory::BeginDeviceWrite(to, left, &run) : nullptr;
		ssize_t        n    = ::pread(fd, host != nullptr ? host : reinterpret_cast<void*>(to),
		                              static_cast<size_t>(std::min<uint64_t>(host != nullptr ? run : left, 1ull << 30u)), at);
		if (n > 0 && host != nullptr) {
			LibKernel::Memory::EndDeviceWrite(to, static_cast<uint64_t>(n));
		}
		if (n < 0 && errno == EINTR) {
			continue;
		}
		if (n < 0 && errno == EFAULT) {
			const auto request = static_cast<size_t>(std::min<uint64_t>(left, APR_HOST_READ_CHUNK_SIZE));
			if (buffer.size() < request) {
				buffer.resize(request);
			}
			n = ::pread(fd, buffer.data(), request, at);
			if (n > 0) {
				std::memcpy(reinterpret_cast<void*>(to), buffer.data(), static_cast<size_t>(n));
			}
		}
		if (n <= 0) {
			return;
		}
		*bytes_read += static_cast<uint64_t>(n);
	}
}
#endif

static int ReadHostFileToGuest(uint32_t file_id, const std::filesystem::path& host_path, uint64_t file_offset,
                               uint64_t destination, uint64_t size, uint64_t* bytes_read) {
	if (bytes_read == nullptr) {
		return LibKernel::KERNEL_ERROR_EINVAL;
	}

	*bytes_read = 0;
	if (size == 0) {
		return OK;
	}
	if (!AprShared::IsValidGuestRange(destination, size, true)) {
		return LibKernel::KERNEL_ERROR_EFAULT;
	}
#if KYTY_PLATFORM != KYTY_PLATFORM_WINDOWS
	if (const AprFile f = AprHostFd(file_id, host_path); f.fd >= 0) {
		if (!f.direct || !PreadDirectToGuest(f.fd, file_offset, destination, size, bytes_read)) {
			if (f.direct) {
				// The file system refused O_DIRECT for this read: read it through a descriptor without it.
				static std::mutex                        mutex;
				static std::unordered_map<uint32_t, int> buffered;
				int                                      fd = -1;
				{
					std::scoped_lock lock(mutex);
					auto [it, fresh] = buffered.try_emplace(file_id, -1);
					if (fresh) {
						it->second = ::open(host_path.c_str(), O_RDONLY | O_CLOEXEC);
					}
					fd = it->second;
				}
				if (fd >= 0) {
					PreadToGuest(fd, file_offset, destination, size, bytes_read);
				}
			} else {
				PreadToGuest(f.fd, file_offset, destination, size, bytes_read);
			}
		}
		return OK;
	}
#else
	(void)file_id;
#endif

	Common::File file;
	if (!file.Open(host_path, Common::File::Mode::Read)) {
		LOGF("\tAPR read missing host file: %s\n", Common::PathToString(host_path).c_str());
		return LibKernel::KERNEL_ERROR_ENOENT;
	}
	const auto file_size = file.Size();
	if (file_offset >= file_size) {
		file.Close();
		return OK;
	}
	if (!file.Seek(file_offset)) {
		file.Close();
		return LibKernel::KERNEL_ERROR_EINVAL;
	}

	const auto readable = std::min<uint64_t>(size, file_size - file_offset);
	if (readable == 0) {
		file.Close();
		return OK;
	}

	static thread_local std::vector<uint8_t> buffer;
	const auto buffer_size = static_cast<size_t>(std::min<uint64_t>(APR_HOST_READ_CHUNK_SIZE, readable));
	if (buffer.size() < buffer_size) {
		buffer.resize(buffer_size);
	}
	while (*bytes_read < readable) {
		const auto request =
		    static_cast<uint32_t>(std::min<uint64_t>(buffer.size(), readable - *bytes_read));
		uint32_t read = 0;
		file.Read(buffer.data(), request, &read);
		if (read == 0) {
			break;
		}
		std::memcpy(reinterpret_cast<void*>(destination + *bytes_read), buffer.data(), read);
		*bytes_read += read;
	}

	file.Close();
	return OK;
}

static int KYTY_SYSV_ABI CommandBufferConstructor(void* command_buffer) {
	PRINT_NAME();

	if (command_buffer == nullptr) {
		return OK;
	}

	return InitializeBaseCommandBuffer(reinterpret_cast<uint64_t>(command_buffer))
	           ? OK
	           : LibKernel::KERNEL_ERROR_EFAULT;
}

static int KYTY_SYSV_ABI AprCommandBufferConstructor(void* command_buffer, void* reserved_state0,
                                                     void* reserved_state1) {
	PRINT_NAME();

	if (command_buffer == nullptr) {
		return OK;
	}

	return InitializeAprReservedState(reinterpret_cast<uint64_t>(command_buffer),
	                                  reinterpret_cast<uint64_t>(reserved_state0),
	                                  reinterpret_cast<uint64_t>(reserved_state1))
	           ? OK
	           : LibKernel::KERNEL_ERROR_EFAULT;
}

static int KYTY_SYSV_ABI AprCommandBufferDestructor(void* command_buffer) {
	PRINT_NAME();

	if (command_buffer == nullptr) {
		return OK;
	}

	const auto       command_buffer_addr = reinterpret_cast<uint64_t>(command_buffer);
	std::scoped_lock lock(g_command_buffer_mutex);
	EraseCommandBufferStateLocked(command_buffer_addr);
	return OK;
}

static int KYTY_SYSV_ABI CommandBufferDestructor(void* command_buffer) {
	PRINT_NAME();

	if (command_buffer == nullptr) {
		return OK;
	}

	const auto       command_buffer_addr = reinterpret_cast<uint64_t>(command_buffer);
	std::scoped_lock lock(g_command_buffer_mutex);
	EraseCommandBufferStateLocked(command_buffer_addr);
	return OK;
}

static int KYTY_SYSV_ABI CommandBufferSetBuffer(void* command_buffer, void* buffer, uint32_t size) {
	PRINT_NAME();

	if (command_buffer == nullptr) {
		return LibKernel::KERNEL_ERROR_EINVAL;
	}

	const auto command_buffer_addr = reinterpret_cast<uint64_t>(command_buffer);
	if (!ValidateCommandBufferHeader(command_buffer_addr)) {
		return LibKernel::KERNEL_ERROR_EFAULT;
	}
	if (buffer == nullptr || (reinterpret_cast<uint64_t>(buffer) & 0x3u) != 0 || size == 0 ||
	    size > COMMAND_BUFFER_SIZE_MAX || (size & 0x3u) != 0) {
		return LibKernel::KERNEL_ERROR_EINVAL;
	}

	const auto old_buffer =
	    ReadCommandBufferUnchecked<uint64_t>(command_buffer_addr + COMMAND_BUFFER_DATA_OFFSET);
	if (old_buffer != 0) {
		return LibKernel::KERNEL_ERROR_EBUSY;
	}

	if (!WriteCommandBufferPointers(command_buffer_addr, reinterpret_cast<uint64_t>(buffer),
	                                size)) {
		return LibKernel::KERNEL_ERROR_EFAULT;
	}

	WriteCommandBufferUnchecked(command_buffer_addr + COMMAND_BUFFER_NUM_OFFSET, int32_t {0});
	return OK;
}

static int KYTY_SYSV_ABI CommandBufferReset(void* command_buffer) {
	PRINT_NAME();

	if (command_buffer == nullptr) {
		return LibKernel::KERNEL_ERROR_EPERM;
	}

	const auto         command_buffer_addr = reinterpret_cast<uint64_t>(command_buffer);
	CommandBufferState state {};
	if (!TryGetCommandBufferState(command_buffer_addr, &state)) {
		return LibKernel::KERNEL_ERROR_EFAULT;
	}
	if (state.buffer == 0) {
		return LibKernel::KERNEL_ERROR_EPERM;
	}

	if (!WriteCommandBufferPointers(command_buffer_addr, state.buffer, state.size)) {
		return LibKernel::KERNEL_ERROR_EFAULT;
	}

	WriteCommandBufferUnchecked(command_buffer_addr + COMMAND_BUFFER_NUM_OFFSET, int32_t {0});
	return OK;
}

static void* KYTY_SYSV_ABI CommandBufferClearBuffer(void* command_buffer) {
	PRINT_NAME();

	if (command_buffer == nullptr) {
		return nullptr;
	}

	const auto command_buffer_addr = reinterpret_cast<uint64_t>(command_buffer);
	if (!ValidateCommandBufferHeader(command_buffer_addr)) {
		return nullptr;
	}
	const auto buffer =
	    ReadCommandBufferUnchecked<uint64_t>(command_buffer_addr + COMMAND_BUFFER_DATA_OFFSET);
	const auto size =
	    ReadCommandBufferUnchecked<uint32_t>(command_buffer_addr + COMMAND_BUFFER_SIZE_OFFSET);
	if (buffer == 0 || size == 0) {
		return nullptr;
	}

	if (!WriteVisibleCommandBufferPointers(command_buffer_addr, 0, 0)) {
		return nullptr;
	}

	std::scoped_lock lock(g_command_buffer_mutex);
	EraseCommandBufferStateLocked(command_buffer_addr);
	return reinterpret_cast<void*>(buffer);
}

static int KYTY_SYSV_ABI AprCommandBufferReadFile(void*    command_buffer, uint64_t, uint64_t,
                                                  uint32_t file_id, void* destination,
                                                  uint64_t size, uint64_t file_offset) {
	PRINT_NAME();

	const auto destination_addr = reinterpret_cast<uint64_t>(destination);
	if (command_buffer == nullptr || !IsValidAprReadRange(destination_addr, size) ||
	    !IsValidAprFileOffset(file_offset)) {
		return LibKernel::KERNEL_ERROR_EINVAL;
	}

	const auto append_ok = AppendReadFileRecord(reinterpret_cast<uint64_t>(command_buffer), 0x17,
	                                            file_id, destination_addr, size, file_offset,
	                                            AprReadFileRecordSize(file_offset));
	return append_ok ? OK : LibKernel::KERNEL_ERROR_EFAULT;
}

static uint64_t AlignUp4(uint64_t value) {
	return (value + 3u) & ~uint64_t {3};
}

static uint64_t MarkerCommandSize(const char* msg, bool with_color) {
	const uint64_t msg_size = (msg == nullptr ? 0 : std::strlen(msg) + 1);
	return AlignUp4((with_color ? 8u : 4u) + msg_size);
}

static uint64_t KYTY_SYSV_ABI MeasureCommandSizeReadFile(uint64_t, uint64_t destination,
                                                         uint64_t size, uint64_t file_offset) {
	PRINT_NAME();

	return IsValidAprReadRange(destination, size) && IsValidAprFileOffset(file_offset)
	           ? AprReadFileRecordSize(file_offset)
	           : KernelErrorU64(LibKernel::KERNEL_ERROR_EINVAL);
}

static uint64_t KYTY_SYSV_ABI MeasureCommandSizeWriteKernelEventQueue(uint64_t, uint64_t, uint64_t,
                                                                      uint64_t, uint64_t,
                                                                      uint64_t) {
	PRINT_NAME();

	return KERNEL_EVENT_RECORD_SIZE;
}

static uint64_t KYTY_SYSV_ABI MeasureCommandSizeWaitOnAddress(volatile uint64_t*, uint64_t value, uint8_t, uint8_t) {
	PRINT_NAME();

	return WaitOnAddressRecordSize(value);
}

static uint64_t KYTY_SYSV_ABI MeasureCommandSizeWaitOnCounter(uint8_t, uint8_t access, uint64_t value, uint8_t, uint8_t mask_op,
                                                              uint64_t mask, uint8_t) {
	PRINT_NAME();

	return WaitOnCounterRecordSize(access, value, mask_op, mask);
}

static uint64_t KYTY_SYSV_ABI MeasureCommandSizeWriteCounter(uint8_t, uint8_t access, uint64_t value, uint8_t operation, uint32_t) {
	PRINT_NAME();

	return WriteCounterRecordSize(access, value, operation);
}

static uint64_t KYTY_SYSV_ABI MeasureCommandSizeWriteAddressFromTimeCounter(volatile uint64_t*, uint32_t) {
	PRINT_NAME();

	return WRITE_ADDRESS_FROM_TIME_COUNTER_SIZE;
}

static uint64_t KYTY_SYSV_ABI MeasureCommandSizeWriteAddressFromCounter(volatile uint64_t*, uint8_t index, uint32_t) {
	PRINT_NAME();

	return WriteAddressFromCounterRecordSize(index);
}

static uint64_t KYTY_SYSV_ABI MeasureCommandSizeWriteAddress(volatile uint64_t*, uint64_t value) {
	PRINT_NAME();

	return WriteAddressRecordSize(value);
}

static uint64_t KYTY_SYSV_ABI
MeasureCommandSizeWriteAddressFromTimeCounterOnCompletion(volatile uint64_t*) {
	PRINT_NAME();

	return WRITE_ADDRESS_FROM_TIME_COUNTER_SIZE;
}

static uint64_t KYTY_SYSV_ABI
MeasureCommandSizeWriteAddressFromCounterOnCompletion(volatile uint64_t*, uint8_t index) {
	PRINT_NAME();

	return WriteAddressFromCounterRecordSize(index);
}

static uint64_t KYTY_SYSV_ABI
MeasureCommandSizeWriteAddressFromCounterPairOnCompletion(volatile uint64_t*, uint8_t index) {
	PRINT_NAME();

	return WriteAddressFromCounterRecordSize(index);
}

static uint64_t KYTY_SYSV_ABI MeasureCommandSizeWriteCounterOnCompletion(uint8_t index, uint32_t value) {
	PRINT_NAME();

	if (!IsApplicationCounter(index)) {
		return static_cast<uint32_t>(LibKernel::KERNEL_ERROR_EINVAL);
	}
	return WriteCounterOnCompletionRecordSize(value);
}

static int64_t KYTY_SYSV_ABI MeasureAmmCommandSizeMap(uint64_t, uint64_t, int32_t, int32_t) {
	PRINT_NAME();

	return AMM_MAP_RECORD_SIZE;
}

static int64_t KYTY_SYSV_ABI MeasureAmmCommandSizeMapWithGpuMaskId(uint64_t, uint64_t, int32_t,
                                                                   int32_t, uint8_t) {
	PRINT_NAME();

	return AMM_MAP_RECORD_SIZE;
}

static int64_t KYTY_SYSV_ABI MeasureAmmCommandSizeMapDirect(uint64_t, uint64_t, uint64_t, int32_t,
                                                            int32_t) {
	PRINT_NAME();

	return AMM_MAP_DIRECT_RECORD_SIZE;
}

static int64_t KYTY_SYSV_ABI MeasureAmmCommandSizeMapDirectWithGpuMaskId(uint64_t, uint64_t,
                                                                         uint64_t, int32_t, int32_t,
                                                                         uint8_t) {
	PRINT_NAME();

	return AMM_MAP_DIRECT_RECORD_SIZE;
}

static int64_t KYTY_SYSV_ABI MeasureAmmCommandSizeUnmap(uint64_t, uint64_t) {
	PRINT_NAME();

	return AMM_UNMAP_RECORD_SIZE;
}

static int64_t KYTY_SYSV_ABI MeasureAprCommandSizeMapBegin(uint64_t va, uint64_t size, int32_t,
                                                           int32_t) {
	PRINT_NAME();

	return ValidateAmmMapArgs(va, size) ? APR_MAP_BEGIN_RECORD_SIZE
	                                    : LibKernel::KERNEL_ERROR_EINVAL;
}

static int64_t KYTY_SYSV_ABI MeasureAprCommandSizeMapDirectBegin(uint64_t va, uint64_t dmem_offset,
                                                                 uint64_t size, int32_t, int32_t) {
	PRINT_NAME();

	return ValidateAmmMapArgs(va, size) && (dmem_offset & (AMM_PAGE_SIZE - 1u)) == 0
	           ? APR_MAP_DIRECT_BEGIN_SIZE
	           : LibKernel::KERNEL_ERROR_EINVAL;
}

static uint64_t KYTY_SYSV_ABI MeasureCommandSizeNop(uint32_t num_u32) {
	PRINT_NAME();

	return num_u32 == 0 ? sizeof(uint32_t)
	                    : AlignUp4(static_cast<uint64_t>(num_u32) * sizeof(uint32_t));
}

static uint64_t KYTY_SYSV_ABI MeasureCommandSizeNopWithData(uint32_t num_u32, const uint32_t*) {
	PRINT_NAME();

	return AlignUp4((static_cast<uint64_t>(num_u32) + 1u) * sizeof(uint32_t));
}

static uint64_t KYTY_SYSV_ABI MeasureCommandSizeReadFileGather(uint64_t size,
                                                               uint64_t file_offset) {
	PRINT_NAME();

	return IsValidAprReadSize(size) && IsValidAprFileOffset(file_offset)
	           ? AprReadGatherRecordSize(file_offset)
	           : KernelErrorU64(LibKernel::KERNEL_ERROR_EINVAL);
}

static uint64_t KYTY_SYSV_ABI MeasureCommandSizeReadFileScatter(uint64_t destination,
                                                                uint64_t size) {
	PRINT_NAME();

	return IsValidAprReadRange(destination, size) ? READ_SCATTER_RECORD_SIZE
	                                              : KernelErrorU64(LibKernel::KERNEL_ERROR_EINVAL);
}

static uint64_t KYTY_SYSV_ABI MeasureCommandSizeReadFileGatherScatter(uint64_t destination,
                                                                      uint64_t size,
                                                                      uint64_t file_offset) {
	PRINT_NAME();

	return IsValidAprReadRange(destination, size) && IsValidAprFileOffset(file_offset)
	           ? AprReadGatherScatterRecordSize(file_offset)
	           : KernelErrorU64(LibKernel::KERNEL_ERROR_EINVAL);
}

static uint64_t KYTY_SYSV_ABI MeasureCommandSizeMarkerWithColor(const char* msg, uint32_t) {
	PRINT_NAME();

	return MarkerCommandSize(msg, true);
}

static uint64_t KYTY_SYSV_ABI MeasureCommandSizeMarker(const char* msg) {
	PRINT_NAME();

	return MarkerCommandSize(msg, false);
}

static uint64_t KYTY_SYSV_ABI MeasureCommandSizePopMarker() {
	PRINT_NAME();

	return sizeof(uint32_t);
}

static uint64_t KYTY_SYSV_ABI CommandBufferGetSize(void* command_buffer) {
	PRINT_NAME();

	if (command_buffer == nullptr) {
		return 0;
	}

	uint32_t size = 0;
	AprShared::ReadGuest(reinterpret_cast<uint64_t>(command_buffer) + COMMAND_BUFFER_SIZE_OFFSET,
	                     &size);
	return size;
}

static uint64_t KYTY_SYSV_ABI CommandBufferGetCurrentOffset(void* command_buffer) {
	PRINT_NAME();

	if (command_buffer == nullptr) {
		return 0;
	}

	uint32_t offset = 0;
	AprShared::ReadGuest(reinterpret_cast<uint64_t>(command_buffer) + COMMAND_BUFFER_OFFSET_OFFSET,
	                     &offset);
	return offset;
}

static int KYTY_SYSV_ABI CommandBufferGetType(void* command_buffer) {
	PRINT_NAME();

	if (command_buffer == nullptr) {
		return 0;
	}

	uint32_t type = 0;
	AprShared::ReadGuest(reinterpret_cast<uint64_t>(command_buffer) + COMMAND_BUFFER_TYPE_OFFSET,
	                     &type);
	return static_cast<int>(type);
}

static void* KYTY_SYSV_ABI CommandBufferGetBufferBaseAddress(void* command_buffer) {
	PRINT_NAME();

	if (command_buffer == nullptr) {
		return nullptr;
	}

	uint64_t buffer = 0;
	AprShared::ReadGuest(reinterpret_cast<uint64_t>(command_buffer) + COMMAND_BUFFER_DATA_OFFSET,
	                     &buffer);
	return reinterpret_cast<void*>(buffer);
}

static uint32_t KYTY_SYSV_ABI CommandBufferGetNumCommands(void* command_buffer) {
	PRINT_NAME();

	if (command_buffer == nullptr) {
		return 0;
	}

	uint32_t num = 0;
	AprShared::ReadGuest(reinterpret_cast<uint64_t>(command_buffer) + COMMAND_BUFFER_NUM_OFFSET,
	                     &num);
	return num;
}

static int AppendNoOpCommand(void* command_buffer, uint64_t size) {
	if (command_buffer == nullptr) {
		return LibKernel::KERNEL_ERROR_EINVAL;
	}

	return AdvanceCommandBuffer(reinterpret_cast<uint64_t>(command_buffer), AlignUp4(size))
	           ? OK
	           : LibKernel::KERNEL_ERROR_EFAULT;
}

static int KYTY_SYSV_ABI CommandBufferWriteKernelEventQueue(void* command_buffer, uint64_t eq,
                                                            uint64_t id, uint64_t data, uint64_t,
                                                            uint64_t) {
	PRINT_NAME();

	if (command_buffer == nullptr) {
		return LibKernel::KERNEL_ERROR_EINVAL;
	}

	return AppendKernelEventRecord(reinterpret_cast<uint64_t>(command_buffer), eq,
	                               static_cast<int32_t>(id), data)
	           ? OK
	           : LibKernel::KERNEL_ERROR_EFAULT;
}

static int KYTY_SYSV_ABI CommandBufferNop(void* command_buffer, uint32_t num_u32) {
	PRINT_NAME();

	if (num_u32 == 0 || num_u32 > 16) {
		return LibKernel::KERNEL_ERROR_EINVAL;
	}
	return AppendNoOpCommand(command_buffer, static_cast<uint64_t>(num_u32) * sizeof(uint32_t));
}

static int KYTY_SYSV_ABI CommandBufferNopWithData(void* command_buffer, uint32_t num_u32,
                                                  const uint32_t*) {
	PRINT_NAME();

	if (num_u32 > 15) {
		return LibKernel::KERNEL_ERROR_EINVAL;
	}
	return AppendNoOpCommand(command_buffer,
	                         (static_cast<uint64_t>(num_u32) + 1u) * sizeof(uint32_t));
}

static int KYTY_SYSV_ABI CommandBufferConstructNop(void*    command_buffer, uint32_t, const void*,
                                                   uint32_t bytes, const uint32_t*) {
	PRINT_NAME();

	return AppendNoOpCommand(command_buffer, sizeof(uint32_t) + bytes);
}

static int KYTY_SYSV_ABI CommandBufferConstructMarker(void*       command_buffer, uint32_t,
                                                      const char* msg, const uint32_t* color) {
	PRINT_NAME();

	return AppendNoOpCommand(command_buffer, MarkerCommandSize(msg, color != nullptr));
}

static int KYTY_SYSV_ABI CommandBufferSetMarker(void* command_buffer, const char* msg) {
	PRINT_NAME();

	return AppendNoOpCommand(command_buffer, MarkerCommandSize(msg, false));
}

static int KYTY_SYSV_ABI CommandBufferSetMarkerWithColor(void* command_buffer, const char* msg,
                                                         uint32_t) {
	PRINT_NAME();

	return AppendNoOpCommand(command_buffer, MarkerCommandSize(msg, true));
}

static int KYTY_SYSV_ABI CommandBufferPushMarker(void* command_buffer, const char* msg) {
	PRINT_NAME();

	return AppendNoOpCommand(command_buffer, MarkerCommandSize(msg, false));
}

static int KYTY_SYSV_ABI CommandBufferPushMarkerWithColor(void* command_buffer, const char* msg,
                                                          uint32_t) {
	PRINT_NAME();

	return AppendNoOpCommand(command_buffer, MarkerCommandSize(msg, true));
}

static int KYTY_SYSV_ABI CommandBufferPopMarker(void* command_buffer) {
	PRINT_NAME();

	return AppendNoOpCommand(command_buffer, sizeof(uint32_t));
}

static int KYTY_SYSV_ABI CommandBufferWaitOnAddress(void*              command_buffer,
                                                    volatile uint64_t* address, uint64_t value,
                                                    uint8_t compare, uint8_t) {
	PRINT_NAME();
	if (command_buffer == nullptr || address == nullptr ||
	    (reinterpret_cast<uint64_t>(address) & 7) != 0 || compare > 6) {
		return LibKernel::KERNEL_ERROR_EINVAL;
	}
	return AppendCommandRecord(reinterpret_cast<uint64_t>(command_buffer),
	                           CommandBufferState::WaitCommand {
	                               reinterpret_cast<uint64_t>(address), value, compare, false},
	                           WaitOnAddressRecordSize(value))
	           ? OK
	           : LibKernel::KERNEL_ERROR_EBUSY;
}

static int KYTY_SYSV_ABI CommandBufferWaitOnCounter(void* command_buffer, uint8_t index,
                                                    uint8_t access, uint64_t value, uint8_t compare,
                                                    uint8_t mask_op, uint64_t mask, uint8_t flush) {
	PRINT_NAME();

	if (command_buffer == nullptr || access > 7 || compare > 6 || mask_op > 1 || flush > 1) {
		return LibKernel::KERNEL_ERROR_EINVAL;
	}
	EXIT_NOT_IMPLEMENTED(access != 1 || mask_op != 0 || flush != 0 || value > UINT32_MAX);
	return AppendCommandRecord(reinterpret_cast<uint64_t>(command_buffer),
	                           CommandBufferState::WaitCommand {index, value, compare, true},
	                           WaitOnCounterRecordSize(access, value, mask_op, mask))
	           ? OK
	           : LibKernel::KERNEL_ERROR_EBUSY;
}

static int AppendWriteAddressCommand(void* command_buffer, volatile uint64_t* address,
                                     uint64_t value, uint64_t record_size) {
	if (command_buffer == nullptr || address == nullptr ||
	    (reinterpret_cast<uint64_t>(address) & 7) != 0) {
		return LibKernel::KERNEL_ERROR_EINVAL;
	}
	return AppendCommandRecord(
	           reinterpret_cast<uint64_t>(command_buffer),
	           CommandBufferState::WriteAddressCommand {reinterpret_cast<uint64_t>(address), value},
	           record_size)
	           ? OK
	           : LibKernel::KERNEL_ERROR_EBUSY;
}

static int KYTY_SYSV_ABI CommandBufferWriteAddress(void* command_buffer, volatile uint64_t* address,
                                                   uint64_t value, uint32_t) {
	PRINT_NAME();

	return AppendWriteAddressCommand(command_buffer, address, value, WriteAddressRecordSize(value));
}

static int KYTY_SYSV_ABI CommandBufferWriteAddressOnCompletion(void*              command_buffer,
                                                               volatile uint64_t* address,
                                                               uint64_t           value) {
	PRINT_NAME();

	return AppendWriteAddressCommand(command_buffer, address, value, WriteAddressRecordSize(value));
}

static int KYTY_SYSV_ABI CommandBufferWriteCounter(void* command_buffer, uint8_t index,
                                                   uint8_t access, uint64_t value,
                                                   uint8_t operation, uint32_t mode) {
	PRINT_NAME();

	if (command_buffer == nullptr || index >= 128 || access > 7 || operation > 4 || mode > 1) {
		return LibKernel::KERNEL_ERROR_EINVAL;
	}
	EXIT_NOT_IMPLEMENTED(access != 1 || operation != 0 || mode != 0);
	return AppendCommandRecord(reinterpret_cast<uint64_t>(command_buffer),
	                           CommandBufferState::WriteCounterCommand {
	                               index, static_cast<uint32_t>(value)},
	                           WriteCounterRecordSize(access, value, operation))
	           ? OK
	           : LibKernel::KERNEL_ERROR_EBUSY;
}

// Writes `value` to counter `index` once the commands before it are done (the engine runs them in order); a stream of
// the other engine can wait for it (CommandBufferWaitOnCounter).
static int KYTY_SYSV_ABI CommandBufferWriteCounterOnCompletion(void* command_buffer, uint8_t index, uint32_t value) {
	PRINT_NAME();

	if (command_buffer == nullptr) {
		return LibKernel::KERNEL_ERROR_EPERM;
	}
	if (!IsApplicationCounter(index)) {
		return LibKernel::KERNEL_ERROR_EINVAL;
	}
	uint32_t type = 0;
	if (!AprShared::ReadGuest(reinterpret_cast<uint64_t>(command_buffer) + COMMAND_BUFFER_TYPE_OFFSET, &type)) {
		return LibKernel::KERNEL_ERROR_EFAULT;
	}
	if ((type & APR_TYPE_MAP_ACTIVE) != 0) {
		return LibKernel::KERNEL_ERROR_EPERM;
	}
	return AppendCommandRecord(reinterpret_cast<uint64_t>(command_buffer), CommandBufferState::WriteCounterCommand {index, value},
	                           WriteCounterOnCompletionRecordSize(value))
	           ? OK
	           : LibKernel::KERNEL_ERROR_EBUSY;
}

static int KYTY_SYSV_ABI CommandBufferWriteAddressFromTimeCounter(void*              command_buffer,
                                                                  volatile uint64_t* address,
                                                                  uint32_t) {
	PRINT_NAME();

	return AppendWriteAddressCommand(command_buffer, address, uint64_t {0}, WRITE_ADDRESS_FROM_TIME_COUNTER_SIZE);
}

static int KYTY_SYSV_ABI CommandBufferWriteAddressFromTimeCounterOnCompletion(
    void* command_buffer, volatile uint64_t* address) {
	PRINT_NAME();

	return AppendWriteAddressCommand(command_buffer, address, uint64_t {0}, WRITE_ADDRESS_FROM_TIME_COUNTER_SIZE);
}

static int KYTY_SYSV_ABI CommandBufferWriteAddressFromCounter(void*              command_buffer,
                                                              volatile uint64_t* address, uint8_t index,
                                                              uint32_t) {
	PRINT_NAME();

	return AppendWriteAddressCommand(command_buffer, address, uint64_t {0}, WriteAddressFromCounterRecordSize(index));
}

static int KYTY_SYSV_ABI CommandBufferWriteAddressFromCounterOnCompletion(
    void* command_buffer, volatile uint64_t* address, uint8_t index) {
	PRINT_NAME();

	return AppendWriteAddressCommand(command_buffer, address, uint64_t {0}, WriteAddressFromCounterRecordSize(index));
}

static int KYTY_SYSV_ABI CommandBufferWriteAddressFromCounterPair(void*              command_buffer,
                                                                  volatile uint64_t* address,
                                                                  uint8_t index, uint32_t) {
	PRINT_NAME();

	return AppendWriteAddressCommand(command_buffer, address, uint64_t {0}, WriteAddressFromCounterRecordSize(index));
}

static int KYTY_SYSV_ABI CommandBufferWriteAddressFromCounterPairOnCompletion(
    void* command_buffer, volatile uint64_t* address, uint8_t index) {
	PRINT_NAME();

	return AppendWriteAddressCommand(command_buffer, address, uint64_t {0}, WriteAddressFromCounterRecordSize(index));
}

static int KYTY_SYSV_ABI AprCommandBufferReadFileGather(void*    command_buffer, uint64_t, uint64_t,
                                                        uint64_t size, uint64_t file_offset) {
	PRINT_NAME();

	if (command_buffer == nullptr || !IsValidAprReadSize(size) ||
	    !IsValidAprFileOffset(file_offset)) {
		return LibKernel::KERNEL_ERROR_EINVAL;
	}

	CommandBufferState state {};
	const auto         command_buffer_addr = reinterpret_cast<uint64_t>(command_buffer);
	if (!TryGetCommandBufferState(command_buffer_addr, &state)) {
		return LibKernel::KERNEL_ERROR_EFAULT;
	}
	if (!state.gather_scatter_valid ||
	    !IsValidAprReadRange(state.gather_scatter_destination, size)) {
		return LibKernel::KERNEL_ERROR_EINVAL;
	}

	return AppendReadFileRecord(command_buffer_addr, 0x18, state.gather_scatter_file_id,
	                            state.gather_scatter_destination, size, file_offset,
	                            AprReadGatherRecordSize(file_offset))
	           ? OK
	           : LibKernel::KERNEL_ERROR_EFAULT;
}

static int KYTY_SYSV_ABI AprCommandBufferReadFileScatter(void* command_buffer, uint64_t, uint64_t,
                                                         void* destination, uint64_t size) {
	PRINT_NAME();

	const auto destination_addr = reinterpret_cast<uint64_t>(destination);
	if (command_buffer == nullptr || !IsValidAprReadRange(destination_addr, size)) {
		return LibKernel::KERNEL_ERROR_EINVAL;
	}

	CommandBufferState state {};
	const auto         command_buffer_addr = reinterpret_cast<uint64_t>(command_buffer);
	if (!TryGetCommandBufferState(command_buffer_addr, &state)) {
		return LibKernel::KERNEL_ERROR_EFAULT;
	}
	if (!state.gather_scatter_valid || !IsValidAprFileOffset(state.gather_scatter_file_offset)) {
		return LibKernel::KERNEL_ERROR_EINVAL;
	}

	return AppendReadFileRecord(command_buffer_addr, 0x19, state.gather_scatter_file_id,
	                            destination_addr, size, state.gather_scatter_file_offset,
	                            READ_SCATTER_RECORD_SIZE)
	           ? OK
	           : LibKernel::KERNEL_ERROR_EFAULT;
}

static int KYTY_SYSV_ABI AprCommandBufferReadFileGatherScatter(void* command_buffer, uint64_t,
                                                               uint64_t, void* destination,
                                                               uint64_t size,
                                                               uint64_t file_offset) {
	PRINT_NAME();

	const auto destination_addr = reinterpret_cast<uint64_t>(destination);
	if (command_buffer == nullptr || !IsValidAprReadRange(destination_addr, size) ||
	    !IsValidAprFileOffset(file_offset)) {
		return LibKernel::KERNEL_ERROR_EINVAL;
	}

	CommandBufferState state {};
	const auto         command_buffer_addr = reinterpret_cast<uint64_t>(command_buffer);
	if (!TryGetCommandBufferState(command_buffer_addr, &state)) {
		return LibKernel::KERNEL_ERROR_EFAULT;
	}
	if (!state.gather_scatter_valid) {
		return LibKernel::KERNEL_ERROR_EINVAL;
	}

	return AppendReadFileRecord(command_buffer_addr, 0x1a, state.gather_scatter_file_id,
	                            destination_addr, size, file_offset,
	                            AprReadGatherScatterRecordSize(file_offset))
	           ? OK
	           : LibKernel::KERNEL_ERROR_EFAULT;
}

static int KYTY_SYSV_ABI AprCommandBufferResetGatherScatterState(void* command_buffer, uint64_t,
                                                                 uint64_t) {
	PRINT_NAME();

	if (command_buffer == nullptr) {
		return LibKernel::KERNEL_ERROR_EINVAL;
	}

	const auto command_buffer_addr = reinterpret_cast<uint64_t>(command_buffer);
	if (AppendNoOpCommand(command_buffer, RESET_GATHER_SCATTER_SIZE) != OK) {
		return LibKernel::KERNEL_ERROR_EFAULT;
	}

	std::scoped_lock lock(g_command_buffer_mutex);
	auto             it = g_command_buffers.find(command_buffer_addr);
	if (it != g_command_buffers.end()) {
		it->second.gather_scatter_valid       = false;
		it->second.gather_scatter_file_id     = 0;
		it->second.gather_scatter_destination = 0;
		it->second.gather_scatter_file_offset = 0;
	}
	UpdateCommandBufferTypeFlags(command_buffer_addr, 0, APR_TYPE_GATHER_SCATTER_VALID);
	return OK;
}

static int KYTY_SYSV_ABI AprCommandBufferMapBegin(void* command_buffer, uint64_t va, uint64_t size,
                                                  int32_t, int32_t) {
	PRINT_NAME();

	if (command_buffer == nullptr || !ValidateAmmMapArgs(va, size)) {
		return LibKernel::KERNEL_ERROR_EINVAL;
	}

	if (AppendNoOpCommand(command_buffer, APR_MAP_BEGIN_RECORD_SIZE) != OK) {
		return LibKernel::KERNEL_ERROR_EFAULT;
	}

	UpdateCommandBufferTypeFlags(reinterpret_cast<uint64_t>(command_buffer), APR_TYPE_MAP_ACTIVE,
	                             0);
	return OK;
}

static int KYTY_SYSV_ABI AprCommandBufferMapDirectBegin(void* command_buffer, uint64_t va,
                                                        uint64_t dmem_offset, uint64_t size,
                                                        int32_t, int32_t) {
	PRINT_NAME();

	if (command_buffer == nullptr || !ValidateAmmMapArgs(va, size) ||
	    (dmem_offset & (AMM_PAGE_SIZE - 1u)) != 0) {
		return LibKernel::KERNEL_ERROR_EINVAL;
	}

	if (AppendNoOpCommand(command_buffer, APR_MAP_DIRECT_BEGIN_SIZE) != OK) {
		return LibKernel::KERNEL_ERROR_EFAULT;
	}

	UpdateCommandBufferTypeFlags(reinterpret_cast<uint64_t>(command_buffer), APR_TYPE_MAP_ACTIVE,
	                             0);
	return OK;
}

static int KYTY_SYSV_ABI AprCommandBufferMapEnd(void* command_buffer) {
	PRINT_NAME();

	if (command_buffer == nullptr) {
		return LibKernel::KERNEL_ERROR_EPERM;
	}

	uint32_t   type                = 0;
	const auto command_buffer_addr = reinterpret_cast<uint64_t>(command_buffer);
	if (!AprShared::ReadGuest(command_buffer_addr + COMMAND_BUFFER_TYPE_OFFSET, &type)) {
		return LibKernel::KERNEL_ERROR_EFAULT;
	}
	if ((type & APR_TYPE_MAP_ACTIVE) == 0) {
		return LibKernel::KERNEL_ERROR_EPERM;
	}

	if (AppendNoOpCommand(command_buffer, APR_MAP_END_RECORD_SIZE) != OK) {
		return LibKernel::KERNEL_ERROR_EFAULT;
	}

	UpdateCommandBufferTypeFlags(command_buffer_addr, 0, APR_TYPE_MAP_ACTIVE);
	return OK;
}

static int KYTY_SYSV_ABI AmmCommandBufferMap(void* command_buffer, uint64_t va, uint64_t size,
                                             int32_t type, int32_t prot) {
	PRINT_NAME();

	if (command_buffer == nullptr || !ValidateAmmMapArgs(va, size)) {
		return LibKernel::KERNEL_ERROR_EINVAL;
	}

	CommandBufferState::AmmMapCommand command {};
	command.kind = AmmCommandKind::MapAuto;
	command.va   = va;
	command.size = size;
	command.type = type;
	command.prot = prot;

	return AppendCommandRecord(reinterpret_cast<uint64_t>(command_buffer), command,
	                           AMM_MAP_RECORD_SIZE)
	           ? OK
	           : LibKernel::KERNEL_ERROR_EBUSY;
}

static int KYTY_SYSV_ABI AmmCommandBufferMapWithGpuMaskId(void* command_buffer, uint64_t va,
                                                          uint64_t size, int32_t type, int32_t prot,
                                                          uint8_t gpu_mask_id) {
	PRINT_NAME();

	if (command_buffer == nullptr || !ValidateAmmMapArgs(va, size)) {
		return LibKernel::KERNEL_ERROR_EINVAL;
	}

	CommandBufferState::AmmMapCommand command {};
	command.kind        = AmmCommandKind::MapAuto;
	command.va          = va;
	command.size        = size;
	command.type        = type;
	command.prot        = prot;
	command.gpu_mask_id = gpu_mask_id;

	return AppendCommandRecord(reinterpret_cast<uint64_t>(command_buffer), command,
	                           AMM_MAP_RECORD_SIZE)
	           ? OK
	           : LibKernel::KERNEL_ERROR_EBUSY;
}

static int KYTY_SYSV_ABI AmmCommandBufferMapDirect(void* command_buffer, uint64_t va,
                                                   uint64_t dmem_offset, uint64_t size,
                                                   int32_t type, int32_t prot) {
	PRINT_NAME();

	if (command_buffer == nullptr || !ValidateAmmMapArgs(va, size) ||
	    (dmem_offset & (AMM_PAGE_SIZE - 1u)) != 0) {
		return LibKernel::KERNEL_ERROR_EINVAL;
	}

	CommandBufferState::AmmMapCommand command {};
	command.kind        = AmmCommandKind::MapDirect;
	command.va          = va;
	command.dmem_offset = dmem_offset;
	command.size        = size;
	command.type        = type;
	command.prot        = prot;

	return AppendCommandRecord(reinterpret_cast<uint64_t>(command_buffer), command,
	                           AMM_MAP_DIRECT_RECORD_SIZE)
	           ? OK
	           : LibKernel::KERNEL_ERROR_EBUSY;
}

static int KYTY_SYSV_ABI AmmCommandBufferMapDirectWithGpuMaskId(void* command_buffer, uint64_t va,
                                                                uint64_t dmem_offset, uint64_t size,
                                                                int32_t type, int32_t prot,
                                                                uint8_t gpu_mask_id) {
	PRINT_NAME();

	if (command_buffer == nullptr || !ValidateAmmMapArgs(va, size) ||
	    (dmem_offset & (AMM_PAGE_SIZE - 1u)) != 0) {
		return LibKernel::KERNEL_ERROR_EINVAL;
	}

	CommandBufferState::AmmMapCommand command {};
	command.kind        = AmmCommandKind::MapDirect;
	command.va          = va;
	command.dmem_offset = dmem_offset;
	command.size        = size;
	command.type        = type;
	command.prot        = prot;
	command.gpu_mask_id = gpu_mask_id;

	return AppendCommandRecord(reinterpret_cast<uint64_t>(command_buffer), command,
	                           AMM_MAP_DIRECT_RECORD_SIZE)
	           ? OK
	           : LibKernel::KERNEL_ERROR_EBUSY;
}

static int KYTY_SYSV_ABI AmmCommandBufferUnmap(void* command_buffer, uint64_t va, uint64_t size) {
	PRINT_NAME();

	if (command_buffer == nullptr || !ValidateAmmMapArgs(va, size)) {
		return LibKernel::KERNEL_ERROR_EINVAL;
	}

	CommandBufferState::AmmMapCommand command {};
	command.kind = AmmCommandKind::Unmap;
	command.va   = va;
	command.size = size;

	return AppendCommandRecord(reinterpret_cast<uint64_t>(command_buffer), command,
	                           AMM_UNMAP_RECORD_SIZE)
	           ? OK
	           : LibKernel::KERNEL_ERROR_EBUSY;
}

static int AppendAmmPrtCommand(void* command_buffer, AmmCommandKind kind, uint64_t va,
                               uint64_t size, int32_t type, int32_t prot, uint64_t record_size) {
	if (command_buffer == nullptr || !ValidateAmmMapArgs(va, size)) {
		return LibKernel::KERNEL_ERROR_EINVAL;
	}

	CommandBufferState::AmmMapCommand command {};
	command.kind = kind;
	command.va   = va;
	command.size = size;
	command.type = type;
	command.prot = prot;

	return AppendCommandRecord(reinterpret_cast<uint64_t>(command_buffer), command, record_size)
	           ? OK
	           : LibKernel::KERNEL_ERROR_EBUSY;
}

static int KYTY_SYSV_ABI AmmCommandBufferMapAsPrt(void* command_buffer, uint64_t va,
                                                  uint64_t size) {
	PRINT_NAME();

	return AppendAmmPrtCommand(command_buffer, AmmCommandKind::MapPrt, va, size, 0, 0,
	                           AMM_MAP_PRT_RECORD_SIZE);
}

static int KYTY_SYSV_ABI AmmCommandBufferAllocatePaForPrt(void* command_buffer, uint64_t va,
                                                          uint64_t size, int32_t type,
                                                          int32_t prot) {
	PRINT_NAME();

	if ((prot & ~AMM_PRT_PROT_MASK) != 0) {
		return LibKernel::KERNEL_ERROR_EINVAL;
	}
	return AppendAmmPrtCommand(command_buffer, AmmCommandKind::AllocatePrt, va, size, type, prot,
	                           AMM_ALLOCATE_PRT_RECORD_SIZE);
}

static int KYTY_SYSV_ABI AmmCommandBufferUnmapToPrt(void* command_buffer, uint64_t va,
                                                    uint64_t size) {
	PRINT_NAME();

	return AppendAmmPrtCommand(command_buffer, AmmCommandKind::UnmapToPrt, va, size, 0, 0,
	                           AMM_UNMAP_TO_PRT_RECORD_SIZE);
}

static int KYTY_SYSV_ABI AmmGiveDirectMemory(int64_t search_start, int64_t search_end,
                                             uint64_t size, uint64_t align, int32_t usage,
                                             int64_t* dmem_offset) {
	PRINT_NAME();

	constexpr uint64_t block_size = 0x200000;
	if (dmem_offset == nullptr || size == 0 || (size & (block_size - 1)) != 0 ||
	    (align & (block_size - 1)) != 0 || (usage != AMM_USAGE_DIRECT && usage != AMM_USAGE_AUTO)) {
		return LibKernel::KERNEL_ERROR_EINVAL;
	}

	return LibKernel::Memory::AllocateDirectMemory(search_start, search_end, size,
	                                               align != 0 ? align : block_size, 0, dmem_offset,
	                                               usage == AMM_USAGE_AUTO);
}

static void KYTY_SYSV_ABI AmmGetVirtualAddressRanges(uint64_t* va_start, uint64_t* va_end,
                                                     uint64_t* multimap_va_start,
                                                     uint64_t* multimap_va_end) {
	PRINT_NAME();

	constexpr auto end = LibKernel::Memory::kExtendedMemoryBase + LibKernel::Memory::kExtendedMemorySize;
	if (va_start != nullptr) {
		AprShared::WriteGuest(reinterpret_cast<uint64_t>(va_start), LibKernel::Memory::kExtendedMemoryBase);
	}
	if (va_end != nullptr) {
		AprShared::WriteGuest(reinterpret_cast<uint64_t>(va_end), end);
	}
	if (multimap_va_start != nullptr) {
		AprShared::WriteGuest(reinterpret_cast<uint64_t>(multimap_va_start), end);
	}
	if (multimap_va_end != nullptr) {
		AprShared::WriteGuest(reinterpret_cast<uint64_t>(multimap_va_end), end);
	}
}

static int KYTY_SYSV_ABI AmmGetUsageStatsData(AmmUsageStatsData* stats) {
	PRINT_NAME();

	if (stats == nullptr || stats->size_in_bytes > sizeof(AmmUsageStatsData)) {
		return LibKernel::KERNEL_ERROR_EINVAL;
	}

	AmmUsageStatsData out {};
	out.size_in_bytes               = stats->size_in_bytes;
	out.num_page_table_pool_entries = 512;
	out.ring_idle_flags             = 0x7;
	const auto write_size           = std::min<uint64_t>(stats->size_in_bytes, sizeof(out));
	return AprShared::WriteGuestBytes(reinterpret_cast<uint64_t>(stats), &out, write_size)
	           ? OK
	           : LibKernel::KERNEL_ERROR_EFAULT;
}

static int KYTY_SYSV_ABI AmmSetPageTablePoolOccupancyNotificationThreshold(uint32_t) {
	PRINT_NAME();

	return OK;
}

static int KYTY_SYSV_ABI AmmSubmitCommandBuffer(void* command_buffer_base, uint32_t bytes,
                                                uint32_t priority) {
	PRINT_NAME();
	return QueueCommandBuffer(Engine::Amm, reinterpret_cast<uint64_t>(command_buffer_base), bytes,
	                          priority, nullptr, nullptr);
}

static int KYTY_SYSV_ABI AmmSubmitCommandBufferAndGetId(void* command_buffer_base, uint32_t bytes,
                                                        uint32_t  priority,
                                                        uint32_t* out_submission_id) {
	PRINT_NAME();
	if (out_submission_id == nullptr) {
		return LibKernel::KERNEL_ERROR_EINVAL;
	}
	return QueueCommandBuffer(Engine::Amm, reinterpret_cast<uint64_t>(command_buffer_base), bytes,
	                          priority, nullptr, out_submission_id);
}

static int KYTY_SYSV_ABI AmmSubmitCommandBufferAndGetResult(void*    command_buffer_base,
                                                            uint32_t bytes, uint32_t priority,
                                                            void*     result,
                                                            uint32_t* out_submission_id) {
	PRINT_NAME();
	return QueueCommandBuffer(Engine::Amm, reinterpret_cast<uint64_t>(command_buffer_base), bytes,
	                          priority, result, out_submission_id);
}

static int KYTY_SYSV_ABI AmmWaitCommandBufferCompletion(uint32_t submission_id) {
	PRINT_NAME();
	return AprShared::CompleteSubmission(submission_id) ? OK : LibKernel::KERNEL_ERROR_ESRCH;
}

} // namespace Ampr

LIB_DEFINE(InitAmpr_1) {
	LIB_FUNC("8aI7R7WaOlc", Ampr::CommandBufferConstructor);
	LIB_FUNC("a8uLzYY--tM", Ampr::AprCommandBufferConstructor);
	LIB_FUNC("Qs1xtplKo0U", Ampr::AprCommandBufferDestructor);
	LIB_FUNC("GuchCTefuZw", Ampr::CommandBufferDestructor);
	LIB_FUNC("N-FSPA4S3nI", Ampr::CommandBufferSetBuffer);
	LIB_FUNC("baQO9ez2gL4", Ampr::CommandBufferReset);
	LIB_FUNC("ULvXMDz56po", Ampr::CommandBufferClearBuffer);
	LIB_FUNC("VEDMaQmJZng", Ampr::CommandBufferGetType);
	LIB_FUNC("RPCAhx-aabE", Ampr::CommandBufferGetBufferBaseAddress);
	LIB_FUNC("gzndltBEzWc", Ampr::CommandBufferGetNumCommands);
	LIB_FUNC("GmOguNIsuKk", Ampr::CommandBufferConstructNop);
	LIB_FUNC("tNn5WBkta60", Ampr::CommandBufferNop);
	LIB_FUNC("pFQ9UHpO52s", Ampr::CommandBufferNopWithData);
	LIB_FUNC("4UkZbYKVF7c", Ampr::CommandBufferConstructMarker);
	LIB_FUNC("sWbST0oQKsc", Ampr::CommandBufferSetMarkerWithColor);
	LIB_FUNC("4quckD2y7Pg", Ampr::CommandBufferSetMarker);
	LIB_FUNC("f12ObAMEi9A", Ampr::CommandBufferPushMarkerWithColor);
	LIB_FUNC("dXPaz65HNmk", Ampr::CommandBufferPushMarker);
	LIB_FUNC("mv0O8Zg0woU", Ampr::CommandBufferPopMarker);
	LIB_FUNC("DLfoNxTFNVk", Ampr::CommandBufferWaitOnAddress);
	LIB_FUNC("V7GQTEeUfhw", Ampr::CommandBufferWaitOnAddress);
	LIB_FUNC("cQb8Zr8Q0Y0", Ampr::CommandBufferWaitOnCounter);
	LIB_FUNC("j0+3uJMxYJY", Ampr::CommandBufferWriteAddress);
	LIB_FUNC("sJXyWHjP-F8", Ampr::CommandBufferWriteAddressOnCompletion);
	LIB_FUNC("jK+yuYCI7MA", Ampr::CommandBufferWriteCounter);
	LIB_FUNC("3wn42MWTzTs", Ampr::CommandBufferWriteCounterOnCompletion);
	LIB_FUNC("bt3LHR9xjK4", Ampr::CommandBufferWriteAddressFromTimeCounter);
	LIB_FUNC("FI2JD0jAHCs", Ampr::CommandBufferWriteAddressFromTimeCounterOnCompletion);
	LIB_FUNC("t4ExS+SwLjs", Ampr::CommandBufferWriteAddressFromCounter);
	LIB_FUNC("gSF5OsXdfIg", Ampr::CommandBufferWriteAddressFromCounterOnCompletion);
	LIB_FUNC("enZm-6GjWqw", Ampr::CommandBufferWriteAddressFromCounterPair);
	LIB_FUNC("ZLWtNUP6R5E", Ampr::CommandBufferWriteAddressFromCounterPairOnCompletion);
	LIB_FUNC("vWU-odnS+fU", Ampr::MeasureCommandSizeReadFile);
	LIB_FUNC("sSAUCCU1dv4", Ampr::MeasureCommandSizeWriteKernelEventQueue);
	LIB_FUNC("Zi3dBUjgyXI", Ampr::MeasureCommandSizeWriteKernelEventQueue);
	LIB_FUNC("C+IEj+BsAFM", Ampr::MeasureCommandSizeWriteAddress);
	LIB_FUNC("x7SQEXfeovg", Ampr::MeasureCommandSizeWriteAddressFromTimeCounterOnCompletion);
	LIB_FUNC("32AcaTaBPSY", Ampr::MeasureCommandSizeWriteAddressFromCounterOnCompletion);
	LIB_FUNC("vxC58+DRk-U", Ampr::MeasureCommandSizeWriteAddressFromCounterPairOnCompletion);
	LIB_FUNC("4muPEJ-x5N8", Ampr::MeasureCommandSizeWriteCounterOnCompletion);
	LIB_FUNC("0BMj1hgG+kE", Ampr::MeasureCommandSizeWaitOnAddress);
	LIB_FUNC("ClnsFLLLcss", Ampr::MeasureCommandSizeWaitOnCounter);
	LIB_FUNC("4fgtGfXDrFc", Ampr::MeasureCommandSizeWriteAddress);
	LIB_FUNC("gAtc79UTt5E", Ampr::MeasureCommandSizeWriteAddressFromTimeCounter);
	LIB_FUNC("JYd9g9L+TmE", Ampr::MeasureCommandSizeWriteAddressFromCounter);
	LIB_FUNC("2Hw8gjMdwSY", Ampr::MeasureCommandSizeWriteAddressFromCounter);
	LIB_FUNC("I-Qm+MEso5c", Ampr::MeasureCommandSizeWriteCounter);
	LIB_FUNC("6hbai6KIXkk", Ampr::MeasureAmmCommandSizeMap);
	LIB_FUNC("m+fYyX8oFqw", Ampr::MeasureAmmCommandSizeMapWithGpuMaskId);
	LIB_FUNC("ZFDZoN9IbVU", Ampr::MeasureAmmCommandSizeMapDirect);
	LIB_FUNC("KUjtdPZJo5I", Ampr::MeasureAmmCommandSizeMapDirectWithGpuMaskId);
	LIB_FUNC("Ayg6PIon2wA", Ampr::MeasureAmmCommandSizeUnmap);
	LIB_FUNC("NNIZ-FMyz3M", Ampr::MeasureCommandSizeNop);
	LIB_FUNC("Xp85BP3+BBI", Ampr::MeasureCommandSizeNopWithData);
	LIB_FUNC("qesF88X4DRg", Ampr::MeasureCommandSizeReadFileGather);
	LIB_FUNC("7nXGDGMXSqo", Ampr::MeasureCommandSizeReadFileScatter);
	LIB_FUNC("DXmgc5op8Yw", Ampr::MeasureCommandSizeReadFileGatherScatter);
	LIB_FUNC("rddQYXM0CjM", Ampr::MeasureCommandSizePopMarker);
	LIB_FUNC("kdFImtTD0hc", Ampr::MeasureAprCommandSizeMapBegin);
	LIB_FUNC("qvbdJc7bG+s", Ampr::MeasureAprCommandSizeMapDirectBegin);
	LIB_FUNC("iwTNhyaemnw", Ampr::MeasureCommandSizePopMarker);
	LIB_FUNC("tmfr97+ED5I", Ampr::MeasureCommandSizeMarkerWithColor);
	LIB_FUNC("VGkEj4d6-Kg", Ampr::MeasureCommandSizeMarker);
	LIB_FUNC("3OfeY4pzDV0", Ampr::MeasureCommandSizeMarkerWithColor);
	LIB_FUNC("0RdLmAh7WVo", Ampr::MeasureCommandSizeMarker);
	LIB_FUNC("pbnNnahE8vk", Ampr::MeasureCommandSizePopMarker);
	LIB_FUNC("tZDDEo2tE5k", Ampr::CommandBufferGetSize);
	LIB_FUNC("GnxKOHEawhk", Ampr::CommandBufferGetCurrentOffset);
	LIB_FUNC("H896Pt-yB4I", Ampr::CommandBufferWriteKernelEventQueue);
	LIB_FUNC("o67gODLFpls", Ampr::CommandBufferWriteKernelEventQueue);
	LIB_FUNC("mQ16-QdKv7k", Ampr::AprCommandBufferReadFile);
	LIB_FUNC("mZSbNJVJpV8", Ampr::AprCommandBufferReadFileGather);
	LIB_FUNC("Jg-AgkdJHkk", Ampr::AprCommandBufferReadFileScatter);
	LIB_FUNC("BVmR1H8l+XI", Ampr::AprCommandBufferReadFileGatherScatter);
	LIB_FUNC("YPxkUDhgoNI", Ampr::AprCommandBufferResetGatherScatterState);
	LIB_FUNC("Eul7AGEpjLo", Ampr::AprCommandBufferMapBegin);
	LIB_FUNC("bFEs0Gs6D2A", Ampr::AprCommandBufferMapDirectBegin);
	LIB_FUNC("X169CE6G3Y4", Ampr::AprCommandBufferMapEnd);
	LIB_FUNC("Q07J7XpvhrU", Ampr::AmmGiveDirectMemory);
	LIB_FUNC("wkQR9+xTFKY", Ampr::AmmGetVirtualAddressRanges);
	LIB_FUNC("KqiWXLgCVe0", Ampr::AmmGetUsageStatsData);
	LIB_FUNC("touqMEt6qXQ", Ampr::AmmSetPageTablePoolOccupancyNotificationThreshold);
	LIB_FUNC("EDq5bqCqYpA", Ampr::AmmCommandBufferConstructor);
	LIB_FUNC("pvUFDOHilnE", Ampr::AmmCommandBufferDestructor);
	LIB_FUNC("JEVYGhDc97M", Ampr::AmmCommandBufferMap);
	LIB_FUNC("ojBkmG7+CgE", Ampr::AmmCommandBufferMapWithGpuMaskId);
	LIB_FUNC("8TBE+9XCZbI", Ampr::AmmCommandBufferMapDirect);
	LIB_FUNC("kOfZlhbVAkc", Ampr::AmmCommandBufferMapDirectWithGpuMaskId);
	LIB_FUNC("M-VFI2DJWQA", Ampr::AmmCommandBufferUnmap);
	LIB_FUNC("ZJCgt+aPHAU", Ampr::AmmCommandBufferMapAsPrt);
	LIB_FUNC("d3lKWPM6odc", Ampr::AmmCommandBufferAllocatePaForPrt);
	LIB_FUNC("3A2X6OCHtnA", Ampr::AmmCommandBufferUnmapToPrt);
	LIB_FUNC("lwS-7y3jcBI", Ampr::AmmSubmitCommandBuffer);
	LIB_FUNC("NnKhlMJtIsI", Ampr::AmmSubmitCommandBufferAndGetId);
	LIB_FUNC("OJf3vCckPAM", Ampr::AmmSubmitCommandBufferAndGetResult);
	LIB_FUNC("HXymib4T8gc", Ampr::AmmWaitCommandBufferCompletion);
}

} // namespace LibAmpr

} // namespace Libs
