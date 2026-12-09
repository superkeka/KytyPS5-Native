#include <cstdarg>
#include "common/abi.h"
#include "common/assert.h"
#include "common/common.h"
#include "common/emulatorConfig.h"
#include "common/file.h"
#include "common/logging/log.h"
#include "common/stringUtils.h"
#include "common/threads.h"
#include "kernel/fileSystem.h"
#include "kernel/pthread.h"
#include "libs/errno.h"
#include "libs/libs.h"
#include "libs/saveDataMountSlots.h"
#include "loader/symbolDatabase.h"
#include "loader/systemContent.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <ctime>
#include <deque>
#include <map>
#include <optional>
#include <set>
#include <vector>

namespace Libs {

LIB_VERSION("SaveData", 1, "SaveData", 1, 1);

namespace SaveData {

// TODO(): specify dir at launcher
static constexpr char     SAVE_DATA_DIR[]      = "_SaveData";
static constexpr uint64_t SAVE_DATA_BLOCKS_MIN = 48;
static constexpr uint64_t SAVE_DATA_BLOCKS_MAX = 16384;

struct SceSaveDataDirName {
	char data[32];
};

struct SceSaveDataTitleId {
	char data[10];
	char padding[6];
};

struct SceSaveDataFingerprint {
	char data[65];
	char padding[15];
};

struct SaveDataParam;

enum class SaveDataSortKey : uint32_t {
	DirName    = 0,
	UserParam  = 1,
	Blocks     = 2,
	Mtime      = 3,
	FreeBlocks = 5,
};

enum class SaveDataSortOrder : uint32_t {
	Ascent  = 0,
	Descent = 1,
};

struct SaveDataDirNameSearchCond {
	int32_t                   user_id;
	int32_t                   pad;
	const SceSaveDataTitleId* title_id;
	const SceSaveDataDirName* dir_name;
	SaveDataSortKey           key;
	SaveDataSortOrder         order;
	uint8_t                   reserved[32];
};

struct SaveDataSearchInfo {
	uint64_t blocks;
	uint64_t free_blocks;
	uint8_t  reserved[32];
};

struct SaveDataDirNameSearchResult {
	uint32_t            hit_num;
	int32_t             pad;
	SceSaveDataDirName* dir_names;
	uint32_t            dir_names_num;
	uint32_t            set_num;
	SaveDataParam*      params;
	SaveDataSearchInfo* infos;
	uint8_t             reserved[12];
	int32_t             pad2;
};

struct SaveDataMountPoint {
	char data[16];
};

struct SaveDataMount3 {
	int                       user_id;
	int                       pad;
	const SceSaveDataDirName* dir_name;
	uint64_t                  blocks;
	uint64_t                  system_blocks;
	uint32_t                  mount_mode;
	int                       pad2;
	int32_t                   resource;
	uint8_t                   reserved[32];
};

struct SaveDataMountResult {
	SaveDataMountPoint mount_point;
	uint64_t           required_blocks;
	uint32_t           unused;
	uint32_t           mount_status;
	uint8_t            reserved[28];
	int                pad;
};

struct SaveDataParam {
	char     title[128];
	char     sub_title[128];
	char     detail[1024];
	uint32_t user_param;
	int      pad;
	int64_t  mtime;
	uint8_t  reserved[32];
};

struct SaveParamTextField {
	char*  data;
	size_t size;
};

static SaveParamTextField param_text_field(SaveDataParam& param, uint32_t type) {
	switch (type) {
		case 1: return {param.title, sizeof(param.title)};
		case 2: return {param.sub_title, sizeof(param.sub_title)};
		case 3: return {param.detail, sizeof(param.detail)};
		default: return {nullptr, 0};
	}
}

struct SaveDataMountInfo {
	uint64_t blocks;
	uint64_t free_blocks;
	uint8_t  reserved[32];
};

struct SaveDataIcon {
	void*   buf;
	size_t  buf_size;
	size_t  data_size;
	uint8_t reserved[32];
};

struct SaveDataMemoryData {
	void*   buf;
	size_t  buf_size;
	int64_t offset;
	uint8_t reserved[40];
};

struct SaveDataMemoryGet2 {
	int32_t             user_id;
	uint8_t             padding[4];
	SaveDataMemoryData* data;
	SaveDataParam*      param;
	SaveDataIcon*       icon;
	uint32_t            slot_id;
	uint8_t             reserved[28];
};

struct SaveDataMemorySetup2 {
	uint32_t             option;
	int32_t              user_id;
	size_t               memory_size;
	size_t               icon_memory_size;
	const SaveDataParam* init_param;
	const SaveDataIcon*  init_icon;
	uint32_t             slot_id;
	uint8_t              reserved[20];
};

struct SaveDataMemorySetupResult {
	size_t  existed_memory_size;
	uint8_t reserved[16];
};

struct SaveDataMemorySet2 {
	int32_t                   user_id;
	uint8_t                   padding[4];
	const SaveDataMemoryData* data;
	const SaveDataParam*      param;
	const SaveDataIcon*       icon;
	uint32_t                  data_num;
	uint32_t                  slot_id;
	uint8_t                   reserved[24];
};

struct SaveDataMemorySync {
	int32_t  user_id;
	uint32_t slot_id;
	uint32_t option;
	uint8_t  reserved[28];
};

struct SaveDataTransferringMount {
	int32_t                   user_id;
	const SceSaveDataTitleId* title_id;
	const SceSaveDataDirName* dir_name;
	const void*               fingerprint;
	uint8_t                   reserved[32];
};

struct SaveDataPrepareParam {
	int32_t  resource;
	uint32_t prepare_mode;
	uint8_t  reserved[32];
};

struct SaveDataCommitParam {
	int32_t  resource;
	uint32_t commit_mode;
	uint8_t  reserved[32];
};

struct SaveDataDelete {
	int32_t                   user_id;
	int32_t                   pad;
	const SceSaveDataTitleId* title_id;
	const SceSaveDataDirName* dir_name;
	uint32_t                  unused;
	uint8_t                   reserved[32];
	int32_t                   pad2;
};

struct SaveDataConvert {
	int32_t                   user_id;
	int32_t                   pad;
	const SceSaveDataDirName* src_dir_name;
	const SceSaveDataDirName* dst_dir_name;
	uint64_t                  dst_blocks;
	uint8_t                   reserved[24];
};

struct SaveDataEvent {
	uint32_t           type;
	int32_t            error_code;
	int32_t            user_id;
	uint8_t            padding[4];
	SceSaveDataTitleId title_id;
	SceSaveDataDirName dir_name;
	uint8_t            reserved[40];
};

struct SaveDataBackup {
	int32_t                   user_id;
	int32_t                   pad;
	const SceSaveDataTitleId* title_id;
	const SceSaveDataDirName* dir_name;
	const void*               fingerprint;
	uint8_t                   reserved[32];
};

static constexpr uint32_t SAVE_DATA_UMOUNT_MODE_BACKUP_ASYNC = (1u << 16u);
static constexpr uint32_t SAVE_DATA_UMOUNT_MODE_COMMIT       = 1u;      // SDK save_data_defs.h
static constexpr uint32_t SAVE_DATA_UMOUNT_MODE_CANCEL       = 1u << 1u;
static constexpr uint32_t SAVE_DATA_COMMIT_MODE_BACKUP_ASYNC = 1u;

static constexpr uint32_t SAVE_DATA_EVENT_TYPE_UMOUNT_BACKUP_END = 1u;
static constexpr uint32_t SAVE_DATA_EVENT_TYPE_BACKUP_END        = 2u;
static constexpr uint32_t SAVE_DATA_EVENT_TYPE_MEMORY_SYNC_END   = 3u;
static constexpr uint32_t SAVE_DATA_EVENT_TYPE_COMMIT_BACKUP_END = 4u;
static constexpr uint32_t SAVE_DATA_EVENT_TYPE_CONVERT_END       = 5u;

static constexpr size_t   SAVE_DATA_MEMORY_MAX_SIZE      = 32 * 1024 * 1024;
static constexpr uint32_t SAVE_DATA_MEMORY_SET_PARAM     = 1u;
static constexpr uint32_t SAVE_DATA_MEMORY_DOUBLE_BUFFER = 2u;

struct SaveDataMemory {
	std::vector<uint8_t> data;
	SaveDataParam        param {};
	uint32_t             option = 0;
};

// A writable mount bound to a transaction resource works on a private copy of the save.
// Commit (or sceSaveDataUmount2 with UMOUNT_MODE_COMMIT) publishes the copy of every prepared
// mount; sceSaveDataCancel starts the copy over from the save; unmounting discards whatever was
// not committed, including a save directory that only the transaction created.
struct SaveDataTransactionMount {
	int32_t               resource = -1;
	std::filesystem::path directory;
	bool                  prepared = false;
};

static std::map<std::filesystem::path, SaveDataMemory> g_save_data_memory;
static int32_t                   g_next_transaction_resource = 1;
static std::set<int32_t>         g_transaction_resources;
static std::deque<SaveDataEvent> g_save_data_events;
static SaveDataMountSlots        g_mount_slots;
static std::array<std::optional<SaveDataTransactionMount>, SaveDataMountSlots::COUNT>
                     g_transaction_mounts;
static Common::Mutex g_mount_mutex;

static bool valid_path_component(std::string_view name) {
	return !name.empty() && name != "." && name != ".." &&
	       name.find_first_not_of(
	           "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_-.@") ==
	           std::string_view::npos;
}

template <size_t N>
static bool valid_path_component(const char (&name)[N]) {
	const auto end = std::find(name, name + N, '\0');
	return end != name + N && valid_path_component(std::string_view(name, end - name));
}

static std::string get_title_id() {
	std::string title_id;
	if (!Loader::SystemContentParamSfoGetString("TITLE_ID", &title_id) ||
	    !valid_path_component(title_id)) {
		title_id = "UNKNOWN";
	}

	return title_id;
}

static std::string memory_dir_name(uint32_t slot_id) {
	return "sce_sdmemory" + (slot_id == 0 ? std::string() : std::to_string(slot_id));
}

static std::filesystem::path save_user_directory(std::string_view title_id, int32_t user_id) {
	auto directory = std::filesystem::path(SAVE_DATA_DIR);
	if (Config::IsGuestUserId(user_id)) {
		directory /= std::filesystem::path("[users]") / std::to_string(user_id);
	}
	return directory / title_id;
}

static bool is_memory_dir_name(std::string_view dir_name) {
	for (uint32_t slot = 0; slot < 4; slot++) {
		if (dir_name == memory_dir_name(slot)) {
			return true;
		}
	}
	return false;
}

static std::filesystem::path save_directory(std::string_view title_id, std::string_view dir_name,
                                            int32_t user_id) {
	if (is_memory_dir_name(dir_name)) {
		return std::filesystem::path(SAVE_DATA_DIR) / title_id / dir_name / std::to_string(user_id);
	}
	return save_user_directory(title_id, user_id) / dir_name;
}

static std::filesystem::path memory_directory(int32_t user_id, uint32_t slot_id) {
	return save_directory(get_title_id(), memory_dir_name(slot_id), user_id);
}

static bool valid_memory_range(const SaveDataMemoryData& data, size_t size) {
	return data.buf != nullptr && data.offset >= 0 && static_cast<uint64_t>(data.offset) <= size &&
	       data.buf_size <= size - static_cast<size_t>(data.offset);
}

// Replacing a flushed temporary file protects the
// previous save if writing fails or the emulator exits partway through an update.
static int write_save_file(const std::filesystem::path& path, const void* data, uint32_t size) {
	const auto   temporary = std::filesystem::path(path.string() + ".tmp");
	Common::File file;
	if (!file.Create(temporary)) {
		return SAVE_DATA_ERROR_INTERNAL;
	}
	uint32_t written = 0;
	file.Write(data, size, &written);
	const bool flushed = file.Flush();
	file.Close();
	std::error_code error;
	if (written == size && flushed) {
		// Common::File::RenameFile deliberately refuses to replace an existing file.
		std::filesystem::rename(temporary, path, error);
		if (!error) {
			return OK;
		}
	}
	std::filesystem::remove(temporary, error);
	return SAVE_DATA_ERROR_INTERNAL;
}

static int read_save_blocks(const std::filesystem::path& directory, uint64_t* blocks) {
	Common::File file(directory / "sce_sys" / "blocks.bin", Common::File::Mode::Read);
	if (file.IsInvalid() || file.Size() != sizeof(*blocks)) {
		return SAVE_DATA_ERROR_BROKEN;
	}
	uint64_t value = 0;
	uint32_t read = 0;
	file.Read(&value, sizeof(value), &read);
	if (read != sizeof(value) || value < SAVE_DATA_BLOCKS_MIN || value > SAVE_DATA_BLOCKS_MAX) {
		return SAVE_DATA_ERROR_BROKEN;
	}
	*blocks = value;
	return OK;
}

static int read_save_param(const std::filesystem::path& path, SaveDataParam* param) {
	std::error_code error;
	const bool exists = std::filesystem::exists(path, error);
	if (error) {
		return SAVE_DATA_ERROR_INTERNAL;
	}
	if (!exists) {
		return SAVE_DATA_ERROR_NOT_FOUND;
	}
	Common::File file(path, Common::File::Mode::Read);
	if (file.IsInvalid()) {
		return SAVE_DATA_ERROR_INTERNAL;
	}
	if (file.Size() != sizeof(*param)) {
		return SAVE_DATA_ERROR_BROKEN;
	}
	uint32_t read = 0;
	file.Read(param, sizeof(*param), &read);
	return read == sizeof(*param) ? OK : SAVE_DATA_ERROR_BROKEN;
}

static std::filesystem::path save_param_path(const std::filesystem::path& directory) {
	return directory / "sce_sys" / "param.bin";
}

static int64_t newest_save_time(const std::filesystem::path& directory) {
	int64_t mtime = 0;
	std::error_code error;
	for (std::filesystem::recursive_directory_iterator it(
	         directory, std::filesystem::directory_options::skip_permission_denied, error),
	     end;
	     it != end; it.increment(error)) {
		if (error) {
			error.clear();
			continue;
		}
		if (it->is_regular_file(error) && !error) {
			if (const auto times = Common::File::GetTimes(it->path())) {
				mtime = std::max(mtime, times->write_ns / 1000000000);
			}
		}
		error.clear();
	}
	return mtime;
}

static int load_save_param(const std::filesystem::path& directory, SaveDataParam* param) {
	*param = {};
	const int status = read_save_param(save_param_path(directory), param);
	if (status == OK) {
		param->mtime = newest_save_time(directory);
	}
	return status;
}

static int save_memory(const std::filesystem::path& directory, const SaveDataMemory& memory) {
	std::error_code error;
	std::filesystem::create_directories(directory, error);
	if (error) {
		return SAVE_DATA_ERROR_INTERNAL;
	}
	// Display metadata is a separate host sidecar, leaving memory.dat as raw guest bytes.
	int result = write_save_file(directory / "param.bin", &memory.param, sizeof(memory.param));
	if (result == OK) {
		result =
		    write_save_file(directory / "memory.dat", memory.data.data(), memory.data.size());
	}
	return result;
}

static int load_memory(const std::filesystem::path& directory, SaveDataMemory* memory,
                       size_t* existed_size) {
	std::error_code error;
	const bool      exists = std::filesystem::exists(directory / "memory.dat", error);
	if (error) {
		return SAVE_DATA_ERROR_INTERNAL;
	}
	if (!exists) {
		return OK;
	}
	Common::File file(directory / "memory.dat", Common::File::Mode::Read);
	if (file.IsInvalid()) {
		return SAVE_DATA_ERROR_INTERNAL;
	}
	*existed_size = file.Size();
	if (*existed_size == 0 || *existed_size > SAVE_DATA_MEMORY_MAX_SIZE) {
		return SAVE_DATA_ERROR_BROKEN;
	}
	const auto size = static_cast<uint32_t>(std::min(*existed_size, memory->data.size()));
	uint32_t   read = 0;
	file.Read(memory->data.data(), size, &read);
	if (read != size) {
		return SAVE_DATA_ERROR_BROKEN;
	}
	file.Close();
	return read_save_param(directory / "param.bin", &memory->param);
}

static void queue_save_data_event(uint32_t type, int32_t user_id,
                                  const SceSaveDataTitleId* title_id,
                                  const SceSaveDataDirName* dir_name, int32_t error_code = OK) {
	SaveDataEvent event = {};
	event.type          = type;
	event.error_code    = error_code;
	event.user_id       = user_id;
	if (title_id != nullptr) {
		std::memcpy(&event.title_id, title_id, sizeof(event.title_id));
	}
	if (dir_name != nullptr) {
		std::memcpy(&event.dir_name, dir_name, sizeof(event.dir_name));
	}

	g_save_data_events.push_back(event);
	if (g_save_data_events.size() > 20) {
		g_save_data_events.pop_front();
	}
}

static bool dir_name_match(const char* str, const char* pattern) {
	while (*str != '\0' && *pattern != '\0') {
		if (*pattern == '%') {
			for (const char* s = str;; s++) {
				if (dir_name_match(s, pattern + 1)) {
					return true;
				}
				if (*s == '\0') {
					break;
				}
			}
			return false;
		}
		if (*pattern == '_') {
			str++;
			pattern++;
			continue;
		}
		if (*pattern != *str) {
			return false;
		}
		str++;
		pattern++;
	}
	return *str == '\0' && *pattern == '\0';
}

// KYTY_LOG_SAVEDATA=1: every mount, prepare, commit, cancel and unmount on stderr (the game's log), for save problems.
[[gnu::format(printf, 1, 2)]] static void sd_trace(const char* format, ...) {
	static const bool on = [] {
		const char* v = std::getenv("KYTY_LOG_SAVEDATA");
		return v != nullptr && v[0] == '1';
	}();
	if (!on) {
		return;
	}
	va_list args;
	va_start(args, format);
	std::fprintf(stderr, "[savedata] ");
	std::vfprintf(stderr, format, args);
	va_end(args);
}

static int mount_save_data(int slot, const std::filesystem::path& directory,
                           uint32_t status, SaveDataMountResult* result) {
	const std::string mount_point = SaveDataMountSlots::MountPoint(static_cast<size_t>(slot));
	LibKernel::FileSystem::Mount(directory, mount_point);
	g_mount_slots.Mount(static_cast<size_t>(slot), directory);
	std::snprintf(result->mount_point.data, sizeof(result->mount_point.data), "%s",
	              mount_point.c_str());
	result->required_blocks = 0;
	result->mount_status    = status;
	return OK;
}

static bool same_directory(const std::filesystem::path& a, const std::filesystem::path& b) {
	std::error_code error;
	return a == b || std::filesystem::equivalent(a, b, error);
}

// Transactional mounts occupy their slot with the private copy, so the save itself is
// checked separately.
static int find_available(const std::filesystem::path& directory) {
	for (const auto& mount: g_transaction_mounts) {
		if (mount.has_value() && same_directory(mount->directory, directory)) {
			return SaveDataMountSlots::BUSY;
		}
	}
	return g_mount_slots.FindAvailable(directory);
}

// Private copies and commit scratch live in a hidden directory next to the saves.
static std::filesystem::path transaction_root(const std::filesystem::path& directory) {
	return directory.parent_path() / ".txn";
}

static std::filesystem::path transaction_stage(const std::filesystem::path& directory,
                                               int32_t                      resource) {
	return transaction_root(directory) / std::to_string(resource) / directory.filename();
}

static std::filesystem::path transaction_scratch(const std::filesystem::path& directory,
                                                 const char*                  suffix) {
	return transaction_root(directory) / (directory.filename().string() + suffix);
}

static void remove_empty_directory(const std::filesystem::path& directory) {
	std::error_code error;
	if (std::filesystem::is_directory(directory, error) &&
	    std::filesystem::is_empty(directory, error)) {
		std::filesystem::remove(directory, error);
	}
}

static void remove_transaction_stage(const std::filesystem::path& stage) {
	std::error_code error;
	std::filesystem::remove_all(stage, error);
	remove_empty_directory(stage.parent_path());
	remove_empty_directory(stage.parent_path().parent_path());
}

// A commit interrupted between moving the old save aside and publishing the new one leaves
// only the old save; bring it back.
static void restore_interrupted_commit(const std::filesystem::path& directory) {
	std::error_code error;
	const auto      old = transaction_scratch(directory, ".old");
	if (!std::filesystem::exists(directory, error) && !error &&
	    std::filesystem::is_directory(old, error)) {
		std::filesystem::rename(old, directory, error);
	}
}

static int copy_directory(const std::filesystem::path& from, const std::filesystem::path& to) {
	std::error_code error;
	std::filesystem::create_directories(to.parent_path(), error);
	if (!error) {
		std::filesystem::copy(from, to, std::filesystem::copy_options::recursive, error);
	}
	if (error) {
		std::filesystem::remove_all(to, error);
		return SAVE_DATA_ERROR_INTERNAL;
	}
	return OK;
}

static int commit_slots(const std::vector<size_t>& slots);

static int commit_transaction(int32_t resource) {
	std::vector<size_t> slots;
	for (size_t slot = 0; slot < g_transaction_mounts.size(); slot++) {
		const auto& mount = g_transaction_mounts[slot];
		if (mount.has_value() && mount->resource == resource && mount->prepared) {
			slots.push_back(slot);
		}
	}
	size_t bound = 0;
	for (const auto& mount: g_transaction_mounts) {
		bound += mount.has_value() && mount->resource == resource ? 1 : 0;
	}
	const int status = commit_slots(slots);
	sd_trace("commit resource %d: %zu prepared of %zu mounts on it published, status 0x%x\n", resource, slots.size(), bound,
	         static_cast<uint32_t>(status));
	return status;
}

// Publishes the private copies of `slots` (all of them or none: each is copied first).
static int commit_slots(const std::vector<size_t>& slots) {

	// Copy every participant before touching any save so a failure leaves all of them as
	// they were.
	std::error_code error;
	for (size_t i = 0; i < slots.size(); i++) {
		const auto& directory = g_transaction_mounts[slots[i]]->directory;
		const auto  incoming  = transaction_scratch(directory, ".new");
		std::filesystem::remove_all(incoming, error);
		if (copy_directory(g_mount_slots.Directory(slots[i]), incoming) != OK) {
			for (size_t j = 0; j < i; j++) {
				std::filesystem::remove_all(
				    transaction_scratch(g_transaction_mounts[slots[j]]->directory, ".new"), error);
			}
			return SAVE_DATA_ERROR_INTERNAL;
		}
	}

	int status = OK;
	for (size_t slot: slots) {
		const auto& directory = g_transaction_mounts[slot]->directory;
		const auto  incoming  = transaction_scratch(directory, ".new");
		const auto  old       = transaction_scratch(directory, ".old");
		std::filesystem::remove_all(old, error);
		error.clear();
		const bool existed = std::filesystem::exists(directory, error);
		if (existed) {
			std::filesystem::rename(directory, old, error);
		}
		if (!error) {
			std::filesystem::rename(incoming, directory, error);
			if (error && existed) {
				std::error_code restore;
				std::filesystem::rename(old, directory, restore);
			}
		}
		if (error) {
			std::filesystem::remove_all(incoming, error);
			status = SAVE_DATA_ERROR_INTERNAL;
			continue;
		}
		std::filesystem::remove_all(old, error);
		remove_empty_directory(transaction_root(directory));
	}
	return status;
}

int KYTY_SYSV_ABI SaveDataInitialize3(const void* /*init*/) {
	PRINT_NAME();

	// EXIT_NOT_IMPLEMENTED(init != nullptr);

	return OK;
}

int KYTY_SYSV_ABI SaveDataTerminate() {
	PRINT_NAME();

	Common::LockGuard lock(g_mount_mutex);
	if (!g_mount_slots.Empty()) {
		return SAVE_DATA_ERROR_BUSY;
	}
	g_save_data_events.clear();
	g_save_data_memory.clear();

	return OK;
}

int KYTY_SYSV_ABI SaveDataCreateTransactionResource(uint32_t size) {
	PRINT_NAME();

	LOGF("\t size = %" PRIu32 "\n", size);

	Common::LockGuard lock(g_mount_mutex);
	const int32_t     resource = g_next_transaction_resource++;
	g_transaction_resources.insert(resource);
	sd_trace("transaction resource %d created\n", resource);
	return resource;
}

int KYTY_SYSV_ABI SaveDataDeleteTransactionResource(int32_t resource) {
	PRINT_NAME();

	LOGF("\t resource = %" PRId32 "\n", resource);

	Common::LockGuard lock(g_mount_mutex);
	if (g_transaction_resources.erase(resource) == 0) {
		return SAVE_DATA_ERROR_PARAMETER;
	}
	// Mounts still bound to the resource can no longer commit; their changes are dropped
	// when they are unmounted.
	for (auto& mount: g_transaction_mounts) {
		if (mount.has_value() && mount->resource == resource) {
			mount->prepared = false;
		}
	}

	return OK;
}

int KYTY_SYSV_ABI SaveDataDirNameSearch(const SaveDataDirNameSearchCond* cond,
                                        SaveDataDirNameSearchResult*     result) {
	PRINT_NAME();

	if (cond == nullptr || result == nullptr ||
	    (cond->title_id != nullptr && !valid_path_component(cond->title_id->data)) ||
	    (result->dir_names_num != 0 && result->dir_names == nullptr) ||
	    (cond->dir_name != nullptr &&
	     std::memchr(cond->dir_name->data, 0, sizeof(cond->dir_name->data)) == nullptr) ||
	    static_cast<uint32_t>(cond->key) > static_cast<uint32_t>(SaveDataSortKey::FreeBlocks) ||
	    static_cast<uint32_t>(cond->order) > static_cast<uint32_t>(SaveDataSortOrder::Descent)) {
		return SAVE_DATA_ERROR_PARAMETER;
	}
	if (cond->user_id < 0) {
		return SAVE_DATA_ERROR_INVALID_LOGIN_USER;
	}

	LOGF("\t user_id       = %d\n"
	     "\t title_id      = %s\n"
	     "\t dir_name      = %s\n"
	     "\t key           = %" PRIu32 "\n"
	     "\t order         = %" PRIu32 "\n"
	     "\t dir_names_num = %" PRIu32 "\n",
	     cond->user_id, cond->title_id != nullptr ? cond->title_id->data : "<default>",
	     cond->dir_name != nullptr ? cond->dir_name->data : "<all>",
	     static_cast<uint32_t>(cond->key), static_cast<uint32_t>(cond->order),
	     result->dir_names_num);

	result->hit_num = 0;
	result->pad     = 0;
	result->set_num = 0;
	std::memset(result->reserved, 0, sizeof(result->reserved));
	result->pad2 = 0;

	Common::LockGuard lock(g_mount_mutex);
	const std::string title_id = cond->title_id != nullptr ? cond->title_id->data : get_title_id();
	const auto        root     = save_user_directory(title_id, cond->user_id);
	struct Found {
		uint64_t    key = 0;
		std::string name;
		auto        operator<=>(const Found&) const = default;
	};
	std::vector<Found> dir_list;

	if (Common::File::IsDirectoryExisting(root)) {
		for (const auto& entry: Common::File::GetDirEntries(root)) {
			if (!entry.is_file && entry.name != "." && entry.name != ".." &&
			    !entry.name.starts_with("sce_") && valid_path_component(entry.name) &&
			    Common::File::IsFileExisting(save_param_path(root / entry.name))) {
				if (cond->dir_name == nullptr || cond->dir_name->data[0] == '\0' ||
				    dir_name_match(Common::ToLower(entry.name).c_str(),
				                   Common::ToLower(std::string(cond->dir_name->data)).c_str())) {
					dir_list.push_back({.name = entry.name});
				}
			}
		}
	}

	// A save whose metadata cannot be read sorts as 0.
	for (auto& found: dir_list) {
		const auto directory = root / found.name;
		switch (cond->key) {
			case SaveDataSortKey::UserParam: {
				SaveDataParam param {};
				read_save_param(save_param_path(directory), &param);
				found.key = param.user_param;
				break;
			}
			case SaveDataSortKey::Blocks:
			case SaveDataSortKey::FreeBlocks: read_save_blocks(directory, &found.key); break;
			case SaveDataSortKey::Mtime:
				found.key = static_cast<uint64_t>(newest_save_time(directory));
				break;
			default: break;
		}
	}
	// Directory names break ties; descending order reverses both.
	std::sort(dir_list.begin(), dir_list.end());
	if (cond->order == SaveDataSortOrder::Descent) {
		std::reverse(dir_list.begin(), dir_list.end());
	}

	auto max_count =
	    (result->dir_names_num < dir_list.size() ? result->dir_names_num : dir_list.size());

	result->hit_num = static_cast<uint32_t>(dir_list.size());
	result->set_num = static_cast<uint32_t>(max_count);

	for (size_t i = 0; i < max_count; i++) {
		std::snprintf(result->dir_names[i].data, sizeof(result->dir_names[i].data), "%s",
		              dir_list[i].name.c_str());
		if (result->params != nullptr) {
			const int status = load_save_param(root / dir_list[i].name, &result->params[i]);
			if (status != OK) {
				return status;
			}
		}
		if (result->infos != nullptr) {
			auto& info = result->infos[i];
			info = {};
			const int status = read_save_blocks(root / dir_list[i].name, &info.blocks);
			if (status != OK) {
				return status;
			}
			// Host-directory saves report their allocation as free space.
			info.free_blocks = info.blocks;
		}
	}

	return OK;
}

int KYTY_SYSV_ABI SaveDataMount3(const SaveDataMount3* mount, SaveDataMountResult* mount_result) {
	PRINT_NAME();

	if (mount == nullptr || mount_result == nullptr || mount->dir_name == nullptr ||
	    !valid_path_component(mount->dir_name->data)) {
		return SAVE_DATA_ERROR_PARAMETER;
	}
	if (mount->user_id < 0) {
		return SAVE_DATA_ERROR_INVALID_LOGIN_USER;
	}

	LOGF("\t user_id       = %d\n"
	     "\t dir_name      = %s\n"
	     "\t blocks        = %" PRIu64 "\n"
	     "\t system_blocks = %" PRIu64 "\n"
	     "\t mount_mode    = %" PRIu32 "\n"
	     "\t resource      = %" PRId32 "\n",
	     mount->user_id, mount->dir_name->data, mount->blocks, mount->system_blocks,
	     mount->mount_mode, mount->resource);

	Common::LockGuard lock(g_mount_mutex);
	const std::string dir_name  = mount->dir_name->data;
	const auto        mount_dir = save_directory(get_title_id(), dir_name, mount->user_id);
	const bool create  = ((mount->mount_mode & 4u) != 0);
	const bool create2 = ((mount->mount_mode & 32u) != 0);
	const bool open    = (!create && !create2 && ((mount->mount_mode & 3u) != 0));
	sd_trace("mount %s mode 0x%x resource %d\n", dir_name.c_str(), mount->mount_mode, mount->resource);

	const int slot = find_available(mount_dir);
	if (slot == SaveDataMountSlots::BUSY) {
		return SAVE_DATA_ERROR_BUSY;
	}
	if (slot == SaveDataMountSlots::FULL) {
		return SAVE_DATA_ERROR_MOUNT_FULL;
	}

	if (!create && !create2 && !open) {
		EXIT("unknown mount mode: %u", mount->mount_mode);
	}

	restore_interrupted_commit(mount_dir);
	const bool exists = Common::File::IsDirectoryExisting(mount_dir);
	if (open && !exists) {
		return SAVE_DATA_ERROR_NOT_FOUND;
	}

	if (create && exists) {
		return SAVE_DATA_ERROR_EXISTS;
	}

	const bool creating = (create || create2) && !exists;
	if (creating &&
	    (mount->blocks < SAVE_DATA_BLOCKS_MIN || mount->blocks > SAVE_DATA_BLOCKS_MAX)) {
		return SAVE_DATA_ERROR_PARAMETER;
	}

	// Read-only mounts never write, so only writable ones need the private copy.
	const bool writable    = create || create2 || (mount->mount_mode & 2u) != 0;
	bool       transaction = writable && g_transaction_resources.contains(mount->resource) &&
	                         !is_memory_dir_name(dir_name);
	auto       target      = mount_dir;
	if (transaction) {
		target = transaction_stage(mount_dir, mount->resource);
		std::error_code error;
		std::filesystem::remove_all(target, error);
		error.clear();
		const bool staged = exists ? copy_directory(mount_dir, target) == OK
		                           : (std::filesystem::create_directories(target, error), !error);
		if (!staged) {
			// No private copy: the save is written in place, outside the transaction, never refused.
			remove_transaction_stage(target);
			std::fprintf(stderr, "SaveData: no private copy of %s; it is written in place, outside the transaction\n",
			             mount_dir.string().c_str());
			transaction = false;
			target      = mount_dir;
		}
	}
	const auto discard = [&] {
		std::error_code error;
		if (transaction) {
			remove_transaction_stage(target);
		} else {
			std::filesystem::remove_all(target, error);
		}
	};

	if (creating) {
		const auto metadata = target / "sce_sys";
		std::error_code error;
		std::filesystem::create_directories(metadata, error);
		if (error) {
			discard();
			return SAVE_DATA_ERROR_INTERNAL;
		}
		const int status = write_save_file(metadata / "blocks.bin", &mount->blocks,
		                                   sizeof(mount->blocks));
		if (status != OK) {
			discard();
			return status;
		}
		const SaveDataParam initial {};
		const int param_status = write_save_file(save_param_path(target), &initial,
		                                         sizeof(initial));
		if (param_status != OK) {
			discard();
			return param_status;
		}
	}

	if (transaction) {
		g_transaction_mounts[static_cast<size_t>(slot)] =
		    SaveDataTransactionMount {.resource = mount->resource, .directory = mount_dir};
	}
	*mount_result = {};
	const int mounted = mount_save_data(slot, target, creating ? 1u : 0u, mount_result);
	sd_trace("  -> %s: %s%s, slot %d, %s\n", mounted == OK ? "ok" : "FAILED", creating ? "created, " : "",
	         transaction ? "private copy" : "in place", slot, mount_result->mount_point.data);
	return mounted;
}

int KYTY_SYSV_ABI SaveDataSetupSaveDataMemory2(const SaveDataMemorySetup2* setup_param,
                                               SaveDataMemorySetupResult*  result) {
	PRINT_NAME();

	if (setup_param == nullptr || setup_param->slot_id >= 4 || setup_param->memory_size == 0 ||
	    setup_param->memory_size > SAVE_DATA_MEMORY_MAX_SIZE || (setup_param->option & ~3u) != 0) {
		return SAVE_DATA_ERROR_PARAMETER;
	}
	if (setup_param->user_id < 0) {
		return SAVE_DATA_ERROR_INVALID_LOGIN_USER;
	}

	LOGF("\t option           = 0x%08" PRIx32 "\n"
	     "\t user_id          = %" PRId32 "\n"
	     "\t memory_size      = %" PRIu64 "\n"
	     "\t icon_memory_size = %" PRIu64 "\n"
	     "\t slot_id          = %" PRIu32 "\n",
	     setup_param->option, setup_param->user_id, static_cast<uint64_t>(setup_param->memory_size),
	     static_cast<uint64_t>(setup_param->icon_memory_size), setup_param->slot_id);

	Common::LockGuard lock(g_mount_mutex);
	const auto        directory = memory_directory(setup_param->user_id, setup_param->slot_id);
	if (g_save_data_memory.contains(directory) ||
	    find_available(directory) ==
	        SaveDataMountSlots::BUSY) {
		return SAVE_DATA_ERROR_BUSY;
	}
	size_t total = setup_param->memory_size *
	               ((setup_param->option & SAVE_DATA_MEMORY_DOUBLE_BUFFER) != 0 ? 2 : 1);
	for (const auto& [path, memory]: g_save_data_memory) {
		total +=
		    memory.data.size() * ((memory.option & SAVE_DATA_MEMORY_DOUBLE_BUFFER) != 0 ? 2 : 1);
	}
	if (g_save_data_memory.size() >= 4 || total > SAVE_DATA_MEMORY_MAX_SIZE) {
		return SAVE_DATA_ERROR_LIMITATION_OVER;
	}
	SaveDataMemory memory;
	memory.data.resize(setup_param->memory_size);
	memory.option = setup_param->option;
	std::snprintf(memory.param.title, sizeof(memory.param.title), "Saved Data");
	size_t    existed_size = 0;
	const int status       = load_memory(directory, &memory, &existed_size);
	if (status != OK) {
		return status;
	}
	if (existed_size == 0 && setup_param->init_param != nullptr &&
	    (memory.option & SAVE_DATA_MEMORY_SET_PARAM) != 0) {
		memory.param       = *setup_param->init_param;
		memory.param.mtime = 0;
	}
	g_save_data_memory.emplace(directory, std::move(memory));

	if (result != nullptr) {
		*result                     = {};
		result->existed_memory_size = existed_size;
	}

	return OK;
}

int KYTY_SYSV_ABI SaveDataGetSaveDataMemory2(SaveDataMemoryGet2* get_param) {
	PRINT_NAME();

	if (get_param == nullptr || get_param->slot_id >= 4) {
		return SAVE_DATA_ERROR_PARAMETER;
	}
	if (get_param->user_id < 0) {
		return SAVE_DATA_ERROR_INVALID_LOGIN_USER;
	}

	LOGF("\t user_id  = %" PRId32 "\n"
	     "\t data     = 0x%016" PRIx64 "\n"
	     "\t param    = 0x%016" PRIx64 "\n"
	     "\t icon     = 0x%016" PRIx64 "\n"
	     "\t slot_id  = %" PRIu32 "\n",
	     get_param->user_id, reinterpret_cast<uint64_t>(get_param->data),
	     reinterpret_cast<uint64_t>(get_param->param), reinterpret_cast<uint64_t>(get_param->icon),
	     get_param->slot_id);

	Common::LockGuard lock(g_mount_mutex);
	const auto        it =
	    g_save_data_memory.find(memory_directory(get_param->user_id, get_param->slot_id));
	if (it == g_save_data_memory.end()) {
		return SAVE_DATA_ERROR_MEMORY_NOT_READY;
	}
	const auto& memory = it->second;
	if ((get_param->param != nullptr && (memory.option & SAVE_DATA_MEMORY_SET_PARAM) == 0) ||
	    (get_param->data != nullptr && !valid_memory_range(*get_param->data, memory.data.size()))) {
		return SAVE_DATA_ERROR_PARAMETER;
	}
	if (get_param->data != nullptr) {
		const auto& data = *get_param->data;
		std::memcpy(data.buf, memory.data.data() + data.offset, data.buf_size);
	}
	if (get_param->param != nullptr) {
		*get_param->param = memory.param;
	}
	if (get_param->icon != nullptr) {
		get_param->icon->data_size = 0;
	}

	return OK;
}

int KYTY_SYSV_ABI SaveDataSetSaveDataMemory2(const SaveDataMemorySet2* set_param) {
	PRINT_NAME();

	if (set_param == nullptr || set_param->slot_id >= 4 || set_param->data_num > 5 ||
	    (set_param->data == nullptr && set_param->data_num != 0)) {
		return SAVE_DATA_ERROR_PARAMETER;
	}
	if (set_param->user_id < 0) {
		return SAVE_DATA_ERROR_INVALID_LOGIN_USER;
	}

	LOGF("\t user_id  = %" PRId32 "\n"
	     "\t data     = 0x%016" PRIx64 "\n"
	     "\t param    = 0x%016" PRIx64 "\n"
	     "\t icon     = 0x%016" PRIx64 "\n"
	     "\t data_num = %" PRIu32 "\n"
	     "\t slot_id  = %" PRIu32 "\n",
	     set_param->user_id, reinterpret_cast<uint64_t>(set_param->data),
	     reinterpret_cast<uint64_t>(set_param->param), reinterpret_cast<uint64_t>(set_param->icon),
	     set_param->data_num, set_param->slot_id);

	Common::LockGuard lock(g_mount_mutex);
	const auto        it =
	    g_save_data_memory.find(memory_directory(set_param->user_id, set_param->slot_id));
	if (it == g_save_data_memory.end()) {
		return SAVE_DATA_ERROR_MEMORY_NOT_READY;
	}
	if (set_param->param != nullptr && (it->second.option & SAVE_DATA_MEMORY_SET_PARAM) == 0) {
		return SAVE_DATA_ERROR_PARAMETER;
	}
	// Some games supply one descriptor with an implicit zero count.
	const uint32_t data_num =
	    set_param->data != nullptr && set_param->data_num == 0 ? 1 : set_param->data_num;
	for (uint32_t i = 0; i < data_num; i++) {
		if (!valid_memory_range(set_param->data[i], it->second.data.size())) {
			return SAVE_DATA_ERROR_PARAMETER;
		}
	}
	if (data_num == 0 && set_param->param == nullptr) {
		return OK;
	}

	// Save the complete update before publishing it so progress survives process exit.
	auto updated = it->second;
	for (uint32_t i = 0; i < data_num; i++) {
		const auto& data = set_param->data[i];
		std::memcpy(updated.data.data() + data.offset, data.buf, data.buf_size);
	}
	if (set_param->param != nullptr) {
		updated.param = *set_param->param;
	}
	updated.param.mtime = static_cast<int64_t>(std::time(nullptr));
	const int status    = save_memory(it->first, updated);
	if (status == OK) {
		it->second = std::move(updated);
	}
	return status;
}

int KYTY_SYSV_ABI SaveDataTransferringMount(const SaveDataTransferringMount* mount,
                                            SaveDataMountResult*             mount_result) {
	PRINT_NAME();

	if (mount == nullptr || mount_result == nullptr || mount->title_id == nullptr ||
	    mount->dir_name == nullptr || !valid_path_component(mount->title_id->data) ||
	    !valid_path_component(mount->dir_name->data)) {
		return SAVE_DATA_ERROR_PARAMETER;
	}
	if (mount->user_id < 0) {
		return SAVE_DATA_ERROR_INVALID_LOGIN_USER;
	}

	LOGF("\t user_id  = %" PRId32 "\n"
	     "\t title_id = %s\n"
	     "\t dir_name = %s\n",
	     mount->user_id, mount->title_id->data, mount->dir_name->data);

	*mount_result = {};

	Common::LockGuard lock(g_mount_mutex);
	const std::string dir_name = mount->dir_name->data;
	const auto mount_dir = save_directory(mount->title_id->data, dir_name, mount->user_id);
	const int slot = find_available(mount_dir);
	if (slot == SaveDataMountSlots::BUSY) {
		return SAVE_DATA_ERROR_BUSY;
	}
	if (slot == SaveDataMountSlots::FULL) {
		return SAVE_DATA_ERROR_MOUNT_FULL;
	}

	if (!Common::File::IsDirectoryExisting(mount_dir)) {
		return SAVE_DATA_ERROR_NOT_FOUND;
	}

	return mount_save_data(slot, mount_dir, 0, mount_result);
}

int KYTY_SYSV_ABI SaveDataUmount2(uint32_t mode, const SaveDataMountPoint* mount_point) {
	PRINT_NAME();

	if (mount_point == nullptr) {
		return SAVE_DATA_ERROR_PARAMETER;
	}

	LOGF("\t mode        = %" PRIu32 "\n"
	     "\t mount_point = %s\n",
	     mode, mount_point->data);

	Common::LockGuard lock(g_mount_mutex);
	const std::string point = mount_point->data;
	const int         slot  = g_mount_slots.Find(point);
	if (slot == SaveDataMountSlots::FULL) {
		return SAVE_DATA_ERROR_NOT_FOUND;
	}

	if ((mode & SAVE_DATA_UMOUNT_MODE_BACKUP_ASYNC) != 0) {
		queue_save_data_event(SAVE_DATA_EVENT_TYPE_UMOUNT_BACKUP_END, 0, nullptr, nullptr);
	}
	const auto directory = g_mount_slots.Directory(static_cast<size_t>(slot));
	auto&      transaction = g_transaction_mounts[static_cast<size_t>(slot)];
	// UMOUNT_MODE_COMMIT publishes this mount's prepared update, as sceSaveDataCommit would (a failed
	// commit keeps the save as it was and still unmounts).
	sd_trace("umount %s mode 0x%x: %s\n", point.c_str(), mode,
	         !transaction.has_value() ? "in place" : transaction->prepared ? "private copy, prepared" : "private copy, not prepared");
	if (transaction.has_value() && (mode & SAVE_DATA_UMOUNT_MODE_COMMIT) != 0 && (mode & SAVE_DATA_UMOUNT_MODE_CANCEL) == 0 &&
	    transaction->prepared && g_transaction_resources.contains(transaction->resource)) {
		const int committed = commit_slots({static_cast<size_t>(slot)});
		sd_trace("  -> committed on unmount, status 0x%x\n", static_cast<uint32_t>(committed));
	}
	LibKernel::FileSystem::Umount(point);
	g_mount_slots.Release(static_cast<size_t>(slot));
	if (transaction.has_value()) {
		remove_transaction_stage(directory);
		transaction.reset();
	}

	return OK;
}

int KYTY_SYSV_ABI SaveDataPrepare(const SaveDataMountPoint*   mount_point,
                                  const SaveDataPrepareParam* param) {
	PRINT_NAME();

	if (mount_point == nullptr || param == nullptr) {
		return SAVE_DATA_ERROR_PARAMETER;
	}

	LOGF("\t mount_point  = %s\n"
	     "\t resource     = %" PRId32 "\n"
	     "\t prepare_mode = %" PRIu32 "\n",
	     mount_point->data, param->resource, param->prepare_mode);

	Common::LockGuard lock(g_mount_mutex);
	const int         slot = g_mount_slots.Find(mount_point->data);
	if (slot == SaveDataMountSlots::FULL) {
		return SAVE_DATA_ERROR_NOT_MOUNTED;
	}
	auto& transaction = g_transaction_mounts[static_cast<size_t>(slot)];
	if (!transaction.has_value()) {
		// Without a transaction every write already lands in the save.
		sd_trace("prepare %s resource %d: no transaction on this mount\n", mount_point->data, param->resource);
		return OK;
	}
	if (transaction->resource != param->resource ||
	    !g_transaction_resources.contains(param->resource)) {
		sd_trace("prepare %s resource %d: REFUSED (mount's resource %d)\n", mount_point->data, param->resource,
		         transaction->resource);
		return SAVE_DATA_ERROR_PARAMETER;
	}
	transaction->prepared = true;
	sd_trace("prepare %s resource %d\n", mount_point->data, param->resource);

	return OK;
}

int KYTY_SYSV_ABI SaveDataCommit(const SaveDataCommitParam* param) {
	PRINT_NAME();

	if (param == nullptr) {
		return SAVE_DATA_ERROR_PARAMETER;
	}

	LOGF("\t resource    = %" PRId32 "\n"
	     "\t commit_mode = %" PRIu32 "\n",
	     param->resource, param->commit_mode);

	Common::LockGuard lock(g_mount_mutex);
	if (!g_transaction_resources.contains(param->resource)) {
		sd_trace("commit resource %d: REFUSED (unknown resource)\n", param->resource);
		return SAVE_DATA_ERROR_PARAMETER;
	}
	const int status = commit_transaction(param->resource);
	if (status != OK) {
		return status;
	}

	if ((param->commit_mode & SAVE_DATA_COMMIT_MODE_BACKUP_ASYNC) != 0) {
		queue_save_data_event(SAVE_DATA_EVENT_TYPE_COMMIT_BACKUP_END, 0, nullptr, nullptr);
	}

	return OK;
}

// Drops the updates of every mount bound to `resource`: each private copy starts over from the save.
int KYTY_SYSV_ABI SaveDataCancel(int32_t resource) {
	PRINT_NAME();

	LOGF("\t resource = %" PRId32 "\n", resource);
	sd_trace("cancel resource %d\n", resource);

	Common::LockGuard lock(g_mount_mutex);
	for (size_t slot = 0; slot < g_transaction_mounts.size(); slot++) {
		auto& mount = g_transaction_mounts[slot];
		if (!mount.has_value() || mount->resource != resource) {
			continue;
		}
		const auto      stage = g_mount_slots.Directory(slot);
		std::error_code error;
		if (!std::filesystem::exists(mount->directory, error)) {
			// A save only this transaction made: it stays made (sce_sys), its files go.
			for (const auto& entry: std::filesystem::directory_iterator(stage, error)) {
				if (entry.path().filename() != "sce_sys") {
					std::error_code ignored;
					std::filesystem::remove_all(entry.path(), ignored);
				}
			}
		} else {
			std::filesystem::remove_all(stage, error);
			if (copy_directory(mount->directory, stage) != OK) {
				std::filesystem::create_directories(stage, error); // (the mount stays usable; a commit would publish it empty)
			}
		}
		mount->prepared = false;
	}
	return OK;
}

int KYTY_SYSV_ABI SaveDataDelete(const SaveDataDelete* del) {
	PRINT_NAME();

	if (del == nullptr || del->dir_name == nullptr || !valid_path_component(del->dir_name->data) ||
	    (del->title_id != nullptr && !valid_path_component(del->title_id->data))) {
		return SAVE_DATA_ERROR_PARAMETER;
	}
	if (del->user_id < 0) {
		return SAVE_DATA_ERROR_INVALID_LOGIN_USER;
	}

	LOGF("\t user_id  = %" PRId32 "\n"
	     "\t title_id = %s\n"
	     "\t dir_name = %s\n",
	     del->user_id, del->title_id != nullptr ? del->title_id->data : "<default>",
	     del->dir_name->data);

	Common::LockGuard lock(g_mount_mutex);
	const auto dir = save_directory(del->title_id != nullptr ? del->title_id->data : get_title_id(),
	                                del->dir_name->data, del->user_id);
	if (find_available(dir) == SaveDataMountSlots::BUSY ||
	    g_save_data_memory.contains(dir)) {
		return SAVE_DATA_ERROR_BUSY;
	}
	std::error_code error;
	std::filesystem::remove_all(dir, error);

	return error ? SAVE_DATA_ERROR_INTERNAL : OK;
}

int KYTY_SYSV_ABI SaveDataGetParam(const SaveDataMountPoint* mount_point, uint32_t param_type,
                                   void* param_buf, size_t param_buf_size, size_t* got_size) {
	PRINT_NAME();

	if (mount_point == nullptr || param_buf == nullptr || param_type > 5 ||
	    std::memchr(mount_point->data, 0, sizeof(mount_point->data)) == nullptr) {
		return SAVE_DATA_ERROR_PARAMETER;
	}

	LOGF("\t mount_point    = %s\n"
	     "\t param_type     = %u\n"
	     "\t param_buf_size = %" PRIu64 "\n",
	     mount_point->data, param_type, param_buf_size);
	Common::LockGuard lock(g_mount_mutex);
	const int slot = g_mount_slots.Find(mount_point->data);
	if (slot == SaveDataMountSlots::FULL) {
		return SAVE_DATA_ERROR_NOT_MOUNTED;
	}

	SaveDataParam param {};
	const int status = load_save_param(g_mount_slots.Directory(static_cast<size_t>(slot)), &param);
	if (status != OK) {
		return status;
	}
	size_t size = 0;
	if (param_type == 0) {
		size = sizeof(param);
		if (param_buf_size < size) {
			return SAVE_DATA_ERROR_PARAMETER;
		}
		std::memcpy(param_buf, &param, size);
	} else if (param_type == 4 || param_type == 5) {
		size = param_type == 4 ? sizeof(param.user_param) : sizeof(param.mtime);
		if (param_buf_size < size) {
			return SAVE_DATA_ERROR_PARAMETER;
		}
		std::memcpy(param_buf, param_type == 4 ? static_cast<const void*>(&param.user_param)
		                                         : static_cast<const void*>(&param.mtime), size);
	} else {
		if (param_buf_size == 0) {
			return SAVE_DATA_ERROR_PARAMETER;
		}
		const auto field = param_text_field(param, param_type);
		size = std::min(static_cast<size_t>(
		                    std::find(field.data, field.data + field.size, '\0') - field.data),
		                param_buf_size - 1);
		std::memcpy(param_buf, field.data, size);
		static_cast<char*>(param_buf)[size++] = '\0';
	}
	if (got_size != nullptr) {
		*got_size = size;
	}

	return OK;
}

int KYTY_SYSV_ABI SaveDataLoadIcon(const SaveDataMountPoint* mount_point, SaveDataIcon* icon) {
	PRINT_NAME();

	if (mount_point == nullptr || icon == nullptr) {
		return SAVE_DATA_ERROR_PARAMETER;
	}

	LOGF("\t mount_point = %s\n"
	     "\t buf         = %016" PRIx64 "\n"
	     "\t buf_size    = %" PRIu64 "\n",
	     mount_point->data, reinterpret_cast<uint64_t>(icon->buf), icon->buf_size);

	icon->data_size = 0;

	return OK;
}

int KYTY_SYSV_ABI SaveDataSaveIconByPath(const SaveDataMountPoint* mount_point, const char* path) {
	PRINT_NAME();

	if (mount_point == nullptr || path == nullptr) {
		return SAVE_DATA_ERROR_PARAMETER;
	}

	LOGF("\t mount_point = %s\n"
	     "\t path        = %s\n",
	     mount_point->data, path);

	return OK;
}

int KYTY_SYSV_ABI SaveDataSyncSaveDataMemory(const SaveDataMemorySync* sync_param) {
	PRINT_NAME();

	if (sync_param == nullptr || sync_param->slot_id >= 4 || sync_param->option > 1) {
		return SAVE_DATA_ERROR_PARAMETER;
	}
	if (sync_param->user_id < 0) {
		return SAVE_DATA_ERROR_INVALID_LOGIN_USER;
	}
	Common::LockGuard lock(g_mount_mutex);
	const auto        it =
	    g_save_data_memory.find(memory_directory(sync_param->user_id, sync_param->slot_id));
	if (it == g_save_data_memory.end()) {
		return SAVE_DATA_ERROR_MEMORY_NOT_READY;
	}
	const auto dir_name = memory_dir_name(sync_param->slot_id);
	if (find_available(it->first) == SaveDataMountSlots::BUSY) {
		return SAVE_DATA_ERROR_BUSY;
	}
	const int status = save_memory(it->first, it->second);
	if (sync_param->option == 1) {
		return status;
	}
	SceSaveDataTitleId title {};
	SceSaveDataDirName directory {};
	std::snprintf(title.data, sizeof(title.data), "%s", get_title_id().c_str());
	std::snprintf(directory.data, sizeof(directory.data), "%s", dir_name.c_str());
	queue_save_data_event(SAVE_DATA_EVENT_TYPE_MEMORY_SYNC_END, sync_param->user_id, &title,
	                      &directory, status);

	return OK;
}

int KYTY_SYSV_ABI SaveDataGetEventResult(const void* /*event_param*/, SaveDataEvent* event) {
	PRINT_NAME();

	if (event == nullptr) {
		return SAVE_DATA_ERROR_PARAMETER;
	}

	Common::LockGuard lock(g_mount_mutex);
	if (g_save_data_events.empty()) {
		return SAVE_DATA_ERROR_NOT_FOUND;
	}

	*event = g_save_data_events.front();
	g_save_data_events.pop_front();

	LOGF("\t type       = %" PRIu32 "\n"
	     "\t error_code = %" PRId32 "\n"
	     "\t user_id    = %" PRId32 "\n"
	     "\t title_id   = %.10s\n"
	     "\t dir_name   = %.32s\n",
	     event->type, event->error_code, event->user_id, event->title_id.data,
	     event->dir_name.data);

	return OK;
}

int KYTY_SYSV_ABI SaveDataConvert(const SaveDataConvert* convert) {
	PRINT_NAME();

	const auto valid_name = [](const SceSaveDataDirName* name) {
		return valid_path_component(name->data) && !is_memory_dir_name(name->data);
	};
	if (convert == nullptr || convert->src_dir_name == nullptr ||
	    !valid_name(convert->src_dir_name) ||
	    (convert->dst_dir_name != nullptr && !valid_name(convert->dst_dir_name)) ||
	    convert->dst_blocks < SAVE_DATA_BLOCKS_MIN || convert->dst_blocks > SAVE_DATA_BLOCKS_MAX) {
		return SAVE_DATA_ERROR_PARAMETER;
	}
	if (convert->user_id < 0) {
		return SAVE_DATA_ERROR_INVALID_LOGIN_USER;
	}

	LOGF("\t user_id      = %" PRId32 "\n"
	     "\t src_dir_name = %s\n"
	     "\t dst_dir_name = %s\n"
	     "\t dst_blocks   = %" PRIu64 "\n",
	     convert->user_id, convert->src_dir_name->data,
	     convert->dst_dir_name != nullptr ? convert->dst_dir_name->data : "<none>",
	     convert->dst_blocks);

	Common::LockGuard lock(g_mount_mutex);
	const auto        source =
	    save_directory(get_title_id(), convert->src_dir_name->data, convert->user_id);
	if (!Common::File::IsDirectoryExisting(source)) {
		return SAVE_DATA_ERROR_NOT_FOUND;
	}
	if (find_available(source) == SaveDataMountSlots::BUSY) {
		return SAVE_DATA_ERROR_BUSY;
	}
	if (convert->dst_dir_name != nullptr &&
	    Common::File::IsDirectoryExisting(
	        save_directory(get_title_id(), convert->dst_dir_name->data, convert->user_id))) {
		return SAVE_DATA_ERROR_EXISTS;
	}
	uint64_t blocks = 0;
	int      status = read_save_blocks(source, &blocks);
	if (status == OK) {
		if (convert->dst_blocks == blocks) {
			return SAVE_DATA_ERROR_NO_NEED_CONVERT;
		}
		if (convert->dst_blocks < blocks) {
			return SAVE_DATA_ERROR_BLOCKS_FEWER_THAN_SRC;
		}
		status = write_save_file(source / "sce_sys" / "blocks.bin", &convert->dst_blocks,
		                         sizeof(convert->dst_blocks));
	}
	const auto* dir_name = convert->src_dir_name;
	if (status == OK && convert->dst_dir_name != nullptr) {
		std::error_code error;
		std::filesystem::rename(
		    source, save_directory(get_title_id(), convert->dst_dir_name->data, convert->user_id),
		    error);
		if (error) {
			status = SAVE_DATA_ERROR_INTERNAL;
		} else {
			dir_name = convert->dst_dir_name;
		}
	}
	SceSaveDataTitleId title {};
	std::snprintf(title.data, sizeof(title.data), "%s", get_title_id().c_str());
	queue_save_data_event(SAVE_DATA_EVENT_TYPE_CONVERT_END, convert->user_id, &title, dir_name,
	                      status);
	return OK;
}

int KYTY_SYSV_ABI SaveDataBackup(const SaveDataBackup* backup) {
	PRINT_NAME();

	LOGF("\t backup = 0x%016" PRIx64 "\n", reinterpret_cast<uint64_t>(backup));

	if (backup == nullptr || backup->dir_name == nullptr) {
		return SAVE_DATA_ERROR_PARAMETER;
	}

	LOGF("\t user_id = %" PRId32 "\n"
	     "\t title_id = %.10s\n"
	     "\t dir_name = %.32s\n",
	     backup->user_id, backup->title_id != nullptr ? backup->title_id->data : "<default>",
	     backup->dir_name->data);

	Common::LockGuard lock(g_mount_mutex);
	queue_save_data_event(SAVE_DATA_EVENT_TYPE_BACKUP_END, backup->user_id, backup->title_id,
	                      backup->dir_name);

	return OK;
}

int KYTY_SYSV_ABI SaveDataSetParam(const SaveDataMountPoint* mount_point, uint32_t param_type,
                                   const void* param_buf, size_t param_buf_size) {
	PRINT_NAME();

	if (mount_point == nullptr || param_buf == nullptr || param_type > 4 ||
	    std::memchr(mount_point->data, 0, sizeof(mount_point->data)) == nullptr ||
	    (param_type == 0 && param_buf_size < sizeof(SaveDataParam)) ||
	    (param_type == 4 && param_buf_size < sizeof(uint32_t)) ||
	    (param_type >= 1 && param_type <= 3 && param_buf_size == 0)) {
		return SAVE_DATA_ERROR_PARAMETER;
	}

	LOGF("\t mount_point    = %s\n"
	     "\t param_type     = %u\n"
	     "\t param_buf_size = %" PRIu64 "\n",
	     mount_point->data, param_type, param_buf_size);
	Common::LockGuard lock(g_mount_mutex);
	const int slot = g_mount_slots.Find(mount_point->data);
	if (slot == SaveDataMountSlots::FULL) {
		return SAVE_DATA_ERROR_NOT_MOUNTED;
	}

	if (param_type == 0) {
		const auto* p = static_cast<const SaveDataParam*>(param_buf);

		LOGF("\t title      = %.128s\n"
		     "\t sub_title  = %.128s\n"
		     "\t detail     = %.1024s\n"
		     "\t user_param = %u\n",
		     p->title, p->sub_title, p->detail, p->user_param);
		return write_save_file(save_param_path(g_mount_slots.Directory(static_cast<size_t>(slot))),
		                       p, sizeof(*p));
	}
	SaveDataParam param {};
	const auto path = save_param_path(g_mount_slots.Directory(static_cast<size_t>(slot)));
	const int status = read_save_param(path, &param);
	if (status != OK) {
		return status;
	}
	if (param_type == 4) {
		std::memcpy(&param.user_param, param_buf, sizeof(param.user_param));
	} else {
		const auto field = param_text_field(param, param_type);
		const auto* text = static_cast<const char*>(param_buf);
		const size_t length = std::min(param_buf_size, field.size - 1);
		const auto* end = static_cast<const char*>(std::memchr(text, '\0', length));
		const size_t count = end != nullptr ? static_cast<size_t>(end - text) : length;
		std::memset(field.data, 0, field.size);
		std::memcpy(field.data, text, count);
	}
	return write_save_file(path, &param, sizeof(param));
}

int KYTY_SYSV_ABI SaveDataGetMountInfo(const SaveDataMountPoint* mount_point,
                                       SaveDataMountInfo*        info) {
	PRINT_NAME();

	if (mount_point == nullptr || info == nullptr ||
	    std::memchr(mount_point->data, 0, sizeof(mount_point->data)) == nullptr) {
		return SAVE_DATA_ERROR_PARAMETER;
	}
	Common::LockGuard lock(g_mount_mutex);
	const int slot = g_mount_slots.Find(mount_point->data);
	if (slot == SaveDataMountSlots::FULL) {
		return SAVE_DATA_ERROR_NOT_MOUNTED;
	}
	uint64_t blocks = 0;
	const int status = read_save_blocks(g_mount_slots.Directory(static_cast<size_t>(slot)), &blocks);
	if (status != OK) {
		return status;
	}
	*info = {};
	info->blocks = blocks;
	info->free_blocks = blocks;

	return OK;
}

int KYTY_SYSV_ABI SaveDataSaveIcon(const SaveDataMountPoint* mount_point,
                                   const SaveDataIcon*       icon) {
	EXIT_NOT_IMPLEMENTED(mount_point == nullptr);
	EXIT_NOT_IMPLEMENTED(icon == nullptr);

	LOGF("\t buf       = %016" PRIx64 "\n"
	     "\t buf_size  = %" PRIu64 "\n"
	     "\t data_size = %" PRIu64 "\n",
	     reinterpret_cast<uint64_t>(icon->buf), icon->buf_size, icon->data_size);

	return OK;
}

} // namespace SaveData

namespace LibSaveDataNative {

LIB_VERSION("SaveData_native", 1, "SaveData_native", 1, 1);

LIB_DEFINE(InitSaveDataNative_1) {
	LIB_FUNC("TywrFKCoLGY", ::Libs::SaveData::SaveDataInitialize3);
	LIB_FUNC("dyIhnXq-0SM", ::Libs::LibKernel::OnHostStack<&::Libs::SaveData::SaveDataDirNameSearch>::Call);
	LIB_FUNC("PHnuI4LhuRk", ::Libs::LibKernel::OnHostStack<&::Libs::SaveData::SaveDataDirNameSearch>::Call);
	LIB_FUNC("ZP4e7rlzOUk", ::Libs::LibKernel::OnHostStack<&::Libs::SaveData::SaveDataMount3>::Call);
	LIB_FUNC("gjRZNnw0JPE", ::Libs::SaveData::SaveDataCreateTransactionResource);
	LIB_FUNC("lJUQuaKqoKY", ::Libs::SaveData::SaveDataDeleteTransactionResource);
	LIB_FUNC("sDCBrmc61XU", ::Libs::SaveData::SaveDataPrepare);
	LIB_FUNC("ie7qhZ4X0Cc", ::Libs::SaveData::SaveDataCommit);
	LIB_FUNC("e6y3WMBYbiM", ::Libs::SaveData::SaveDataCancel);
	LIB_FUNC("oQySEUfgXRA", ::Libs::LibKernel::OnHostStack<&::Libs::SaveData::SaveDataSetupSaveDataMemory2>::Call);
	LIB_FUNC("QwOO7vegnV8", ::Libs::SaveData::SaveDataGetSaveDataMemory2);
	LIB_FUNC("cduy9v4YmT4", ::Libs::SaveData::SaveDataSetSaveDataMemory2);
	LIB_FUNC("wiT9jeC7xPw", ::Libs::SaveData::SaveDataSyncSaveDataMemory);
	LIB_FUNC("j8xKtiFj0SY", ::Libs::SaveData::SaveDataGetEventResult);
	LIB_FUNC("2mfSRGdshtk", ::Libs::SaveData::SaveDataConvert);
	LIB_FUNC("WAzWTZm1H+I", ::Libs::SaveData::SaveDataTransferringMount);
	LIB_FUNC("RjMlsR8EXrw", ::Libs::SaveData::SaveDataTransferringMount);
	LIB_FUNC("z1JA8-iJt3k", ::Libs::SaveData::SaveDataBackup);
	LIB_FUNC("uW4vfTwMQVo", ::Libs::SaveData::SaveDataUmount2);
	LIB_FUNC("S1GkePI17zQ", ::Libs::SaveData::SaveDataDelete);
	LIB_FUNC("85zul--eGXs", ::Libs::LibKernel::OnHostStack<&::Libs::SaveData::SaveDataSetParam>::Call);
	LIB_FUNC("XgvSuIdnMlw", ::Libs::LibKernel::OnHostStack<&::Libs::SaveData::SaveDataGetParam>::Call);
	LIB_FUNC("65VH0Qaaz6s", ::Libs::SaveData::SaveDataGetMountInfo);
	LIB_FUNC("c88Yy54Mx0w", ::Libs::SaveData::SaveDataSaveIcon);
	LIB_FUNC("Z7z6HXWORJY", ::Libs::SaveData::SaveDataSaveIconByPath);
	LIB_FUNC("cGjO3wM3V28", ::Libs::SaveData::SaveDataLoadIcon);
	LIB_FUNC("X4MYzukPc3g", ::Libs::LibKernel::OnHostStack<&::Libs::SaveData::SaveDataDirNameSearch>::Call);
	LIB_FUNC("yKDy8S5yLA0", ::Libs::SaveData::SaveDataTerminate);
}

} // namespace LibSaveDataNative

LIB_DEFINE(InitSaveData_1) {
	LIB_FUNC("TywrFKCoLGY", SaveData::SaveDataInitialize3);
	LIB_FUNC("dyIhnXq-0SM", SaveData::SaveDataDirNameSearch);
	LIB_FUNC("ZP4e7rlzOUk", ::Libs::LibKernel::OnHostStack<&SaveData::SaveDataMount3>::Call);
	LIB_FUNC("gjRZNnw0JPE", SaveData::SaveDataCreateTransactionResource);
	LIB_FUNC("lJUQuaKqoKY", SaveData::SaveDataDeleteTransactionResource);
	LIB_FUNC("sDCBrmc61XU", SaveData::SaveDataPrepare);
	LIB_FUNC("ie7qhZ4X0Cc", SaveData::SaveDataCommit);
	LIB_FUNC("e6y3WMBYbiM", SaveData::SaveDataCancel);
	LIB_FUNC("oQySEUfgXRA", ::Libs::LibKernel::OnHostStack<&SaveData::SaveDataSetupSaveDataMemory2>::Call);
	LIB_FUNC("QwOO7vegnV8", SaveData::SaveDataGetSaveDataMemory2);
	LIB_FUNC("cduy9v4YmT4", SaveData::SaveDataSetSaveDataMemory2);
	LIB_FUNC("wiT9jeC7xPw", SaveData::SaveDataSyncSaveDataMemory);
	LIB_FUNC("j8xKtiFj0SY", SaveData::SaveDataGetEventResult);
	LIB_FUNC("2mfSRGdshtk", SaveData::SaveDataConvert);
	LIB_FUNC("WAzWTZm1H+I", SaveData::SaveDataTransferringMount);
	LIB_FUNC("RjMlsR8EXrw", SaveData::SaveDataTransferringMount);
	LIB_FUNC("z1JA8-iJt3k", SaveData::SaveDataBackup);
	LIB_FUNC("uW4vfTwMQVo", SaveData::SaveDataUmount2);
	LIB_FUNC("S1GkePI17zQ", SaveData::SaveDataDelete);
	LIB_FUNC("85zul--eGXs", ::Libs::LibKernel::OnHostStack<&SaveData::SaveDataSetParam>::Call);
	LIB_FUNC("XgvSuIdnMlw", ::Libs::LibKernel::OnHostStack<&SaveData::SaveDataGetParam>::Call);
	LIB_FUNC("65VH0Qaaz6s", SaveData::SaveDataGetMountInfo);
	LIB_FUNC("c88Yy54Mx0w", SaveData::SaveDataSaveIcon);
	LIB_FUNC("Z7z6HXWORJY", SaveData::SaveDataSaveIconByPath);
	LIB_FUNC("cGjO3wM3V28", SaveData::SaveDataLoadIcon);
	LIB_FUNC("X4MYzukPc3g", SaveData::SaveDataDirNameSearch);
	LIB_FUNC("yKDy8S5yLA0", SaveData::SaveDataTerminate);

	LibSaveDataNative::InitSaveDataNative_1(s);
}

} // namespace Libs
