// Save data update transactions (sceSaveDataPrepare / Commit / Cancel, sceSaveDataUmount2 COMMIT|CANCEL), on superkeka's
// staged transactions (2d680732): a writable mount bound to a resource works on a private copy that only a commit publishes.
// Same harness as tests/SaveDataMemoryTests.cpp: the guest ABI without unrelated emulator subsystems.
#include "libs/libSaveData.cpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <sstream>

namespace {
std::string                                  g_test_title = "PPSA00001";
std::map<std::string, std::filesystem::path> g_test_mounts;
} // namespace

namespace Loader {
bool SystemContentParamSfoGetString(const char*, std::string* value) {
	*value = g_test_title;
	return true;
}
void SymbolDatabase::Add(const SymbolResolve&, uint64_t, const std::string&) {}
namespace Timer {
double GetTimeMs() { return 0.0; }
} // namespace Timer
} // namespace Loader

namespace Libs::LibKernel::FileSystem {
void Mount(const std::filesystem::path& directory, const std::string& point, bool) { g_test_mounts[point] = directory; }
void Umount(const std::string& point) { g_test_mounts.erase(point); }
std::filesystem::path GetRealFilename(const std::string& point) { return g_test_mounts.at(point); }
} // namespace Libs::LibKernel::FileSystem

namespace {
using namespace Libs::SaveData;
namespace fs = std::filesystem;

#define CHECK(condition)                                                                           \
	do {                                                                                           \
		if (!(condition)) {                                                                        \
			std::fprintf(stderr, "SaveDataTransactionTests:%d: %s\n", __LINE__, #condition);       \
			std::abort();                                                                          \
		}                                                                                          \
	} while (false)

constexpr uint32_t kRdonly = 1, kCreate = 4, kCreate2 = 0x20;
constexpr uint32_t kUmountDefault = 0, kUmountCommit = 1, kUmountCancel = 2;

SceSaveDataDirName DirName(const char* text) {
	SceSaveDataDirName name {};
	std::snprintf(name.data, sizeof(name.data), "%s", text);
	return name;
}
int Mount(const char* dir, uint32_t mode, int32_t resource, SaveDataMountResult* out) {
	const auto        name = DirName(dir);
	struct SaveDataMount3 mount {};
	mount.user_id       = 1000;
	mount.dir_name      = &name;
	mount.blocks        = 48;
	mount.system_blocks = ~0ull;
	mount.mount_mode    = mode;
	mount.resource      = resource;
	*out                = {};
	return SaveDataMount3(&mount, out);
}
fs::path Host(const SaveDataMountResult& r) { return g_test_mounts.at(r.mount_point.data); }
int Prepare(const SaveDataMountResult& r, int32_t resource, uint32_t mode = 0) {
	SaveDataPrepareParam param {};
	param.resource     = resource;
	param.prepare_mode = mode;
	return SaveDataPrepare(&r.mount_point, &param);
}
int Commit(int32_t resource) {
	SaveDataCommitParam param {};
	param.resource = resource;
	return SaveDataCommit(&param);
}
int Delete(const char* dir) {
	const auto            name = DirName(dir);
	struct SaveDataDelete del {};
	del.user_id  = 1000;
	del.dir_name = &name;
	return SaveDataDelete(&del);
}
std::string Read(const fs::path& p) {
	std::ifstream     f(p);
	std::stringstream s;
	s << f.rdbuf();
	return s.str();
}
std::vector<std::string> Search(const char* pattern) {
	const auto                        name = DirName(pattern);
	SaveDataDirNameSearchCond         cond {};
	cond.user_id  = 1000;
	cond.dir_name = &name;
	std::array<SceSaveDataDirName, 16> names {};
	SaveDataDirNameSearchResult        result {};
	result.dir_names     = names.data();
	result.dir_names_num = names.size();
	CHECK(SaveDataDirNameSearch(&cond, &result) == OK);
	std::vector<std::string> found;
	for (uint32_t i = 0; i < result.set_num; ++i) found.emplace_back(names[i].data);
	return found;
}
// The folder of private copies for the saves of the test title.
fs::path StageRoot() { return transaction_root(save_directory(get_title_id(), "ANY", 1000)); }
bool AnyTransactionMount() {
	return std::any_of(g_transaction_mounts.begin(), g_transaction_mounts.end(), [](const auto& m) { return m.has_value(); });
}
bool NoTransactionsLeft() { return !AnyTransactionMount() && (!fs::exists(StageRoot()) || fs::is_empty(StageRoot())); }

// The open-world title's boot check, call for call (traced on Kyty 2026-11-27): the file written inside a cancelled update is
// gone.
void TestOpenWorldBootCheck() {
	const int32_t r = SaveDataCreateTransactionResource(0);
	CHECK(r > 0);
	Delete("SAVEDATA00");
	SaveDataMountResult m {};
	CHECK(Mount("SAVEDATA00", kCreate2, r, &m) == OK && m.mount_status == 1);
	CHECK(Prepare(m, r, 0) == OK);
	std::ofstream(Host(m) / "probe.bin") << std::string(64, 'x');
	CHECK(fs::exists(Host(m) / "probe.bin"));
	CHECK(SaveDataUmount2(kUmountCancel, &m.mount_point) == OK);
	// superkeka's rule (2d680732): a save only the cancelled transaction created does not exist (verify on the title
	// with no save present: it must take NOT_FOUND here as "no save").
	SaveDataMountResult ro {};
	CHECK(Mount("SAVEDATA00", kRdonly, -1, &ro) == SAVE_DATA_ERROR_NOT_FOUND);
	// An existing save: the probe written inside the cancelled update is gone, the save stays.
	CHECK(Mount("SAVEDATA00", kCreate2, 0, &m) == OK && m.mount_status == 1);
	CHECK(SaveDataUmount2(kUmountDefault, &m.mount_point) == OK);
	CHECK(Mount("SAVEDATA00", kCreate2, r, &m) == OK && m.mount_status == 0);
	CHECK(Prepare(m, r, 0) == OK);
	std::ofstream(Host(m) / "probe.bin") << std::string(64, 'x');
	CHECK(SaveDataUmount2(kUmountCancel, &m.mount_point) == OK);
	CHECK(Mount("SAVEDATA00", kRdonly, -1, &ro) == OK);
	CHECK(!fs::exists(Host(ro) / "probe.bin")); // the game's stat() must fail
	CHECK(fs::exists(Host(ro) / "sce_sys"));
	CHECK(SaveDataUmount2(kUmountDefault, &ro.mount_point) == OK);
	CHECK(Delete("SAVEDATA00") == OK);
	CHECK(SaveDataDeleteTransactionResource(r) == OK);
	CHECK(NoTransactionsLeft());
}

void TestCommitKeeps() {
	const int32_t       r = SaveDataCreateTransactionResource(0);
	SaveDataMountResult m {};
	CHECK(Mount("KEEP1", kCreate2, r, &m) == OK);
	CHECK(Prepare(m, r) == OK);
	std::ofstream(Host(m) / "data") << "v1";
	CHECK(Commit(r) == OK);
	CHECK(SaveDataUmount2(kUmountDefault, &m.mount_point) == OK);
	CHECK(Mount("KEEP1", kRdonly, -1, &m) == OK && Read(Host(m) / "data") == "v1");
	CHECK(SaveDataUmount2(kUmountDefault, &m.mount_point) == OK);
	CHECK(NoTransactionsLeft());
}

void TestUmountCommitKeeps() {
	const int32_t       r = SaveDataCreateTransactionResource(0);
	SaveDataMountResult m {};
	CHECK(Mount("KEEP2", kCreate2, r, &m) == OK);
	CHECK(Prepare(m, r) == OK);
	std::ofstream(Host(m) / "data") << "v2";
	CHECK(SaveDataUmount2(kUmountCommit, &m.mount_point) == OK);
	CHECK(Mount("KEEP2", kRdonly, -1, &m) == OK && Read(Host(m) / "data") == "v2");
	CHECK(SaveDataUmount2(kUmountDefault, &m.mount_point) == OK);
	CHECK(NoTransactionsLeft());
}

// An existing save: changed, removed and new files all return to their state at Prepare.
void TestCancelRestoresExactState() {
	SaveDataMountResult m {};
	CHECK(Mount("EXACT", kCreate, 0, &m) == OK);
	std::ofstream(Host(m) / "a") << "a";
	std::ofstream(Host(m) / "b") << "b";
	fs::create_directories(Host(m) / "sub");
	std::ofstream(Host(m) / "sub" / "c") << "c";
	const auto old_time = fs::last_write_time(Host(m) / "a") - std::chrono::hours(24 * 30);
	fs::last_write_time(Host(m) / "a", old_time);
	CHECK(SaveDataUmount2(kUmountDefault, &m.mount_point) == OK);
	const int32_t r = SaveDataCreateTransactionResource(0);
	CHECK(Mount("EXACT", kCreate2, r, &m) == OK && m.mount_status == 0);
	CHECK(Prepare(m, r) == OK);
	std::ofstream(Host(m) / "a") << "changed";
	fs::remove(Host(m) / "b");
	fs::remove_all(Host(m) / "sub");
	std::ofstream(Host(m) / "new") << "new";
	CHECK(SaveDataUmount2(kUmountCancel, &m.mount_point) == OK);
	CHECK(Mount("EXACT", kRdonly, -1, &m) == OK);
	CHECK(Read(Host(m) / "a") == "a" && Read(Host(m) / "b") == "b" && Read(Host(m) / "sub" / "c") == "c");
	CHECK(fs::last_write_time(Host(m) / "a") == old_time); // sorts as before the update
	CHECK(!fs::exists(Host(m) / "new"));
	CHECK(SaveDataUmount2(kUmountDefault, &m.mount_point) == OK);
	CHECK(Search("EXACT") == std::vector<std::string> {"EXACT"});
	CHECK(NoTransactionsLeft());
}

// sceSaveDataCancel while still mounted: later writes go to the restored directory.
void TestCancelWhileMounted() {
	const int32_t       r = SaveDataCreateTransactionResource(0);
	SaveDataMountResult m {};
	CHECK(Mount("LIVE", kCreate2, r, &m) == OK);
	CHECK(Prepare(m, r) == OK);
	std::ofstream(Host(m) / "dropped") << "x";
	CHECK(SaveDataCancel(r) == OK);
	CHECK(!fs::exists(Host(m) / "dropped"));
	std::ofstream(Host(m) / "after") << "y";
	CHECK(Prepare(m, r) == OK);
	std::ofstream(Host(m) / "committed") << "z";
	CHECK(Commit(r) == OK);
	CHECK(SaveDataUmount2(kUmountDefault, &m.mount_point) == OK);
	CHECK(Mount("LIVE", kRdonly, -1, &m) == OK && Read(Host(m) / "committed") == "z" && !fs::exists(Host(m) / "dropped"));
	CHECK(SaveDataUmount2(kUmountDefault, &m.mount_point) == OK);
	CHECK(SaveDataCancel(r) == OK); // nothing left to cancel
	CHECK(NoTransactionsLeft());
}

// As on the PS5: a plain unmount drops an update nobody committed, here with the save the transaction created.
void TestPlainUmountDropsUncommitted() {
	const int32_t       r = SaveDataCreateTransactionResource(0);
	SaveDataMountResult m {};
	CHECK(Mount("UNCOMMITTED", kCreate2, r, &m) == OK);
	CHECK(Prepare(m, r) == OK);
	std::ofstream(Host(m) / "data") << "dropped";
	CHECK(SaveDataUmount2(kUmountDefault, &m.mount_point) == OK);
	CHECK(Mount("UNCOMMITTED", kRdonly, -1, &m) == SAVE_DATA_ERROR_NOT_FOUND); // (only the transaction made it)
	CHECK(NoTransactionsLeft());
}

void TestPrepareNeedsMount() {
	SaveDataMountResult fake {};
	std::snprintf(fake.mount_point.data, sizeof(fake.mount_point.data), "/savedata9");
	CHECK(Prepare(fake, 99) == SAVE_DATA_ERROR_NOT_MOUNTED);
	CHECK(NoTransactionsLeft());
}

// The private copy is never a save of its own.
void TestCopyInvisibleToSearch() {
	const int32_t       r = SaveDataCreateTransactionResource(0);
	SaveDataMountResult m {};
	CHECK(Mount("HIDDEN", kCreate2, r, &m) == OK);
	CHECK(Prepare(m, r) == OK);
	CHECK(AnyTransactionMount() && Host(m).string().find(".txn") != std::string::npos && fs::exists(Host(m)));
	for (const auto& name: Search("%")) CHECK(name.find("txn") == std::string::npos && name != "HIDDEN_COPY");
	CHECK(SaveDataUmount2(kUmountCancel, &m.mount_point) == OK);
	CHECK(NoTransactionsLeft());
}

// One resource, two mounts: Cancel and Commit act on both.
void TestOneResourceTwoMounts() {
	const int32_t       r = SaveDataCreateTransactionResource(0);
	SaveDataMountResult a {}, b {};
	CHECK(Mount("PAIR_A", kCreate2, r, &a) == OK && Mount("PAIR_B", kCreate2, r, &b) == OK);
	CHECK(Prepare(a, r) == OK && Prepare(b, r) == OK);
	CHECK(Prepare(a, r) == OK); // again: keeps the first copy
	std::ofstream(Host(a) / "x") << "a";
	std::ofstream(Host(b) / "x") << "b";
	CHECK(SaveDataCancel(r) == OK);
	CHECK(!fs::exists(Host(a) / "x") && !fs::exists(Host(b) / "x"));
	CHECK(Prepare(a, r) == OK && Prepare(b, r) == OK);
	std::ofstream(Host(a) / "y") << "a";
	std::ofstream(Host(b) / "y") << "b";
	CHECK(Commit(r) == OK);
	CHECK(SaveDataUmount2(kUmountDefault, &a.mount_point) == OK && SaveDataUmount2(kUmountDefault, &b.mount_point) == OK);
	CHECK(Mount("PAIR_A", kRdonly, -1, &a) == OK && Read(Host(a) / "y") == "a");
	CHECK(Mount("PAIR_B", kRdonly, -1, &b) == OK && Read(Host(b) / "y") == "b");
	CHECK(SaveDataUmount2(kUmountDefault, &a.mount_point) == OK && SaveDataUmount2(kUmountDefault, &b.mount_point) == OK);
	CHECK(NoTransactionsLeft());
}

// A second resource on another mount is left alone by Cancel of the first.
void TestCancelLeavesOtherResource() {
	const int32_t       r1 = SaveDataCreateTransactionResource(0), r2 = SaveDataCreateTransactionResource(0);
	SaveDataMountResult a {}, b {};
	CHECK(Mount("SOLO_A", kCreate2, r1, &a) == OK && Mount("SOLO_B", kCreate2, r2, &b) == OK);
	CHECK(Prepare(a, r1) == OK && Prepare(b, r2) == OK);
	std::ofstream(Host(a) / "x") << "a";
	std::ofstream(Host(b) / "x") << "b";
	CHECK(SaveDataCancel(r1) == OK);
	CHECK(!fs::exists(Host(a) / "x") && Read(Host(b) / "x") == "b");
	CHECK(SaveDataUmount2(kUmountCommit, &b.mount_point) == OK && SaveDataUmount2(kUmountDefault, &a.mount_point) == OK);
	CHECK(NoTransactionsLeft());
}

// A failed private copy (here: its folder is a file) never fails the save: the mount writes in place, outside the
// transaction, so the update is kept.
void TestFailedCopyKeepsSaving() {
	fs::remove_all(StageRoot());
	std::ofstream(StageRoot()) << "not a directory";
	CHECK(fs::is_regular_file(StageRoot()));
	const int32_t       r = SaveDataCreateTransactionResource(0);
	SaveDataMountResult m {};
	CHECK(Mount("NOCOPY", kCreate2, r, &m) == OK);
	CHECK(Prepare(m, r) == OK);
	CHECK(!AnyTransactionMount());
	std::ofstream(Host(m) / "data") << "kept";
	CHECK(SaveDataUmount2(kUmountCancel, &m.mount_point) == OK);
	CHECK(Mount("NOCOPY", kRdonly, -1, &m) == OK && Read(Host(m) / "data") == "kept");
	CHECK(SaveDataUmount2(kUmountDefault, &m.mount_point) == OK);
	fs::remove(StageRoot());
}

// The open-world title's two real save paths (eboot 0x84081f8 / 0x84092c4, 2026-11-28): Mount3 CREATE2|COPY_ICON|RDONLY (0x31) or
// CREATE2|RDONLY (0x21) with 16384 blocks and the transaction resource, Prepare(mode 0), write, sceSaveDataCommit,
// Umount2(DEFAULT). Its only CANCEL is the boot check. New save, then an update of it: the writes are kept every time.
void TestOpenWorldRealSavePaths() {
	const int32_t r = SaveDataCreateTransactionResource(0);
	for (const uint32_t mode: {0x31u, 0x21u}) {
		const std::string dir = mode == 0x31u ? "SAVEDATA_OW_A" : "SAVEDATA_OW_B";
		for (const char* contents: {"first", "second"}) {
			SaveDataMountResult m {};
			CHECK(Mount(dir.c_str(), mode, r, &m) == OK);
			CHECK(m.mount_status == (std::string(contents) == "first" ? 1u : 0u));
			CHECK(Prepare(m, r, 0) == OK);
			std::ofstream(Host(m) / "save.dat") << contents;
			CHECK(Commit(r) == OK);
			CHECK(SaveDataUmount2(kUmountDefault, &m.mount_point) == OK);
			SaveDataMountResult ro {};
			CHECK(Mount(dir.c_str(), kRdonly, -1, &ro) == OK && Read(Host(ro) / "save.dat") == contents);
			CHECK(SaveDataUmount2(kUmountDefault, &ro.mount_point) == OK);
		}
	}
	CHECK(Search("SAVEDATA_OW_%") == (std::vector<std::string> {"SAVEDATA_OW_A", "SAVEDATA_OW_B"}));
	CHECK(NoTransactionsLeft());
}

void TestInitializePreservesOtherCopies() {
	fs::create_directories(StageRoot() / "7" / "OTHER" / "sce_sys");
	CHECK(SaveDataInitialize3(nullptr) == OK);
	CHECK(fs::is_directory(StageRoot() / "7" / "OTHER" / "sce_sys"));
}
} // namespace

int main() {
	Config::Initialize();
	const auto previous = fs::current_path();
	const auto unique   = std::chrono::steady_clock::now().time_since_epoch().count();
	const auto temp     = fs::temp_directory_path() / ("kyty_save_transactions_" + std::to_string(unique));
	CHECK(fs::create_directories(temp));
	fs::current_path(temp);
	CHECK(SaveDataInitialize3(nullptr) == OK);
	TestOpenWorldBootCheck();
	TestCommitKeeps();
	TestUmountCommitKeeps();
	TestCancelRestoresExactState();
	TestCancelWhileMounted();
	TestPlainUmountDropsUncommitted();
	TestPrepareNeedsMount();
	TestCopyInvisibleToSearch();
	TestOneResourceTwoMounts();
	TestCancelLeavesOtherResource();
	TestFailedCopyKeepsSaving();
	TestOpenWorldRealSavePaths();
	TestInitializePreservesOtherCopies();
	CHECK(SaveDataTerminate() == OK);
	fs::current_path(previous);
	fs::remove_all(temp);
	Config::Shutdown();
	std::printf("SaveDataTransactionTests: 13 tests passed\n");
	return 0;
}
