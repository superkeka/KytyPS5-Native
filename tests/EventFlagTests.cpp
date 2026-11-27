#include "kernel/eventFlag.h"
#include "libs/errno.h"

#include <atomic>
#include <fstream>
#include <string>
#include <unistd.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>

namespace {

namespace EventFlag = Libs::LibKernel::EventFlag;
using Libs::LibKernel::KERNEL_ERROR_ECANCELED;
using Libs::LibKernel::KERNEL_ERROR_ETIMEDOUT;

constexpr uint32_t kMultiThread = 0x20;
constexpr uint32_t kAnd         = 0x01;
constexpr uint32_t kOr          = 0x02;
constexpr uint32_t kClearAll    = 0x10;
constexpr uint32_t kClearBits   = 0x20;

void Check(bool value, const char* text) {
	if (!value) {
		std::fprintf(stderr, "EventFlagTests: failed: %s\n", text);
		std::abort();
	}
}

EventFlag::KernelEventFlag Make(uint64_t bits) {
	EventFlag::KernelEventFlag ef = nullptr;
	Check(EventFlag::KernelCreateEventFlag(&ef, "test", kMultiThread, bits, nullptr) == OK, "create a flag");
	return ef;
}

void Settle() {
	std::this_thread::sleep_for(std::chrono::milliseconds(30));
}

// Eight threads, each waiting for its own bit and clearing it: each is released once, by its own bit, with it set.
void TestEachWaiterItsOwnBit() {
	auto                  ef = Make(0);
	std::atomic<int>      done {0};
	std::vector<uint64_t> got(8, 0);
	std::vector<std::thread> threads;
	for (int i = 0; i < 8; i++) {
		threads.emplace_back([&, i] {
			uint64_t result = 0;
			Check(EventFlag::KernelWaitEventFlag(ef, 1ull << i, kOr | kClearBits, &result, nullptr) == OK, "own bit wait");
			got[i] = result;
			done++;
		});
	}
	Settle();
	for (int i = 0; i < 8; i++) {
		Check(EventFlag::KernelSetEventFlag(ef, 1ull << i) == OK, "set one bit");
		Settle();
		Check(done.load() == i + 1, "only the waiter of that bit is released");
	}
	for (auto& t: threads) {
		t.join();
	}
	for (int i = 0; i < 8; i++) {
		Check((got[i] & (1ull << i)) != 0, "a waiter's result holds its bit");
	}
	uint64_t left = 0;
	Check(EventFlag::KernelPollEventFlag(ef, ~0ull, kOr, &left) != OK && left == 0, "every bit cleared by its waiter");
	EventFlag::KernelDeleteEventFlag(ef);
}

// Two threads wait for one bit that clears on release: one Set releases one of them, the next Set the other.
void TestClearOnReleaseHandsOff() {
	auto             ef = Make(0);
	std::atomic<int> done {0};
	auto             wait = [&] {
		Check(EventFlag::KernelWaitEventFlag(ef, 1, kOr | kClearAll, nullptr, nullptr) == OK, "hand-off wait");
		done++;
	};
	std::thread a(wait), b(wait);
	Settle();
	Check(EventFlag::KernelSetEventFlag(ef, 1) == OK, "first set");
	Settle();
	Check(done.load() == 1, "one set releases one waiter of a clearing flag");
	Check(EventFlag::KernelSetEventFlag(ef, 1) == OK, "second set");
	a.join();
	b.join();
	Check(done.load() == 2, "the second set releases the other");
	EventFlag::KernelDeleteEventFlag(ef);
}

// An And wait is released only when all its bits are there; its result has both.
void TestAndWaitsForAll() {
	auto             ef = Make(0);
	std::atomic<int> done {0};
	uint64_t         result = 0;
	std::thread      t([&] {
        Check(EventFlag::KernelWaitEventFlag(ef, 3, kAnd, &result, nullptr) == OK, "and wait");
        done++;
    });
	Settle();
	EventFlag::KernelSetEventFlag(ef, 1);
	Settle();
	Check(done.load() == 0, "one of two bits does not release an And wait");
	EventFlag::KernelSetEventFlag(ef, 2);
	t.join();
	Check(result == 3, "the And wait sees both bits");
	EventFlag::KernelDeleteEventFlag(ef);
}

// A timed wait times out; a cancel releases every waiter with ECANCELED and says how many there were.
void TestTimeoutAndCancel() {
	auto     ef     = Make(0);
	uint32_t micros = 20000;
	Check(EventFlag::KernelWaitEventFlag(ef, 1, kOr, nullptr, &micros) == KERNEL_ERROR_ETIMEDOUT && micros == 0, "a timed wait times out");
	std::atomic<int> canceled {0};
	std::vector<std::thread> threads;
	for (int i = 0; i < 3; i++) {
		threads.emplace_back([&, i] {
			if (EventFlag::KernelWaitEventFlag(ef, 1ull << i, kOr, nullptr, nullptr) == KERNEL_ERROR_ECANCELED) {
				canceled++;
			}
		});
	}
	Settle();
	int waiting = 0;
	Check(EventFlag::KernelCancelEventFlag(ef, 0, &waiting) == OK && waiting == 3, "cancel counts the waiters");
	for (auto& t: threads) {
		t.join();
	}
	Check(canceled.load() == 3, "cancel releases every waiter");
	EventFlag::KernelDeleteEventFlag(ef);
}

// Times thread `tid` of this process went to sleep and was woken (Linux).
long Switches(pid_t tid) {
	std::ifstream in("/proc/self/task/" + std::to_string(tid) + "/status");
	std::string   line;
	while (std::getline(in, line)) {
		if (line.rfind("voluntary_ctxt_switches:", 0) == 0) {
			return std::stol(line.substr(24));
		}
	}
	return -1;
}

// A thread waiting for bit 63 is not woken by 2,000 sets of bit 0 that no one waits for. Woken on every set, eight
// such waiters took about six hardware threads of the BC-250 in a title's job system.
void TestOthersBitsDoNotWake() {
	auto               ef = Make(0);
	std::atomic<pid_t> tid {0};
	std::thread        t([&] {
        tid = gettid();
        Check(EventFlag::KernelWaitEventFlag(ef, 1ull << 63, kOr, nullptr, nullptr) == OK, "bit 63 wait");
    });
	Settle();
	const long before = Switches(tid);
	for (int i = 0; i < 2000; i++) {
		EventFlag::KernelSetEventFlag(ef, 1);
		EventFlag::KernelClearEventFlag(ef, ~1ull);
	}
	const long after = Switches(tid);
	std::printf("EventFlagTests: a waiter for another bit woke %ld times in 2,000 sets\n", after - before);
	Check(before >= 0 && after - before < 100, "sets of bits no one waits for do not wake a waiter");
	EventFlag::KernelSetEventFlag(ef, 1ull << 63);
	t.join();
	EventFlag::KernelDeleteEventFlag(ef);
}

} // namespace

int main() {
	TestOthersBitsDoNotWake();
	TestEachWaiterItsOwnBit();
	TestClearOnReleaseHandsOff();
	TestAndWaitsForAll();
	TestTimeoutAndCancel();
	std::printf("EventFlagTests: all passed\n");
	return 0;
}
