#include "kernel/semaphore.h"
#include "libs/errno.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>

namespace {

namespace Semaphore = Libs::LibKernel::Semaphore;
using Libs::LibKernel::KERNEL_ERROR_EACCES;
using Libs::LibKernel::KERNEL_ERROR_EBUSY;
using Libs::LibKernel::KERNEL_ERROR_ECANCELED;
using Libs::LibKernel::KERNEL_ERROR_ETIMEDOUT;

constexpr uint32_t kFifo = 0x01;
constexpr uint32_t kPriority = 0x02;

void Check(bool value, const char* text) {
	if (!value) {
		std::fprintf(stderr, "SemaphoreTests: failed: %s\n", text);
		std::abort();
	}
}

Semaphore::KernelSema Make(int init, int max, uint32_t attr = kFifo) {
	Semaphore::KernelSema sem = nullptr;
	Check(Semaphore::KernelCreateSema(&sem, "test", attr, init, max, nullptr) == OK, "create a semaphore");
	return sem;
}

void Settle() {
	std::this_thread::sleep_for(std::chrono::milliseconds(30));
}

double Seconds(std::chrono::steady_clock::time_point start) {
	return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

// A waiter for two counts is not released by one, is by the second, and takes both.
void TestNeedCount() {
	auto             sem = Make(0, 10);
	std::atomic<int> done {0};
	std::thread      t([&] {
        Check(Semaphore::KernelWaitSema(sem, 2, nullptr) == OK, "wait for two");
        done++;
    });
	Settle();
	Check(Semaphore::KernelSignalSema(sem, 1) == OK, "signal one");
	Settle();
	Check(done.load() == 0, "one count does not release a wait for two");
	Check(Semaphore::KernelSignalSema(sem, 1) == OK, "signal another");
	t.join();
	Check(done.load() == 1, "two counts release it");
	Check(Semaphore::KernelPollSema(sem, 1) == KERNEL_ERROR_EBUSY, "the waiter took both counts");
	Semaphore::KernelDeleteSema(sem);
}

// A timed wait times out with no time left; one a signal releases returns OK with time left; counts too many are
// refused.
void TestTimeouts() {
	auto     sem    = Make(0, 4);
	uint32_t micros = 20000;
	Check(Semaphore::KernelWaitSema(sem, 1, &micros) == KERNEL_ERROR_ETIMEDOUT && micros == 0, "a timed wait times out");
	micros = 0;
	Check(Semaphore::KernelWaitSema(sem, 1, &micros) == KERNEL_ERROR_ETIMEDOUT, "a zero wait times out at once");
	micros  = 2000000;
	int ret = -1;
	std::thread t([&] { ret = Semaphore::KernelWaitSema(sem, 1, &micros); });
	Settle();
	Semaphore::KernelSignalSema(sem, 1);
	t.join();
	Check(ret == OK && micros > 0 && micros < 2000000, "a released timed wait returns OK with time left");
	Check(Semaphore::KernelSignalSema(sem, 5) != OK, "a signal past the maximum is refused");
	Semaphore::KernelDeleteSema(sem);
}

// Cancel releases every waiter with ECANCELED, says how many, and sets the count; delete releases with EACCES.
void TestCancelAndDelete() {
	auto             sem = Make(0, 10);
	std::atomic<int> canceled {0};
	std::vector<std::thread> threads;
	for (int i = 0; i < 3; i++) {
		threads.emplace_back([&] {
			if (Semaphore::KernelWaitSema(sem, 1, nullptr) == KERNEL_ERROR_ECANCELED) {
				canceled++;
			}
		});
	}
	Settle();
	int waiting = 0;
	Check(Semaphore::KernelCancelSema(sem, 2, &waiting) == OK && waiting == 3, "cancel counts the waiters");
	for (auto& t: threads) {
		t.join();
	}
	threads.clear();
	Check(canceled.load() == 3, "cancel releases every waiter");
	Check(Semaphore::KernelPollSema(sem, 2) == OK, "cancel set the count");

	std::atomic<int> deleted {0};
	for (int i = 0; i < 3; i++) {
		threads.emplace_back([&] {
			if (Semaphore::KernelWaitSema(sem, 1, nullptr) == KERNEL_ERROR_EACCES) {
				deleted++;
			}
		});
	}
	Settle();
	Semaphore::KernelDeleteSema(sem);
	for (auto& t: threads) {
		t.join();
	}
	Check(deleted.load() == 3, "delete releases every waiter");
}

// Two threads pass a token back and forth 20,000 times on two semaphores: no hand-off is lost or waits out a poll slice.
void TestPingPong() {
	auto          a      = Make(0, 1);
	auto          b      = Make(0, 1);
	constexpr int rounds = 20000;
	const auto    start  = std::chrono::steady_clock::now();
	std::thread   t([&] {
        for (int i = 0; i < rounds; i++) {
            Check(Semaphore::KernelWaitSema(a, 1, nullptr) == OK, "ping wait");
            Check(Semaphore::KernelSignalSema(b, 1) == OK, "pong signal");
        }
    });
	for (int i = 0; i < rounds; i++) {
		Check(Semaphore::KernelSignalSema(a, 1) == OK, "ping signal");
		Check(Semaphore::KernelWaitSema(b, 1, nullptr) == OK, "pong wait");
	}
	t.join();
	const double s = Seconds(start);
	std::printf("SemaphoreTests: %d round trips in %.3f s\n", rounds, s);
	Check(s < 5.0, "round trips do not wait out poll slices");
	Semaphore::KernelDeleteSema(a);
	Semaphore::KernelDeleteSema(b);
}

// Four producers signal 20,000 counts each, four consumers take them one at a time: every count is taken once.
void TestNoCountLostOrDoubled(uint32_t attr) {
	auto             sem       = Make(0, 1000000, attr);
	constexpr int    producers = 4;
	constexpr int    consumers = 4;
	constexpr int    each      = 20000;
	std::atomic<int> taken {0};
	std::vector<std::thread> threads;
	for (int c = 0; c < consumers; c++) {
		threads.emplace_back([&] {
			for (;;) {
				uint32_t  micros = 200000;
				const int ret    = Semaphore::KernelWaitSema(sem, 1, &micros);
				if (ret == KERNEL_ERROR_ETIMEDOUT) {
					return;
				}
				Check(ret == OK, "consumer wait");
				taken++;
			}
		});
	}
	for (int p = 0; p < producers; p++) {
		threads.emplace_back([&] {
			for (int i = 0; i < each; i++) {
				Check(Semaphore::KernelSignalSema(sem, 1) == OK, "producer signal");
				if ((i & 63) == 0) {
					std::this_thread::yield();
				}
			}
		});
	}
	for (auto& t: threads) {
		t.join();
	}
	std::printf("SemaphoreTests: %d counts signaled, %d taken\n", producers * each, taken.load());
	Check(taken.load() == producers * each, "each count is taken once");
	Check(Semaphore::KernelPollSema(sem, 1) == KERNEL_ERROR_EBUSY, "no count is left");
	Semaphore::KernelDeleteSema(sem);
}

} // namespace

int main() {
	TestNeedCount();
	TestTimeouts();
	TestCancelAndDelete();
	TestPingPong();
	TestNoCountLostOrDoubled(kFifo);
	TestNoCountLostOrDoubled(kPriority);
	std::printf("SemaphoreTests: all passed\n");
	return 0;
}
