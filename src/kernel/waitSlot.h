#ifndef KERNEL_WAITSLOT_H_
#define KERNEL_WAITSLOT_H_

#include "common/threads.h"
#include "common/config.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iterator>
#include <vector>

#if KYTY_PLATFORM == KYTY_PLATFORM_LINUX && !defined(__APPLE__)
#include <linux/futex.h>
#include <sys/syscall.h>
#include <unistd.h>
#define KYTY_WAIT_SLOT_FUTEX 1
#else
#include <condition_variable>
#include <mutex>
#endif

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace Libs::LibKernel {

// One thread blocked in a kernel object's wait (an event flag, a semaphore), on its own stack. The thread that
// releases it does so under the object's lock and hands it its result there, so the waiter, once released, needs
// neither the lock nor the object again: it does not wake to queue on the lock its releaser still holds.
//
// KYTY_WAIT_SPIN_US=<us> has a waiter spin that long before it sleeps; each sleep a spin saves is two context
// switches. Off by default: on the BC-250 a title's twelve job threads spinning 20 us cut their sleeps by a third but
// cost frame rate, as the spinners take the hardware threads the work runs on.
class WaitSlot {
public:
	WaitSlot() = default;
	WaitSlot(const WaitSlot&)            = delete;
	WaitSlot& operator=(const WaitSlot&) = delete;
#ifndef KYTY_WAIT_SLOT_FUTEX
	// The releaser may still be inside Release on the slot's mutex.
	~WaitSlot() { std::lock_guard<std::mutex> lock(m_mutex); }
#endif

	// The releaser, under the object's lock, after it wrote the waiter's result (WaitWakes::Release). The word to wake
	// once the lock is released, nullptr when the waiter does not sleep.
	[[nodiscard]] const void* Release() {
#ifdef KYTY_WAIT_SLOT_FUTEX
		return m_state.exchange(RELEASED, std::memory_order_release) == SLEEPING ? &m_state : nullptr;
#else
		std::lock_guard<std::mutex> lock(m_mutex);
		m_state.store(RELEASED, std::memory_order_release);
		m_cv.notify_one();
		return nullptr;
#endif
	}

	// The waiter may have returned and its stack been reused: a futex wake of a word no one waits on, or a spurious one
	// of whatever waits there now, is harmless.
	static void Wake(const void* word) {
#ifdef KYTY_WAIT_SLOT_FUTEX
		syscall(SYS_futex, word, FUTEX_WAKE_PRIVATE, 1, nullptr, nullptr, 0);
#else
		(void)word;
#endif
	}

	[[nodiscard]] bool Released() const { return m_state.load(std::memory_order_acquire) == RELEASED; }

	// Spins up to `micros` for the release; true when released.
	[[nodiscard]] bool Spin(uint32_t micros) const {
		if (micros == 0) {
			return Released();
		}
		const auto end = std::chrono::steady_clock::now() + std::chrono::microseconds(micros);
		for (;;) {
			for (int i = 0; i < 64; i++) {
				if (Released()) {
					return true;
				}
				Pause();
			}
			if (std::chrono::steady_clock::now() >= end) {
				return Released();
			}
		}
	}

	// Sleeps up to `micros` (a host signal may end it sooner); true when released.
	[[nodiscard]] bool Sleep(uint32_t micros) {
#ifdef KYTY_WAIT_SLOT_FUTEX
		uint32_t expected = WAITING;
		if (!m_state.compare_exchange_strong(expected, SLEEPING, std::memory_order_acquire)) {
			return true;
		}
		timespec timeout {static_cast<time_t>(micros / 1000000u), static_cast<long>(micros % 1000000u) * 1000};
		syscall(SYS_futex, reinterpret_cast<uint32_t*>(&m_state), FUTEX_WAIT_PRIVATE, SLEEPING, &timeout, nullptr, 0);
		expected = SLEEPING;
		return !m_state.compare_exchange_strong(expected, WAITING, std::memory_order_acquire);
#else
		std::unique_lock<std::mutex> lock(m_mutex);
		return m_cv.wait_for(lock, std::chrono::microseconds(micros), [this] { return Released(); });
#endif
	}

	// KYTY_WAIT_SPIN_US, 0 (no spin) when unset.
	static uint32_t SpinMicros() {
		static const uint32_t micros = [] {
			const char* v = std::getenv("KYTY_WAIT_SPIN_US");
			return v == nullptr ? 0u : static_cast<uint32_t>(std::strtoul(v, nullptr, 10));
		}();
		return micros;
	}

private:
	static void Pause() {
#if defined(__x86_64__) || defined(_M_X64)
		_mm_pause();
#elif defined(__aarch64__)
		__asm__ __volatile__("yield");
#endif
	}

	static constexpr uint32_t WAITING  = 0;
	static constexpr uint32_t RELEASED = 1;
	static constexpr uint32_t SLEEPING = 2;

	std::atomic<uint32_t> m_state {WAITING};
#ifndef KYTY_WAIT_SLOT_FUTEX
	std::mutex              m_mutex;
	std::condition_variable m_cv;
#endif
};

// The waiters released under an object's lock, woken when this goes out of scope: declared before the lock, so after it
// is released. Woken under it, they come back to wait again and queue on the lock, for long when one of them takes the
// releaser's CPU.
class WaitWakes {
public:
	WaitWakes() = default;
	~WaitWakes() {
		for (size_t i = 0; i < m_count; i++) {
			WaitSlot::Wake(m_words[i]);
		}
		for (const void* word: m_more) {
			WaitSlot::Wake(word);
		}
	}
	WaitWakes(const WaitWakes&)            = delete;
	WaitWakes& operator=(const WaitWakes&) = delete;

	void Release(WaitSlot* slot) {
		const void* word = slot->Release();
		if (word == nullptr) {
			return;
		}
		if (m_count < std::size(m_words)) {
			m_words[m_count++] = word;
		} else {
			m_more.push_back(word);
		}
	}

private:
	const void*              m_words[16];
	size_t                   m_count = 0;
	std::vector<const void*> m_more;
};

void KernelPollPendingSignalsForCurrentThread();

// Microseconds since `start`, saturated.
inline uint32_t WaitElapsedMicros(std::chrono::steady_clock::time_point start) {
	const auto micros = std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - start).count();
	return micros >= 0xffffffffll ? 0xffffffffu : static_cast<uint32_t>(micros);
}

// A registered waiter, the object's lock not held: spins, then sleeps in slices (Common::GuestWaitSliceMicros: 10 ms on
// Windows, where a guest signal is dispatched between them; on Linux it comes as a host signal inside the sleep), until released or, for a timed wait, `micros` after `start`.
// True when released; when false the caller takes the lock and looks again, as a release may have come since.
inline bool WaitForRelease(WaitSlot* slot, bool infinitely, uint32_t micros, std::chrono::steady_clock::time_point start) {
	const uint32_t SIGNAL_POLL_MICROS = Common::GuestWaitSliceMicros();

	uint32_t spin = WaitSlot::SpinMicros();
	if (!infinitely && spin > micros) {
		spin = micros;
	}
	if (slot->Spin(spin)) {
		return true;
	}
	for (;;) {
		uint32_t slice = SIGNAL_POLL_MICROS;
		if (!infinitely) {
			const uint32_t elapsed = WaitElapsedMicros(start);
			if (elapsed >= micros) {
				return slot->Released();
			}
			slice = std::min(slice, micros - elapsed);
		}
		if (slot->Sleep(slice)) {
			return true;
		}
		KernelPollPendingSignalsForCurrentThread();
		if (slot->Released()) {
			return true;
		}
	}
}

} // namespace Libs::LibKernel

#endif /* KERNEL_WAITSLOT_H_ */
