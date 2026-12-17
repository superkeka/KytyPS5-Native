#include "kernel/eventFlag.h"
#include "kernel/longWait.h"
#include "kernel/waitSlot.h"

#include "common/assert.h"
#include "common/common.h"
#include "common/logging/log.h"
#include "common/stringUtils.h"
#include "common/threads.h"
#include "libs/errno.h"
#include "libs/libs.h"

#include <atomic>
#include <chrono>
#include <mutex>
#include <vector>

namespace Libs::LibKernel::EventFlag {

LIB_NAME("libkernel", "libkernel");

class KernelEventFlagPrivate {
public:
	enum class Result { Ok, AlreadyWaiting, TimedOut, Canceled, Deleted };

	enum class ClearMode { None, All, Bits };

	enum class WaitMode { And, Or };

	KernelEventFlagPrivate(const std::string& name, bool single, bool /*fifo*/, uint64_t bits)
	    : m_name(name), m_single_thread(single), m_bits(bits) {}
	virtual ~KernelEventFlagPrivate();

	KYTY_CLASS_NO_COPY(KernelEventFlagPrivate);

	void   Set(uint64_t bits);
	void   Clear(uint64_t bits);
	void   Cancel(uint64_t bits, int* num_waiting_threads);
	Result Wait(uint64_t bits, WaitMode wait_mode, ClearMode clear_mode, uint64_t* result,
	            uint32_t* ptr_micros);

	Result Poll(uint64_t bits, WaitMode wait_mode, ClearMode clear_mode, uint64_t* result) {
		uint32_t micros = 0;
		return Wait(bits, wait_mode, clear_mode, result, &micros);
	}

private:
	// A thread in Wait, on its own stack, in m_waiters while it sleeps. Set releases only the waiters whose condition
	// the new bits meet, in the order they came, and hands each its result there: the bits as they were when it was
	// released, its clear mode applied before the next waiter is looked at (as the console's kernel does). Waking every
	// waiter on every Set had a title's eight job threads, each waiting for its own bits, wake some 12,000 times a
	// second each to find nothing, about six of the BC-250's twelve hardware threads (a title, 2026-11-27).
	// A released waiter returns without the lock (WaitSlot).
	struct Waiter {
		uint64_t bits;
		WaitMode wait_mode;
		ClearMode clear_mode;
		Result   result      = Result::Ok;
		uint64_t result_bits = 0;
		WaitSlot slot;
	};

	static bool Met(uint64_t bits, WaitMode wait_mode, uint64_t value) {
		return (wait_mode == WaitMode::And && (value & bits) == bits) || (wait_mode == WaitMode::Or && (value & bits) != 0);
	}

	static uint64_t Cleared(ClearMode clear_mode, uint64_t bits, uint64_t value) {
		switch (clear_mode) {
			case ClearMode::All: return 0;
			case ClearMode::Bits: return value & ~bits;
			case ClearMode::None: break;
		}
		return value;
	}

	void ReleaseMet(uint64_t set_bits);
	void ReleaseAll(Result result);
	void RemoveWaiter(Waiter* waiter);

	// m_bits changes only in single atomic steps, each the whole of one call's effect, so that a Set that found no
	// waiter can store its bits without the lock. Everything else takes m_mutex, and every holder of it first releases
	// the waiters such a Set's bits meet (ReleaseMet(0)), so they come before what the holder does next.
	std::mutex           m_mutex;
	std::vector<Waiter*> m_waiters;
	std::vector<Waiter*> m_releasing;
	// Threads in Wait from before they read the bits until they leave m_waiters; a Set reads it after it stored its
	// bits, a Wait counts itself before it reads them, so one of the two sees the other.
	std::atomic<int> m_num_waiters {0};
	// Threads in Wait that may still touch the object; the destructor waits for them.
	std::atomic<int>      m_inside {0};
	std::string           m_name;
	bool                  m_single_thread = false;
	std::atomic<uint64_t> m_bits {0};
};

namespace {

struct EventFlagWaitMode {
	KernelEventFlagPrivate::WaitMode  wait  = KernelEventFlagPrivate::WaitMode::And;
	KernelEventFlagPrivate::ClearMode clear = KernelEventFlagPrivate::ClearMode::None;
};

EventFlagWaitMode DecodeEventFlagWaitMode(uint32_t wait_mode) {
	EventFlagWaitMode mode;

	switch (wait_mode & 0xfu) {
		case 0x01: mode.wait = KernelEventFlagPrivate::WaitMode::And; break;
		case 0x02: mode.wait = KernelEventFlagPrivate::WaitMode::Or; break;
		default: EXIT("unknown mode: %u\n", wait_mode);
	}

	switch (wait_mode & 0xf0u) {
		case 0x00: mode.clear = KernelEventFlagPrivate::ClearMode::None; break;
		case 0x10: mode.clear = KernelEventFlagPrivate::ClearMode::All; break;
		case 0x20: mode.clear = KernelEventFlagPrivate::ClearMode::Bits; break;
		default: EXIT("unknown mode: %u\n", wait_mode);
	}

	return mode;
}

} // namespace


// Under m_mutex: Set's `set_bits` (none for a holder that only settles a Set made without the lock) and the waiters
// they release, in order, each one's clear mode applied before the next is looked at, stored in one step.
void KernelEventFlagPrivate::ReleaseMet(uint64_t set_bits) {
	uint64_t old = m_bits.load();
	for (;;) {
		uint64_t value = old | set_bits;
		m_releasing.clear();
		for (auto* w: m_waiters) {
			if (value == 0) {
				break;
			}
			if (Met(w->bits, w->wait_mode, value)) {
				w->result_bits = value;
				m_releasing.push_back(w);
				value = Cleared(w->clear_mode, w->bits, value);
			}
		}
		if (value == old || m_bits.compare_exchange_strong(old, value)) {
			break;
		}
	}
	if (m_releasing.empty()) {
		return;
	}
	size_t next = 0;
	size_t kept = 0;
	for (auto* w: m_waiters) {
		if (next < m_releasing.size() && m_releasing[next] == w) {
			next++;
		} else {
			m_waiters[kept++] = w;
		}
	}
	m_waiters.resize(kept);
	m_num_waiters.fetch_sub(static_cast<int>(m_releasing.size()));
	for (auto* w: m_releasing) {
		w->result = Result::Ok;
		w->slot.Release();
	}
	m_releasing.clear();
}

// Under m_mutex: every waiter leaves with `result` and the bits (a cancel, a delete).
void KernelEventFlagPrivate::ReleaseAll(Result result) {
	const uint64_t bits = m_bits.load();
	auto           waiters = std::move(m_waiters);
	m_waiters.clear();
	m_num_waiters.fetch_sub(static_cast<int>(waiters.size()));
	for (auto* w: waiters) {
		w->result      = result;
		w->result_bits = bits;
		w->slot.Release();
	}
}

void KernelEventFlagPrivate::RemoveWaiter(Waiter* waiter) {
	std::erase(m_waiters, waiter);
	m_num_waiters.fetch_sub(1);
}

KernelEventFlagPrivate::~KernelEventFlagPrivate() {
	{
		std::lock_guard lock(m_mutex);
		ReleaseMet(0);
		ReleaseAll(Result::Deleted);
	}
	while (m_inside.load(std::memory_order_acquire) > 0) {
		Common::Thread::SleepMicro(10);
	}
}

KernelEventFlagPrivate::Result KernelEventFlagPrivate::Wait(uint64_t bits, WaitMode wait_mode,
                                                            ClearMode clear_mode, uint64_t* result,
                                                            uint32_t* ptr_micros) {
	const bool     infinitely = (ptr_micros == nullptr);
	const uint32_t micros     = (infinitely ? 0 : *ptr_micros);

	// Fast path: when no thread is queued in Wait and the bits already satisfy our condition,
	// consume them atomically without taking m_mutex or reading steady_clock.
	if (m_num_waiters.load(std::memory_order_acquire) == 0) {
		uint64_t value = m_bits.load(std::memory_order_acquire);
		while (Met(bits, wait_mode, value)) {
			if (m_num_waiters.load(std::memory_order_acquire) != 0) {
				break;
			}
			if (clear_mode == ClearMode::None) {
				if (result != nullptr) {
					*result = value;
				}
				return Result::Ok;
			}
			if (m_bits.compare_exchange_weak(value, Cleared(clear_mode, bits, value), std::memory_order_acq_rel,
			                                 std::memory_order_acquire)) {
				if (result != nullptr) {
					*result = value;
				}
				return Result::Ok;
			}
		}
	}

	const auto start = infinitely ? std::chrono::steady_clock::time_point {} : std::chrono::steady_clock::now();

	Waiter waiter {bits, wait_mode, clear_mode};

	{
		std::lock_guard lock(m_mutex);

		if (m_single_thread && !m_waiters.empty()) {
			return Result::AlreadyWaiting;
		}

		m_num_waiters.fetch_add(1);
		ReleaseMet(0);

		// Met already: the bits are taken with the clear mode applied, in one step.
		uint64_t value = m_bits.load();
		while (Met(bits, wait_mode, value)) {
			if (m_bits.compare_exchange_weak(value, Cleared(clear_mode, bits, value))) {
				m_num_waiters.fetch_sub(1);
				if (result != nullptr) {
					*result = value;
				}
				return Result::Ok;
			}
		}

		if (!infinitely && micros == 0) {
			m_num_waiters.fetch_sub(1);
			if (result != nullptr) {
				*result = value;
			}
			*ptr_micros = 0;
			return Result::TimedOut;
		}

		m_waiters.push_back(&waiter);
		m_inside.fetch_add(1, std::memory_order_relaxed);
	}

	if (!WaitForRelease(&waiter.slot, infinitely, micros, start)) {
		std::lock_guard lock(m_mutex);
		// A Set may have released it since, or stored bits that do.
		ReleaseMet(0);
		if (!waiter.slot.Released()) {
			RemoveWaiter(&waiter);
			waiter.result      = Result::TimedOut;
			waiter.result_bits = m_bits.load();
		}
	}

	if (result != nullptr) {
		*result = waiter.result_bits;
	}
	if (ptr_micros != nullptr) {
		const uint32_t elapsed = WaitElapsedMicros(start);
		*ptr_micros            = (elapsed >= micros ? 0 : micros - elapsed);
	}
	const Result ret = waiter.result;
	m_inside.fetch_sub(1, std::memory_order_release);
	return ret;
}

void KernelEventFlagPrivate::Set(uint64_t bits) {
	// No one waits: the bits are stored without the lock. A Wait that counts itself meanwhile sees them, or is
	// released by them in its first look under the lock, before anything else is done there.
	if (m_num_waiters.load() == 0) {
		m_bits.fetch_or(bits);
		if (m_num_waiters.load() == 0) {
			return;
		}
		bits = 0;
	}

	std::lock_guard lock(m_mutex);
	ReleaseMet(bits);
}

void KernelEventFlagPrivate::Clear(uint64_t bits) {
	std::lock_guard lock(m_mutex);
	ReleaseMet(0);
	m_bits.fetch_and(bits);
}

void KernelEventFlagPrivate::Cancel(uint64_t bits, int* num_waiting_threads) {
	std::lock_guard lock(m_mutex);
	ReleaseMet(0);

	if (num_waiting_threads != nullptr) {
		*num_waiting_threads = static_cast<int>(m_waiters.size());
	}

	m_bits.store(bits);
	ReleaseAll(Result::Canceled);
}

int KYTY_SYSV_ABI KernelCreateEventFlag(KernelEventFlag* ef, const char* name, uint32_t attr,
                                        uint64_t init_pattern, const void* param) {
	PRINT_NAME();

	if (ef == nullptr || name == nullptr) {
		return KERNEL_ERROR_EINVAL;
	}

	if (param != nullptr || (attr & ~0x33u) != 0) {
		return KERNEL_ERROR_EINVAL;
	}

	bool single = true;
	bool fifo   = true;

	switch (attr & 0x0fu) {
		case 0x00:
		case 0x01: fifo = true; break;
		case 0x02: fifo = false; break;
		default: return KERNEL_ERROR_EINVAL;
	}

	switch (attr & 0xf0u) {
		case 0x00:
		case 0x10: single = true; break;
		case 0x20: single = false; break;
		default: return KERNEL_ERROR_EINVAL;
	}

	*ef = new KernelEventFlagPrivate(std::string(name), single, fifo, init_pattern);

	LOGF("\tEventFlag create: %s\n", name);

	return OK;
}

int KYTY_SYSV_ABI KernelDeleteEventFlag(KernelEventFlag ef) {
	PRINT_NAME();

	if (ef == nullptr) {
		return KERNEL_ERROR_ESRCH;
	}

	delete ef;

	return OK;
}

int KYTY_SYSV_ABI KernelWaitEventFlag(KernelEventFlag ef, uint64_t bit_pattern, uint32_t wait_mode,
                                      uint64_t* result_pat, KernelUseconds* timeout) {
	LongWait long_wait("event_flag", ef, __builtin_return_address(0), bit_pattern);
	PRINT_NAME();

	if (ef == nullptr) {
		return KERNEL_ERROR_ESRCH;
	}

	if (bit_pattern == 0) {
		return KERNEL_ERROR_EINVAL;
	}

	const auto mode   = DecodeEventFlagWaitMode(wait_mode);
	auto       result = ef->Wait(bit_pattern, mode.wait, mode.clear, result_pat, timeout);

	int ret = OK;

	switch (result) {
		case KernelEventFlagPrivate::Result::Ok: ret = OK; break;
		case KernelEventFlagPrivate::Result::AlreadyWaiting: ret = KERNEL_ERROR_EPERM; break;
		case KernelEventFlagPrivate::Result::TimedOut: ret = KERNEL_ERROR_ETIMEDOUT; break;
		case KernelEventFlagPrivate::Result::Canceled: ret = KERNEL_ERROR_ECANCELED; break;
		case KernelEventFlagPrivate::Result::Deleted: ret = KERNEL_ERROR_EACCES; break;
	}

	return ret;
}

int KYTY_SYSV_ABI KernelPollEventFlag(KernelEventFlag ef, uint64_t bit_pattern, uint32_t wait_mode,
                                      uint64_t* result_pat) {
	PRINT_NAME();

	if (ef == nullptr) {
		return KERNEL_ERROR_ESRCH;
	}

	if (bit_pattern == 0) {
		return KERNEL_ERROR_EINVAL;
	}

	const auto mode   = DecodeEventFlagWaitMode(wait_mode);
	auto       result = ef->Poll(bit_pattern, mode.wait, mode.clear, result_pat);

	int ret = OK;

	switch (result) {
		case KernelEventFlagPrivate::Result::Ok: ret = OK; break;
		case KernelEventFlagPrivate::Result::AlreadyWaiting: ret = KERNEL_ERROR_EPERM; break;
		case KernelEventFlagPrivate::Result::TimedOut:
		case KernelEventFlagPrivate::Result::Canceled:
		case KernelEventFlagPrivate::Result::Deleted: ret = KERNEL_ERROR_EBUSY; break;
	}

	return ret;
}

int KYTY_SYSV_ABI KernelSetEventFlag(KernelEventFlag ef, uint64_t bit_pattern) {
	PRINT_NAME();

	if (ef == nullptr) {
		return KERNEL_ERROR_ESRCH;
	}

	ef->Set(bit_pattern);

	return OK;
}

int KYTY_SYSV_ABI KernelClearEventFlag(KernelEventFlag ef, uint64_t bit_pattern) {
	PRINT_NAME();

	if (ef == nullptr) {
		return KERNEL_ERROR_ESRCH;
	}

	ef->Clear(bit_pattern);

	return OK;
}

int KYTY_SYSV_ABI KernelCancelEventFlag(KernelEventFlag ef, uint64_t set_pattern,
                                        int* num_wait_threads) {
	PRINT_NAME();

	if (ef == nullptr) {
		return KERNEL_ERROR_ESRCH;
	}

	ef->Cancel(set_pattern, num_wait_threads);

	return OK;
}

} // namespace Libs::LibKernel::EventFlag
