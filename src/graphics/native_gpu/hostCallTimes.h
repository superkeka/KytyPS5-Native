#ifndef GRAPHICS_NATIVE_GPU_HOSTCALLTIMES_H_
#define GRAPHICS_NATIVE_GPU_HOSTCALLTIMES_H_

#include <cstdint>
#include <ctime>

namespace Libs::Graphics::NativeGpu {

// KYTY_AMM_STATS=1: what the calling thread spent in GemBacking's host calls (seconds, calls), read by the AMM stats.
struct HostCallTimes {
	enum Kind { GemVa, VaWait, OtherIoctl, Mmap, Mremap, Munmap, Count };
	double   s[Count] {};
	uint64_t n[Count] {};
};
inline thread_local HostCallTimes t_host_calls;

inline double HostCallNow() {
	struct timespec ts;
	clock_gettime(CLOCK_MONOTONIC, &ts);
	return static_cast<double>(ts.tv_sec) + static_cast<double>(ts.tv_nsec) * 1e-9;
}

struct HostCallTimer {
	HostCallTimes::Kind kind;
	double              t0 = HostCallNow();
	~HostCallTimer() {
		t_host_calls.s[kind] += HostCallNow() - t0;
		t_host_calls.n[kind]++;
	}
};

} // namespace Libs::Graphics::NativeGpu

#endif // GRAPHICS_NATIVE_GPU_HOSTCALLTIMES_H_
