#ifndef COMMON_DEVICETHREAD_H_
#define COMMON_DEVICETHREAD_H_

#include "common/common.h"

#include <cstdlib>
#include <cstring>

#if KYTY_PLATFORM == KYTY_PLATFORM_LINUX && !defined(__APPLE__)
#include <pthread.h>
#include <sched.h>
#endif

namespace Common::Thread {

// KYTY_GUEST_CPU_THREADS=<name>,<name>...: the comm names of Kyty's threads that run on the title's CPUs instead of
// Kyty's own (kernel/pthread.cpp keeps them there), comma separated; empty: none. By default the audio decoders and
// the convolution reverb, which the console runs in its audio hardware, not on the CPUs it keeps for the system;
// they stay real-time devices there (RunAsDevice) so a busy title cannot make them late.
inline const char* GuestCpuThreadNames() {
	static const char* const names = [] {
		const char* v = std::getenv("KYTY_GUEST_CPU_THREADS");
		return v != nullptr ? v : "AjmWorker,kyty-acm";
	}();
	return names;
}

// The calling thread stands in for a device that works beside the title on the console (the audio DSP): unless `env`
// is set to 0 it runs SCHED_FIFO at a low real-time level, so Kyty's bulk work on the same CPUs cannot keep it waiting
// while the title waits for it (`priority`: the GPU's front end, which nothing on the console holds up, sits above the
// audio devices). Needs RLIMIT_RTPRIO or CAP_SYS_NICE; false when refused or turned off.
inline bool RunAsDevice(const char* env, int priority = 10) {
	const char* v = std::getenv(env);
	if (v != nullptr && std::strcmp(v, "0") == 0) {
		return false;
	}
#if KYTY_PLATFORM == KYTY_PLATFORM_LINUX && !defined(__APPLE__)
	sched_param param {};
	param.sched_priority = priority;
	return pthread_setschedparam(pthread_self(), SCHED_FIFO, &param) == 0;
#else
	return false;
#endif
}

} // namespace Common::Thread

#endif // COMMON_DEVICETHREAD_H_
