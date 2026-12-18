#ifndef COMMON_DEVICETHREAD_H_
#define COMMON_DEVICETHREAD_H_

#include "common/common.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#if KYTY_PLATFORM == KYTY_PLATFORM_LINUX && !defined(__APPLE__)
#include <cerrno>
#include <csignal>
#include <dlfcn.h>
#include <pthread.h>
#include <sched.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <unistd.h>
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

#if KYTY_PLATFORM == KYTY_PLATFORM_LINUX && !defined(__APPLE__)
// Real time for the calling thread from rtkit, the system service that grants it to desktop audio, where the process has
// no RLIMIT_RTPRIO of its own (a system update can drop the limits file that raised it). 0, or a negative errno.
// rtkit wants RLIMIT_RTTIME at 200 ms or less: a thread that then runs longer without sleeping goes back to normal
// scheduling at 150 ms (SIGXCPU), ahead of the hard limit, which kills. Not for threads that spin.
inline int RealtimeFromRtkit(int priority) {
	using OpenSystem  = int (*)(void**);
	using SetTimeout  = int (*)(void*, uint64_t);
	using CallMethod  = int (*)(void*, const char*, const char*, const char*, const char*, void*, void**, const char*, ...);
	using CloseUnref  = void* (*)(void*);
	void* const lib = ::dlopen("libsystemd.so.0", RTLD_NOW);
	if (lib == nullptr) {
		return -ENOSYS;
	}
	const auto open_system = reinterpret_cast<OpenSystem>(::dlsym(lib, "sd_bus_open_system"));
	const auto set_timeout = reinterpret_cast<SetTimeout>(::dlsym(lib, "sd_bus_set_method_call_timeout"));
	const auto call_method = reinterpret_cast<CallMethod>(::dlsym(lib, "sd_bus_call_method"));
	const auto close_unref = reinterpret_cast<CloseUnref>(::dlsym(lib, "sd_bus_flush_close_unref"));
	if (open_system == nullptr || set_timeout == nullptr || call_method == nullptr || close_unref == nullptr) {
		return -ENOSYS;
	}
	static const bool limited = [] {
		struct sigaction action {};
		action.sa_handler = [](int) {
			const int   saved = errno;
			sched_param normal {};
			::sched_setscheduler(0, SCHED_OTHER | SCHED_RESET_ON_FORK, &normal);
			errno = saved;
		};
		action.sa_flags = SA_RESTART;
		sigemptyset(&action.sa_mask);
		const rlimit limit {150000, 200000};
		return ::sigaction(SIGXCPU, &action, nullptr) == 0 && ::setrlimit(RLIMIT_RTTIME, &limit) == 0;
	}();
	if (!limited) {
		return -EPERM;
	}
	void* bus    = nullptr;
	int   result = open_system(&bus);
	if (result < 0) {
		return result;
	}
	set_timeout(bus, 1000000); // us: a service that does not answer must not hold the audio up
	result = call_method(bus, "org.freedesktop.RealtimeKit1", "/org/freedesktop/RealtimeKit1", "org.freedesktop.RealtimeKit1",
	                     "MakeThreadRealtime", nullptr, nullptr, "tu", static_cast<uint64_t>(::syscall(SYS_gettid)),
	                     static_cast<uint32_t>(priority));
	close_unref(bus);
	return result < 0 ? result : 0;
}
#endif

// The calling thread stands in for a device that works beside the title on the console (the audio DSP): unless `env`
// is set to 0 it runs SCHED_FIFO at a low real-time level, so Kyty's bulk work on the same CPUs cannot keep it waiting
// while the title waits for it (`priority`: the GPU's front end, which nothing on the console holds up, sits above the
// audio devices). Needs RLIMIT_RTPRIO or CAP_SYS_NICE, else rtkit grants it (RealtimeFromRtkit); false when refused,
// which the log then says, or turned off.
inline bool RunAsDevice(const char* env, int priority = 10) {
	const char* v = std::getenv(env);
	if (v != nullptr && std::strcmp(v, "0") == 0) {
		return false;
	}
#if KYTY_PLATFORM == KYTY_PLATFORM_LINUX && !defined(__APPLE__)
	sched_param param {};
	param.sched_priority = priority;
	const int refused    = pthread_setschedparam(pthread_self(), SCHED_FIFO, &param);
	const int rtkit      = refused != 0 ? RealtimeFromRtkit(priority) : 0;
	char      name[16] {};
	pthread_getname_np(pthread_self(), name, sizeof(name));
	if (rtkit != 0) {
		std::fprintf(stderr, "%s: no real time: %s, rtkit: %s\n", name, std::strerror(refused), std::strerror(-rtkit));
	} else {
		std::fprintf(stderr, "%s: real time %d%s\n", name, priority, refused != 0 ? " from rtkit" : "");
	}
	return rtkit == 0;
#else
	return false;
#endif
}

} // namespace Common::Thread

#endif // COMMON_DEVICETHREAD_H_
