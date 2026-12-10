#include "libs/steamGripHaptics.h"

#include <SDL3/SDL.h>
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <cstring>
#include <deque>
#include <dirent.h>
#include <fcntl.h>
#include <memory>
#include <pthread.h>
#include <mutex>
#include <string>
#include <thread>
#include <time.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace Libs::Controller::SteamGrip {

namespace {

constexpr uint16_t kValve          = 0x28de;
constexpr uint16_t kTritonUsb      = 0x1302;
constexpr uint16_t kTritonDongle   = 0x1304;
constexpr int      kSamples        = 31;     // per grip and report 0x88
constexpr int      kMonoSamples    = 61;     // report 0x89 [0x89, 61, 2, 61 samples] (puck mono)
constexpr uint64_t kTailNs         = 100'000'000ULL; // keep sending this long after the last signal, then let it drain
constexpr uint64_t kBusyMs         = 250;
constexpr uint64_t kModeRefreshNs  = 3'000'000'000ULL; // re-send 0x86 "on" this often while playing (RenHDrum 0.5.0)
constexpr uint32_t kDriftSkipEvery = 25'000;            // continuous reports per skipped one: 40 ppm (iafx, RenHDrum#5)
constexpr int      kMaxFailsInRow  = 100;
constexpr size_t   kMaxBufferedMs  = 120;     // older samples are dropped: latency stays bounded
constexpr float    kSilent         = 1.0f / 1024;

bool Enabled() {
	static const bool on = [] {
		const char* v = SDL_getenv("KYTY_STEAM_GRIP_HAPTICS");
		return v == nullptr || v[0] != '0';
	}();
	return on;
}

float Gain() { // the grips are ~5 dB louder than a DualSense's actuators (iafx): -5 dB by default
	static const float g = [] {
		const char* v = SDL_getenv("KYTY_STEAM_GRIP_GAIN");
		const float f = v != nullptr ? static_cast<float>(std::atof(v)) : 0.56f;
		return std::clamp(f, 0.0f, 4.0f);
	}();
	return g;
}

// KYTY_STEAM_GRIP_IDLE_OFF=0 keeps the old behaviour (PCM mode on for the whole session). Default: 0x86 "off" once the
// tail after the last sound has passed, "on" again at the next sound. iafx (RenHDrum#5) once found the grips silent
// across a full power loss after a long session with grip audio left on, until "off" was sent.
bool IdleOff() {
	static const bool on = [] {
		const char* v = SDL_getenv("KYTY_STEAM_GRIP_IDLE_OFF");
		return v == nullptr || v[0] != '0';
	}();
	return on;
}

// KYTY_STEAM_GRIP_PUCK_MONO=1: over the puck, one 8 kHz mono stream to both grips (report 0x89, 61 samples) instead of
// 4 kHz stereo (0x88). Same report rate, twice the bandwidth, so speech keeps 1.8-3.6 kHz, where the grips are loudest
// (measured with a mic 2026-12-10). The haptics are mixed to mono. (0x87 plays 63 samples per 62 sent: a 127 Hz buzz.)
bool PuckMono() {
	static const bool on = [] {
		const char* v = SDL_getenv("KYTY_STEAM_GRIP_PUCK_MONO");
		return v != nullptr && v[0] == '1';
	}();
	return on;
}

double EnvNum(const char* name, double def, double lo, double hi) {
	const char* v = SDL_getenv(name);
	return v != nullptr ? std::clamp(std::atof(v), lo, hi) : def;
}

bool SpeakerOn() {
	static const bool on = [] {
		const char* v = SDL_getenv("KYTY_STEAM_GRIP_SPEAKER");
		return v != nullptr && v[0] == '1';
	}();
	return on;
}

// KYTY_STEAM_GRIP_SPEAKER_GAIN_PUCK / _USB, else KYTY_STEAM_GRIP_SPEAKER_GAIN, else 1.0 (0 to 4): the puck's 4 kHz loses
// more of the voice than the cable's 8 kHz, so each can have its own level.
float SpeakerGainFor(const char* name) {
	const char* v = SDL_getenv(name);
	if (v == nullptr) {
		v = SDL_getenv("KYTY_STEAM_GRIP_SPEAKER_GAIN");
	}
	const float f = v != nullptr ? static_cast<float>(std::atof(v)) : 1.0f;
	return std::clamp(f, 0.0f, 4.0f);
}

float SpeakerGain(uint16_t pid) {
	static const float puck = SpeakerGainFor("KYTY_STEAM_GRIP_SPEAKER_GAIN_PUCK");
	static const float usb  = SpeakerGainFor("KYTY_STEAM_GRIP_SPEAKER_GAIN_USB");
	return pid == kTritonUsb ? usb : puck;
}

// KYTY_STEAM_GRIP_SPEAKER_FILTER=0 turns the speech filter off. Default on: the grips are resonant actuators, so the speaker
// port is shaped for them before it is resampled: high-pass 300 Hz, 4th order (below it the grips make little sound),
// +12 dB shelf from 1.2 kHz (measured with a mic: the grips are loudest at 1.2-2.6 kHz, 20-30 dB above the low range),
// a light compressor (quiet syllables up, peaks no higher than before) and a low-pass at 0.45 x the grip rate.
// Tunable: KYTY_STEAM_GRIP_SPEAKER_HP_HZ, _SHELF_HZ, _SHELF_DB.
bool SpeakerFilter() {
	static const bool on = [] {
		const char* v = SDL_getenv("KYTY_STEAM_GRIP_SPEAKER_FILTER");
		return v == nullptr || v[0] != '0';
	}();
	return on;
}

// A biquad from the RBJ audio EQ cookbook (direct form I).
struct Biquad {
	double b0 = 1, b1 = 0, b2 = 0, a1 = 0, a2 = 0, x1 = 0, x2 = 0, y1 = 0, y2 = 0;
	void   Set(double nb0, double nb1, double nb2, double a0, double na1, double na2) {
        b0 = nb0 / a0;
        b1 = nb1 / a0;
        b2 = nb2 / a0;
        a1 = na1 / a0;
        a2 = na2 / a0;
	}
	void HighPass(double fs, double f0, double q) {
		const double w = 2 * M_PI * f0 / fs, c = std::cos(w), al = std::sin(w) / (2 * q);
		Set((1 + c) / 2, -(1 + c), (1 + c) / 2, 1 + al, -2 * c, 1 - al);
	}
	void LowPass(double fs, double f0, double q) {
		const double w = 2 * M_PI * f0 / fs, c = std::cos(w), al = std::sin(w) / (2 * q);
		Set((1 - c) / 2, 1 - c, (1 - c) / 2, 1 + al, -2 * c, 1 - al);
	}
	void HighShelf(double fs, double f0, double db) {
		const double A = std::pow(10.0, db / 40), w = 2 * M_PI * f0 / fs, c = std::cos(w);
		const double al = std::sin(w) / 2 * std::sqrt(2.0), sa = 2 * std::sqrt(A) * al;
		Set(A * ((A + 1) + (A - 1) * c + sa), -2 * A * ((A - 1) + (A + 1) * c), A * ((A + 1) + (A - 1) * c - sa),
		    (A + 1) - (A - 1) * c + sa, 2 * ((A - 1) - (A + 1) * c), (A + 1) - (A - 1) * c - sa);
	}
	double Run(double x) {
		const double y = b0 * x + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2;
		x2             = x1;
		x1             = x;
		y2             = y1;
		y1             = std::isfinite(y) ? y : 0.0;
		return y1;
	}
};

struct SpeechFilter {
	uint32_t fs = 0;
	Biquad   hp, hp2, shelf, lp;
	double   env = 0, att = 0, rel = 0;
	void     Setup(uint32_t freq, int grip_rate) {
        fs = freq;
        // Defaults from the mic measurement: the grips are 20-30 dB weaker below ~1.1 kHz than at 1.2-2.6 kHz.
        static const double hp_hz = EnvNum("KYTY_STEAM_GRIP_SPEAKER_HP_HZ", 300.0, 20.0, 2000.0);
        static const double sh_hz = EnvNum("KYTY_STEAM_GRIP_SPEAKER_SHELF_HZ", 1200.0, 200.0, 3500.0);
        static const double sh_db = EnvNum("KYTY_STEAM_GRIP_SPEAKER_SHELF_DB", 12.0, -12.0, 24.0);
        hp.HighPass(freq, hp_hz, 0.707);
        hp2.HighPass(freq, hp_hz, 0.707);
        shelf.HighShelf(freq, sh_hz, sh_db);
        lp.LowPass(freq, std::min(0.45 * grip_rate, 0.45 * freq), 0.707);
        att = std::exp(-1.0 / (0.005 * freq)); // 5 ms
        rel = std::exp(-1.0 / (0.150 * freq)); // 150 ms
        env = 0;
	}
	double Run(double x) {
		x = shelf.Run(hp2.Run(hp.Run(x)));
		// Compressor: above -26 dBFS 4:1, +12 dB make-up (a peak at full scale stays at about 0.42).
		const double level = std::fabs(x);
		env                = level > env ? att * env + (1 - att) * level : rel * env + (1 - rel) * level;
		constexpr double kThreshold = 0.05, kRatio = 4.0, kMakeup = 4.0;
		const double     g          = env > kThreshold ? std::pow(kThreshold / env, 1.0 - 1.0 / kRatio) : 1.0;
		return lp.Run(x * g * kMakeup);
	}
};

uint8_t MulawEncode(float x) { // G.711 mu-law; 0.0 -> 0xff
	x     = std::clamp(x, -1.0f, 1.0f);
	int s = static_cast<int>(std::lrintf(x * 32767.0f));
	const int sign = s < 0 ? 0x80 : 0;
	s              = std::min(std::abs(s), 32635) + 0x84;
	int exp        = 7;
	for (int mask = 0x4000; (s & mask) == 0 && exp > 0; mask >>= 1) {
		exp--;
	}
	const int mant = (s >> (exp + 3)) & 0x0f;
	return static_cast<uint8_t>(~(sign | (exp << 4) | mant));
}

uint64_t NowNs() {
	timespec t {};
	clock_gettime(CLOCK_MONOTONIC, &t);
	return static_cast<uint64_t>(t.tv_sec) * 1'000'000'000ULL + static_cast<uint64_t>(t.tv_nsec);
}

struct HidNode {
	std::string path;
	uint16_t    pid = 0;
};

// The hidraw nodes of a Steam Controller (2026) with product `pid` whose report descriptor has report ID 0x88.
std::vector<HidNode> GripNodes(uint16_t pid) {
	std::vector<HidNode> out;
	DIR*                 d = opendir("/sys/class/hidraw");
	if (d == nullptr) {
		return out;
	}
	while (const dirent* e = readdir(d)) {
		if (std::strncmp(e->d_name, "hidraw", 6) != 0) {
			continue;
		}
		const std::string sys = std::string("/sys/class/hidraw/") + e->d_name + "/device/";
		unsigned          bus = 0, vid = 0, product = 0;
		bool              ids = false;
		if (FILE* f = std::fopen((sys + "uevent").c_str(), "re"); f != nullptr) {
			char line[256];
			while (std::fgets(line, sizeof(line), f) != nullptr) {
				if (std::sscanf(line, "HID_ID=%x:%x:%x", &bus, &vid, &product) == 3) {
					ids = true;
					break;
				}
			}
			std::fclose(f);
		}
		if (!ids || vid != kValve || product != pid) {
			continue;
		}
		bool has88 = false;
		if (FILE* f = std::fopen((sys + "report_descriptor").c_str(), "rbe"); f != nullptr) {
			unsigned char desc[4096];
			const size_t  len = std::fread(desc, 1, sizeof(desc), f);
			std::fclose(f);
			for (size_t i = 0; i + 1 < len; i++) {
				has88 |= desc[i] == 0x85 && desc[i + 1] == 0x88; // Report ID (0x88)
			}
		}
		if (has88) {
			out.push_back({std::string("/dev/") + e->d_name, static_cast<uint16_t>(product)});
		}
	}
	closedir(d);
	return out;
}

// The dongle has one interface per controller slot: the one whose controller sends input reports.
int OpenActiveNode(const std::vector<HidNode>& nodes, std::string* path) {
	int best = -1, best_reports = 0;
	for (const auto& n: nodes) {
		const int fd = ::open(n.path.c_str(), O_RDONLY | O_NONBLOCK | O_CLOEXEC);
		if (fd < 0) {
			continue;
		}
		int            reports = 0;
		unsigned char  buf[128];
		const uint64_t end = NowNs() + 300'000'000ULL;
		while (NowNs() < end) {
			if (::read(fd, buf, sizeof(buf)) > 0) {
				reports++;
			} else {
				usleep(2000);
			}
		}
		::close(fd);
		if (reports > best_reports) {
			best_reports = reports;
			best         = static_cast<int>(&n - nodes.data());
		}
	}
	if (best < 0) {
		return -1;
	}
	*path = nodes[best].path;
	return ::open(path->c_str(), O_RDWR | O_CLOEXEC);
}

struct Grip {
	int         controller = -1;
	std::string path; // its hidraw node: SDL's path for the pad, or "" (found in the sender by input activity)
	uint16_t    pid        = 0;
	int         rate       = 0; // 8000 (USB) or 4000 (dongle)
	uint8_t     format     = 0; // 8 or 9
	bool        mono       = false; // puck at 8 kHz: one stream for both grips, report 0x89
	FILE*       dump_spk   = nullptr; // KYTY_STEAM_GRIP_DUMP: the ports as Kyty received them (f32, interleaved stereo)
	FILE*       dump_hap   = nullptr;
	FILE*       dump_idx   = nullptr; // "<ms since start> <port> <frames> <Hz>" per chunk, to line the two up
	uint64_t    dump_t0    = 0;
	std::thread thread;
	std::atomic<bool>     running {false};
	std::atomic<bool>     failed {false};
	std::atomic<uint64_t> last_signal_ms {0};
	std::mutex            mutex; // the sample queue and the resampler
	std::deque<float>     left, right;
	double                pos = 0.0, acc[2] = {0.0, 0.0};
	int                   acc_n = 0;
	// The pad speaker port (KYTY_STEAM_GRIP_SPEAKER=1): its own queue and resampler, mixed in by the sender.
	std::deque<float>     speaker;
	double                spk_pos = 0.0, spk_acc = 0.0;
	int                   spk_n = 0;
	bool                  spk_logged = false;
	SpeechFilter          spk_filter;
};

std::mutex                                       g_mutex;
std::unordered_map<int, bool>                    g_claims; // controller id -> Steam Controller (2026) by SDL's ids
std::unordered_map<int, std::unique_ptr<Grip>>   g_grips;

bool WriteReport(int fd, const uint8_t* r, size_t len) {
	return ::write(fd, r, len) == static_cast<ssize_t>(len);
}

// 0x86 [id, op, channel, format]: grip channels 2 and 5 (mono: only 2 = both grips); op 2 on, 1 off
void Mode(int fd, uint8_t op, uint8_t format, bool mono = false) {
	for (const uint8_t ch: {uint8_t {2}, uint8_t {5}}) {
		if (mono && ch != 2) {
			continue;
		}
		const uint8_t r[4] = {0x86, op, ch, format};
		(void)WriteReport(fd, r, sizeof(r));
	}
}

// KYTY_STEAM_GRIP_DUMP=<dir>: record what the game sends to the two ports, to replay it without the game.
void DumpOpen(Grip* g) {
	const char* dir = SDL_getenv("KYTY_STEAM_GRIP_DUMP");
	if (dir == nullptr || dir[0] == '\0') {
		return;
	}
	char       stamp[32];
	const auto now = std::time(nullptr);
	std::strftime(stamp, sizeof(stamp), "%Y%m%d-%H%M%S", std::localtime(&now));
	const std::string base = std::string(dir) + "/kyty-grip-" + stamp + "-c" + std::to_string(g->controller);
	g->dump_spk = std::fopen((base + "-speaker.f32").c_str(), "wb");
	g->dump_hap = std::fopen((base + "-haptics.f32").c_str(), "wb");
	g->dump_idx = std::fopen((base + ".idx").c_str(), "w");
	g->dump_t0  = NowNs();
	std::fprintf(stderr, "SteamGrip: controller %d: recording the speaker and haptics ports to %s-*\n", g->controller,
	             base.c_str());
}

void DumpClose(Grip* g) {
	for (FILE** f: {&g->dump_spk, &g->dump_hap, &g->dump_idx}) {
		if (*f != nullptr) {
			std::fclose(*f);
			*f = nullptr;
		}
	}
}

void DumpChunk(Grip* g, bool speaker, const float* stereo, uint32_t frames, uint32_t freq) { // caller holds g->mutex
	FILE* f = speaker ? g->dump_spk : g->dump_hap;
	if (f == nullptr) {
		return;
	}
	std::fwrite(stereo, sizeof(float) * 2, frames, f);
	std::fprintf(g->dump_idx, "%llu %s %u %u\n", static_cast<unsigned long long>((NowNs() - g->dump_t0) / 1'000'000ULL),
	             speaker ? "speaker" : "haptics", frames, freq);
}

void SenderLoop(Grip* g, std::vector<std::string> taken) {
	pthread_setname_np(pthread_self(), "kyty-steam-grip");
	std::string path = g->path;
	int         fd   = -1;
	if (!path.empty()) {
		fd = ::open(path.c_str(), O_RDWR | O_CLOEXEC);
	} else {
		// SDL named no hidraw node: one of this product's nodes no other grip has, by input activity.
		auto nodes = GripNodes(g->pid);
		std::erase_if(nodes, [&](const HidNode& n) { return std::find(taken.begin(), taken.end(), n.path) != taken.end(); });
		fd = OpenActiveNode(nodes, &path);
	}
	if (fd < 0) {
		std::fprintf(stderr, "SteamGrip: controller %d: no Steam Controller (2026) hidraw node with report 0x88 that sends input; "
		                     "rumble motors instead\n", g->controller);
		g->failed = true;
		return;
	}
	Mode(fd, 1, 0);
	usleep(10'000);
	Mode(fd, 2, g->format, g->mono);
	usleep(200'000); // the controller needs a moment after switching PCM mode on
	std::fprintf(stderr, "SteamGrip: controller %d: haptics play on the grips (%s, 28DE:%04X, mu-law %d Hz %s, gain %.2f)\n",
	             g->controller, path.c_str(), g->pid, g->rate, g->mono ? "mono 0x89" : "stereo 0x88", static_cast<double>(Gain()));
	const int      per         = g->mono ? kMonoSamples : kSamples;
	const uint64_t period_ns   = static_cast<uint64_t>(1e9 * per / g->rate);
	uint64_t       next        = NowNs();
	uint64_t       last_signal = 0;
	int            fails       = 0;
	uint64_t       sent = 0, dropped_writes = 0, mode_offs = 0, drift_skips = 0;
	bool           mode_on    = true;
	uint64_t       last_on    = NowNs();
	uint32_t       continuous = 0; // reports written without a break
	while (g->running.load(std::memory_order_acquire)) {
		next += period_ns;
		uint8_t r[64] = {0x88, static_cast<uint8_t>(kSamples)};
		if (g->mono) { // 0x89 [length][target 2 = both grips][samples]
			r[0] = 0x89;
			r[1] = static_cast<uint8_t>(kMonoSamples);
			r[2] = 2;
		}
		bool    signal = false;
		// The controller plays on its own clock and keeps what piles up: with an unbroken stream its delay grows
		// ~18-20 ms per 10 min (iafx). One period without a report every 25 000 (samples kept for the next one).
		if (continuous >= kDriftSkipEvery) {
			continuous = 0;
			drift_skips++;
			const timespec ts {static_cast<time_t>(next / 1'000'000'000ULL), static_cast<long>(next % 1'000'000'000ULL)};
			clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &ts, nullptr);
			continue;
		}
		{
			std::lock_guard lock(g->mutex);
			for (int i = 0; i < per; i++) {
				float l = 0.0f, rr = 0.0f, s = 0.0f;
				if (!g->left.empty()) {
					l  = g->left.front();
					rr = g->right.front();
					g->left.pop_front();
					g->right.pop_front();
				}
				if (!g->speaker.empty()) { // the pad speaker, on both grips
					s = g->speaker.front();
					g->speaker.pop_front();
				}
				if (g->mono) { // both grips play one stream: the haptics mixed to mono, plus the speaker
					const float m = std::clamp(0.5f * (l + rr) + s, -1.0f, 1.0f);
					signal |= std::fabs(m) > kSilent;
					r[3 + i] = MulawEncode(m);
					continue;
				}
				l  = std::clamp(l + s, -1.0f, 1.0f);
				rr = std::clamp(rr + s, -1.0f, 1.0f);
				signal |= std::fabs(l) > kSilent || std::fabs(rr) > kSilent;
				r[2 + i]            = MulawEncode(l);
				r[2 + kSamples + i] = MulawEncode(rr);
			}
		}
		const uint64_t now = NowNs();
		if (signal) {
			last_signal = now;
		}
		// Nothing on the wire after the tail: the controller's ~80 ms buffer drains and latency does not build up.
		if (last_signal != 0 && now - last_signal < kTailNs) {
			// PCM mode back on after an idle "off"; while playing re-sent every 3 s and after a failed write, since a
			// Steam client, a power cycle behind the dongle or a suspend can switch it off (RenHDrum 0.5.0).
			if (!mode_on || fails > 0 || now - last_on >= kModeRefreshNs) {
				Mode(fd, 2, g->format, g->mono);
				mode_on = true;
				last_on = now;
			}
			if (WriteReport(fd, r, sizeof(r))) {
				fails = 0;
				sent++;
				continuous++;
			} else if (++fails >= kMaxFailsInRow) {
				std::fprintf(stderr, "SteamGrip: controller %d: %d writes in a row failed (%s); rumble motors instead\n",
				             g->controller, fails, std::strerror(errno));
				g->failed = true;
				break;
			} else {
				dropped_writes++;
			}
		} else {
			continuous = 0;
			if (mode_on && IdleOff()) {
				Mode(fd, 1, g->format, g->mono);
				mode_on = false;
				mode_offs++;
			}
		}
		const uint64_t after = NowNs();
		if (next > after) {
			const timespec ts {static_cast<time_t>(next / 1'000'000'000ULL), static_cast<long>(next % 1'000'000'000ULL)};
			clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &ts, nullptr);
		} else if (after - next > 100'000'000ULL) {
			next = after; // stalled: resync instead of bursting
		}
	}
	Mode(fd, 1, g->format, g->mono);
	Mode(fd, 1, 0);
	::close(fd);
	{
		std::lock_guard lock(g->mutex);
		DumpClose(g);
	}
	std::fprintf(stderr, "SteamGrip: controller %d: stopped, %llu reports sent, %llu writes failed, %llu idle offs, %llu drift skips\n",
	             g->controller, static_cast<unsigned long long>(sent), static_cast<unsigned long long>(dropped_writes),
	             static_cast<unsigned long long>(mode_offs), static_cast<unsigned long long>(drift_skips));
}

// Whether `path` is a hidraw node of Steam Controller (2026) product `pid` with output report 0x88.
bool IsGripNode(const char* path, uint16_t pid) {
	if (path == nullptr || std::strncmp(path, "/dev/hidraw", 11) != 0) {
		return false;
	}
	for (const auto& n: GripNodes(pid)) {
		if (n.path == path) {
			return true;
		}
	}
	return false;
}

void StopLocked(std::unique_ptr<Grip>& g) { // caller holds g_mutex
	g->running = false;
	if (g->thread.joinable()) {
		g->thread.join();
	}
}

} // namespace

bool Claims(int controller) {
	if (!Enabled() || controller < 0) {
		return false;
	}
	std::lock_guard lock(g_mutex);
	if (auto it = g_grips.find(controller); it != g_grips.end()) {
		return !it->second->failed.load();
	}
	if (auto it = g_claims.find(controller); it != g_claims.end()) {
		return false; // asked before: not a Steam Controller (2026), or its grip sender stopped
	}
	const auto     id      = static_cast<SDL_JoystickID>(controller);
	const uint16_t vendor  = SDL_GetGamepadVendorForID(id);
	const uint16_t product = SDL_GetGamepadProductForID(id);
	const bool     triton  = vendor == kValve && (product == kTritonUsb || product == kTritonDongle);
	const char*    name    = SDL_GetGamepadNameForID(id);
	const char*    sdlpath = SDL_GetGamepadPathForID(id);
	std::fprintf(stderr, "SteamGrip: controller %d is %04X:%04X (%s, type %d, %s)%s\n", controller, vendor, product,
	             name != nullptr ? name : "?", static_cast<int>(SDL_GetGamepadTypeForID(id)), sdlpath != nullptr ? sdlpath : "no path",
	             triton ? ": a Steam Controller (2026), its grips take the haptics"
	                    : ": not a Steam Controller (2026) by USB or dongle, unchanged");
	g_claims[controller] = triton;
	if (!triton) {
		return false;
	}
	// Each Steam Controller has its own grip sender on its own node. A sender whose pad SDL no longer has (it was
	// unplugged or reconnected under a new id) or that holds this pad's node goes first.
	const std::string path = IsGripNode(sdlpath, product) ? std::string(sdlpath) : std::string();
	std::vector<std::string> taken;
	for (auto it = g_grips.begin(); it != g_grips.end();) {
		const bool gone = SDL_GetGamepadNameForID(static_cast<SDL_JoystickID>(it->first)) == nullptr;
		if (gone || (!path.empty() && it->second->path == path)) {
			StopLocked(it->second);
			it = g_grips.erase(it);
			continue;
		}
		if (!it->second->path.empty()) {
			taken.push_back(it->second->path);
		}
		++it;
	}
	auto g        = std::make_unique<Grip>();
	g->controller = controller;
	g->path       = path;
	g->pid        = product;
	g->mono       = product != kTritonUsb && PuckMono();
	g->rate       = product == kTritonUsb || g->mono ? 8000 : 4000;
	g->format     = product == kTritonUsb || g->mono ? 8 : 9;
	DumpOpen(g.get());
	g->running    = true;
	g->thread     = std::thread(SenderLoop, g.get(), std::move(taken));
	g_grips.emplace(controller, std::move(g));
	return true;
}

bool SpeakerEnabled() {
	return Enabled() && SpeakerOn();
}

uint64_t Queue(int controller, const float* stereo, uint32_t frames, uint32_t freq, bool speaker) {
	if (stereo == nullptr || frames == 0 || freq == 0) {
		return 0;
	}
	Grip* g = nullptr;
	{
		std::lock_guard lock(g_mutex);
		auto            it = g_grips.find(controller);
		if (it == g_grips.end() || it->second->failed.load()) {
			return 0;
		}
		g = it->second.get();
	}
	const float gain   = Gain();
	bool        signal = false;
	if (speaker) {
		// Mono (the mean of both channels), box-decimated to the grip rate like the haptics, scaled by both gains.
		// Its own last-signal time is not kept: Busy() (which holds the rumble back) stays about the haptics.
		const float     spk_gain = gain * SpeakerGain(g->pid);
		const bool      filter   = SpeakerFilter();
		std::lock_guard lock(g->mutex);
		if (!g->spk_logged) {
			g->spk_logged = true;
			std::fprintf(stderr, "SteamGrip: controller %d: the pad speaker port plays on the grips too (%u Hz in, "
			                     "speaker gain %.2f (%s) x grip gain %.2f, speech filter %s)\n", g->controller, freq,
			             static_cast<double>(SpeakerGain(g->pid)), g->pid == kTritonUsb ? "USB" : "puck",
			             static_cast<double>(gain), filter ? "on" : "off");
		}
		DumpChunk(g, true, stereo, frames, freq);
		if (filter && g->spk_filter.fs != freq) {
			g->spk_filter.Setup(freq, g->rate);
		}
		for (uint32_t f = 0; f < frames; f++) {
			double mono = 0.5 * (static_cast<double>(stereo[2 * f]) + stereo[2 * f + 1]);
			if (filter) {
				mono = g->spk_filter.Run(mono);
			}
			g->spk_acc += mono;
			g->spk_n++;
			g->spk_pos += g->rate;
			if (g->spk_pos >= freq) {
				g->spk_pos -= freq;
				const float s = static_cast<float>(g->spk_acc / g->spk_n) * spk_gain;
				g->speaker.push_back(std::isfinite(s) ? s : 0.0f);
				g->spk_acc = 0.0;
				g->spk_n   = 0;
			}
		}
		const size_t max = static_cast<size_t>(g->rate) * kMaxBufferedMs / 1000;
		while (g->speaker.size() > max) {
			g->speaker.pop_front();
		}
		return static_cast<uint64_t>(frames) * 1'000'000ULL / freq;
	}
	{
		std::lock_guard lock(g->mutex);
		DumpChunk(g, false, stereo, frames, freq);
		// Box decimation to the grip rate: the mean of the input frames behind each output sample.
		for (uint32_t f = 0; f < frames; f++) {
			g->acc[0] += stereo[2 * f];
			g->acc[1] += stereo[2 * f + 1];
			g->acc_n++;
			g->pos += g->rate;
			if (g->pos >= freq) {
				g->pos -= freq;
				const float l = static_cast<float>(g->acc[0] / g->acc_n) * gain;
				const float r = static_cast<float>(g->acc[1] / g->acc_n) * gain;
				g->left.push_back(std::isfinite(l) ? l : 0.0f);
				g->right.push_back(std::isfinite(r) ? r : 0.0f);
				signal |= std::fabs(l) > kSilent || std::fabs(r) > kSilent;
				g->acc[0] = g->acc[1] = 0.0;
				g->acc_n              = 0;
			}
		}
		const size_t max = static_cast<size_t>(g->rate) * kMaxBufferedMs / 1000;
		while (g->left.size() > max) {
			g->left.pop_front();
			g->right.pop_front();
		}
	}
	if (signal) {
		g->last_signal_ms.store(SDL_GetTicks(), std::memory_order_relaxed);
	}
	return static_cast<uint64_t>(frames) * 1'000'000ULL / freq;
}

bool Busy(int controller) {
	std::lock_guard lock(g_mutex);
	auto            it = g_grips.find(controller);
	if (it == g_grips.end() || it->second->failed.load()) {
		return false;
	}
	const uint64_t last = it->second->last_signal_ms.load(std::memory_order_relaxed);
	return last != 0 && SDL_GetTicks() - last < kBusyMs;
}

void Shutdown() {
	std::lock_guard lock(g_mutex);
	for (auto& [id, g]: g_grips) {
		StopLocked(g);
	}
	g_grips.clear();
	g_claims.clear();
}

} // namespace Libs::Controller::SteamGrip
