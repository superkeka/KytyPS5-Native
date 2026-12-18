// native_gpu_frame_replay [--baseline FILE [--accept]] [--limit PCT] RECORD...
//
// Runs a title's recorded buffers (nativeRecord.h) through what the CPU does with each before the GPU gets it: the
// scan, the note of what it writes, the layout of its plan and the forwarding. No GPU is used. What it costs is counted
// in user instructions, which do not depend on the machine's load, clock or heat; the time is only shown. What it hands
// on is counted too (its own dwords for the GPU, the points the tracker follows, the label writes, the waits): the
// submission and the tracker work through each of them.
//
// With a baseline (a file of earlier results) it fails when a phase or the whole costs more than PCT percent (3) over
// it; --accept writes the results there instead. A recording not in the baseline is added.

#include "graphics/native_gpu/nativePassthrough.h"
#include "graphics/native_gpu/nativePm4.h"
#include "graphics/native_gpu/nativeRecord.h"
#include "graphics/native_gpu/nativeSafeForms.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <set>
#include <span>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include <fcntl.h>
#include <linux/perf_event.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>

using namespace Libs::Graphics::NativeGpu;
namespace SF = Libs::Graphics::NativeGpu::SafeForms;

namespace {

[[noreturn]] void Die(const char* what, const std::string& arg = {}) {
	std::fprintf(stderr, "native_gpu_frame_replay: %s%s%s\n", what, arg.empty() ? "" : ": ", arg.c_str());
	std::exit(2);
}

// ---- Guest memory at its own addresses ----

constexpr uint64_t kChunk = 64u << 10u;
// The title's addresses lie below this; ours above.
constexpr uint64_t kGuestEnd = 0x500000000000ull;
std::set<uint64_t> g_chunks;
volatile uint32_t  g_unrecorded = 0; // chunks read that no recording holds (mapped as zeros)

bool MapChunk(uint64_t chunk) {
	return ::mmap(reinterpret_cast<void*>(chunk), kChunk, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE, -1, 0) !=
	       MAP_FAILED;
}

void OnFault(int sig, siginfo_t* info, void*) {
	const uint64_t at = reinterpret_cast<uint64_t>(info->si_addr) & ~(kChunk - 1);
	if (at != 0 && at < kGuestEnd && MapChunk(at)) {
		g_unrecorded = g_unrecorded + 1;
		return;
	}
	std::signal(sig, SIG_DFL);
}

void Place(uint64_t va, const void* bytes, uint64_t size) {
	for (uint64_t c = va & ~(kChunk - 1); c < va + size; c += kChunk) {
		if (g_chunks.insert(c).second && !MapChunk(c) && errno != EEXIST) {
			Die("cannot map the title's memory");
		}
	}
	std::memcpy(reinterpret_cast<void*>(va), bytes, size);
}

// ---- The recording ----

struct Buffer {
	RecordBuffer             b;
	std::vector<RecordRange> ranges; // as recorded: one kept for each part of the buffer may lie over another's
	std::vector<const void*> bytes;
	std::vector<RecordRange> cover; // what they hold together, ascending and apart
	std::span<const uint8_t> plans;
	std::vector<uint64_t>    known;
};

struct Recording {
	std::string          name;
	std::vector<uint8_t> file;
	std::vector<Buffer>  buffers;
	uint32_t             flips = 0;
};

Recording Load(const std::string& path) {
	Recording  r;
	std::FILE* f = std::fopen(path.c_str(), "rb");
	if (f == nullptr) {
		Die("cannot open", path);
	}
	struct stat st {};
	::fstat(::fileno(f), &st);
	r.file.resize(static_cast<size_t>(st.st_size));
	if (std::fread(r.file.data(), 1, r.file.size(), f) != r.file.size()) {
		Die("cannot read", path);
	}
	std::fclose(f);
	r.name = path.substr(path.find_last_of('/') + 1);
	r.name = r.name.substr(0, r.name.find('.'));
	size_t at   = sizeof(kRecordMagic);
	auto   take = [&](uint64_t bytes) -> const uint8_t* {
		const uint64_t whole = (bytes + 7u) & ~7ull;
		if (whole > r.file.size() - at) {
			Die("a recording cut short", path);
		}
		const uint8_t* p = r.file.data() + at;
		at += whole;
		return p;
	};
	if (r.file.size() < at || std::memcmp(r.file.data(), kRecordMagic, at) != 0) {
		Die("not a recording", path);
	}
	while (at < r.file.size()) {
		Buffer x;
		std::memcpy(&x.b, take(sizeof(x.b)), sizeof(x.b));
		x.ranges.resize(x.b.ranges);
		std::memcpy(x.ranges.data(), take(x.b.ranges * sizeof(RecordRange)), x.b.ranges * sizeof(RecordRange));
		for (const RecordRange& g: x.ranges) {
			x.bytes.push_back(take(g.bytes));
		}
		x.cover = x.ranges;
		std::sort(x.cover.begin(), x.cover.end(), [](const RecordRange& a, const RecordRange& b) { return a.va < b.va; });
		size_t n = 0;
		for (const RecordRange& g: x.cover) {
			if (n != 0 && g.va <= x.cover[n - 1].va + x.cover[n - 1].bytes) {
				x.cover[n - 1].bytes = std::max(x.cover[n - 1].bytes, g.va + g.bytes - x.cover[n - 1].va);
			} else {
				x.cover[n++] = g;
			}
		}
		x.cover.resize(n);
		x.plans = {take(x.b.plans), x.b.plans};
		x.known.resize(x.b.known);
		std::memcpy(x.known.data(), take(8ull * x.b.known), 8ull * x.b.known);
		r.flips += x.b.flips;
		r.buffers.push_back(std::move(x));
	}
	return r;
}

bool g_verbose = false; // --verbose: each refused buffer

// ---- What it costs ----

int g_counter = -1;

void OpenCounter() {
	perf_event_attr a {};
	a.type           = PERF_TYPE_HARDWARE;
	a.size           = sizeof(a);
	a.config         = PERF_COUNT_HW_INSTRUCTIONS;
	a.exclude_kernel = 1;
	a.exclude_hv     = 1;
	g_counter        = static_cast<int>(::syscall(SYS_perf_event_open, &a, 0, -1, -1, 0));
	if (g_counter < 0) {
		Die("no instruction counter (perf_event_paranoid above 2?)");
	}
}

enum Phase : uint32_t { kScan, kNote, kPassthrough, kForward, kAcbScan, kAcbPassthrough, kAcbForward, kPhases };
constexpr const char* kPhaseNames[] = {"scan", "note", "passthrough", "forward", "acb_scan", "acb_passthrough", "acb_forward"};

// What is handed on.
enum Out : uint32_t { kDwords, kPoints, kWrites, kWaits, kSegments, kOuts };
constexpr const char* kOutNames[] = {"out_dwords", "out_points", "out_writes", "out_waits", "out_segments"};

struct Cost {
	std::array<uint64_t, kPhases> instructions {};
	std::array<uint64_t, kOuts>   out {};
	std::array<double, kPhases>   ns {};
	uint64_t                      Instructions() const {
		uint64_t n = 0;
		for (const uint64_t v: instructions) {
			n += v;
		}
		return n;
	}
};

struct Clock {
	uint64_t                              instructions = 0;
	std::chrono::steady_clock::time_point t;
	static Clock Now() {
		Clock c;
		c.t = std::chrono::steady_clock::now();
		if (::read(g_counter, &c.instructions, 8) != 8) {
			Die("the instruction counter cannot be read");
		}
		return c;
	}
	// What the phase since the last call cost.
	void Lap(Cost* cost, Phase p) {
		const Clock now = Now();
		cost->instructions[p] += now.instructions - instructions;
		cost->ns[p] += std::chrono::duration<double, std::nano>(now.t - t).count();
		*this = Now();
	}
};

// ---- The session, set up as Shadow's is by default ----

class RecordedOracle final: public LabelOracle {
public:
	bool GpuWritable(uint64_t) override { return true; }
	Plan PlanWait(const WaitCond& w) override {
		if (m_at < m_plans.size()) {
			return static_cast<Plan>(m_plans[m_at++]);
		}
		if (g_verbose) {
			std::fprintf(stderr, "a wait for 0x%llx at 0x%llx after the %zu answered\n", static_cast<unsigned long long>(w.ref),
			             static_cast<unsigned long long>(w.addr), m_plans.size());
		}
		asked_more++;
		return Plan::Native;
	}
	[[nodiscard]] size_t Left() const { return m_plans.size() - m_at; }
	void Use(std::span<const uint8_t> plans) {
		m_plans = plans;
		m_at    = 0;
	}
	uint64_t asked_more = 0;

private:
	std::span<const uint8_t> m_plans;
	size_t                   m_at = 0;
};

constexpr uint64_t kScratch = 0x600000000000ull; // the session's own memory: only named in what it emits

struct Session {
	RecordedOracle                  oracle;
	Pm4Forwarder                   dcb, acb;
	SF::BufferScan                  scan;
	SF::BufferResult                acb_scan;
	PassthroughLayout                      passthrough;
	SF::GpuWrittenBytes             written;
	std::unordered_set<uint64_t>    gpu_words;
	std::vector<uint32_t>           stream;
	uint64_t                        refused = 0;
	uint64_t                        hash    = 0xcbf29ce484222325ull; // of what the forwarder made
	std::map<std::string, uint32_t> why;
	bool                            verbose = false;

	Session() {
		dcb.SeedPs5Defaults();
		dcb.SetExitGuard(kScratch, kScratch + 8, kScratch + 64);
		dcb.SetFlipsAtEop(true);
		dcb.SetWaitsVerbatim(true);
		dcb.SetCpShadowGatedLoads(true);
		dcb.SetCpShadowWaitOff(true, false);
		dcb.SetCpShadow(kScratch + 0x100000, CpShadowMode::Load);
		dcb.SetCpShadowPushPop(true, false);
		dcb.SetDirectSession(true);
		acb.SetComputeQueue(true);
		acb.SetComputeRing(true);
		acb.SetDirectForms({.acquire = false, .span_uconfig = false, .held_spans = false});
		for (Pm4Forwarder* t: {&dcb, &acb}) {
			const uint64_t tracker = kScratch + (t == &dcb ? 0x1000u : 0x1400u);
			t->SetNativeLabels(&oracle, tracker);
			t->SetFenceAddress(tracker + 12);
			t->SetNativeWaits(true);
			t->SetGdsAvailable(true);
			t->SetCompactRefs(true);
			t->SetCollectRefs(false);
		}
	}

	void Hash(std::span<const uint32_t> w) {
		for (const uint32_t v: w) {
			hash = (hash ^ v) * 0x100000001b3ull;
		}
	}
	void Refused(const Buffer& x, const std::string& reason) {
		refused++;
		why[reason.substr(0, reason.find(" at 0x"))]++;
		if (verbose) {
			std::fprintf(stderr, "ring %u frame %llu buffer 0x%llx +%u: %s\n", x.b.slot, static_cast<unsigned long long>(x.b.frame),
			             static_cast<unsigned long long>(x.b.va), x.b.dwords, reason.c_str());
		}
	}
	void Forwarded(const Buffer& x, const Pm4ForwardResult& r, Cost* cost) {
		if (!r.ok || r.direct_refused != DirectRefusal::None) {
			return Refused(x, r.direct_refused != DirectRefusal::None ? DirectRefusalName(r.direct_refused) : "the forwarder");
		}
		Hash(r.ib);
		cost->out[kDwords] += r.ib.size();
		cost->out[kSegments] += r.segments.size();
		for (const Pm4Segment& s: r.segments) {
			cost->out[kPoints] += s.points.size();
			cost->out[kWrites] += s.writes.size();
			cost->out[kWaits] += s.gpu_waits.size();
			for (const LabelWrite& w: s.writes) {
				if (w.gpu && w.span_dw <= 2u) {
					gpu_words.insert(w.addr & ~3ull);
					if (w.wide || w.span_dw == 2u) {
						gpu_words.insert((w.addr & ~3ull) + 4u);
					}
				}
			}
		}
	}
	void Run(const Buffer& x, Cost* cost);
};

std::string ScanWhy(const SF::BufferResult& r) {
	char at[48];
	if (r.plan.refuse == SF::Refuse::None) {
		return std::string("a cut not laid out: ") + SF::ItemName(r.plan.FirstLater(4));
	}
	std::snprintf(at, sizeof(at), " at 0x%llx", static_cast<unsigned long long>(r.plan.refuse_va));
	return std::string(SF::RefuseName(r.plan.refuse)) + (r.plan.refuse == SF::Refuse::Form ? std::string(" ") + SF::Info(r.plan.form).name : "") + at;
}

void Session::Run(const Buffer& x, Cost* cost) {
	const bool graphics = x.b.slot == 0;
	oracle.Use(x.plans);
	const uint64_t asked = oracle.asked_more;
	// The range of the last lookup is kept, as the session keeps its view.
	const RecordRange* last = nullptr;
	auto               find = [&](uint64_t va) -> const RecordRange* {
		if (last != nullptr && va >= last->va && va < last->va + last->bytes) {
			return last;
		}
		auto it = std::upper_bound(x.cover.begin(), x.cover.end(), va, [](uint64_t v, const RecordRange& r) { return v < r.va; });
		if (it == x.cover.begin() || va >= std::prev(it)->va + std::prev(it)->bytes) {
			return nullptr;
		}
		return last = &*std::prev(it);
	};
	PassthroughLayout::Guest guest;
	guest.read = [&](uint64_t va, void* dst, size_t bytes) -> size_t {
		const RecordRange* r = find(va);
		const size_t       n = r == nullptr ? 0 : std::min<uint64_t>(bytes, r->va + r->bytes - va);
		std::memcpy(dst, reinterpret_cast<const void*>(va), n);
		return n;
	};
	guest.gpu_mapped = [](uint64_t) { return true; };
	SF::Options opt;
	opt.plan = true;
	opt.read = guest.read;
	opt.view = [&](uint64_t va, uint64_t dwords) -> const uint32_t* {
		const RecordRange* r = find(va);
		return r != nullptr && 4ull * dwords <= r->va + r->bytes - va ? reinterpret_cast<const uint32_t*>(va) : nullptr;
	};
	// Labels the GPU wrote before the recording began.
	for (const uint64_t a: x.known) {
		gpu_words.insert(a & ~3ull);
	}
	static const std::bitset<1024> none, all = std::bitset<1024>().set();
	Clock                          clock = Clock::Now();
	const SF::BufferResult*        res   = nullptr;
	if (graphics) {
		opt.ring        = SF::Ring::Dcb;
		opt.slot_pushed = x.b.pushed != 0;
		opt.keep_ctx    = &PassthroughKeepContext();
		opt.keep_sh     = &PassthroughKeepSh();
		opt.stop_va     = x.b.stop;
		opt.gpu_wrote   = [&](uint64_t lo, uint64_t hi) { return written.First(lo, hi, x.b.finished); };
		written.DropFinished(x.b.finished);
		(void)scan.Begin(x.b.va, x.b.dwords, std::move(opt));
		res = &scan.Result();
		clock.Lap(cost, kScan);
		for (const SF::GpuWrite& w: res->gpu_writes) {
			written.Note(w.lo, w.hi, x.b.mark, x.b.frame, w.va);
		}
		clock.Lap(cost, kNote);
		if (!res->plan.Direct(4)) {
			return Refused(x, "the scan: " + ScanWhy(*res));
		}
	} else {
		opt.ring          = SF::Ring::Acb;
		opt.acb_plan      = true;
		opt.keep_ctx      = &none;
		opt.keep_sh       = &all;
		opt.gpu_elsewhere = [&](uint64_t addr) { return gpu_words.count(addr & ~3ull) != 0; };
		SF::ScanBuffer(x.b.va, x.b.dwords, opt, &acb_scan);
		res = &acb_scan;
		clock.Lap(cost, kAcbScan);
		if (!SF::AcbDirect(*res, 2) || res->plan.refuse != SF::Refuse::None) {
			return Refused(x, "the compute scan: " + ScanWhy(*res));
		}
	}
	if (const char* bad = passthrough.Lay(res->plan, x.b.stop, guest, &stream, !graphics); bad != nullptr) {
		return Refused(x, bad);
	}
	std::vector<DirectWrite> writes;
	writes.reserve(res->gpu_writes.size());
	for (const SF::GpuWrite& w: res->gpu_writes) {
		writes.push_back({w.lo, w.hi, w.va, w.block});
	}
	Pm4Forwarder& t = graphics ? dcb : acb;
	if (!graphics) {
		for (const DirectSpan& s: passthrough.spans) {
			uint32_t at = 0;
			if (const char* bad = AcbAsWrittenWhy({reinterpret_cast<const uint32_t*>(s.va), s.guest_dw}, &at); bad != nullptr) {
				return Refused(x, bad);
			}
		}
		for (const SF::GpuWrite& w: res->gpu_writes) {
			for (uint64_t a = w.lo & ~3ull; w.hi - w.lo <= 8u && a < w.hi; a += 4) {
				gpu_words.insert(a);
			}
		}
		t.SetRingIbSpans(true);
	}
	t.SetDirectSpans(std::move(passthrough.spans), std::move(writes), std::move(passthrough.waits), std::move(passthrough.regs));
	clock.Lap(cost, graphics ? kPassthrough : kAcbPassthrough);
	const Pm4ForwardResult r = t.Forward(stream);
	clock.Lap(cost, graphics ? kForward : kAcbForward);
	if (oracle.Left() != 0 || oracle.asked_more != asked) {
		if (verbose) {
			std::fprintf(stderr, "ring %u frame %llu buffer 0x%llx +%u: %zu answers, %zu left, parts %s\n", x.b.slot, static_cast<unsigned long long>(x.b.frame),
			             static_cast<unsigned long long>(x.b.va), x.b.dwords, x.plans.size(), oracle.Left(), x.cover.size() != x.ranges.size() ? "yes" : "?");
		}
	}
	Forwarded(x, r, cost);
}

struct Result {
	std::map<std::string, double> per_flip; // instructions by phase, "total" and the "worst" flip; kOutNames
	std::array<double, kPhases>   ms {};
	uint64_t                      hash = 0;
};

Result Measure(const Recording& r) {
	if (r.flips < 3) {
		Die("a recording of fewer than 3 flips", r.name);
	}
	Result                        out;
	std::array<double, kPhases>   best {};
	constexpr int                 kPasses = 3;
	for (int pass = 0; pass < kPasses; pass++) {
		Session  s;
		s.verbose     = pass == 0 && g_verbose;
		Cost     flip, sum;
		uint64_t worst = 0;
		uint32_t n     = 0; // flips in the sum
		bool     begun = false;
		for (const Buffer& x: r.buffers) {
			for (size_t i = x.ranges.size(); i-- != 0;) { // the first part's last: it stays where two hold the same bytes
				Place(x.ranges[i].va, x.bytes[i], x.ranges[i].bytes);
			}
			s.Run(x, &flip);
			if (x.b.flips == 0) {
				continue;
			}
			// The first frames find no storage to reuse, which a session has long had.
			if (std::exchange(begun, true)) {
				n += x.b.flips;
				for (uint32_t p = 0; p < kPhases; p++) {
					sum.instructions[p] += flip.instructions[p];
					sum.ns[p] += flip.ns[p];
				}
				for (uint32_t o = 0; o < kOuts; o++) {
					sum.out[o] += flip.out[o];
				}
				worst = std::max(worst, flip.Instructions() / x.b.flips);
			}
			flip = {};
		}
		if (n == 0) {
			Die("a recording of one frame", r.name);
		}
		for (uint32_t p = 0; p < kPhases; p++) {
			best[p] = pass == 0 ? sum.ns[p] : std::min(best[p], sum.ns[p]);
		}
		if (pass + 1 < kPasses) {
			continue;
		}
		for (uint32_t p = 0; p < kPhases; p++) {
			out.per_flip[kPhaseNames[p]] = static_cast<double>(sum.instructions[p]) / n;
			out.ms[p]                    = best[p] / n * 1e-6;
		}
		for (uint32_t o = 0; o < kOuts; o++) {
			out.per_flip[kOutNames[o]] = static_cast<double>(sum.out[o]) / n;
		}
		out.per_flip["total"] = static_cast<double>(sum.Instructions()) / n;
		out.per_flip["worst"] = static_cast<double>(worst);
		out.hash              = s.hash;
		for (const auto& [why, count]: s.why) {
			std::fprintf(stderr, "%s: %u buffers refused: %s\n", r.name.c_str(), count, why.c_str());
		}
		if (s.oracle.asked_more != 0 || g_unrecorded != 0) {
			std::fprintf(stderr, "%s: %llu waits the recording has no answer for, %u chunks of memory it does not hold\n", r.name.c_str(),
			             static_cast<unsigned long long>(s.oracle.asked_more), static_cast<unsigned>(g_unrecorded));
		}
		if (s.refused != 0) {
			Die("a buffer that ran when it was recorded does not now", r.name);
		}
	}
	return out;
}

} // namespace

int main(int argc, char** argv) {
	std::string              baseline;
	bool                     accept = false;
	double                   limit  = 3.0;
	std::vector<std::string> paths;
	for (int i = 1; i < argc; i++) {
		const std::string a = argv[i];
		if (a == "--baseline" && i + 1 < argc) {
			baseline = argv[++i];
		} else if (a == "--limit" && i + 1 < argc) {
			limit = std::atof(argv[++i]);
		} else if (a == "--accept") {
			accept = true;
		} else if (a == "--verbose") {
			g_verbose = true;
		} else {
			paths.push_back(a);
		}
	}
	if (paths.empty() || (accept && baseline.empty())) {
		Die("[--baseline FILE [--accept]] [--limit PCT] RECORD...");
	}
	OpenCounter();
	struct sigaction sa {};
	sa.sa_sigaction = OnFault;
	sa.sa_flags     = SA_SIGINFO;
	::sigaction(SIGSEGV, &sa, nullptr);

	std::map<std::pair<std::string, std::string>, double> base;
	if (std::FILE* f = baseline.empty() ? nullptr : std::fopen(baseline.c_str(), "r"); f != nullptr) {
		char   name[128], phase[64];
		double v = 0;
		while (std::fscanf(f, "%127s %63s %lf", name, phase, &v) == 3) {
			base[{name, phase}] = v;
		}
		std::fclose(f);
	}
	// Below so much a flip a difference is nothing: instructions (some 5 us), and what is handed on.
	constexpr double kFloor = 20000.0, kOutFloor = 16.0;
	bool             worse = false, write = accept;
	for (const std::string& path: paths) {
		const Recording r   = Load(path);
		const Result    res = Measure(r);
		double          ms  = 0;
		std::printf("%-12s %3u flips, %5.1f buffers each; thousand instructions per flip:", r.name.c_str(), r.flips,
		            static_cast<double>(r.buffers.size()) / r.flips);
		for (uint32_t p = 0; p < kPhases; p++) {
			std::printf(" %s %.0f", kPhaseNames[p], res.per_flip.at(kPhaseNames[p]) / 1e3);
			ms += res.ms[p];
		}
		std::printf("; total %.0f, worst flip %.0f; %.2f ms; hands on %.0f dwords, %.0f points, %.0f label writes, %.0f waits in %.0f segments; output %016llx\n", res.per_flip.at("total") / 1e3, res.per_flip.at("worst") / 1e3, ms,
		            res.per_flip.at("out_dwords"), res.per_flip.at("out_points"), res.per_flip.at("out_writes"), res.per_flip.at("out_waits"),
		            res.per_flip.at("out_segments"),
		            static_cast<unsigned long long>(res.hash));
		for (const auto& [phase, now]: res.per_flip) {
			const auto it = base.find({r.name, phase});
			if (it == base.end() || accept) {
				base[{r.name, phase}] = now;
				write                 = write || !baseline.empty();
				continue;
			}
			const bool   out   = phase.rfind("out_", 0) == 0;
			const double diff  = now - it->second;
			const double pct   = it->second > 0 ? diff / it->second * 100.0 : 100.0;
			const double unit  = out ? 1.0 : 1e3;
			if (std::abs(diff) > (out ? kOutFloor : kFloor) && std::abs(pct) > limit) {
				worse = worse || diff > 0;
				std::printf("%-12s %s: %s %.0f -> %.0f%s per flip (%+.1f%%)\n", r.name.c_str(), diff > 0 ? "COSTS MORE" : "cheaper", phase.c_str(),
				            it->second / unit, now / unit, out ? "" : " thousand instructions", pct);
			}
		}
		// The next recording is another title's: none of this one's memory stays.
		for (const uint64_t c: g_chunks) {
			::munmap(reinterpret_cast<void*>(c), kChunk);
		}
		g_chunks.clear();
		g_unrecorded = 0;
	}
	if (write) {
		std::FILE* f = std::fopen(baseline.c_str(), "w");
		if (f == nullptr) {
			Die("cannot write", baseline);
		}
		for (const auto& [key, v]: base) {
			std::fprintf(f, "%s %s %.1f\n", key.first.c_str(), key.second.c_str(), v);
		}
		std::fclose(f);
	}
	return worse ? 1 : 0;
}
