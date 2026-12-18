#include "graphics/native_gpu/nativeRecord.h"

#include <algorithm>
#include <cerrno>
#include <cstring>

namespace Libs::Graphics::NativeGpu {

BufferRecorder& BufferRecorder::Instance() {
	static BufferRecorder r;
	return r;
}

void BufferRecorder::Start(uint32_t flips, std::string path) {
	if (On() || flips == 0) {
		return;
	}
	m_file = std::fopen(path.c_str(), "wb");
	if (m_file == nullptr) {
		std::fprintf(stderr, "native record: cannot write %s: %s\n", path.c_str(), std::strerror(errno));
		return;
	}
	std::fwrite(kRecordMagic, sizeof(kRecordMagic), 1, m_file);
	m_path    = std::move(path);
	m_buffers = 0;
	m_written = 0;
	m_shown.store(0, std::memory_order_relaxed);
	m_left.store(flips, std::memory_order_release);
}

void BufferRecorder::Begin() {
	Open& o = *m_now;
	o.ranges.clear();
	o.kept.clear();
	o.bytes.clear();
	o.plans.clear();
	o.known.clear();
}

void BufferRecorder::Planned(const SafeForms::Plan& plan, const Read& read) {
	Open& o = *m_now;
	for (const auto* waits: {&plan.waits, &plan.segment_waits}) {
		for (const SafeForms::PlanWait& w: *waits) {
			Touch(w.addr & ~7ull, 8);
		}
	}
	for (const SafeForms::PlanItem& i: plan.items) {
		Touch(i.va, 4ull * std::max(i.dw, i.packet_dw));
	}
	// Joined where they meet, so that each byte is kept once.
	std::sort(o.ranges.begin(), o.ranges.end());
	for (size_t i = 0; i < o.ranges.size();) {
		const uint64_t lo = o.ranges[i].first;
		uint64_t       hi = lo + o.ranges[i].second;
		for (i++; i < o.ranges.size() && o.ranges[i].first <= hi; i++) {
			hi = std::max(hi, o.ranges[i].first + o.ranges[i].second);
		}
		const size_t at = o.bytes.size();
		o.bytes.resize(at + (hi - lo + 7u) / 8u);
		const uint64_t got = read(lo, o.bytes.data() + at, hi - lo);
		o.bytes.resize(at + (got + 7u) / 8u);
		o.kept.push_back({lo, got});
	}
	o.ranges.clear();
}

void BufferRecorder::Done(const RecordBuffer& b) {
	if (m_file == nullptr) { // the recording ended while this one was open
		return Begin();
	}
	Open&        o   = *m_now;
	RecordBuffer out = b;
	out.flips        = m_shown.exchange(0, std::memory_order_relaxed);
	out.ranges       = static_cast<uint32_t>(o.kept.size());
	out.plans        = static_cast<uint32_t>(o.plans.size());
	out.known        = static_cast<uint32_t>(o.known.size());
	o.plans.resize((o.plans.size() + 7u) & ~size_t {7});
	std::fwrite(&out, sizeof(out), 1, m_file);
	std::fwrite(o.kept.data(), sizeof(RecordRange), o.kept.size(), m_file);
	std::fwrite(o.bytes.data(), 8, o.bytes.size(), m_file);
	std::fwrite(o.plans.data(), 1, o.plans.size(), m_file);
	std::fwrite(o.known.data(), 8, o.known.size(), m_file);
	m_buffers++;
	m_written += 8ull * o.bytes.size();
	const uint32_t left = m_left.load(std::memory_order_relaxed);
	const uint32_t now  = m_written < kRecordMaxBytes ? left - std::min(left, out.flips) : 0u;
	Begin();
	if (now == 0) {
		const bool bad = std::ferror(m_file) != 0;
		std::fclose(m_file);
		m_file = nullptr;
		std::fprintf(stderr, "native record: %s %s, %u buffers\n", m_path.c_str(), bad ? "NOT WHOLE (write error)" : "done", m_buffers);
	}
	m_left.store(now, std::memory_order_release);
}

} // namespace Libs::Graphics::NativeGpu
