#include "libs/acm.h"

#include "common/assert.h"
#include "common/deviceThread.h"
#include "common/threads.h"
#include "libs/errno.h"
#include "libs/libs.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <mutex>
#include <pthread.h>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#endif

namespace Libs::Audio {

namespace Acm {

LIB_NAME("Acm", "Acm");

struct AcmBatchInfo {
	void*  buffer;
	size_t offset;
	size_t buffer_size;
};

struct AcmBatchError {
	uint32_t reserved[8];
};

static std::atomic_uint32_t g_acm_next_context {1};
static std::atomic_uint32_t g_acm_next_batch {1};

static void acm_advance_batch(AcmBatchInfo* info, size_t bytes) {
	if (info == nullptr || info->buffer == nullptr || info->buffer_size == 0) {
		return;
	}

	info->offset = std::min(info->buffer_size, info->offset + bytes);
}

// ---- Convolution reverb ------------------------------------------------------------------------------------------
// The structures are libSceAcm's. That library only encodes jobs for the console's audio DSP; what the DSP computes is not documented. Here a job runs when its batch starts, on that thread:
//   sceAcm_FFT (real, forward)       keeps each block's samples in the output slot (the slots are read back by this
//                                    library alone, so their content is ours to choose; a block fits every format);
//   sceAcm_ConvReverb_SharedInput    puts the new input block in the history ring at the block the real library
//                                    moves to, and writes to each output the last `blockSize` samples of the
//                                    uniformly partitioned convolution of the history with the filter's blocks.
// A title sends the sound of phone calls and of boomboxes through it; with the jobs as no-ops both are silent.
struct AcmReverbBuffer {
	void*       samples;
	const void* block_metadata;
};
struct AcmReverbInput {
	uint32_t                      block_size;
	uint32_t                      block_count;
	uint32_t                      channel_count;
	uint32_t                      sample_format; // 0: 8 bytes a sample in a slot, 1: 4
	uint32_t                      current_block;
	uint32_t                      available_blocks;
	const AcmReverbBuffer* const* history;
	const void* const*            input_channels;
};
struct AcmReverbFilter {
	uint32_t                      block_size;
	uint32_t                      block_count;
	uint32_t                      channel_count;
	uint32_t                      sample_format;
	const void*                   block_metadata;
	const AcmReverbBuffer* const* channels;
};
// Two pointer arrays, in this order. A title points them 1024 bytes apart into
// one 2048-byte buffer a channel and plays the second: with a test tone in each, only the one behind the second was
// heard. The DSP presumably leaves its whole inverse transform there, the finished block in the upper half.
struct AcmReverbOutput {
	uint32_t     block_size;
	uint32_t     channel_count;
	void* const* transform;
	void* const* samples; // what the title plays
};

static bool acm_pointer(const void* p) {
	const auto v = reinterpret_cast<uintptr_t>(p);
	return v >= 0x10000 && v < 0x800000000000ull && (v & 3u) == 0;
}

// Radix-2 complex FFT, in place, for the sizes the library takes (twice a block: 256 to 2048).
struct AcmFftPlan {
	uint32_t                                  n = 0;
	std::vector<std::pair<uint32_t, uint32_t>> swaps;
	// Contiguous per-stage twiddles at offset `half` for half = 1, 2, 4, ..., n/2 (size n).
	std::vector<float> stage_cos, stage_sin, stage_neg_sin;
	explicit AcmFftPlan(uint32_t size): n(size), stage_cos(size, 0.0f), stage_sin(size, 0.0f), stage_neg_sin(size, 0.0f) {
		uint32_t bits = 0;
		while ((1u << bits) < n) {
			bits++;
		}
		swaps.reserve(n / 2);
		for (uint32_t i = 0; i < n; i++) {
			uint32_t r = 0;
			for (uint32_t b = 0; b < bits; b++) {
				r |= ((i >> b) & 1u) << (bits - 1 - b);
			}
			if (r > i) {
				swaps.emplace_back(i, r);
			}
		}
		for (uint32_t len = 2; len <= n; len <<= 1) {
			const uint32_t half = len / 2;
			for (uint32_t k = 0; k < half; k++) {
				const double a            = -2.0 * 3.14159265358979323846 * k / len;
				const float  c            = static_cast<float>(std::cos(a));
				const float  s            = static_cast<float>(std::sin(a));
				stage_cos[half + k]       = c;
				stage_sin[half + k]       = s;
				stage_neg_sin[half + k]   = -s;
			}
		}
	}
	void Run(float* __restrict re, float* __restrict im, bool inverse) const {
		for (const auto& [i, j]: swaps) {
			std::swap(re[i], re[j]);
			std::swap(im[i], im[j]);
		}
		// Stage len = 2 (half = 1, twiddle = (1, 0)): pure add/sub.
		for (uint32_t a = 0; a < n; a += 2) {
			const float ar = re[a], ai = im[a];
			const float br = re[a + 1], bi = im[a + 1];
			re[a]     = ar + br;
			im[a]     = ai + bi;
			re[a + 1] = ar - br;
			im[a + 1] = ai - bi;
		}
		// Stage len = 4 (half = 2, k=0 -> (1, 0), k=1 -> (0, inverse ? +1 : -1)): no multiplies.
		if (n >= 4) {
			if (!inverse) {
				for (uint32_t a = 0; a < n; a += 4) {
					const float ar0 = re[a], ai0 = im[a], br0 = re[a + 2], bi0 = im[a + 2];
					re[a]     = ar0 + br0;
					im[a]     = ai0 + bi0;
					re[a + 2] = ar0 - br0;
					im[a + 2] = ai0 - bi0;
					const float ar1 = re[a + 1], ai1 = im[a + 1], tr1 = im[a + 3], ti1 = -re[a + 3];
					re[a + 1] = ar1 + tr1;
					im[a + 1] = ai1 + ti1;
					re[a + 3] = ar1 - tr1;
					im[a + 3] = ai1 - ti1;
				}
			} else {
				for (uint32_t a = 0; a < n; a += 4) {
					const float ar0 = re[a], ai0 = im[a], br0 = re[a + 2], bi0 = im[a + 2];
					re[a]     = ar0 + br0;
					im[a]     = ai0 + bi0;
					re[a + 2] = ar0 - br0;
					im[a + 2] = ai0 - bi0;
					const float ar1 = re[a + 1], ai1 = im[a + 1], tr1 = -im[a + 3], ti1 = re[a + 3];
					re[a + 1] = ar1 + tr1;
					im[a + 1] = ai1 + ti1;
					re[a + 3] = ar1 - tr1;
					im[a + 3] = ai1 - ti1;
				}
			}
		}
		const float* const sin_base = inverse ? stage_neg_sin.data() : stage_sin.data();
		const float* const cos_base = stage_cos.data();
#if defined(__AVX2__) && defined(__FMA__)
		// Stage len = 8 (half = 4): 128-bit SSE+FMA.
		if (n >= 8) {
			const __m128 vc = _mm_loadu_ps(cos_base + 4);
			const __m128 vs = _mm_loadu_ps(sin_base + 4);
			for (uint32_t start = 0; start < n; start += 8) {
				const __m128 vra = _mm_loadu_ps(re + start);
				const __m128 via = _mm_loadu_ps(im + start);
				const __m128 vrb = _mm_loadu_ps(re + start + 4);
				const __m128 vib = _mm_loadu_ps(im + start + 4);
				const __m128 vtr = _mm_fmsub_ps(vrb, vc, _mm_mul_ps(vib, vs));
				const __m128 vti = _mm_fmadd_ps(vrb, vs, _mm_mul_ps(vib, vc));
				_mm_storeu_ps(re + start, _mm_add_ps(vra, vtr));
				_mm_storeu_ps(im + start, _mm_add_ps(via, vti));
				_mm_storeu_ps(re + start + 4, _mm_sub_ps(vra, vtr));
				_mm_storeu_ps(im + start + 4, _mm_sub_ps(via, vti));
			}
		}
		// Stages len >= 16 (half >= 8): 256-bit AVX2+FMA.
		for (uint32_t len = 16; len <= n; len <<= 1) {
			const uint32_t     half = len / 2;
			const float* const tw_c = cos_base + half;
			const float* const tw_s = sin_base + half;
			for (uint32_t start = 0; start < n; start += len) {
				float* const ra = re + start;
				float* const ia = im + start;
				float* const rb = ra + half;
				float* const ib = ia + half;
				for (uint32_t k = 0; k < half; k += 8) {
					const __m256 vc  = _mm256_loadu_ps(tw_c + k);
					const __m256 vs  = _mm256_loadu_ps(tw_s + k);
					const __m256 vra = _mm256_loadu_ps(ra + k);
					const __m256 via = _mm256_loadu_ps(ia + k);
					const __m256 vrb = _mm256_loadu_ps(rb + k);
					const __m256 vib = _mm256_loadu_ps(ib + k);
					const __m256 vtr = _mm256_fmsub_ps(vrb, vc, _mm256_mul_ps(vib, vs));
					const __m256 vti = _mm256_fmadd_ps(vrb, vs, _mm256_mul_ps(vib, vc));
					_mm256_storeu_ps(ra + k, _mm256_add_ps(vra, vtr));
					_mm256_storeu_ps(ia + k, _mm256_add_ps(via, vti));
					_mm256_storeu_ps(rb + k, _mm256_sub_ps(vra, vtr));
					_mm256_storeu_ps(ib + k, _mm256_sub_ps(via, vti));
				}
			}
		}
#else
		for (uint32_t len = 8; len <= n; len <<= 1) {
			const uint32_t     half = len / 2;
			const float* const tw_c = cos_base + half;
			const float* const tw_s = sin_base + half;
			for (uint32_t start = 0; start < n; start += len) {
				for (uint32_t k = 0; k < half; k++) {
					const float    c = tw_c[k], s = tw_s[k];
					const uint32_t a = start + k, b = a + half;
					const float    tr = re[b] * c - im[b] * s, ti = re[b] * s + im[b] * c;
					re[b] = re[a] - tr;
					im[b] = im[a] - ti;
					re[a] += tr;
					im[a] += ti;
				}
			}
		}
#endif
	}
};
static const AcmFftPlan* acm_plan(uint32_t n) { // (under g_acm_conv_mutex)
	static std::unordered_map<uint32_t, AcmFftPlan> plans;
	if (n != 256 && n != 512 && n != 1024 && n != 2048) {
		return nullptr;
	}
	auto it = plans.find(n);
	if (it == plans.end()) {
		it = plans.emplace(n, AcmFftPlan(n)).first;
	}
	return &it->second;
}

// The spectra of a ring of blocks (a history, or a filter's blocks): bins 0..blockSize of the 2 x blockSize transform.
// Each row is padded to a multiple of 8 floats (block_size + 8) for aligned/fast SIMD loads.
struct AcmSpectra {
	uint32_t              block_size = 0, block_count = 0, stride = 0;
	uint64_t              validated_job = 0;
	uint32_t              validated_len = 0;
	uint64_t              last_job      = 0;
	std::vector<float>    re, im;
	std::vector<uint64_t> tag;   // filters: what the block held when its spectrum was made
	std::vector<uint8_t>  state; // 0 not made, 1 made, 2 made and all zero
	void Shape(uint32_t size, uint32_t count) {
		if (size == block_size && count == block_count) {
			return;
		}
		block_size    = size;
		block_count   = count;
		stride        = (size + 8u) & ~7u; // size is 128..1024 -> size + 8 (holds bins 0..size)
		validated_job = 0;
		validated_len = 0;
		re.assign(static_cast<size_t>(count) * stride, 0.0f);
		im.assign(static_cast<size_t>(count) * stride, 0.0f);
		tag.assign(count, 0);
		state.assign(count, 0);
	}
};
static std::mutex                                g_acm_conv_mutex;
static std::unordered_map<uintptr_t, AcmSpectra> g_acm_histories, g_acm_filters;
static uint64_t g_acm_conv_jobs = 0, g_acm_conv_ns = 0, g_acm_conv_max_ns = 0, g_acm_conv_blocks = 0, g_acm_conv_loud = 0;
static int64_t  g_acm_conv_report_ms = 0;

// Cap cached FFT spectra so streamed reverb IRs/histories over multi-hour runs cannot leak host RAM.
static void acm_evict_old_spectra(std::unordered_map<uintptr_t, AcmSpectra>& cache, size_t max_entries = 256) {
	if (cache.size() <= max_entries) {
		return;
	}
	std::vector<std::pair<uint64_t, uintptr_t>> entries;
	entries.reserve(cache.size());
	for (const auto& [addr, spec]: cache) {
		entries.emplace_back(spec.last_job, addr);
	}
	const size_t evict_count = entries.size() / 2;
	std::nth_element(entries.begin(), entries.begin() + static_cast<std::ptrdiff_t>(evict_count), entries.end());
	for (size_t i = 0; i < evict_count; ++i) {
		cache.erase(entries[i].second);
	}
}

// A filter block's fingerprint: 24 of its words (12 u64 pairs) + tail, hashed across 4 parallel
// lanes to hide IMUL latency. Enough to see a block the title filled later.
static uint64_t acm_block_tag(const float* block, uint32_t block_size) {
	const uint32_t stride = block_size / 12u; // >= 10 since block_size >= 128
	uint64_t       h0     = 0x9e3779b97f4a7c15ull ^ block_size;
	uint64_t       h1     = 0xbf58476d1ce4e5b9ull ^ block_size;
	uint64_t       h2     = 0x94d049bb133111ebull ^ block_size;
	uint64_t       h3     = 0x517cc1b727220a95ull ^ block_size;
	auto           load64 = [block](uint32_t idx) {
        uint64_t w = 0;
        std::memcpy(&w, block + idx, sizeof(w));
        return w;
    };
	for (uint32_t g = 0; g < 3u; g++) {
		const uint32_t base = g * 4u * stride;
		h0                  = (h0 ^ load64(base + 0u * stride)) * 0x100000001b3ull;
		h1                  = (h1 ^ load64(base + 1u * stride)) * 0x100000001b3ull;
		h2                  = (h2 ^ load64(base + 2u * stride)) * 0x100000001b3ull;
		h3                  = (h3 ^ load64(base + 3u * stride)) * 0x100000001b3ull;
	}
	const uint64_t tail = load64(block_size - 2u);
	const uint64_t h    = (h0 ^ (h1 << 1u) ^ (h2 >> 1u) ^ (h3 << 3u) ^ tail) * 0x100000001b3ull;
	return (h ^ (h >> 33u)) | 1u;
}

// The spectrum of [first | second] (each blockSize samples; null: zeros) into slot `index` of `spectra`.
static void acm_block_spectrum(AcmSpectra* spectra, uint32_t index, const float* first, const float* second, const AcmFftPlan& plan,
                               std::vector<float>* work_re, std::vector<float>* work_im) {
	const uint32_t b = spectra->block_size, n = 2 * b, stride = spectra->stride;
	work_re->resize(n);
	work_im->resize(n);
	float* const wre  = work_re->data();
	float* const wim  = work_im->data();
	bool         loud = false;
	if (first != nullptr) {
		for (uint32_t i = 0; i < b; i++) {
			const float x = first[i];
			const float v = std::isfinite(x) ? x : 0.0f;
			wre[i]        = v;
			loud          = loud || v != 0.0f;
		}
	} else {
		std::memset(wre, 0, static_cast<size_t>(b) * sizeof(float));
	}
	if (second != nullptr) {
		for (uint32_t i = 0; i < b; i++) {
			const float y = second[i];
			const float v = std::isfinite(y) ? y : 0.0f;
			wre[b + i]    = v;
			loud          = loud || v != 0.0f;
		}
	} else {
		std::memset(wre + b, 0, static_cast<size_t>(b) * sizeof(float));
	}
	float* const re = spectra->re.data() + static_cast<size_t>(index) * stride;
	float* const im = spectra->im.data() + static_cast<size_t>(index) * stride;
	if (!loud) {
		std::memset(re, 0, (b + 1) * sizeof(float));
		std::memset(im, 0, (b + 1) * sizeof(float));
		spectra->state[index] = 2;
		return;
	}
	std::memset(wim, 0, static_cast<size_t>(n) * sizeof(float));
	plan.Run(wre, wim, false);
	std::memcpy(re, wre, (b + 1) * sizeof(float));
	std::memcpy(im, wim, (b + 1) * sizeof(float));
	spectra->state[index] = 1;
}

// sceAcm_FFT, real and forward: each input block's samples are kept in its output slot (see above).
static void acm_fft_execute(int size, int count, int input_format, const void* const input[], int output_format, void* const output[],
                            uint32_t flags) {
	if ((flags & 1u) == 0 || input_format != 0 || count <= 0 || input == nullptr || output == nullptr ||
	    (size != 256 && size != 512 && size != 1024 && size != 2048)) {
		return;
	}
	(void)output_format; // (a slot is size x 2 or size x 4 bytes: size / 2 samples fit both)
	for (int i = 0; i < count; i++) {
		if (acm_pointer(input[i]) && acm_pointer(output[i])) {
			std::memmove(output[i], input[i], static_cast<size_t>(size / 2) * sizeof(float));
		}
	}
}

// A recorded job. The console's DSP runs it once its batch is started, so a title may fill the input or clear the
// output between the two calls, and may reuse or clear the descriptors themselves: the ring moves and the descriptors
// (sizes, channel counts, the buffers they point at) are read when the job is recorded, as the library does; the
// samples when a batch starts. The batch runs on the ACM thread, so nothing of the title's but the samples is read
// there.
struct AcmConvFilterJob {
	uint32_t             block_count = 0, channel_count = 0, format = 0; // channel_count 0: the pair is left out
	const unsigned char* taps[16] {};                                    // nullptr: the channel is left out
};
struct AcmConvOutputJob {
	uint32_t channel_count = 0;
	float*   samples[16] {}; // nullptr: the channel is left out
};
struct AcmConvJob {
	uint32_t         b = 0, blocks = 0, channels = 0, format = 0, current = 0, available = 0, count = 0; // b 0: left out
	unsigned char*   history[16] {}; // each input channel's ring (nullptr: the channel is left out)
	const float*     fresh[16] {};
	AcmConvFilterJob filter[16];
	AcmConvOutputJob output[16];
	float            gain[16] {};
};
static std::mutex               g_acm_pending_mutex;
static std::vector<AcmConvJob>  g_acm_pending;

// Started batches run on a thread of their own, the way the console's audio DSP runs them beside the title: a start
// hands the jobs recorded so far over in order, AcmBatchWait returns once that batch is done. The title's audio thread
// no longer computes the reverb itself (a quarter of it in a streaming open-world title). KYTY_ACM_ASYNC=0 runs a
// batch's jobs on the thread that starts it, as before.
static bool acm_async() {
	static const bool on = [] {
		const char* v = std::getenv("KYTY_ACM_ASYNC");
		return v == nullptr || v[0] != '0';
	}();
	return on;
}
struct AcmBatchWork {
	AcmBatchId              id = 0;
	std::vector<AcmConvJob> jobs;
	std::chrono::steady_clock::time_point started;
};
// The ACM thread's state. Never destroyed: the thread waits on it for good, and a condition variable destroyed at exit
// while a thread waits on it blocks the exit.
struct AcmWorkState {
	std::mutex               mutex;
	std::condition_variable  work_cv;
	std::condition_variable  done_cv;
	std::deque<AcmBatchWork> work;
	AcmBatchId               done = 0; // every batch up to this one has run
	std::unordered_map<AcmBatchId, std::chrono::steady_clock::time_point> started; // KYTY_ACM_STATS
	uint64_t waits = 0, wait_ns = 0, wait_max_ns = 0, gap_ns = 0;
};
static AcmWorkState& acm_work() {
	static auto* state = new AcmWorkState;
	return *state;
}


static void acm_conv_run(const AcmConvJob& job) {
	const uint32_t count = job.count;
	const uint32_t b = job.b, blocks = job.blocks, channels = job.channels;
	if (b == 0) {
		return;
	}
	const auto started = std::chrono::steady_clock::now();
	// The ring moves as in the library: one block down, wrapping to the last; the count of blocks held grows to the ring's.
	const uint32_t current = job.current, available = std::min(job.available, blocks);
	if (current >= blocks || available == 0) {
		return;
	}
	const size_t slot_bytes  = static_cast<size_t>(b) * (job.format == 0 ? 8 : 4);

	std::lock_guard    lock(g_acm_conv_mutex);
	const AcmFftPlan*  plan = acm_plan(2 * b);
	if (plan == nullptr) {
		return;
	}
	static std::vector<float>                    work_re, work_im, sum_re, sum_im;
	static std::vector<std::pair<size_t, size_t>> active_offsets;
	const uint64_t                               job_seq     = g_acm_conv_jobs + 1u;
	uint64_t                                     used_blocks = 0;
	bool                                         any_loud    = false;

	for (uint32_t channel = 0; channel < channels; channel++) {
		unsigned char* ring  = job.history[channel];
		const float*   fresh = job.fresh[channel];
		if (ring == nullptr || fresh == nullptr) {
			continue;
		}
		auto  slot = [&](uint32_t age) { return reinterpret_cast<float*>(ring + static_cast<size_t>((current + age) % blocks) * slot_bytes); };
		std::memmove(slot(0), fresh, static_cast<size_t>(b) * sizeof(float));

		AcmSpectra& past = g_acm_histories[reinterpret_cast<uintptr_t>(ring)];
		past.Shape(b, blocks);
		past.last_job = job_seq;
		// The newest block's spectrum, over [the block before it | it]. Older ones were made when they were the newest;
		// one this table never saw (the table is younger than the ring) is made from the ring now.
		acm_block_spectrum(&past, current % blocks, available > 1 ? slot(1) : nullptr, slot(0), *plan, &work_re, &work_im);

		for (uint32_t o = 0; o < count; o++) {
			const AcmConvFilterJob& filter          = job.filter[o];
			const AcmConvOutputJob& output          = job.output[o];
			const uint32_t          filter_channels = filter.channel_count;
			if (filter_channels == 0 || (filter_channels != channels && channels != 1 && filter_channels != 1)) {
				continue;
			}
			const uint32_t first  = filter_channels == channels ? channel : 0;
			const uint32_t last   = filter_channels == channels ? channel + 1 : channels == 1 ? filter_channels : 1;
			const uint32_t length = std::min(available, filter.block_count);
			const float    scale  = job.gain[o] / static_cast<float>(2 * b);
			for (uint32_t fc = first; fc < last; fc++) {
				const uint32_t       oc       = channel - first + fc;
				const unsigned char* tap_base = filter.taps[fc];
				float*               target   = oc < output.channel_count ? output.samples[oc] : nullptr;
				if (tap_base == nullptr || target == nullptr) {
					continue;
				}
				const size_t filter_slot = static_cast<size_t>(b) * (filter.format == 0 ? 8 : 4);
				AcmSpectra&  response    = g_acm_filters[reinterpret_cast<uintptr_t>(tap_base)];
				response.Shape(b, filter.block_count);
				response.last_job = job_seq;
				const bool   filter_checked = response.validated_job == job_seq && response.validated_len >= length;
				const size_t past_stride    = past.stride;
				const size_t resp_stride    = response.stride;
				active_offsets.clear();
				for (uint32_t k = 0; k < length; k++) {
					const uint32_t at = (current + k) % blocks;
					if (past.state[at] == 0) {
						acm_block_spectrum(&past, at, k + 1 < available ? slot(k + 1) : nullptr, slot(k), *plan, &work_re, &work_im);
					}
					if (past.state[at] != 1) {
						continue;
					}
					if (!filter_checked || response.state[k] == 0) {
						const auto*    tap = reinterpret_cast<const float*>(tap_base + static_cast<size_t>(k) * filter_slot);
						const uint64_t tag = acm_block_tag(tap, b);
						if (response.tag[k] != tag) {
							acm_block_spectrum(&response, k, tap, nullptr, *plan, &work_re, &work_im);
							response.tag[k] = tag;
						}
					}
					if (response.state[k] != 1) {
						continue;
					}
					active_offsets.emplace_back(static_cast<size_t>(at) * past_stride, static_cast<size_t>(k) * resp_stride);
				}
				if (!filter_checked) {
					bool all_seen = true;
					for (uint32_t k = 0; k < length; k++) {
						if (response.state[k] == 0) {
							all_seen = false;
							break;
						}
					}
					if (all_seen) {
						response.validated_job = job_seq;
						response.validated_len = length;
					}
				}
				if (active_offsets.empty()) {
					std::memset(target, 0, static_cast<size_t>(b) * sizeof(float));
					continue;
				}
				used_blocks += active_offsets.size();
				sum_re.resize(2 * b);
				sum_im.resize(2 * b);
				const float* const pre = past.re.data();
				const float* const pim = past.im.data();
				const float* const rre = response.re.data();
				const float* const rim = response.im.data();
				float* const       sr  = sum_re.data();
				float* const       si  = sum_im.data();
#if defined(__AVX2__) && defined(__FMA__)
				// Cache-friendly sequential AVX2+FMA complex MAC: keeps sum_re/sum_im (2-8 KiB) hot in L1d
				// while streaming 4 contiguous spectrum rows per active block; block 0 initializes directly.
				{
					const auto [poff0, roff0] = active_offsets[0];
					const float* const xr     = pre + poff0;
					const float* const xi     = pim + poff0;
					const float* const hr     = rre + roff0;
					const float* const hi     = rim + roff0;
					for (uint32_t bin = 0; bin < b; bin += 8) {
						const __m256 vxr = _mm256_loadu_ps(xr + bin);
						const __m256 vxi = _mm256_loadu_ps(xi + bin);
						const __m256 vhr = _mm256_loadu_ps(hr + bin);
						const __m256 vhi = _mm256_loadu_ps(hi + bin);
						_mm256_storeu_ps(sr + bin, _mm256_fmsub_ps(vxr, vhr, _mm256_mul_ps(vxi, vhi)));
						_mm256_storeu_ps(si + bin, _mm256_fmadd_ps(vxr, vhi, _mm256_mul_ps(vxi, vhr)));
					}
					sr[b] = xr[b] * hr[b] - xi[b] * hi[b];
					si[b] = xr[b] * hi[b] + xi[b] * hr[b];
				}
				for (size_t idx = 1; idx < active_offsets.size(); idx++) {
					const auto [poff, roff] = active_offsets[idx];
					const float* const xr   = pre + poff;
					const float* const xi   = pim + poff;
					const float* const hr   = rre + roff;
					const float* const hi   = rim + roff;
					for (uint32_t bin = 0; bin < b; bin += 8) {
						__m256             vsr = _mm256_loadu_ps(sr + bin);
						__m256             vsi = _mm256_loadu_ps(si + bin);
						const __m256       vxr = _mm256_loadu_ps(xr + bin);
						const __m256       vxi = _mm256_loadu_ps(xi + bin);
						const __m256       vhr = _mm256_loadu_ps(hr + bin);
						const __m256       vhi = _mm256_loadu_ps(hi + bin);
						vsr                    = _mm256_fmadd_ps(vxr, vhr, vsr);
						vsr                    = _mm256_fnmadd_ps(vxi, vhi, vsr);
						vsi                    = _mm256_fmadd_ps(vxr, vhi, vsi);
						vsi                    = _mm256_fmadd_ps(vxi, vhr, vsi);
						_mm256_storeu_ps(sr + bin, vsr);
						_mm256_storeu_ps(si + bin, vsi);
					}
					sr[b] += xr[b] * hr[b] - xi[b] * hi[b];
					si[b] += xr[b] * hi[b] + xi[b] * hr[b];
				}
#else
				std::memset(sr, 0, (b + 1) * sizeof(float));
				std::memset(si, 0, (b + 1) * sizeof(float));
				for (const auto& [poff, roff]: active_offsets) {
					const float* const xr = pre + poff;
					const float* const xi = pim + poff;
					const float* const hr = rre + roff;
					const float* const hi = rim + roff;
					for (uint32_t bin = 0; bin <= b; bin++) {
						sr[bin] += xr[bin] * hr[bin] - xi[bin] * hi[bin];
						si[bin] += xr[bin] * hi[bin] + xi[bin] * hr[bin];
					}
				}
#endif
				for (uint32_t bin = 1; bin < b; bin++) { // (a real signal's upper half mirrors the lower)
					sum_re[2 * b - bin] = sum_re[bin];
					sum_im[2 * b - bin] = -sum_im[bin];
				}
				plan->Run(sum_re.data(), sum_im.data(), true);
				for (uint32_t i = 0; i < b; i++) {
					const float v = sum_re[b + i] * scale;
					target[i]     = std::isfinite(v) ? v : 0.0f;
				}
				any_loud = true;
			}
		}
	}
	acm_evict_old_spectra(g_acm_histories);
	acm_evict_old_spectra(g_acm_filters);

	// KYTY_ACM_STATS=1: the jobs, their cost and how many carried sound, every 10 s.
	static const bool stats = [] {
		const char* v = std::getenv("KYTY_ACM_STATS");
		return v != nullptr && v[0] == '1';
	}();
	const auto     now = std::chrono::steady_clock::now();
	const uint64_t ns  = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(now - started).count());
	g_acm_conv_jobs++;
	g_acm_conv_ns += ns;
	g_acm_conv_max_ns = std::max(g_acm_conv_max_ns, ns);
	g_acm_conv_blocks += used_blocks;
	g_acm_conv_loud += any_loud ? 1u : 0u;
	const int64_t now_ms = std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()).count();
	if (g_acm_conv_report_ms == 0) {
		g_acm_conv_report_ms = now_ms;
	}
	if (stats && now_ms - g_acm_conv_report_ms >= 10000) {
		uint64_t waits = 0, wait_ns = 0, wait_max_ns = 0, gap_ns = 0;
		{
			std::lock_guard work_lock(acm_work().mutex);
			waits = acm_work().waits, wait_ns = acm_work().wait_ns, wait_max_ns = acm_work().wait_max_ns, gap_ns = acm_work().gap_ns;
			acm_work().waits = acm_work().wait_ns = acm_work().wait_max_ns = acm_work().gap_ns = 0;
		}
		std::fprintf(stderr,
		             "[acm] conv in %.1f s: %llu jobs (%llu with sound), %.1f us each (max %.1f), %.1f blocks a job, %.1f%% of a core%s; "
		             "%llu waits: start to wait %.1f us, blocked %.1f us (max %.1f)\n",
		             static_cast<double>(now_ms - g_acm_conv_report_ms) / 1000.0, static_cast<unsigned long long>(g_acm_conv_jobs),
		             static_cast<unsigned long long>(g_acm_conv_loud), static_cast<double>(g_acm_conv_ns) / 1000.0 / g_acm_conv_jobs,
		             static_cast<double>(g_acm_conv_max_ns) / 1000.0, static_cast<double>(g_acm_conv_blocks) / g_acm_conv_jobs,
		             static_cast<double>(g_acm_conv_ns) / 1e4 / static_cast<double>(now_ms - g_acm_conv_report_ms),
		             acm_async() ? " (on the ACM thread)" : "", static_cast<unsigned long long>(waits),
		             waits != 0 ? static_cast<double>(gap_ns) / 1000.0 / static_cast<double>(waits) : 0.0,
		             waits != 0 ? static_cast<double>(wait_ns) / 1000.0 / static_cast<double>(waits) : 0.0,
		             static_cast<double>(wait_max_ns) / 1000.0);
		g_acm_conv_jobs = g_acm_conv_ns = g_acm_conv_max_ns = g_acm_conv_blocks = g_acm_conv_loud = 0;
		g_acm_conv_report_ms = now_ms;
	}
}

// The job as the title records it: the ring moves now, as in the library (one block down, wrapping to the last; the
// count of blocks held grows to the ring's), the descriptors are read, and the job waits for its batch to start.
static void acm_conv_record(void* in, uint32_t count, const void* const ir[], const float* gain, void* const out[]) {
	auto* input = static_cast<AcmReverbInput*>(in);
	if (!acm_pointer(input) || ir == nullptr || out == nullptr || count == 0 || count > 16) {
		return;
	}
	const uint32_t blocks = input->block_count;
	if (blocks == 0 || blocks > 4096) {
		return;
	}
	AcmConvJob job;
	job.current =
	    (input->available_blocks == 0 || input->current_block == 0 || input->current_block > blocks ? blocks : input->current_block) - 1;
	job.available           = std::min(input->available_blocks + 1, blocks);
	input->current_block    = job.current;
	input->available_blocks = job.available;

	const uint32_t                b = input->block_size, channels = input->channel_count, format = input->sample_format;
	const AcmReverbBuffer* const* history = input->history;
	const void* const*            fresh   = input->input_channels;
	if ((b != 128 && b != 256 && b != 512 && b != 1024) || channels == 0 || channels > 16 || format > 1 || !acm_pointer(history) ||
	    !acm_pointer(fresh)) {
		return;
	}
	job.b = b, job.blocks = blocks, job.channels = channels, job.format = format, job.count = count;
	for (uint32_t c = 0; c < channels; c++) {
		const AcmReverbBuffer* ring = history[c];
		void*                  data = acm_pointer(ring) ? ring->samples : nullptr;
		const void*            in_c = fresh[c];
		if (acm_pointer(data) && acm_pointer(in_c)) {
			job.history[c] = static_cast<unsigned char*>(data);
			job.fresh[c]   = static_cast<const float*>(in_c);
		}
	}
	for (uint32_t o = 0; o < count; o++) {
		job.gain[o]        = gain != nullptr ? gain[o] : 1.0f;
		const auto* filter = static_cast<const AcmReverbFilter*>(ir[o]);
		const auto* output = static_cast<const AcmReverbOutput*>(out[o]);
		if (!acm_pointer(filter) || !acm_pointer(output)) {
			continue;
		}
		const uint32_t                filter_blocks = filter->block_count, filter_channels = filter->channel_count;
		const AcmReverbBuffer* const* taps          = filter->channels;
		void* const*                  samples       = output->samples;
		if (filter->block_size != b || output->block_size != b || filter_blocks == 0 || filter_blocks > 4096 || filter_channels == 0 ||
		    filter_channels > 16 || !acm_pointer(taps) || !acm_pointer(samples)) {
			continue;
		}
		AcmConvFilterJob& f = job.filter[o];
		AcmConvOutputJob& w = job.output[o];
		f.block_count       = filter_blocks;
		f.channel_count     = filter_channels;
		f.format            = filter->sample_format;
		w.channel_count     = std::min<uint32_t>(output->channel_count, 16);
		for (uint32_t fc = 0; fc < filter_channels; fc++) {
			const AcmReverbBuffer* t = taps[fc];
			const void*            d = acm_pointer(t) ? t->samples : nullptr;
			f.taps[fc]               = acm_pointer(d) ? static_cast<const unsigned char*>(d) : nullptr;
		}
		for (uint32_t oc = 0; oc < w.channel_count; oc++) {
			void* d       = samples[oc];
			w.samples[oc] = acm_pointer(d) ? static_cast<float*>(d) : nullptr;
		}
	}
	std::lock_guard lock(g_acm_pending_mutex);
	g_acm_pending.push_back(job);
}

// A batch starts (or is waited for): the jobs recorded so far run, in order.
static void acm_conv_flush() {
	std::vector<AcmConvJob> jobs;
	{
		std::lock_guard lock(g_acm_pending_mutex);
		jobs.swap(g_acm_pending);
	}
	for (const auto& job: jobs) {
		acm_conv_run(job);
	}
}

static bool acm_batch_done(AcmBatchId batch) { return static_cast<int32_t>(acm_work().done - batch) >= 0; }

static void acm_worker() {
#if KYTY_PLATFORM == KYTY_PLATFORM_LINUX && !defined(__APPLE__)
	pthread_setname_np(pthread_self(), "kyty-acm");
#endif
	Common::Thread::RunAtTopClock("KYTY_UCLAMP");
	Common::Thread::RunAsDevice("KYTY_AUDIO_RT");
	for (;;) {
		AcmBatchWork work;
		{
			std::unique_lock lock(acm_work().mutex);
			acm_work().work_cv.wait(lock, [] { return !acm_work().work.empty(); });
			work = std::move(acm_work().work.front());
			acm_work().work.pop_front();
		}
		for (const auto& job: work.jobs) {
			acm_conv_run(job);
		}
		{
			std::lock_guard lock(acm_work().mutex);
			acm_work().done = work.id;
		}
		acm_work().done_cv.notify_all();
	}
}

// A batch starts: its jobs (those recorded since the last start) run, here or on the worker. Returns its id, taken
// with the hand-over so the worker gets batches in the order of their ids.
static AcmBatchId acm_batch_start() {
	if (!acm_async()) {
		acm_conv_flush();
		return g_acm_next_batch.fetch_add(1, std::memory_order_relaxed);
	}
	static std::once_flag worker;
	std::call_once(worker, [] { std::thread(acm_worker).detach(); });
	AcmBatchWork work;
	work.started = std::chrono::steady_clock::now();
	{
		std::lock_guard lock(g_acm_pending_mutex);
		work.jobs.swap(g_acm_pending);
	}
	AcmBatchId id = 0;
	{
		std::lock_guard lock(acm_work().mutex);
		id      = g_acm_next_batch.fetch_add(1, std::memory_order_relaxed);
		work.id = id;
		if (acm_work().started.size() > 4096) {
			acm_work().started.clear();
		}
		acm_work().started[id] = work.started;
		acm_work().work.push_back(std::move(work));
	}
	acm_work().work_cv.notify_one();
	return id;
}

// Waits until batch `batch` has run (each one in order after the one before it).
static void acm_batch_wait(AcmBatchId batch) {
	if (!acm_async()) {
		acm_conv_flush();
		return;
	}
	const auto      t0 = std::chrono::steady_clock::now();
	std::unique_lock lock(acm_work().mutex);
	acm_work().done_cv.wait(lock, [batch] { return acm_batch_done(batch) || static_cast<int32_t>(batch - g_acm_next_batch.load()) >= 0; });
	const auto t1 = std::chrono::steady_clock::now();
	const auto it = acm_work().started.find(batch);
	acm_work().waits++;
	const auto waited = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
	acm_work().wait_ns += waited;
	acm_work().wait_max_ns = std::max(acm_work().wait_max_ns, waited);
	if (it != acm_work().started.end()) {
		acm_work().gap_ns += static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(t0 - it->second).count());
		acm_work().started.erase(it);
	}
	if (acm_work().started.size() > 4096) {
		acm_work().started.clear(); // batches started and never waited for
	}
}

int KYTY_SYSV_ABI AcmContextCreate(AcmContextId* context) {
	PRINT_NAME();

	EXIT_NOT_IMPLEMENTED(context == nullptr);

	*context = g_acm_next_context.fetch_add(1, std::memory_order_relaxed);

	LOGF("\t context = %" PRIu32 "\n", *context);

	return OK;
}

int KYTY_SYSV_ABI AcmContextDestroy(AcmContextId context) {
	PRINT_NAME();
	LOGF("\t context = %" PRIu32 "\n", context);
	return OK;
}

int KYTY_SYSV_ABI AcmBatchStartBuffer(AcmContextId context, const void* batch_commands,
                                      size_t batch_size, AcmBatchError* batch_error,
                                      AcmBatchId* batch) {
	PRINT_NAME();

	EXIT_NOT_IMPLEMENTED(batch == nullptr);

	if (batch_error != nullptr) {
		std::memset(batch_error, 0, sizeof(AcmBatchError));
	}

	*batch = acm_batch_start();

	return OK;
}

int KYTY_SYSV_ABI AcmBatchStartBuffers(AcmContextId context, uint32_t batch_info_count,
                                       const AcmBatchInfo* const batch_info[],
                                       AcmBatchError* batch_error, AcmBatchId* batch) {
	PRINT_NAME();

	EXIT_NOT_IMPLEMENTED(batch_info_count != 0 && batch_info == nullptr);
	EXIT_NOT_IMPLEMENTED(batch == nullptr);

	if (batch_error != nullptr) {
		std::memset(batch_error, 0, sizeof(AcmBatchError));
	}

	*batch = acm_batch_start();

	return OK;
}

int KYTY_SYSV_ABI AcmBatchWait(AcmContextId context, AcmBatchId batch, uint32_t timeout) {
	acm_batch_wait(batch);
	return OK;
}

int KYTY_SYSV_ABI AcmBatchJobNotification(AcmBatchInfo* batch_info) {
	PRINT_NAME();
	acm_advance_batch(batch_info, 2 * 16);
	return OK;
}

int KYTY_SYSV_ABI AcmBatchJobPriority(AcmBatchInfo* batch_info, uint32_t priority) {
	PRINT_NAME();
	(void)batch_info;
	(void)priority;
	return OK;
}

int KYTY_SYSV_ABI AcmConvReverbSharedInput(AcmBatchInfo* batch_info, uint32_t block_count, void* in,
                                           uint32_t count, const void* const ir[],
                                           const float* gain, void* const out[]) {
	PRINT_NAME();
	if (block_count == 1) {
		acm_conv_record(in, count, ir, gain, out);
	}
	acm_advance_batch(batch_info, 1024);
	return OK;
}

int KYTY_SYSV_ABI AcmConvReverbSharedIr(AcmBatchInfo* batch_info, uint32_t block_count,
                                        const void* ir, uint32_t count, void* const in[],
                                        const float* gain, void* const out[]) {
	PRINT_NAME();
	(void)block_count;
	(void)ir;
	(void)count;
	(void)in;
	(void)gain;
	(void)out;
	acm_advance_batch(batch_info, 1024);
	return OK;
}

int KYTY_SYSV_ABI AcmFft(AcmBatchInfo* batch_info, int size, int count, int input_format,
                         const void* const input[], int output_format, void* const output[],
                         uint32_t flags) {
	PRINT_NAME();
	acm_fft_execute(size, count, input_format, input, output_format, output, flags);
	acm_advance_batch(batch_info, 256);
	return OK;
}

int KYTY_SYSV_ABI AcmIfft(AcmBatchInfo* batch_info, int size, int count, int input_format,
                          const void* const input[], int output_format, void* const output[],
                          uint32_t flags) {
	PRINT_NAME();
	(void)size;
	(void)count;
	(void)input_format;
	(void)input;
	(void)output_format;
	(void)output;
	(void)flags;
	acm_advance_batch(batch_info, 256);
	return OK;
}

int KYTY_SYSV_ABI AcmPanner(AcmBatchInfo* batch_info, uint32_t in_count, const float* const in[],
                            uint32_t biquad_count, uint32_t biquad_update_count, uint32_t out_count,
                            const void* const parameter[], void* const state[],
                            const float* const out_init[], float* const out[]) {
	PRINT_NAME();
	(void)in_count;
	(void)in;
	(void)biquad_count;
	(void)biquad_update_count;
	(void)out_count;
	(void)parameter;
	(void)state;
	(void)out_init;
	(void)out;
	acm_advance_batch(batch_info, 512);
	return OK;
}

} // namespace Acm

} // namespace Libs::Audio
