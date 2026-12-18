#include "libs/acm.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

// The convolution reverb against a direct sum: a title's objects as libSceAcm takes them, blocks fed one at a time,
// each job run when its batch starts.

namespace {

namespace Acm = Libs::Audio::Acm;

void Check(bool value, const char* text) {
	if (!value) {
		std::fprintf(stderr, "AcmConvReverbTests: failed: %s\n", text);
		std::abort();
	}
}

struct ReverbBuffer {
	void*       samples;
	const void* block_metadata;
};
struct ReverbInput {
	uint32_t                   block_size;
	uint32_t                   block_count;
	uint32_t                   channel_count;
	uint32_t                   sample_format;
	uint32_t                   current_block;
	uint32_t                   available_blocks;
	const ReverbBuffer* const* history;
	const void* const*         input_channels;
};
struct ReverbFilter {
	uint32_t                   block_size;
	uint32_t                   block_count;
	uint32_t                   channel_count;
	uint32_t                   sample_format;
	const void*                block_metadata;
	const ReverbBuffer* const* channels;
};
struct ReverbOutput {
	uint32_t     block_size;
	uint32_t     channel_count;
	void* const* transform;
	void* const* samples;
};

float* Blocks(size_t samples) {
	auto* p = static_cast<float*>(std::aligned_alloc(128, samples * sizeof(float)));
	Check(p != nullptr, "allocation");
	std::memset(p, 0, samples * sizeof(float));
	return p;
}

// `filter_blocks` blocks of impulse response over a ring of `ring_blocks`, `steps` blocks of input; a job is recorded
// and its batch started for each. The output must be the convolution, block for block, times the gain. `reuse`: the
// title clears its descriptors' pointers once a job is recorded, before the batch starts, and sets them again after it.
void Convolves(uint32_t block, uint32_t ring_blocks, uint32_t filter_blocks, uint32_t steps, float gain, bool reuse = false) {
	std::mt19937                          rng(block * 31u + filter_blocks);
	std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
	std::vector<float>                    h(static_cast<size_t>(filter_blocks) * block), x(static_cast<size_t>(steps) * block);
	for (auto& v: h) v = dist(rng) * 0.1f;
	for (auto& v: x) v = dist(rng);
	for (uint32_t i = 3 * block; i < 5 * block && i < x.size(); i++) x[i] = 0.0f; // (a silent stretch)

	float* ring      = Blocks(static_cast<size_t>(ring_blocks) * block);
	float* taps      = Blocks(static_cast<size_t>(filter_blocks) * block);
	float* fresh     = Blocks(block);
	float* transform = Blocks(2 * static_cast<size_t>(block));
	float* played    = transform + block; // (as a title lays the two out: one buffer, the played block in its upper half)
	float* time_taps = Blocks(static_cast<size_t>(filter_blocks) * block);
	std::memcpy(time_taps, h.data(), h.size() * sizeof(float));

	// The impulse response goes through sceAcm_FFT block by block, as a title prepares it.
	std::vector<const void*> fft_in(filter_blocks);
	std::vector<void*>       fft_out(filter_blocks);
	for (uint32_t k = 0; k < filter_blocks; k++) {
		fft_in[k]  = time_taps + static_cast<size_t>(k) * block;
		fft_out[k] = taps + static_cast<size_t>(k) * block;
	}
	Check(Acm::AcmFft(nullptr, static_cast<int>(2 * block), static_cast<int>(filter_blocks), 0, fft_in.data(), 1, fft_out.data(), 1) == 0,
	      "AcmFft");

	ReverbBuffer        history {ring, nullptr};
	const ReverbBuffer* history_p = &history;
	const void*         fresh_p   = fresh;
	ReverbInput         input {block, ring_blocks, 1, 1, 0, 0, &history_p, &fresh_p};
	ReverbBuffer        tap_buffer {taps, nullptr};
	const ReverbBuffer* tap_p = &tap_buffer;
	ReverbFilter        filter {block, filter_blocks, 1, 1, nullptr, &tap_p};
	void*               transform_p = transform;
	void*               played_p    = played;
	ReverbOutput        output {block, 1, &transform_p, &played_p};
	const void*         filters[1] = {&filter};
	void*               outputs[1] = {&output};

	double worst = 0.0, peak = 0.0;
	for (uint32_t n = 0; n < steps; n++) {
		std::memcpy(fresh, x.data() + static_cast<size_t>(n) * block, block * sizeof(float));
		Check(Acm::AcmConvReverbSharedInput(nullptr, 1, &input, 1, filters, &gain, outputs) == 0, "AcmConvReverbSharedInput");
		if (reuse) {
			history.samples    = nullptr;
			tap_buffer.samples = nullptr;
			played_p           = nullptr;
			fresh_p            = nullptr;
		}
		// Nothing is computed before the batch starts: a title may still prepare its buffers.
		Acm::AcmBatchId batch = 0;
		Check(Acm::AcmBatchStartBuffers(1, 0, nullptr, nullptr, &batch) == 0, "AcmBatchStartBuffers");
		Check(Acm::AcmBatchWait(1, batch, 0) == 0, "AcmBatchWait");
		if (reuse) {
			history.samples    = ring;
			tap_buffer.samples = taps;
			played_p           = played;
			fresh_p            = fresh;
		}
		for (uint32_t i = 0; i < block; i++) {
			const size_t t      = static_cast<size_t>(n) * block + i;
			double       expect = 0.0;
			for (size_t m = 0; m < h.size() && m <= t; m++) expect += static_cast<double>(h[m]) * x[t - m];
			expect *= gain;
			worst = std::max(worst, std::fabs(expect - played[i]));
			peak  = std::max(peak, std::fabs(expect));
		}
	}
	std::printf("block %u, ring %u, filter %u blocks, %u steps: peak %.3f, worst error %.3g\n", block, ring_blocks, filter_blocks, steps, peak,
	            worst);
	Check(peak > 0.1, "the reference is not silent");
	Check(worst < 1e-4 * peak, "the output is the convolution");
	// The ring walks one block down a call, wrapping to the last, and holds at most its own length.
	Check(input.available_blocks == std::min(steps, ring_blocks), "available blocks");
	Check(input.current_block == (ring_blocks - (steps % ring_blocks)) % ring_blocks, "current block");

	std::free(ring);
	std::free(taps);
	std::free(fresh);
	std::free(transform);
	std::free(time_taps);
}

// A response of a room's length, with what happens to one in play. `joined`: the ring holds that many blocks before the
// first job. At a third of the steps the title changes one block of the response (`patched`), at half of them it clears
// the ring, at two thirds it puts another response into the same buffer. The output stays the convolution throughout;
// a single changed block may take up to eight jobs to show.
void LongConvolves(uint32_t block, uint32_t ring_blocks, uint32_t filter_blocks, uint32_t steps, uint32_t joined = 0, bool changes = false) {
	std::mt19937                          rng(block * 7u + filter_blocks * 3u + joined);
	std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
	const size_t                          taps_size = static_cast<size_t>(filter_blocks) * block;
	float*                                ring      = Blocks(static_cast<size_t>(ring_blocks) * block);
	float*                                taps      = Blocks(taps_size);
	float*                                fresh     = Blocks(block);
	float*                                played    = Blocks(block);
	const auto fill = [&] {
		for (size_t i = 0; i < taps_size; i++) {
			taps[i] = dist(rng) * 0.2f * std::exp(-3.0f * static_cast<float>(i) / static_cast<float>(taps_size));
		}
	};
	fill();
	std::vector<float> x(static_cast<size_t>(joined) * block); // all the input so far
	for (auto& v: x) v = dist(rng);
	for (uint32_t age = 0; age < joined; age++) { // the newest of them in slot 0, older ones after it
		std::memcpy(ring + static_cast<size_t>(age) * block, x.data() + static_cast<size_t>(joined - 1 - age) * block, block * sizeof(float));
	}
	ReverbBuffer        history {ring, nullptr};
	const ReverbBuffer* history_p = &history;
	const void*         fresh_p   = fresh;
	ReverbInput         input {block, ring_blocks, 1, 1, 0, joined, &history_p, &fresh_p};
	ReverbBuffer        tap_buffer {taps, nullptr};
	const ReverbBuffer* tap_p = &tap_buffer;
	ReverbFilter        filter {block, filter_blocks, 1, 1, nullptr, &tap_p};
	void*               played_p = played;
	ReverbOutput        output {block, 1, &played_p, &played_p};
	const void*         filters[1] = {&filter};
	void*               outputs[1] = {&output};
	const float         gain       = 0.75f;
	double              worst = 0.0, peak = 0.0;
	uint32_t            settle = 0; // the steps a changed block may still take to show
	for (uint32_t n = 0; n < steps; n++) {
		if (changes && n == steps / 3) {
			for (uint32_t i = 0; i < block; i++) taps[static_cast<size_t>(filter_blocks - 3) * block + i] = dist(rng) * 0.2f;
			settle = 8;
		}
		if (changes && n == steps / 2) {
			input.current_block    = 0;
			input.available_blocks = 0;
			x.clear();
		}
		if (changes && n == steps * 2 / 3) {
			fill();
		}
		const bool silence = n % 40 >= 30; // (longer than a group)
		for (uint32_t i = 0; i < block; i++) fresh[i] = silence ? 0.0f : dist(rng);
		x.insert(x.end(), fresh, fresh + block);
		Check(Acm::AcmConvReverbSharedInput(nullptr, 1, &input, 1, filters, &gain, outputs) == 0, "AcmConvReverbSharedInput");
		Acm::AcmBatchId batch = 0;
		Check(Acm::AcmBatchStartBuffers(1, 0, nullptr, nullptr, &batch) == 0, "AcmBatchStartBuffers");
		Check(Acm::AcmBatchWait(1, batch, 0) == 0, "AcmBatchWait");
		if (settle != 0) {
			settle--;
			continue;
		}
		for (uint32_t i = 0; i < block; i += 5) {
			const size_t t      = x.size() - block + i;
			double       expect = 0.0;
			for (size_t m = 0; m < taps_size && m <= t; m++) expect += static_cast<double>(taps[m]) * x[t - m];
			expect *= gain;
			worst = std::max(worst, std::fabs(expect - played[i]));
			peak  = std::max(peak, std::fabs(expect));
		}
	}
	std::printf("long: block %u, ring %u (%u held), filter %u blocks, %u steps%s: peak %.3f, worst error %.3g\n", block, ring_blocks, joined,
	            filter_blocks, steps, changes ? ", changed in play" : "", peak, worst);
	Check(peak > 0.1, "the reference is not silent");
	Check(worst < 1e-4 * peak, "the output is the convolution");
	std::free(ring);
	std::free(taps);
	std::free(fresh);
	std::free(played);
}

void EvictionKeepsConvolutionExact() {
	// Exercise >256 unique history/filter addresses so LRU eviction runs and verify recomputation stays exact.
	constexpr uint32_t block  = 128;
	constexpr uint32_t blocks = 2;
	float*             fresh  = Blocks(block);
	float*             out_buf = Blocks(2 * block);
	float*             played  = out_buf + block;
	for (uint32_t i = 0; i < block; ++i) {
		fresh[i] = (i == 0) ? 1.0f : 0.0f;
	}
	std::vector<float*> rings;
	std::vector<float*> taps_list;
	rings.reserve(300);
	taps_list.reserve(300);
	for (uint32_t n = 0; n < 300; ++n) {
		float* ring = Blocks(static_cast<size_t>(blocks) * block);
		float* taps = Blocks(static_cast<size_t>(blocks) * block);
		taps[0]     = 0.5f;
		rings.push_back(ring);
		taps_list.push_back(taps);

		ReverbBuffer        history {ring, nullptr};
		const ReverbBuffer* history_p = &history;
		const void*         fresh_p   = fresh;
		ReverbInput         input {block, blocks, 1, 1, 0, 0, &history_p, &fresh_p};
		ReverbBuffer        tap_buffer {taps, nullptr};
		const ReverbBuffer* tap_p = &tap_buffer;
		ReverbFilter        filter {block, blocks, 1, 1, nullptr, &tap_p};
		void*               transform_p = out_buf;
		void*               played_p    = played;
		ReverbOutput        output {block, 1, &transform_p, &played_p};
		const void*         filters[1] = {&filter};
		void*               outputs[1] = {&output};
		const float         gain       = 1.0f;
		Check(Acm::AcmConvReverbSharedInput(nullptr, 1, &input, 1, filters, &gain, outputs) == 0,
		      "eviction AcmConvReverbSharedInput");
		Acm::AcmBatchId batch = 0;
		Check(Acm::AcmBatchStartBuffers(1, 0, nullptr, nullptr, &batch) == 0, "eviction AcmBatchStartBuffers");
		Check(Acm::AcmBatchWait(1, batch, 0) == 0, "eviction AcmBatchWait");
		Check(std::fabs(played[0] - 0.5f) < 1e-4f, "eviction impulse response mismatch");
	}
	for (float* p: rings) std::free(p);
	for (float* p: taps_list) std::free(p);
	std::free(fresh);
	std::free(out_buf);
}

} // namespace

int main() {
	Convolves(256, 8, 5, 40, 0.5f);   // (the ring longer than the filter)
	Convolves(256, 6, 6, 30, 1.0f);   // (as long)
	Convolves(128, 16, 3, 50, 0.25f); // (another block size)
	Convolves(512, 4, 4, 12, 1.0f);
	Convolves(256, 8, 5, 40, 0.5f, true); // (the descriptors cleared between the job and its batch)
	LongConvolves(256, 48, 48, 130);
	LongConvolves(256, 70, 37, 110);          // (the last group of the filter is not whole)
	LongConvolves(128, 61, 61, 200, 0, true); // (nor is the ring a whole number of groups)
	LongConvolves(256, 48, 40, 120, 48);      // (a full ring from before the first job)
	LongConvolves(256, 50, 40, 150, 13, true);
	LongConvolves(1024, 26, 26, 70);
	EvictionKeepsConvolutionExact();
	std::printf("AcmConvReverbTests: ok\n");
	return 0;
}
