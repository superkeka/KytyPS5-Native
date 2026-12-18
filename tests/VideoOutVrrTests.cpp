// VRR vblank timing (graphics/presentation/vrr.h), driven through a simulated title and display.
#include "graphics/presentation/displayVblank.h"
#include "graphics/presentation/vrr.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

namespace {

namespace Vrr = Libs::VideoOut::Vrr;

constexpr double INF = std::numeric_limits<double>::infinity();

void Check(bool value, const char* message) {
	if (!value) {
		std::fprintf(stderr, "VideoOutVrrTests: failed: %s\n", message);
		std::abort();
	}
}

bool Near(double a, double b) {
	return std::fabs(a - b) < 1e-9;
}

void TestFlipDue() {
	const auto t = Vrr::MakeTiming(60, 0);
	// Rate 0: one period after the last flip; rate 1 (a title capped at 30): two.
	Check(Near(Vrr::FlipDue(1.0, 0, t), 1.0 + 1.0 / 60.0), "rate 0 waits one period");
	Check(Near(Vrr::FlipDue(1.0, 1, t), 1.0 + 2.0 / 60.0), "rate 1 waits two periods");
	Check(Near(Vrr::FlipDue(1.0, 2, t), 1.0 + 3.0 / 60.0), "rate 2 waits three periods");
	// The display's highest refresh bounds it too: a 120 Hz output on a 60 Hz display flips at 60.
	const auto fast = Vrr::MakeTiming(120, 60);
	Check(Near(Vrr::FlipDue(0.0, 0, fast), 1.0 / 60.0), "display refresh bounds the flip");
	Check(Near(Vrr::FlipDue(0.0, 1, fast), 2.0 / 120.0), "flip rate on a faster output");
}

void TestNextVblank() {
	const auto t = Vrr::MakeTiming(60, 60);
	// Nothing to show: one period, as at a fixed rate; a pending flip holds it to the lowest refresh.
	Check(Near(Vrr::NextVblank(0.0, INF, false, t), 1.0 / 60.0), "idle vblank after one period");
	Check(Near(Vrr::NextVblank(0.0, INF, true, t), 1.0 / Vrr::MIN_REFRESH_HZ), "pending flip holds to 48 Hz");
	// A ready flip due 12 ms after the last vblank comes then, not at 16.7 ms.
	Check(Near(Vrr::NextVblank(0.0, 0.012, true, t), 0.012), "flip shown when due");
	// Never two vblanks closer than the minimum gap.
	Check(Near(Vrr::NextVblank(0.0, 0.0, true, t), Vrr::MIN_VBLANK_GAP), "minimum gap between vblanks");
	// A flip due later than the idle vblank waits for the vblank after.
	Check(Near(Vrr::NextVblank(0.0, 0.030, false, t), 1.0 / 60.0), "late due flip after an idle vblank");
}

// A title that flips every `frame` seconds (its frame is done `frame` after the previous one was shown,
// or after it was done when that is later), at flip rate `rate`. Returns the times its flips are shown.
std::vector<double> Simulate(double frame, int rate, const Vrr::Timing& t, double seconds, size_t* vblanks) {
	std::vector<double> shown;
	double              last_vblank = 0;
	double              last_flip   = -1.0;
	double              done        = frame;
	*vblanks                        = 0;
	while (last_vblank < seconds) {
		const double due  = std::max(done, Vrr::FlipDue(last_flip, rate, t));
		const double next = Vrr::NextVblank(last_vblank, due, true, t);
		last_vblank       = next;
		(*vblanks)++;
		if (next + 1e-12 >= due) {
			shown.push_back(next);
			last_flip = next;
			done      = std::max(done, next) + frame;
		}
	}
	return shown;
}

void TestTitles() {
	const auto t       = Vrr::MakeTiming(60, 60);
	size_t     vblanks = 0;
	// A title that takes 28 ms a frame: every frame 28 ms apart, where a fixed 60 Hz vblank shows
	// them 33.3 ms apart.
	auto shown = Simulate(0.028, 0, t, 10.0, &vblanks);
	for (size_t i = 1; i < shown.size(); i++) {
		Check(Near(shown[i] - shown[i - 1], 0.028), "28 ms frames shown 28 ms apart");
	}
	// Capped at 30 by its flip rate, a title faster than that still flips at 30.
	shown = Simulate(0.010, 1, t, 10.0, &vblanks);
	for (size_t i = 1; i < shown.size(); i++) {
		Check(Near(shown[i] - shown[i - 1], 2.0 / 60.0), "rate 1 stays at 30 Hz");
	}
	Check(vblanks <= static_cast<size_t>(10.0 * 60.0) + 2, "a 30 Hz title sees at most 60 vblanks a second");
	// At rate 0 a title faster than the output stays at the output's rate.
	shown = Simulate(0.005, 0, t, 10.0, &vblanks);
	for (size_t i = 1; i < shown.size(); i++) {
		Check(Near(shown[i] - shown[i - 1], 1.0 / 60.0), "rate 0 stays at 60 Hz");
	}
	// A late 36 ms frame of a title capped at 30 is shown at 36 ms, not at the 50 ms vblank.
	shown = Simulate(0.036, 1, t, 10.0, &vblanks);
	for (size_t i = 1; i < shown.size(); i++) {
		Check(Near(shown[i] - shown[i - 1], 0.036), "36 ms frames shown 36 ms apart");
	}
}

// The fixed-rate timer's lead to the display's vblank (graphics/presentation/displayVblank.h).
void TestDisplayVblank() {
	namespace Dv = Libs::VideoOut::DisplayVblank;
	const double p60 = 1.0 / 60.0;
	Check(Near(Dv::Grid(p60, p60), p60), "a 60 Hz output follows a 60 Hz display");
	Check(Near(Dv::Grid(p60, 1.0 / 59.94), 1.0 / 59.94), "and one a little slower");
	Check(Near(Dv::Grid(p60, 1.0 / 120.0), 1.0 / 120.0), "a 60 Hz output on a 120 Hz display ticks at every second vblank");
	Check(Near(Dv::Grid(1.0 / 120.0, p60), p60 / 2.0), "a 120 Hz output on a 60 Hz display ticks twice a refresh");
	Check(Dv::Grid(p60, 1.0 / 50.0) == 0 && Dv::Grid(p60, 1.0 / 144.0) == 0, "an output the display's rate does not divide is left alone");
	Check(Dv::Grid(p60, 0) == 0, "no display period, no grid");

	// A timer with its own phase reaches the lead and stays there, a step of at most half a millisecond at a time.
	const Dv::Reading display {100.0, 1.0 / 59.95};
	const double      lead = 0.006;
	double            tick = 100.0 + 0.0129; // 4 ms short of the lead
	double            worst = 0;
	for (int i = 0; i < 120; i++) {
		const double step = Dv::Correction(tick, p60, display, lead, 0.0005);
		worst             = std::max(worst, std::fabs(step));
		tick += p60 + step;
	}
	const double phase = std::remainder(tick - (display.vblank - lead), display.period);
	Check(worst <= 0.0005 + 1e-12, "the vblanks never jump");
	Check(std::fabs(phase) < 50e-6, "the ticks keep the lead, following the display's rate");
	Check(Dv::Correction(tick, p60, Dv::Reading {100.0, 1.0 / 50.0}, lead, 0.0005) == 0, "no correction without a grid");
}

} // namespace

int main() {
	TestFlipDue();
	TestNextVblank();
	TestTitles();
	TestDisplayVblank();
	std::printf("VideoOutVrrTests: ok\n");
	return 0;
}
