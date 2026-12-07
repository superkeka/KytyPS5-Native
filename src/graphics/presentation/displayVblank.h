#ifndef EMULATOR_SRC_GRAPHICS_PRESENTATION_DISPLAYVBLANK_H_
#define EMULATOR_SRC_GRAPHICS_PRESENTATION_DISPLAYVBLANK_H_

#include <algorithm>
#include <cmath>

// The display's own vblanks. On a PS5 the vblank a title counts and flips at is the display's; here the
// output's fixed-rate vblank is a timer, and a frame it shows still has to reach the host's display,
// which takes it at its own vblank. A timer with its own phase hands frames over at any distance from
// that vblank: those that come too close to it are shown one refresh late, and the time a frame stays on
// screen then differs from the flip rate. So the timer keeps a fixed lead to the display's vblanks.
namespace Libs::VideoOut::DisplayVblank {

// All in seconds on the monotonic clock.
struct Reading {
	double vblank = 0; // the time of a vblank of the display
	double period = 0; // the display's refresh period, as measured between its vblanks
};

// The display's last vblank and its period; false when the host has no display to read them from, or
// the period is not measured yet.
[[nodiscard]] bool Read(Reading* out);

// How long before the display's vblank a tick comes. KYTY_VBLANK_LEAD_MS; 0 leaves the timer free.
[[nodiscard]] double Lead();

// The spacing of the ticks that keep the lead: the display's period, or a whole part of it where the
// output's vblank is faster than the display. 0 when the output's period is not a whole number of those
// (within a percent): such an output cannot follow this display.
inline double Grid(double period, double display_period) {
	if (period <= 0 || display_period <= 0) {
		return 0;
	}
	const double grid   = display_period / std::max(1.0, std::round(display_period / period));
	const double ratio  = period / grid;
	const double nearby = std::round(ratio);
	return nearby >= 1.0 && std::fabs(ratio - nearby) <= 0.01 * nearby ? grid : 0;
}

// What to add to the wait for the next tick, the last one having come at `tick`: it moves the ticks
// toward the grid `lead` before the display's vblanks, half of the distance at a time and no more than
// `max_step`, so the vblanks a title sees never jump.
inline double Correction(double tick, double period, const Reading& display, double lead, double max_step) {
	const double grid = Grid(period, display.period);
	if (grid <= 0) {
		return 0;
	}
	const double phase = std::remainder(tick - (display.vblank - lead), grid); // in [-grid / 2, grid / 2]
	return std::clamp(-0.5 * phase, -max_step, max_step);
}

} // namespace Libs::VideoOut::DisplayVblank

#endif // EMULATOR_SRC_GRAPHICS_PRESENTATION_DISPLAYVBLANK_H_
