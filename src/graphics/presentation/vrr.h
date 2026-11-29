#ifndef EMULATOR_SRC_GRAPHICS_PRESENTATION_VRR_H_
#define EMULATOR_SRC_GRAPHICS_PRESENTATION_VRR_H_

#include <algorithm>
#include <cstdint>

// Variable refresh. On a PS5 whose display runs VRR, a frame that a title flips with a vsync flip mode
// is shown as soon as it is ready instead of at the next tick of a fixed-rate vblank: the vblank comes
// with the frame, bounded only by the display's range. Without a frame to show, the output still
// refreshes (the display repeats the frame on screen). The title sees the same flip rate, flip
// status and events as at a fixed rate; only their times follow its frames.
namespace Libs::VideoOut::Vrr {

// All in seconds.
struct Timing {
	double period     = 0; // one vblank of the output mode (1 / vblank frequency)
	double min_frame  = 0; // the display's shortest frame (1 / its highest refresh); 0: not known
	double min_vblank = 0; // the shortest gap between two vblanks
	double max_hold   = 0; // the longest gap while a flip is pending (the display's lowest refresh)
};

// The PS5's VRR range is 48 to 120 Hz; two vblanks are at least a millisecond apart.
constexpr double MIN_REFRESH_HZ = 48.0;
constexpr double MIN_VBLANK_GAP = 0.001;

inline Timing MakeTiming(uint32_t vblank_hz, uint32_t display_hz) {
	Timing t;
	t.period     = 1.0 / static_cast<double>(vblank_hz);
	t.min_frame  = display_hz != 0 ? 1.0 / static_cast<double>(display_hz) : 0.0;
	t.min_vblank = MIN_VBLANK_GAP;
	t.max_hold   = 1.0 / MIN_REFRESH_HZ;
	return t;
}

// When a port's next flip may be shown, the previous one having been shown at `last_flip`: the flip
// rate still holds (a flip every flip_rate + 1 vblank periods at most, so a title capped at 30 stays at
// 30), and the display shows no frame shorter than its highest refresh allows.
inline double FlipDue(double last_flip, int flip_rate, const Timing& t) {
	return last_flip + std::max(static_cast<double>(flip_rate + 1) * t.period, t.min_frame);
}

// When the vblank after one at `last_vblank` comes. With a flip ready to be shown at `flip_due` (a
// large value when none is): then, but not sooner than min_vblank after the last vblank. Otherwise one
// period after the last vblank, as at a fixed rate; while a flip is pending (the title asked for it and
// its frame is not done) the output waits for it up to the display's lowest refresh.
inline double NextVblank(double last_vblank, double flip_due, bool flip_pending, const Timing& t) {
	const double idle = last_vblank + (flip_pending ? std::max(t.period, t.max_hold) : t.period);
	return std::min(idle, std::max(flip_due, last_vblank + t.min_vblank));
}

// Whether flips are timed for VRR now. KYTY_VRR=1 turns it on, KYTY_VRR=0 off; otherwise it is on while
// gamescope reports VRR in use on its display (GAMESCOPE_VRR_FEEDBACK on the root window, read once a
// second, and followed as it changes). gamescope's root window is the one of KYTYPS5_ROOT_DISPLAY when
// set, otherwise of $DISPLAY, or of :0 when $DISPLAY (the game Xwayland) has no gamescope state. A
// title that pegs the output to a fixed rate (sceVideoOutVrrPegToFixedRate) gets the fixed rate until
// it unpegs.
[[nodiscard]] bool Active();
// The display's refresh rate as gamescope reports it (GAMESCOPE_DISPLAY_REFRESH_RATE_FEEDBACK), its
// highest under VRR; 0 when not known.
[[nodiscard]] uint32_t DisplayHz();
void                   SetPegged(bool pegged);
// Starts reading gamescope's state, once (not with KYTY_VRR=0, or without X).
void Start();

} // namespace Libs::VideoOut::Vrr

#endif // EMULATOR_SRC_GRAPHICS_PRESENTATION_VRR_H_
