#ifndef EMULATOR_SRC_LIBS_PADPORTS_H_
#define EMULATOR_SRC_LIBS_PADPORTS_H_

#include <atomic>

namespace Libs::Controller {

// Whether player 1's active host pad has the DualSense's speaker and vibration ports. The controller layer
// sets it whenever the player's device changes; the audio layer reads it to answer AudioOut2PortGetState.
// A DualShock 4 has neither port: a title that is told it does feeds a pad speaker the pad cannot take, its
// Bluetooth output path backs up, and its input stops (PPSA38500, DualShock 4 over Bluetooth).
//
// An inline variable rather than a call into the controller module, so the audio unit tests, which compile
// libAudio2.cpp without the controller, still link; they see the default (no DualSense), which is the
// conservative answer a pad-less host gives.
inline std::atomic<bool> g_pad_ports_are_dualsense {false};

inline bool ActiveControllerHasDualSensePorts() {
	return g_pad_ports_are_dualsense.load(std::memory_order_relaxed);
}

inline void SetActiveControllerHasDualSensePorts(bool on) {
	g_pad_ports_are_dualsense.store(on, std::memory_order_relaxed);
}

} // namespace Libs::Controller

#endif // EMULATOR_SRC_LIBS_PADPORTS_H_
