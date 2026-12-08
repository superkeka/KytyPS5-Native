#ifndef EMULATOR_INCLUDE_EMULATOR_STEAM_GRIP_HAPTICS_H_
#define EMULATOR_INCLUDE_EMULATOR_STEAM_GRIP_HAPTICS_H_

#include <cstdint>

// A title's DualSense haptics (the pad's vibration audio port) play on the grip actuators of a Steam Controller (2026)
// as PCM, instead of being reduced to the rumble motors. On by default; KYTY_STEAM_GRIP_HAPTICS=0 turns it off.
// Only for a pad SDL reports as 28DE:1302 (USB) or 28DE:1304 (wireless dongle), on that pad's own hidraw node (SDL's
// path for it, checked for the ids and output report 0x88), so with several Steam Controllers each plays its own.
// Bluetooth (28DE:1303) is not measured on Linux and keeps the rumble. Protocol (reports 0x86 / 0x88, mu-law,
// 31 samples per grip, rates) from RenHDrum's research
// (docs/research/08-steam-controller-haptics.md, measured by iafx; LiveHaptics); the code is Kyty's own.
namespace Libs::Controller::SteamGrip {

// Whether `controller` (an SDL joystick instance id) is a Steam Controller (2026) whose grips take the haptics.
bool Claims(int controller);
// Queues `frames` stereo frames (left, right; already scaled by the title's volume) at `freq` Hz. Returns the
// microseconds they cover, or 0 when the grips did not take them.
uint64_t Queue(int controller, const float* stereo, uint32_t frames, uint32_t freq);
// Whether the grips played haptics in the last 250 ms (the pad's rumble motors are left alone meanwhile).
bool Busy(int controller);
void Shutdown();

} // namespace Libs::Controller::SteamGrip

#endif // EMULATOR_INCLUDE_EMULATOR_STEAM_GRIP_HAPTICS_H_
