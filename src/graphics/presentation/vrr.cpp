#include "graphics/presentation/vrr.h"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <mutex>

#if defined(KYTY_DIRECT_PRESENT) && KYTY_DIRECT_PRESENT
#include <algorithm>
#include <chrono>
#include <cstring>
#include <string>
#include <thread>
#include <vector>
#include <xcb/xcb.h>
#endif

namespace Libs::VideoOut::Vrr {

namespace {

std::atomic<bool>     g_gamescope_vrr {false};
std::atomic<uint32_t> g_display_hz {0};
std::atomic<bool>     g_pegged {false};
std::once_flag        g_started;

// KYTY_VRR: -1 unset (follow gamescope), 0 off, 1 on.
int Mode() {
	static const int mode = [] {
		const char* v = std::getenv("KYTY_VRR");
		if (v == nullptr || v[0] == '\0') {
			return -1;
		}
		return v[0] == '0' ? 0 : 1;
	}();
	return mode;
}

#if defined(KYTY_DIRECT_PRESENT) && KYTY_DIRECT_PRESENT

xcb_atom_t Atom(xcb_connection_t* conn, const char* name) {
	auto* reply = xcb_intern_atom_reply(conn, xcb_intern_atom(conn, 0, static_cast<uint16_t>(std::strlen(name)), name),
	                                    nullptr);
	if (reply == nullptr) {
		return XCB_ATOM_NONE;
	}
	const xcb_atom_t atom = reply->atom;
	std::free(reply);
	return atom;
}

// A CARDINAL of the root window; false when it is not set.
bool Cardinal(xcb_connection_t* conn, xcb_window_t root, xcb_atom_t atom, uint32_t* value) {
	auto* reply = xcb_get_property_reply(conn, xcb_get_property(conn, 0, root, atom, XCB_ATOM_CARDINAL, 0, 1), nullptr);
	if (reply == nullptr) {
		return false;
	}
	const bool ok = reply->format == 32 && xcb_get_property_value_length(reply) >= 4;
	if (ok) {
		std::memcpy(value, xcb_get_property_value(reply), sizeof(*value));
	}
	std::free(reply);
	return ok;
}

// gamescope's root window on one X display, on a connection of its own (xcb is thread-safe; SDL's Xlib
// display stays the window's).
struct Root {
	xcb_connection_t* conn     = nullptr;
	xcb_window_t      root     = 0;
	xcb_atom_t        feedback = XCB_ATOM_NONE;
	xcb_atom_t        refresh  = XCB_ATOM_NONE;
	std::string       name;

	bool Connect(const std::string& display) {
		conn = xcb_connect(display.c_str(), nullptr);
		if (xcb_connection_has_error(conn) != 0) {
			Close();
			return false;
		}
		const xcb_screen_t* screen = xcb_setup_roots_iterator(xcb_get_setup(conn)).data;
		if (screen == nullptr) {
			Close();
			return false;
		}
		root     = screen->root;
		feedback = Atom(conn, "GAMESCOPE_VRR_FEEDBACK");
		refresh  = Atom(conn, "GAMESCOPE_DISPLAY_REFRESH_RATE_FEEDBACK");
		name     = display;
		return true;
	}
	void Close() {
		if (conn != nullptr) {
			xcb_disconnect(conn);
		}
		conn = nullptr;
	}
	// gamescope keeps its state on this root window.
	bool HasState() {
		uint32_t value = 0;
		return Cardinal(conn, root, refresh, &value) || Cardinal(conn, root, feedback, &value);
	}
};

// Where gamescope keeps its state: KYTYPS5_ROOT_DISPLAY (the launcher's name for gamescope's root
// Xwayland) when set; otherwise $DISPLAY, or :0 when $DISPLAY's root has none of it (a title on the
// game Xwayland of gamescope, whose state is on its first one). Empty: no X display at all.
Root FindRoot() {
	std::vector<std::string> names;
	if (const char* forced = std::getenv("KYTYPS5_ROOT_DISPLAY"); forced != nullptr && forced[0] != '\0') {
		names.emplace_back(forced);
	} else {
		if (const char* display = std::getenv("DISPLAY"); display != nullptr && display[0] != '\0') {
			names.emplace_back(display);
		}
		if (std::find(names.begin(), names.end(), ":0") == names.end()) {
			names.emplace_back(":0");
		}
	}
	Root found;
	for (const auto& name: names) {
		Root root;
		if (!root.Connect(name)) {
			continue;
		}
		if (root.HasState()) {
			found.Close();
			return root;
		}
		if (found.conn == nullptr) {
			found = root;
		} else {
			root.Close();
		}
	}
	return found;
}

void Poll() {
	bool     logged   = false;
	bool     last_vrr = false;
	uint32_t last_hz  = 0;
	for (;;) {
		Root root = FindRoot();
		if (root.conn == nullptr) {
			break;
		}
		// Without gamescope's state on any display, the search runs again every 10 s (gamescope may
		// come up later); on the display that has it, polling goes on as long as the connection.
		const bool has_state = root.HasState();
		for (int polls = 0; xcb_connection_has_error(root.conn) == 0 && (has_state || polls < 10); polls++) {
			uint32_t   in_use = 0;
			uint32_t   hz     = 0;
			const bool vrr    = Cardinal(root.conn, root.root, root.feedback, &in_use) && in_use != 0;
			if (!Cardinal(root.conn, root.root, root.refresh, &hz)) {
				hz = 0;
			}
			g_display_hz.store(hz, std::memory_order_relaxed);
			g_gamescope_vrr.store(vrr, std::memory_order_relaxed);
			if (!logged || vrr != last_vrr || hz != last_hz) {
				std::fprintf(stderr, "video out: gamescope reports VRR %s, display at %u Hz (root window of %s)%s\n",
				             vrr ? "in use" : "not in use", hz, root.name.c_str(),
				             Mode() == 1 ? " (KYTY_VRR=1: VRR timing on)" : (vrr ? ": flips are timed for VRR" : ""));
				logged   = true;
				last_vrr = vrr;
				last_hz  = hz;
			}
			std::this_thread::sleep_for(std::chrono::seconds(1));
		}
		const bool lost = xcb_connection_has_error(root.conn) != 0;
		root.Close();
		if (lost) {
			break;
		}
	}
	g_gamescope_vrr.store(false, std::memory_order_relaxed);
	g_display_hz.store(0, std::memory_order_relaxed);
	if (logged) {
		std::fprintf(stderr, "video out: the connection to gamescope's root window is lost\n");
	}
}

#endif

} // namespace

bool Active() {
	if (g_pegged.load(std::memory_order_relaxed)) {
		return false;
	}
	const int mode = Mode();
	return mode == 1 || (mode < 0 && g_gamescope_vrr.load(std::memory_order_relaxed));
}

uint32_t DisplayHz() {
	return g_display_hz.load(std::memory_order_relaxed);
}

void SetPegged(bool pegged) {
	if (g_pegged.exchange(pegged, std::memory_order_relaxed) != pegged && Mode() != 0) {
		std::fprintf(stderr, "video out: the title %s the output %s a fixed rate\n", pegged ? "pegs" : "unpegs",
		             pegged ? "to" : "from");
	}
}

void Start() {
	std::call_once(g_started, [] {
		if (Mode() == 1) {
			std::fprintf(stderr, "video out: KYTY_VRR=1: flips are timed for VRR\n");
		}
#if defined(KYTY_DIRECT_PRESENT) && KYTY_DIRECT_PRESENT
		if (Mode() != 0 && (std::getenv("DISPLAY") != nullptr || std::getenv("KYTYPS5_ROOT_DISPLAY") != nullptr)) {
			// Never joined: a connection that blocks holds only this thread, until the process ends.
			std::thread(Poll).detach();
		}
#endif
	});
}

} // namespace Libs::VideoOut::Vrr
