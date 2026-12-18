#include "graphics/presentation/displayVblank.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>

#if defined(__linux__)
#include <drm/drm.h>
#include <drm/drm_mode.h>
#include <fcntl.h>
#include <sys/ioctl.h>
#include <unistd.h>
#endif

namespace Libs::VideoOut::DisplayVblank {

double Lead() {
	static const double lead = [] {
		const char* v = std::getenv("KYTY_VBLANK_LEAD_MS");
		return (v == nullptr || v[0] == '\0' ? 6.0 : std::atof(v)) * 1e-3;
	}();
	return lead;
}

#if defined(__linux__)

namespace {

// The display controller that drives the screen: the first active CRTC of a DRM card. Its vblank counter
// and the time of its last vblank are readable without being the DRM master. Used by the vblank thread only.
struct Crtc {
	int      fd       = -1;
	uint32_t id       = 0;
	bool     searched = false;
	uint64_t base_seq = 0; // the reading the period is measured from
	uint64_t base_ns  = 0;
	double   period   = 0;

	static bool Sequence(int card, uint32_t crtc, drm_crtc_get_sequence* seq) {
		*seq         = {};
		seq->crtc_id = crtc;
		return ::ioctl(card, DRM_IOCTL_CRTC_GET_SEQUENCE, seq) == 0 && seq->active != 0 && seq->sequence_ns != 0;
	}

	void Find() {
		searched = true;
		for (int card = 0; card < 4 && fd < 0; card++) {
			const int c = ::open(("/dev/dri/card" + std::to_string(card)).c_str(), O_RDWR | O_CLOEXEC);
			if (c < 0) {
				continue;
			}
			uint32_t          crtcs[16] = {};
			drm_mode_card_res res {};
			res.crtc_id_ptr = reinterpret_cast<uintptr_t>(crtcs);
			res.count_crtcs = 16;
			if (::ioctl(c, DRM_IOCTL_MODE_GETRESOURCES, &res) == 0) {
				for (uint32_t i = 0; i < res.count_crtcs && i < 16 && fd < 0; i++) {
					drm_crtc_get_sequence seq {};
					if (Sequence(c, crtcs[i], &seq)) {
						fd = c;
						id = crtcs[i];
						std::fprintf(stderr, "video out: the vblank timer follows the display (card%d, CRTC %u), %.1f ms ahead of its vblank\n",
						             card, id, Lead() * 1e3);
					}
				}
			}
			if (fd != c) {
				::close(c);
			}
		}
	}
};

} // namespace

bool Read(Reading* out) {
	static Crtc crtc;
	if (!crtc.searched) {
		crtc.Find();
	}
	if (crtc.fd < 0) {
		return false;
	}
	drm_crtc_get_sequence seq {};
	if (!Crtc::Sequence(crtc.fd, crtc.id, &seq)) {
		crtc.base_seq = 0; // the display is off or its mode is changing: measure again once it is back
		crtc.period   = 0;
		return false;
	}
	// The period over up to ten seconds of vblanks; a jump of the counter or the clock starts it over.
	const uint64_t vblanks = seq.sequence - crtc.base_seq;
	if (crtc.base_seq == 0 || seq.sequence < crtc.base_seq || static_cast<uint64_t>(seq.sequence_ns) <= crtc.base_ns) {
		crtc.base_seq = seq.sequence;
		crtc.base_ns  = static_cast<uint64_t>(seq.sequence_ns);
	} else if (vblanks >= 4) {
		const double period = static_cast<double>(static_cast<uint64_t>(seq.sequence_ns) - crtc.base_ns) * 1e-9 / static_cast<double>(vblanks);
		if (period < 1.0 / 500.0 || period > 1.0 / 20.0) {
			crtc.base_seq = 0;
			crtc.period   = 0;
			return false;
		}
		crtc.period = period;
		if (vblanks >= 600) {
			crtc.base_seq = seq.sequence;
			crtc.base_ns  = static_cast<uint64_t>(seq.sequence_ns);
		}
	}
	if (crtc.period <= 0) {
		return false;
	}
	out->vblank = static_cast<double>(seq.sequence_ns) * 1e-9;
	out->period = crtc.period;
	return true;
}

#else

bool Read(Reading*) {
	return false;
}

#endif

} // namespace Libs::VideoOut::DisplayVblank
