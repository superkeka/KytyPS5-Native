#include "graphics/native_gpu/nativePassthrough.h"

#include <algorithm>
#include <array>
#include <utility>

namespace Libs::Graphics::NativeGpu {

// The registers the heads SET from the copy, which the plan keeps for it (SafeForms::Options::keep_ctx): every context
// register a head does not LOAD (PA_SC_SHADER_CONTROL) and the color targets' base, extension and info, which the
// display-DCC check reads, with their DCC base, extension, control and ATTRIB3, from which the copy pass learns how a
// video-out buffer is compressed; every SH register a head does not LOAD (COMPUTE_STATIC_THREAD_MGMT_SE0..3). Never
// one whose write is a command or the kernel's, which no head sets either.
const std::bitset<1024>& PassthroughKeepContext() {
	static const std::bitset<1024> bits = [] {
		std::bitset<1024> b;
		for (uint32_t off = 0; off < 1024; off++) {
			// CB_COLORn_BASE, INFO, DCC_CONTROL, DCC_BASE; BASE_EXT, DCC_BASE_EXT, ATTRIB3.
			const uint32_t rel = (off - 0x318u) % 0xFu;
			const bool     cb  = (off >= 0x318u && off < 0x318u + 8u * 0xFu && (rel == 0u || rel == 4u || rel == 6u || rel == 0xDu)) ||
			                (off >= 0x390u && off < 0x398u) || (off >= 0x3A8u && off < 0x3B0u) || (off >= 0x3B8u && off < 0x3C0u);
			b[off] = cb || HeadSetsContext(off);
		}
		return b;
	}();
	return bits;
}

const std::bitset<1024>& PassthroughKeepSh() {
	static const std::bitset<1024> bits = [] {
		std::bitset<1024> b;
		for (uint32_t off = 0; off < 1024; off++) {
			b[off] = HeadSetsSh(off);
		}
		return b;
	}();
	return bits;
}

const char* PassthroughLayout::Lay(const SafeForms::Plan& plan, uint64_t stop, const Guest& guest, std::vector<uint32_t>* stream, bool mec) {
	stream->clear();
	spans.clear();
	waits.clear();
	regs.clear();
	m_ranges.clear();
	size_t     w = 0, k = 0;
	uint64_t   skip_to = 0; // a WaitUntilSafe's group ends here: the segment after it starts here
	uint64_t   group_from = 0; // and the part the segment holds starts here
	auto copy = [&](uint64_t va, uint32_t dw) {
		const size_t at = stream->size();
		stream->resize(at + dw);
		return dw == 0 || guest.read(va, stream->data() + at, 4ull * dw) == 4ull * dw;
	};
	for (uint32_t i = 0; i < plan.items.size(); i++) {
		const SafeForms::PlanItem& it = plan.items[i];
		switch (it.kind) {
			case SafeForms::Item::Segment: {
				uint64_t va = it.va;
				uint32_t dw = it.dw;
				if (skip_to != 0) {
					if (va != group_from || skip_to > va + 4ull * dw) {
						return "a WaitUntilSafe's end tag not in the segment after it";
					}
					dw -= static_cast<uint32_t>((skip_to - va) / 4u);
					va = skip_to;
				}
				skip_to = 0;
				DirectSpan sp;
				sp.dw         = static_cast<uint32_t>(stream->size());
				sp.guest_dw   = dw;
				sp.va         = va;
				sp.wait_first = static_cast<uint32_t>(waits.size());
				sp.reg_first  = static_cast<uint32_t>(regs.size());
				for (; w < plan.segment_waits.size() && plan.segment_waits[w].item <= i; w++) {
					const SafeForms::PlanWait& pw = plan.segment_waits[w];
					if (pw.item != i || pw.va < va) {
						continue; // in the group a WaitUntilSafe took
					}
					DirectWait d;
					d.va         = pw.va;
					d.dw         = pw.packet_dw;
					d.after      = pw.kind == SafeForms::Item::AfterWait;
					d.cut        = d.after;
					d.w.addr     = pw.addr;
					d.w.ref      = pw.ref;
					d.w.mask     = pw.mask;
					d.w.function = pw.control & 7u;
					d.w.wide     = pw.wide;
					d.w.pfp      = !mec && ((pw.control >> 8u) & 1u) != 0;
					waits.push_back(d);
				}
				for (; k < plan.regs.size() && plan.regs[k].item <= i; k++) {
					const SafeForms::PlanReg& r = plan.regs[k];
					if (r.item == i) {
						regs.push_back({static_cast<uint8_t>(r.space), r.reg, r.value});
					}
				}
				sp.wait_count = static_cast<uint32_t>(waits.size()) - sp.wait_first;
				sp.reg_count  = static_cast<uint32_t>(regs.size()) - sp.reg_first;
				if (dw == 0) {
					break; // the group took all of it
				}
				if (!guest.gpu_mapped(va) || !guest.gpu_mapped(va + 4ull * dw - 4)) {
					return "a segment in memory the GPU VM does not map";
				}
				spans.push_back(sp);
				break;
			}
			case SafeForms::Item::Interrupt:
			case SafeForms::Item::Packet:
				if (!copy(it.va, it.dw)) {
					return "a cut could not be read";
				}
				break;
			case SafeForms::Item::Context:
				if (!it.cond && it.ctx == SafeForms::kSlotEmpty && (it.detail & 0xfu) == 2u) {
					empty_pops++;
					break;
				}
				if (!copy(it.va, it.dw)) {
					return "a cut could not be read";
				}
				break;
			case SafeForms::Item::WaitUntilSafe: {
				std::array<uint32_t, 32> g {};
				const uint64_t got   = guest.read(it.va, g.data(), sizeof(g)) / 4u;
				const uint32_t group = WaitFlipGroupDw(std::span<const uint32_t>(g.data(), static_cast<size_t>(got)), 0);
				const uint32_t dw    = std::max(group, it.dw);
				if (!copy(it.va, dw)) {
					return "a cut could not be read";
				}
				skip_to    = dw > it.dw ? it.va + 4ull * dw : 0;
				group_from = it.va + 4ull * it.dw;
				break;
			}
			case SafeForms::Item::GateWait:
				// A wait on a word the CPU writes, or no GPU work was seen writing: the forwarder walks it as written
				// (a GPU writer ahead in the ring runs it on the GPU, else the rest is held on the CPU until memory
				// meets it, with GL2 written back before and invalidated after the gate).
			case SafeForms::Item::GateLod:
				// GET_LOD_STATS: never on the GPU; the tracker fills the report once the GPU is past it.
				if (!copy(it.va, it.dw)) {
					return "a cut could not be read";
				}
				gate_items[it.kind == SafeForms::Item::GateWait ? 0 : 1]++;
				break;
			case SafeForms::Item::Table:
				// A register table the CP may not load as written: the forwarder loads it (as written when it can, else
				// as SETs), and its copy takes the registers.
				if (!copy(it.va, it.dw)) {
					return "a cut could not be read";
				}
				break;
			case SafeForms::Item::CondBegin:
				if (!copy(it.va, it.dw)) {
					return "a cut could not be read";
				}
				m_ranges.push_back(stream->size());
				break;
			case SafeForms::Item::CondEnd: {
				// Its count is what the stream has for the range; the filler parts the spans in it from those after it.
				stream->push_back(0xffff1000u);
				const size_t from = m_ranges.back();
				m_ranges.pop_back();
				if (stream->size() - from > 0x3fffu) {
					return "a COND_EXEC range whose cuts are more than its count can say";
				}
				(*stream)[from - 1u] = static_cast<uint32_t>(stream->size() - from);
				break;
			}
			case SafeForms::Item::Rewind: gate_items[2]++; break; // valid at the scan: the CP never runs it
			case SafeForms::Item::GateRewind:
				// Not valid yet, or where the worker cut the job (FindRewindStop, down a chain): the plan ends here, and
				// the rest is the next job, planned once the title sets it valid. A REWIND not valid anywhere else would
				// leave what follows it to nobody.
				if (i + 1 != plan.items.size()) {
					return "a REWIND gate inside the plan";
				}
				if (it.va != stop) {
					return "a REWIND not valid where the job was not cut";
				}
				gate_items[3]++;
				if (plan.stop_valid) {
					stop_valid++;
				}
				break;
			case SafeForms::Item::Call:
			case SafeForms::Item::Chain:
			case SafeForms::Item::AfterWait: break;
			default: return "a cut the passthrough does not lay out";
		}
	}
	if (skip_to != 0) {
		return "a WaitUntilSafe group past the plan's segments";
	}
	return nullptr;
}

} // namespace Libs::Graphics::NativeGpu
