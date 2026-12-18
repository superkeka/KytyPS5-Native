#include "libs/agc.h"
#include "libs/agcDiff.h"

#include "common/assert.h"
#include "common/emulatorConfig.h"
#include "common/file.h"
#include "common/logging/log.h"
#include "common/singleton.h"
#include "common/stringUtils.h"
#include "graphics/guest_gpu/command_processor/commandProcessor.h"
#include "graphics/guest_gpu/gpu_defs.h"
#include "graphics/guest_gpu/graphicsRun.h"
#include "graphics/guest_gpu/hardwareContext.h"
#include "graphics/guest_gpu/pm4.h"
#include "graphics/guest_gpu/tile.h"
#include "graphics/host_gpu/renderer/render.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "graphics/host_gpu/renderer/sync.h"
#include "graphics/native_gpu/nativePm4.h"
#include "graphics/native_gpu/nativeSafeForms.h"
#include "graphics/native_gpu/nativeShadow.h"
#include "graphics/presentation/presenter.h"
#include "graphics/presentation/renderDoc.h"
#include "graphics/presentation/videoOut.h"
#include "graphics/presentation/window.h"
#include "graphics/shader/shader.h"
#include "kernel/memory.h"
#include "kernel/pthread.h"
#include "libs/errno.h"
#include "libs/libs.h"
#include "loader/runtimeLinker.h"
#include "loader/systemContent.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bitset>
#include <cmath>
#include <csetjmp>
#include <cstdarg>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace Libs::Graphics {

static RenderContext* g_renderer = nullptr;

namespace Gen5Driver {

static constexpr uint64_t DriverDmemBase = 0x0fe0000000ull;
static constexpr uint32_t DriverDmemSize = 0x200000;
static constexpr uint32_t AgcDmemOffset  = 0x40000;
// The active-workload masks, one u64 per workload stream (32): libSceAgcDriver's sub-region 2 of
// this region (offset 0x3a000, 0x200 bytes, in the 2 MiB layout), zeroed with the region.
static constexpr uint32_t WorkloadDmemOffset = 0x3a000;

struct DriverDmem {
	std::mutex mutex;
	int64_t    physical_offset = -1;
};

static DriverDmem g_driver_dmem;
static void ReleaseDmem();

} // namespace Gen5Driver

// Logs each call's arguments when true.
static constexpr bool TraceCalls = false;

template <typename... Args>
static void AgcTrace(const char* format, const Args&... args) {
	if constexpr (TraceCalls) {
		LOGF(format, args...);
	}
}

void Initialize() {
	// Some games lock up if this is not called first
	if (Config::RenderDocEnabled()) {
		RenderDocInit();
	}

	auto width  = Config::GetScreenWidth();
	auto height = Config::GetScreenHeight();

	auto& presenter = WindowInit(width, height);
	auto& video_out = VideoOut::VideoOutInit(width, height, presenter);
	g_renderer      = &presenter.Renderer();
	g_renderer->InitializeGpu(&video_out);
	// BC-250 native labels raise EOP interrupts and write timestamps from their tracker thread.
	NativeGpu::ShadowSetHost([](int event_id, uint32_t context_id) { g_renderer->TriggerInterrupt(event_id, context_id); },
	                         [] { return Sync::ReadReferenceClock(); });
	NativeGpu::ShadowSetFlipHost([](int handle, int index, int flip_mode, int64_t flip_arg) {
		g_renderer->GetGpu().SubmitEopFlip(handle, index, flip_mode, flip_arg);
	});
	// The GPU order of the flip releases so far, for the WaitUntilSafeForRendering pads of a native
	// command buffer's CPU tail (the flips whose release ran before the wait hold its buffer).
	NativeGpu::ShadowSetEopFlipOrderHost([] { return g_renderer->GetVideoOut().EopFlipOrder(); });
	// The copy of an EOP flip's frame is queued when its command buffer went to the GPU, not at its interrupt.
	NativeGpu::ShadowSetFlipAheadHost([](uint32_t ctx) { return g_renderer->GetVideoOut().EopFlipAhead(ctx); });
	// Native driver module startup reserves its DMEM before the guest can allocate it.
	EXIT_IF(Gen5Driver::Initialize() != OK);
	ShaderInit();
}

void Shutdown() {
	EXIT_IF(g_renderer == nullptr);
	g_renderer->ShutdownGpu();
	Gen5Driver::ReleaseDmem();
	VideoOut::VideoOutShutdown();
	WindowShutdown();
	g_renderer = nullptr;
}

void EmergencyShutdown() {
	NativeGpu::ShadowStopGpu("exit");
}

void GraphicsDbgDumpDcb(const char* type, uint32_t num_dw, const uint32_t* cmd_buffer) {
	EXIT_IF(type == nullptr);

	static std::atomic_int id = 0;

	if (Config::CommandBufferDumpEnabled() && num_dw > 0 && cmd_buffer != nullptr) {
		Common::File f;
		auto         file_name = Config::GetCommandBufferDumpFolder() /
		                         fmt::format("{:04d}_{:04d}_buffer_{}.log",
		                                     g_renderer->GetGpu().GetFrameNum(), id++, type);
		Common::File::CreateDirectories(file_name.parent_path());
		f.Create(file_name);
		if (f.IsInvalid()) {
			auto file_name_text = Common::PathToString(file_name);
			LOGF_COLOR(Log::Color::BrightRed, "Can't create file: %s\n", file_name_text.c_str());
			return;
		}
		Pm4::DumpPm4PacketStream(&f, cmd_buffer, 0, num_dw);
		f.Close();
	}
}

namespace Gen5 {

LIB_NAME("Graphics5", "Graphics5");

struct RegisterDefaults {
	ShaderRegister** tbl0                = nullptr;
	ShaderRegister** tbl1                = nullptr;
	ShaderRegister** tbl2                = nullptr;
	ShaderRegister** tbl3                = nullptr;
	uint32_t         tbl0_register_count = 0;
	uint32_t         tbl1_register_count = 0;
	uint32_t         tbl2_register_count = 0;
	uint32_t         tbl3_register_count = 0;
	uint32_t*        types               = nullptr;
	uint32_t         count               = 0;
};

static_assert(offsetof(RegisterDefaults, count) == 0x38);

struct CompactRegisterDefaults {
	ShaderRegister* tbl0_regs            = nullptr;
	uint32_t        tbl0_register_count  = 0;
	const uint16_t* tbl0_pointer_offsets = nullptr;
	uint32_t        tbl0_pointer_count   = 0;
	ShaderRegister* tbl1_regs            = nullptr;
	uint32_t        tbl1_register_count  = 0;
	const uint16_t* tbl1_pointer_offsets = nullptr;
	uint32_t        tbl1_pointer_count   = 0;
	ShaderRegister* tbl2_regs            = nullptr;
	uint32_t        tbl2_register_count  = 0;
	const uint16_t* tbl2_pointer_offsets = nullptr;
	uint32_t        tbl2_pointer_count   = 0;
	ShaderRegister* tbl3_regs            = nullptr;
	uint32_t        tbl3_register_count  = 0;
	const uint16_t* tbl3_pointer_offsets = nullptr;
	uint32_t        tbl3_pointer_count   = 0;
	uint32_t*       types                = nullptr;
	uint32_t        count                = 0;
};

struct RegisterDefaultsStorage {
	RegisterDefaults             defaults;
	std::vector<ShaderRegister*> tbl0;
	std::vector<ShaderRegister*> tbl1;
	std::vector<ShaderRegister*> tbl2;
	std::vector<ShaderRegister*> tbl3;
	bool                         initialized = false;
};

#include "libs/agcRegisterDefaults.inc"

#include <fmt/format.h>

static constexpr uint32_t GRAPHICS_REGISTER_DEFAULTS_MAX_VERSION      = 13;
static constexpr uint32_t GRAPHICS_REGISTER_DEFAULTS_FALLBACK_VERSION = 13;

static std::mutex g_register_defaults_mutex;

static ShaderRegister** init_register_default_pointer_table(std::vector<ShaderRegister*>* table,
                                                            ShaderRegister*               regs,
                                                            uint32_t        register_count,
                                                            const uint16_t* offsets,
                                                            uint32_t        pointer_count) {
	EXIT_IF(table == nullptr);

	table->clear();
	if (pointer_count == 0) {
		return nullptr;
	}

	EXIT_IF(regs == nullptr);
	EXIT_IF(offsets == nullptr);

	table->resize(pointer_count);
	for (uint32_t i = 0; i < pointer_count; i++) {
		EXIT_IF(offsets[i] >= register_count);
		(*table)[i] = regs + offsets[i];
	}

	return table->data();
}

static RegisterDefaults* get_register_defaults(CompactRegisterDefaults* compact,
                                               RegisterDefaultsStorage* storage) {
	EXIT_IF(compact == nullptr);
	EXIT_IF(storage == nullptr);

	std::lock_guard lock(g_register_defaults_mutex);
	if (!storage->initialized) {
		storage->defaults.tbl0 = init_register_default_pointer_table(
		    &storage->tbl0, compact->tbl0_regs, compact->tbl0_register_count,
		    compact->tbl0_pointer_offsets, compact->tbl0_pointer_count);
		storage->defaults.tbl1 = init_register_default_pointer_table(
		    &storage->tbl1, compact->tbl1_regs, compact->tbl1_register_count,
		    compact->tbl1_pointer_offsets, compact->tbl1_pointer_count);
		storage->defaults.tbl2 = init_register_default_pointer_table(
		    &storage->tbl2, compact->tbl2_regs, compact->tbl2_register_count,
		    compact->tbl2_pointer_offsets, compact->tbl2_pointer_count);
		storage->defaults.tbl3 = init_register_default_pointer_table(
		    &storage->tbl3, compact->tbl3_regs, compact->tbl3_register_count,
		    compact->tbl3_pointer_offsets, compact->tbl3_pointer_count);
		storage->defaults.tbl0_register_count = compact->tbl0_register_count;
		storage->defaults.tbl1_register_count = compact->tbl1_register_count;
		storage->defaults.tbl2_register_count = compact->tbl2_register_count;
		storage->defaults.tbl3_register_count = compact->tbl3_register_count;
		storage->defaults.types               = compact->types;
		storage->defaults.count               = compact->count;
		storage->initialized                  = true;
	}

	return &storage->defaults;
}

static uint32_t normalize_register_defaults_version(uint32_t ver) {
	return ver <= GRAPHICS_REGISTER_DEFAULTS_MAX_VERSION
	           ? ver
	           : GRAPHICS_REGISTER_DEFAULTS_FALLBACK_VERSION;
}

static RegisterDefaults* get_public_register_defaults(uint32_t ver) {
	static RegisterDefaultsStorage storage[GRAPHICS_REGISTER_DEFAULTS_MAX_VERSION + 1] = {};
	const auto                     index = normalize_register_defaults_version(ver);
	return get_register_defaults(g_agc_public_reg_defaults_by_version[index], &storage[index]);
}

std::vector<std::pair<uint32_t, uint32_t>> AgcContextRegisterDefaults() {
	// Table 0 of the public defaults holds the context registers (offsets 0x000..0x3ff); the same
	// register can appear in several state templates, and the first value is taken.
	const CompactRegisterDefaults&             defaults = g_agc_public_reg_defaults_v11;
	std::vector<std::pair<uint32_t, uint32_t>> out;
	std::vector<bool>                          seen(0x400, false);
	for (uint32_t i = 0; i < defaults.tbl0_register_count; i++) {
		const ShaderRegister& reg = defaults.tbl0_regs[i];
		if (reg.offset < seen.size() && !seen[reg.offset]) {
			seen[reg.offset] = true;
			out.emplace_back(reg.offset, reg.value);
		}
	}
	return out;
}

static std::atomic<uint32_t> g_register_defaults_version {UINT32_MAX};

uint32_t AgcRegisterDefaultsVersion() {
	return g_register_defaults_version.load();
}

AgcStartState AgcStartStateDefaults(uint32_t ver) {
	const auto                         index     = normalize_register_defaults_version(ver);
	const CompactRegisterDefaults*     blobs[]   = {g_agc_public_reg_defaults_by_version[index],
	                                                g_agc_internal_reg_defaults_by_version[index]};
	std::map<uint32_t, uint32_t>       spaces[3];
	for (const auto* blob: blobs) {
		const ShaderRegister* regs[]   = {blob->tbl0_regs, blob->tbl1_regs, blob->tbl2_regs};
		const uint32_t        counts[] = {blob->tbl0_register_count, blob->tbl1_register_count,
		                                  blob->tbl2_register_count};
		for (int t = 0; t < 3; t++) {
			for (uint32_t i = 0; regs[t] != nullptr && i < counts[t]; i++) {
				spaces[t][regs[t][i].offset] = regs[t][i].value;
			}
		}
	}
	AgcStartState out;
	out.context.assign(spaces[0].begin(), spaces[0].end());
	out.sh.assign(spaces[1].begin(), spaces[1].end());
	out.uconfig.assign(spaces[2].begin(), spaces[2].end());
	out.version = index;
	return out;
}

static RegisterDefaults* get_internal_register_defaults(uint32_t ver) {
	static RegisterDefaultsStorage storage[GRAPHICS_REGISTER_DEFAULTS_MAX_VERSION + 1] = {};
	const auto                     index = normalize_register_defaults_version(ver);
	return get_register_defaults(g_agc_internal_reg_defaults_by_version[index], &storage[index]);
}

struct CommandBuffer;
static void agc_note_moved(const CommandBuffer* buf, const uint32_t* old_bottom);

struct CommandBuffer {
	using Callback = KYTY_SYSV_ABI bool (*)(CommandBuffer*, uint32_t, void*);

	uint32_t* bottom;
	uint32_t* top;
	uint32_t* cursor_up;
	uint32_t* cursor_down;
	Callback  callback;
	void*     user_data;
	uint32_t  reserved_dw;

	[[nodiscard]] KYTY_SYSV_ABI uint64_t GetAvailableSizeDW() const {
		// Interpret the signed cursor distance as an unsigned 64-bit DWORD count.
		const auto distance = static_cast<int64_t>(reinterpret_cast<uintptr_t>(cursor_down) -
		                                           reinterpret_cast<uintptr_t>(cursor_up));
		const auto available = static_cast<uint64_t>(distance >> 2);
		if (available <= reserved_dw) {
			return 0;
		}
		return available - reserved_dw;
	}

	// libSceAgc's reserve: when the space left (less reserved_dw) is short, the grow callback is asked for
	// reserved_dw + N dwords unless that sum overflows 32 bits. The strict form fails when the callback
	// fails; the soft form (variable-size builders) only checks the space afterwards.
	KYTY_SYSV_ABI bool ReserveDW(uint32_t num_dw, bool strict = true) {
		if (GetAvailableSizeDW() >= num_dw) {
			return true;
		}
		if (static_cast<uint64_t>(reserved_dw) + num_dw > UINT32_MAX || callback == nullptr) {
			LOGF_COLOR(Log::Color::Red,
			           "\t command buffer exhausted: requested = %" PRIu32 ", reserved_dw = %" PRIu32 "\n", num_dw,
			           reserved_dw);
			return false;
		}
		const uint32_t* old_bottom = bottom;
		const bool      result     = callback(this, num_dw + reserved_dw, user_data);
		if (bottom != old_bottom) {
			agc_note_moved(this, old_bottom);
		}
		if ((strict && !result) || GetAvailableSizeDW() < num_dw) {
			LOGF_COLOR(Log::Color::Red,
			           "\t command buffer grow callback failed: requested = %" PRIu32 ", remaining = %" PRIu64
			           ", reserved_dw = %" PRIu32 "\n",
			           num_dw, GetAvailableSizeDW(), reserved_dw);
			return false;
		}
		return true;
	}

	// The packet starts at the cursor rounded up to 4 bytes.
	KYTY_SYSV_ABI uint32_t* AllocateDW(uint32_t size_dw) {
		if (size_dw == 0 || !ReserveDW(size_dw)) {
			return nullptr;
		}
		auto* ret_ptr = reinterpret_cast<uint32_t*>((reinterpret_cast<uintptr_t>(cursor_up) + 3u) & ~uintptr_t {3});
		if (ret_ptr == nullptr) {
			return nullptr;
		}
		cursor_up = ret_ptr + size_dw;
		return ret_ptr;
	}

	// The soft reserve of the variable-size builders: the callback's result is not checked.
	KYTY_SYSV_ABI bool ReserveSoftDW(uint32_t num_dw) { return ReserveDW(num_dw, false); }
};

// libSceAgc's DISPATCH_DIRECT builder (AgcCbDispatch) serves both kinds of command buffer, and a CommandBuffer does not
// say which it is. Every ACB builder notes its buffer here with the memory it writes into; every DCB builder drops its
// buffer's note, and so does a CommandBuffer set over other memory. A grow callback that moves a noted buffer to new
// memory carries the note along. Direct-mapped: a note another ACB evicts only leaves bit 13 in that buffer's next
// dispatches until its next ACB builder call.
namespace {
constexpr size_t kAcbNotes = 256;
struct AcbNote {
	std::atomic<const CommandBuffer*> buf {nullptr};
	std::atomic<const uint32_t*>      bottom {nullptr};
};
AcbNote g_acb_notes[kAcbNotes];

AcbNote& acb_note(const CommandBuffer* buf) {
	const auto v = reinterpret_cast<uintptr_t>(buf);
	return g_acb_notes[((v >> 3u) ^ (v >> 12u)) % kAcbNotes];
}
} // namespace

static void agc_note_acb(const CommandBuffer* buf) {
	if (buf == nullptr) {
		return;
	}
	AcbNote& n = acb_note(buf);
	n.bottom.store(buf->bottom, std::memory_order_relaxed);
	n.buf.store(buf, std::memory_order_release);
}

static bool agc_noted_acb(const CommandBuffer* buf, const uint32_t* bottom) {
	const AcbNote& n = acb_note(buf);
	return n.buf.load(std::memory_order_acquire) == buf && n.bottom.load(std::memory_order_relaxed) == bottom;
}

static void agc_note_dcb(const CommandBuffer* buf) {
	if (buf == nullptr) {
		return;
	}
	AcbNote& n = acb_note(buf);
	if (n.buf.load(std::memory_order_relaxed) == buf) {
		n.buf.store(nullptr, std::memory_order_relaxed);
	}
}

static void agc_note_moved(const CommandBuffer* buf, const uint32_t* old_bottom) {
	if (agc_noted_acb(buf, old_bottom)) {
		agc_note_acb(buf);
	}
}

// In a compute buffer libSceAgc's tag packets are written as their NOP stand-ins (SafeForms::StandInForTag): the stock
// MEC stops its queue on a write to the thread-trace registers.
static void agc_tag_in(uint32_t* packet, bool acb) {
	if (acb) {
		packet[0] = NativeGpu::SafeForms::TagStandInHeader(packet[0]);
	}
}

struct Label {
	volatile uint64_t m_value;
	uint64_t          m_reserved[3];
};

static int agc_init(uint32_t ver, bool from_title);

int KYTY_SYSV_ABI AgcInit(uint32_t* state, uint32_t ver) {
	PRINT_NAME();

	AgcTrace("\t state = 0x%016" PRIx64 "\n"
	         "\t ver   = %u\n",
	         reinterpret_cast<uint64_t>(state), ver);

	if (ver > GRAPHICS_REGISTER_DEFAULTS_MAX_VERSION) {
		LOGF_COLOR(Log::Color::Red, "\t unsupported version %u\n", ver);
	}

	printf("version = %u\n", ver);
	// The first argument is ignored, as libSceAgc does; the call is the title's.
	return agc_init(ver, true);
}

void* KYTY_SYSV_ABI AgcGetRegisterDefaults2(uint32_t ver) {
	PRINT_NAME();

	if (ver > GRAPHICS_REGISTER_DEFAULTS_MAX_VERSION) {
		LOGF_COLOR(Log::Color::Red, "\t unsupported version %u\n", ver);
	}
	return get_public_register_defaults(ver);
}

void* KYTY_SYSV_ABI AgcGetRegisterDefaults2Internal(uint32_t ver) {
	PRINT_NAME();

	if (ver > GRAPHICS_REGISTER_DEFAULTS_MAX_VERSION) {
		LOGF_COLOR(Log::Color::Red, "\t unsupported version %u\n", ver);
	}
	return get_internal_register_defaults(ver);
}

static void dbg_dump_shader(const Shader* h) {
	AgcTrace("\t file_header  = 0x%08" PRIx32 "\n"
	         "\t version      = 0x%08" PRIx32 "\n"
	         "\t user_data    = 0x%016" PRIx64 "\n",
	         h->file_header, h->version, reinterpret_cast<uint64_t>(h->user_data));
	if (h->user_data != nullptr) {
		AgcTrace("\t\t direct_resource_count    = 0x%04" PRIx16 "\n"
		         "\t\t direct_resource_offset   = 0x%016" PRIx64 "\n",
		         h->user_data->direct_resource_count,
		         reinterpret_cast<uint64_t>(h->user_data->direct_resource_offset));
		for (int i = 0; i < static_cast<int>(h->user_data->direct_resource_count); i++) {
			AgcTrace("\t\t\t offset[%02d] = %04" PRIx16 "\n", i,
			         h->user_data->direct_resource_offset[i]);
		}
		for (int imm = 0; imm < 4; imm++) {
			AgcTrace("\t\t sharp_resource_count  [%d] = 0x%04" PRIx16 "\n", imm,
			         h->user_data->sharp_resource_count[imm]);
			AgcTrace("\t\t sharp_resource_offset [%d] = 0x%016" PRIx64 "\n", imm,
			         reinterpret_cast<uint64_t>(h->user_data->sharp_resource_offset[imm]));
			for (int i = 0; i < static_cast<int>(h->user_data->sharp_resource_count[imm]); i++) {
				AgcTrace(
				    "\t\t\t offset_dw[%d] = %04" PRIx16 ", size = %" PRIu16 "\n", i,
				    static_cast<uint16_t>(h->user_data->sharp_resource_offset[imm][i].offset_dw),
				    static_cast<uint16_t>(h->user_data->sharp_resource_offset[imm][i].size));
			}
		}
		AgcTrace("\t\t eud_size_dw    = 0x%04" PRIx16 "\n"
		         "\t\t srt_size_dw    = 0x%04" PRIx16 "\n",
		         h->user_data->eud_size_dw, h->user_data->srt_size_dw);
	}
	AgcTrace("\t code             = 0x%016" PRIx64 "\n"
	         "\t num_cx_registers = 0x%02" PRIx8 "\n"
	         "\t cx_registers     = 0x%016" PRIx64 "\n",
	         reinterpret_cast<uint64_t>(h->code), h->num_cx_registers,
	         reinterpret_cast<uint64_t>(h->cx_registers));
	for (int i = 0; i < static_cast<int>(h->num_cx_registers); i++) {
		AgcTrace("\t\t cx[%d]: offset = %08" PRIx32 ", value = %08" PRIx32 "\n", i,
		         h->cx_registers[i].offset, h->cx_registers[i].value);
	}
	AgcTrace("\t num_sh_registers = 0x%02" PRIx8 "\n"
	         "\t sh_registers     = 0x%016" PRIx64 "\n",
	         h->num_sh_registers, reinterpret_cast<uint64_t>(h->sh_registers));
	for (int i = 0; i < static_cast<int>(h->num_sh_registers); i++) {
		AgcTrace("\t\t sh[%d]: offset = %08" PRIx32 ", value = %08" PRIx32 "\n", i,
		         h->sh_registers[i].offset, h->sh_registers[i].value);
	}
	AgcTrace("\t specials                          = 0x%016" PRIx64 "\n",
	         reinterpret_cast<uint64_t>(h->specials));
	AgcTrace("\t\t ge_cntl:              offset = %08" PRIx32 ", value = %08" PRIx32 "\n",
	         h->specials->ge_cntl.offset, h->specials->ge_cntl.value);
	AgcTrace("\t\t vgt_shader_stages_en: offset = %08" PRIx32 ", value = %08" PRIx32 "\n",
	         h->specials->vgt_shader_stages_en.offset, h->specials->vgt_shader_stages_en.value);
	AgcTrace("\t\t vgt_gs_out_prim_type: offset = %08" PRIx32 ", value = %08" PRIx32 "\n",
	         h->specials->vgt_gs_out_prim_type.offset, h->specials->vgt_gs_out_prim_type.value);
	AgcTrace("\t\t ge_user_vgpr_en:      offset = %08" PRIx32 ", value = %08" PRIx32 "\n",
	         h->specials->ge_user_vgpr_en.offset, h->specials->ge_user_vgpr_en.value);
	AgcTrace("\t\t dispatch_modifier = %08" PRIx32 "\n", h->specials->dispatch_modifier);
	AgcTrace("\t\t user_data_range: start = %08" PRIx32 ", end = %08" PRIx32 "\n",
	         h->specials->user_data_range.start, h->specials->user_data_range.end);
	AgcTrace("\t\t draw_modifier: enbl_start_vertex_offset   = %08" PRIx32 "\n"
	         "\t\t draw_modifier: enbl_start_index_offset    = %08" PRIx32 "\n"
	         "\t\t draw_modifier: enbl_start_instance_offset = %08" PRIx32 "\n"
	         "\t\t draw_modifier: enbl_draw_index            = %08" PRIx32 "\n"
	         "\t\t draw_modifier: enbl_user_vgprs            = %08" PRIx32 "\n"
	         "\t\t draw_modifier: render_target_slice_offset = %08" PRIx32 "\n"
	         "\t\t draw_modifier: fuse_draws                 = %08" PRIx32 "\n"
	         "\t\t draw_modifier: compiler_flags             = %08" PRIx32 "\n"
	         "\t\t draw_modifier: is_default                 = %08" PRIx32 "\n"
	         "\t\t draw_modifier: reserved                   = %08" PRIx32 "\n"
	         "\t num_input_semantics               = 0x%08" PRIx32 "\n"
	         "\t input_semantics                   = 0x%016" PRIx64 "\n",
	         static_cast<uint32_t>(h->specials->draw_modifier.enbl_start_vertex_offset),
	         static_cast<uint32_t>(h->specials->draw_modifier.enbl_start_index_offset),
	         static_cast<uint32_t>(h->specials->draw_modifier.enbl_start_instance_offset),
	         static_cast<uint32_t>(h->specials->draw_modifier.enbl_draw_index),
	         static_cast<uint32_t>(h->specials->draw_modifier.enbl_user_vgprs),
	         static_cast<uint32_t>(h->specials->draw_modifier.render_target_slice_offset),
	         static_cast<uint32_t>(h->specials->draw_modifier.fuse_draws),
	         static_cast<uint32_t>(h->specials->draw_modifier.compiler_flags),
	         static_cast<uint32_t>(h->specials->draw_modifier.is_default),
	         static_cast<uint32_t>(h->specials->draw_modifier.reserved), h->num_input_semantics,
	         reinterpret_cast<uint64_t>(h->input_semantics));
	for (int i = 0; i < static_cast<int>(h->num_input_semantics); i++) {
		AgcTrace("\t\t input_semantics[%d]: semantic         = %08" PRIx32 "\n"
		         "\t\t input_semantics[%d]: hardware_mapping = %08" PRIx32 "\n"
		         "\t\t input_semantics[%d]: size_in_elements = %08" PRIx32 "\n"
		         "\t\t input_semantics[%d]: is_f16           = %08" PRIx32 "\n"
		         "\t\t input_semantics[%d]: is_flat_shaded   = %08" PRIx32 "\n"
		         "\t\t input_semantics[%d]: is_linear        = %08" PRIx32 "\n"
		         "\t\t input_semantics[%d]: is_custom        = %08" PRIx32 "\n"
		         "\t\t input_semantics[%d]: static_vb_index  = %08" PRIx32 "\n"
		         "\t\t input_semantics[%d]: static_attribute = %08" PRIx32 "\n"
		         "\t\t input_semantics[%d]: reserved         = %08" PRIx32 "\n"
		         "\t\t input_semantics[%d]: default_value    = %08" PRIx32 "\n"
		         "\t\t input_semantics[%d]: default_value_hi = %08" PRIx32 "\n",
		         i, static_cast<uint32_t>(h->input_semantics[i].semantic), i,
		         static_cast<uint32_t>(h->input_semantics[i].hardware_mapping), i,
		         static_cast<uint32_t>(h->input_semantics[i].size_in_elements), i,
		         static_cast<uint32_t>(h->input_semantics[i].is_f16), i,
		         static_cast<uint32_t>(h->input_semantics[i].is_flat_shaded), i,
		         static_cast<uint32_t>(h->input_semantics[i].is_linear), i,
		         static_cast<uint32_t>(h->input_semantics[i].is_custom), i,
		         static_cast<uint32_t>(h->input_semantics[i].static_vb_index), i,
		         static_cast<uint32_t>(h->input_semantics[i].static_attribute), i,
		         static_cast<uint32_t>(h->input_semantics[i].reserved), i,
		         static_cast<uint32_t>(h->input_semantics[i].default_value), i,
		         static_cast<uint32_t>(h->input_semantics[i].default_value_hi));
	}
	AgcTrace("\t num_output_semantics              = 0x%04" PRIx16 "\n"
	         "\t output_semantics                  = 0x%016" PRIx64 "\n",
	         h->num_output_semantics, reinterpret_cast<uint64_t>(h->output_semantics));
	for (int i = 0; i < static_cast<int>(h->num_output_semantics); i++) {
		AgcTrace("\t\t output_semantics[%d]: semantic         = %08" PRIx32 "\n"
		         "\t\t output_semantics[%d]: hardware_mapping = %08" PRIx32 "\n"
		         "\t\t output_semantics[%d]: size_in_elements = %08" PRIx32 "\n"
		         "\t\t output_semantics[%d]: is_f16           = %08" PRIx32 "\n"
		         "\t\t output_semantics[%d]: is_flat_shaded   = %08" PRIx32 "\n"
		         "\t\t output_semantics[%d]: is_linear        = %08" PRIx32 "\n"
		         "\t\t output_semantics[%d]: is_custom        = %08" PRIx32 "\n"
		         "\t\t output_semantics[%d]: static_vb_index  = %08" PRIx32 "\n"
		         "\t\t output_semantics[%d]: static_attribute = %08" PRIx32 "\n"
		         "\t\t output_semantics[%d]: reserved         = %08" PRIx32 "\n"
		         "\t\t output_semantics[%d]: default_value    = %08" PRIx32 "\n"
		         "\t\t output_semantics[%d]: default_value_hi = %08" PRIx32 "\n",
		         i, static_cast<uint32_t>(h->output_semantics[i].semantic), i,
		         static_cast<uint32_t>(h->output_semantics[i].hardware_mapping), i,
		         static_cast<uint32_t>(h->output_semantics[i].size_in_elements), i,
		         static_cast<uint32_t>(h->output_semantics[i].is_f16), i,
		         static_cast<uint32_t>(h->output_semantics[i].is_flat_shaded), i,
		         static_cast<uint32_t>(h->output_semantics[i].is_linear), i,
		         static_cast<uint32_t>(h->output_semantics[i].is_custom), i,
		         static_cast<uint32_t>(h->output_semantics[i].static_vb_index), i,
		         static_cast<uint32_t>(h->output_semantics[i].static_attribute), i,
		         static_cast<uint32_t>(h->output_semantics[i].reserved), i,
		         static_cast<uint32_t>(h->output_semantics[i].default_value), i,
		         static_cast<uint32_t>(h->output_semantics[i].default_value_hi));
	}
	AgcTrace("\t header_size                       = 0x%08" PRIx32 "\n"
	         "\t shader_size                       = 0x%08" PRIx32 "\n"
	         "\t embedded_constant_buffer_size_dqw = 0x%08" PRIx32 "\n"
	         "\t target                            = 0x%08" PRIx32 "\n"
	         "\t scratch_size_dw_per_thread        = 0x%04" PRIx16 "\n"
	         "\t special_sizes_bytes               = 0x%04" PRIx16 "\n"
	         "\t type                              = 0x%02" PRIx8 "\n",
	         h->header_size, h->shader_size, h->embedded_constant_buffer_size_dqw, h->target,
	         h->scratch_size_dw_per_thread, h->special_sizes_bytes, h->type);
}

static constexpr int GRAPHICS5_ERROR_INVALID_SHADER_PROGRAM = static_cast<int>(0x8a6c0005u);
static constexpr int GRAPHICS5_ERROR_INVALID_SHADER_HALVES  = static_cast<int>(0x8a6c0008u);

static bool get_shader_program_address_register(uint8_t type, uint32_t* lo_offset) {
	if (lo_offset == nullptr) {
		return false;
	}

	switch (static_cast<Prospero::ShaderBinaryType>(type)) {
		case Prospero::ShaderBinaryType::kCs: *lo_offset = Pm4::COMPUTE_PGM_LO; return true;
		case Prospero::ShaderBinaryType::kPs: *lo_offset = Pm4::SPI_SHADER_PGM_LO_PS; return true;
		case Prospero::ShaderBinaryType::kGs: *lo_offset = Pm4::SPI_SHADER_PGM_LO_ES; return true;
		case Prospero::ShaderBinaryType::kHs: *lo_offset = Pm4::SPI_SHADER_PGM_LO_LS; return true;
		case Prospero::ShaderBinaryType::kGsBack:
			*lo_offset = Pm4::SPI_SHADER_PGM_LO_GS;
			return true;
		case Prospero::ShaderBinaryType::kHsBack:
			*lo_offset = Pm4::SPI_SHADER_PGM_LO_HS;
			return true;
		case Prospero::ShaderBinaryType::kGsFront:
		case Prospero::ShaderBinaryType::kHsFront:
		case Prospero::ShaderBinaryType::kFs: return false;
	}

	return false;
}

static int patch_program_address_register(ShaderRegister* regs, uint32_t num_regs, uint8_t type,
                                          uint64_t base) {
	uint32_t lo_offset = 0;
	if (!get_shader_program_address_register(type, &lo_offset)) {
		return OK;
	}

	if (regs == nullptr || num_regs == 0) {
		return GRAPHICS5_ERROR_INVALID_SHADER_PROGRAM;
	}

	for (auto lo_index = 0u; lo_index < num_regs; lo_index++) {
		if (regs[lo_index].offset != lo_offset) {
			continue;
		}

		const auto hi_index  = lo_index + 1u;
		const auto hi_offset = lo_offset + 1u;
		if (hi_index >= num_regs || regs[hi_index].offset != hi_offset) {
			return GRAPHICS5_ERROR_INVALID_SHADER_PROGRAM;
		}

		const auto shader_offset = (static_cast<uint64_t>(regs[lo_index].value) << 8u) |
		                           ((static_cast<uint64_t>(regs[hi_index].value) & 0xffu) << 40u);
		const auto addr          = base + shader_offset;

		regs[lo_index].value = static_cast<uint32_t>((addr >> 8u) & 0xffffffffu);
		regs[hi_index].value &= 0xffffff00u;
		regs[hi_index].value |= static_cast<uint32_t>((addr >> 40u) & 0xffu);
		return OK;
	}

	return GRAPHICS5_ERROR_INVALID_SHADER_PROGRAM;
}

static ShaderRegister* find_shader_register(ShaderRegister* regs, uint32_t num_regs,
                                            uint32_t offset, uint32_t occurrence = 0) {
	if (regs == nullptr) {
		return nullptr;
	}

	for (uint32_t i = 0; i < num_regs; i++) {
		if (regs[i].offset != offset) {
			continue;
		}
		if (occurrence == 0) {
			return regs + i;
		}
		occurrence--;
	}

	return nullptr;
}

static void patch_shader_register_address(ShaderRegister* regs, uint32_t num_regs,
                                          uint32_t lo_offset, uint64_t address) {
	auto* lo = find_shader_register(regs, num_regs, lo_offset);
	if (lo == nullptr) {
		return;
	}

	auto* hi = (lo + 1 < regs + num_regs && (lo + 1)->offset == lo_offset + 1u ? lo + 1 : nullptr);
	if (hi == nullptr) {
		return;
	}

	lo->value = static_cast<uint32_t>((address >> 8u) & 0xffffffffu);
	hi->value &= 0xffffff00u;
	hi->value |= static_cast<uint32_t>((address >> 40u) & 0xffu);
}

int KYTY_SYSV_ABI AgcCreateShader(Shader** dst, void* header, const volatile void* code) {
	PRINT_NAME();

	EXIT_NOT_IMPLEMENTED(dst == nullptr);
	EXIT_NOT_IMPLEMENTED(header == nullptr);
	EXIT_NOT_IMPLEMENTED(code == nullptr);

	AgcTrace("\t header = 0x%016" PRIx64 "\n"
	         "\t code   = 0x%016" PRIx64 "\n",
	         reinterpret_cast<uint64_t>(header), reinterpret_cast<uint64_t>(code));

	auto* h = static_cast<Shader*>(header);

	auto update_addr = [](auto& m) {
		if (m != nullptr) {
			m = reinterpret_cast<typename std::remove_reference<decltype(m)>::type>(
			    reinterpret_cast<uintptr_t>(m) + reinterpret_cast<uintptr_t>(&m));
		}
	};

	update_addr(h->cx_registers);
	update_addr(h->sh_registers);
	update_addr(h->user_data);
	update_addr(h->specials);
	update_addr(h->input_semantics);
	update_addr(h->output_semantics);
	if (h->user_data != nullptr) {
		update_addr(h->user_data->direct_resource_offset);
		update_addr(h->user_data->sharp_resource_offset[0]);
		update_addr(h->user_data->sharp_resource_offset[1]);
		update_addr(h->user_data->sharp_resource_offset[2]);
		update_addr(h->user_data->sharp_resource_offset[3]);
	}

	h->code = code;

	EXIT_NOT_IMPLEMENTED(h->file_header != 0x34333231);
	EXIT_NOT_IMPLEMENTED(h->version != 0x00000018);

	auto base = reinterpret_cast<uint64_t>(code);

	ShaderMappedData map;
	map.type                = static_cast<Prospero::ShaderBinaryType>(h->type);
	map.user_data           = h->user_data;
	map.input_semantics     = h->input_semantics;
	map.num_input_semantics = h->num_input_semantics;
	map.code_size_bytes     = h->shader_size;
	map.scratch_size_dwords = h->scratch_size_dw_per_thread;

	ShaderMapUserData(base, map);

	EXIT_NOT_IMPLEMENTED((base & 0xFFFF0000000000FFull) != 0);

	auto patch_result =
	    patch_program_address_register(h->sh_registers, h->num_sh_registers, h->type, base);
	if (patch_result != OK) {
		return patch_result;
	}

	*dst = h;

	dbg_dump_shader(h);

	return OK;
}

int KYTY_SYSV_ABI AgcGetFusedShaderSize(SizeAlign* dst, const Shader* front,
                                               const Shader* back) {
	PRINT_NAME();

	AgcTrace("\t dst   = 0x%016" PRIx64 "\n"
	         "\t front = 0x%016" PRIx64 "\n"
	         "\t back  = 0x%016" PRIx64 "\n",
	         reinterpret_cast<uint64_t>(dst), reinterpret_cast<uint64_t>(front),
	         reinterpret_cast<uint64_t>(back));

	EXIT_NOT_IMPLEMENTED(dst == nullptr);
	EXIT_NOT_IMPLEMENTED(front == nullptr);
	EXIT_NOT_IMPLEMENTED(back == nullptr);

	const auto front_type = static_cast<Prospero::ShaderBinaryType>(front->type);
	const auto back_type  = static_cast<Prospero::ShaderBinaryType>(back->type);
	if (!((front_type == Prospero::ShaderBinaryType::kGsFront &&
	       back_type == Prospero::ShaderBinaryType::kGsBack) ||
	      (front_type == Prospero::ShaderBinaryType::kHsFront &&
	       back_type == Prospero::ShaderBinaryType::kHsBack))) {
		return GRAPHICS5_ERROR_INVALID_SHADER_HALVES;
	}

	dst->m_size  = static_cast<uint64_t>(back->num_sh_registers) * sizeof(ShaderRegister);
	dst->m_align = 4;

	return OK;
}

static void merge_shader_register_max_field(ShaderRegister* dst, const ShaderRegister* src,
                                            uint32_t shift, uint32_t mask) {
	const auto dst_field = (dst->value >> shift) & mask;
	const auto src_field = (src->value >> shift) & mask;
	const auto field     = std::max(dst_field, src_field);

	dst->value &= ~(mask << shift);
	dst->value |= field << shift;
}

static int fuse_shader_halves(Shader* fused_result, const Shader* front,
                              const Shader* back, void* scratch_mem,
                              bool recompute_shared_vgprs) {
	AgcTrace("\t fused_result = 0x%016" PRIx64 "\n"
	         "\t front        = 0x%016" PRIx64 "\n"
	         "\t back         = 0x%016" PRIx64 "\n"
	         "\t scratch_mem  = 0x%016" PRIx64 "\n",
	         reinterpret_cast<uint64_t>(fused_result), reinterpret_cast<uint64_t>(front),
	         reinterpret_cast<uint64_t>(back), reinterpret_cast<uint64_t>(scratch_mem));

	EXIT_NOT_IMPLEMENTED(fused_result == nullptr);
	EXIT_NOT_IMPLEMENTED(front == nullptr);
	EXIT_NOT_IMPLEMENTED(back == nullptr);

	const auto front_type = static_cast<Prospero::ShaderBinaryType>(front->type);
	const auto is_gs      = front_type == Prospero::ShaderBinaryType::kGsFront;
	const auto is_hs      = front_type == Prospero::ShaderBinaryType::kHsFront;
	if ((!is_gs && !is_hs) ||
	    (is_gs && back->type != static_cast<uint8_t>(Prospero::ShaderBinaryType::kGsBack)) ||
	    (is_hs && back->type != static_cast<uint8_t>(Prospero::ShaderBinaryType::kHsBack))) {
		return GRAPHICS5_ERROR_INVALID_SHADER_HALVES;
	}

	*fused_result      = *back;
	fused_result->type = static_cast<uint8_t>(is_gs ? Prospero::ShaderBinaryType::kGs
	                                                : Prospero::ShaderBinaryType::kHs);

	const auto back_stages  = back->specials->vgt_shader_stages_en.value;
	const auto front_stages = front->specials->vgt_shader_stages_en.value;
	const auto mismatch_bit = is_gs ? (1u << 22u) : (1u << 21u);
	if (((front_stages ^ back_stages) & mismatch_bit) != 0) {
		return GRAPHICS5_ERROR_INVALID_SHADER_HALVES;
	}

	if (scratch_mem != nullptr) {
		auto* sh_registers = static_cast<ShaderRegister*>(scratch_mem);
		memcpy(sh_registers, back->sh_registers,
		       static_cast<size_t>(back->num_sh_registers) * sizeof(ShaderRegister));
		fused_result->sh_registers = sh_registers;
	}

	auto*      fused_regs      = fused_result->sh_registers;
	const auto fused_reg_count = static_cast<uint32_t>(fused_result->num_sh_registers);
	const auto front_reg_count = static_cast<uint32_t>(front->num_sh_registers);
	const auto checksum_offset =
	    is_gs ? Pm4::SPI_SHADER_PGM_CHKSUM_GS : Pm4::SPI_SHADER_PGM_CHKSUM_HS;
	for (uint32_t occurrence = 0; occurrence < 2; occurrence++) {
		const auto* src = find_shader_register(front->sh_registers, front_reg_count,
		                                       checksum_offset, occurrence);
		auto* dst = find_shader_register(fused_regs, fused_reg_count, checksum_offset, occurrence);
		dst->value = src->value;
	}

	const auto  rsrc1_offset = is_gs ? Pm4::SPI_SHADER_PGM_RSRC1_GS : Pm4::SPI_SHADER_PGM_RSRC1_HS;
	const auto  rsrc2_offset = is_gs ? Pm4::SPI_SHADER_PGM_RSRC2_GS : Pm4::SPI_SHADER_PGM_RSRC2_HS;
	const auto* front_rsrc1 =
	    find_shader_register(front->sh_registers, front_reg_count, rsrc1_offset);
	const auto* front_rsrc2 =
	    find_shader_register(front->sh_registers, front_reg_count, rsrc2_offset);
	auto* fused_rsrc1 = find_shader_register(fused_regs, fused_reg_count, rsrc1_offset);
	auto* fused_rsrc2 = find_shader_register(fused_regs, fused_reg_count, rsrc2_offset);

	if (recompute_shared_vgprs) {
		const auto front_vgprs = ((front_rsrc1->value & 0x3fu) + 1u) * 4u;
		const auto back_vgprs  = ((fused_rsrc1->value & 0x3fu) + 1u) * 4u;
		const auto front_total = front_vgprs + (front_rsrc2->value >> 28u) * 8u;
		const auto back_total  = back_vgprs + (fused_rsrc2->value >> 28u) * 8u;
		const auto max_total   = std::max(front_total, back_total);
		// sceAgcFuseShaderHalves reallocates shared VGPRs; the older export takes the maximum.
		const auto shared = std::max(front_vgprs, back_vgprs) >= max_total
		                        ? 0u
		                        : (max_total - std::min(front_total, back_total) + 7u) / 64u;
		fused_rsrc2->value = (fused_rsrc2->value & 0x0fffffffu) | ((shared & 0xfu) << 28u);
	} else {
		merge_shader_register_max_field(fused_rsrc2, front_rsrc2, 28, 0x0fu);
	}
	merge_shader_register_max_field(fused_rsrc1, front_rsrc1, 0, 0x3fu);
	if (is_gs) {
		merge_shader_register_max_field(fused_rsrc1, front_rsrc1, 29, 0x03u);
		merge_shader_register_max_field(fused_rsrc2, front_rsrc2, 16, 0x03u);
		fused_rsrc2->value =
		    (fused_rsrc2->value & 0xfffbffffu) | (front_rsrc2->value & 0x00040000u);
	} else {
		merge_shader_register_max_field(fused_rsrc1, front_rsrc1, 28, 0x03u);
	}
	fused_rsrc2->value =
	    (fused_rsrc2->value & 0xf7ffffc1u) | (front_rsrc2->value & 0x0800003eu);

	patch_shader_register_address(fused_regs, fused_reg_count,
	                              is_gs ? Pm4::SPI_SHADER_PGM_LO_ES : Pm4::SPI_SHADER_PGM_LO_LS,
	                              reinterpret_cast<uint64_t>(front->code));
	fused_result->user_data = recompute_shared_vgprs ? nullptr : front->user_data;
	return OK;
}

int KYTY_SYSV_ABI AgcFuseShaderHalves_0200(Shader* fused_result, const Shader* front,
                                           const Shader* back, void* scratch_mem) {
	PRINT_NAME();
	return fuse_shader_halves(fused_result, front, back, scratch_mem, true);
}

int KYTY_SYSV_ABI AgcFuseShaderHalves(Shader* fused_result, const Shader* front,
                                      const Shader* back, void* scratch_mem) {
	PRINT_NAME();
	return fuse_shader_halves(fused_result, front, back, scratch_mem, false);
}

static constexpr int GRAPHICS5_ERROR_INVALID_PACKET = static_cast<int>(0x8a6c000cu);

enum class RegIndirectPacket : uint32_t {
	Cx,
	Sh,
	Uc,
};

static constexpr uint32_t RegIndirectPacketSizeDw = 5;

static uint32_t reg_indirect_native_op(RegIndirectPacket type) {
	switch (type) {
		case RegIndirectPacket::Cx: return Pm4::IT_SET_CONTEXT_REG_INDIRECT;
		case RegIndirectPacket::Sh: return Pm4::IT_SET_SH_REG_INDIRECT;
		case RegIndirectPacket::Uc: return Pm4::IT_SET_UCONFIG_REG_INDIRECT;
	}
	return 0;
}

static bool is_native_reg_indirect_packet(const uint32_t* cmd, RegIndirectPacket type) {
	return ((cmd[0] >> 8u) & 0xffu) == reg_indirect_native_op(type);
}

static bool is_trinity_mode() {
	return Loader::SystemContentIsTrinityMode();
}

// Bit 2 of the header stays clear, in Trinity mode too.
static uint32_t reg_indirect_pm4_r(RegIndirectPacket /*type*/) {
	return 0u;
}

// KYTY_CMD_TRAP=hle (diagnostics): a pixel shader an SH register setter sets, with its caller (NativeGpu::CmdTrapHleRecord).
static void TrapShPairs(const volatile ShaderRegister* regs, uint32_t num_regs, uint32_t kind) {
	if (!NativeGpu::CmdTrapHleArmed() || regs == nullptr) {
		return;
	}
	uint32_t first[8] = {};
	for (uint32_t i = 0; i < num_regs && i < 4; i++) {
		first[2 * i]     = regs[i].offset;
		first[2 * i + 1] = regs[i].value;
	}
	for (uint32_t i = 0; i < num_regs && i < 256; i++) {
		const uint32_t off = regs[i].offset & 0xffffu;
		if (off == 0x08u || off == 0x2c08u || off == 0x20cu) { // PGM_LO_PS; COMPUTE_PGM_LO (kind + 16)
			NativeGpu::CmdTrapHleRecord(regs[i].value, kind + (off == 0x20cu ? 16u : 0u), reinterpret_cast<uint64_t>(regs), first, 8);
			return;
		}
	}
	NativeGpu::CmdTrapHleRecord(0, kind, reinterpret_cast<uint64_t>(regs), first, 8);
}

static void reg_indirect_write_packet(uint32_t* cmd, uint64_t vaddr, uint32_t num_regs,
                                      RegIndirectPacket type) {
	cmd[0] = KYTY_PM4(RegIndirectPacketSizeDw, reg_indirect_native_op(type), reg_indirect_pm4_r(type));
	cmd[1] = static_cast<uint32_t>(vaddr) & 0xfffffffcu;
	cmd[2] = static_cast<uint32_t>(vaddr >> 32u);
	cmd[3] = 0x80000000u;
	cmd[4] = num_regs & 0x3fffu;
}

static int reg_indirect_patch_set_address(uint32_t* cmd, uint64_t vaddr, RegIndirectPacket type) {
	EXIT_NOT_IMPLEMENTED(cmd == nullptr);

	if (is_native_reg_indirect_packet(cmd, type)) {
		cmd[1] = (cmd[1] & 0x3u) | (static_cast<uint32_t>(vaddr) & 0xfffffffcu);
		cmd[2] = static_cast<uint32_t>(vaddr >> 32u);
		return OK;
	}

	return GRAPHICS5_ERROR_INVALID_PACKET;
}

static int reg_indirect_patch_set_num_registers(uint32_t* cmd, uint32_t num_regs,
                                                RegIndirectPacket type) {
	EXIT_NOT_IMPLEMENTED(cmd == nullptr);

	if (is_native_reg_indirect_packet(cmd, type)) {
		cmd[4] = (cmd[4] & ~0x3fffu) | (num_regs & 0x3fffu);
		return OK;
	}

	return GRAPHICS5_ERROR_INVALID_PACKET;
}

static int reg_indirect_patch_add_registers(uint32_t* cmd, uint32_t num_regs,
                                            RegIndirectPacket type) {
	EXIT_NOT_IMPLEMENTED(cmd == nullptr);

	if (is_native_reg_indirect_packet(cmd, type)) {
		auto new_num_regs = ((cmd[4] & 0x3fffu) + num_regs) & 0x3fffu;
		cmd[4]            = (cmd[4] & ~0x3fffu) | new_num_regs;
		return OK;
	}

	return GRAPHICS5_ERROR_INVALID_PACKET;
}

int KYTY_SYSV_ABI AgcSetCxRegIndirectPatchSetAddress(uint32_t*                      cmd,
                                                     const volatile ShaderRegister* regs) {
	PRINT_NAME();

	AgcTrace("\t cmd  = 0x%016" PRIx64 "\n"
	         "\t regs = 0x%016" PRIx64 "\n",
	         reinterpret_cast<uint64_t>(cmd), reinterpret_cast<uint64_t>(regs));

	EXIT_NOT_IMPLEMENTED(cmd == nullptr);
	EXIT_NOT_IMPLEMENTED(regs == nullptr);

	auto vaddr = reinterpret_cast<uint64_t>(regs);

	return reg_indirect_patch_set_address(cmd, vaddr, RegIndirectPacket::Cx);
}

int KYTY_SYSV_ABI AgcSetShRegIndirectPatchSetAddress(uint32_t*                      cmd,
                                                     const volatile ShaderRegister* regs) {
	PRINT_NAME();

	AgcTrace("\t cmd  = 0x%016" PRIx64 "\n"
	         "\t regs = 0x%016" PRIx64 "\n",
	         reinterpret_cast<uint64_t>(cmd), reinterpret_cast<uint64_t>(regs));

	EXIT_NOT_IMPLEMENTED(cmd == nullptr);
	EXIT_NOT_IMPLEMENTED(regs == nullptr);

	auto vaddr = reinterpret_cast<uint64_t>(regs);

	TrapShPairs(regs, cmd[4] & 0x3fffu, 1);
	return reg_indirect_patch_set_address(cmd, vaddr, RegIndirectPacket::Sh);
}

int KYTY_SYSV_ABI AgcSetUcRegIndirectPatchSetAddress(uint32_t*                      cmd,
                                                     const volatile ShaderRegister* regs) {
	PRINT_NAME();

	AgcTrace("\t cmd  = 0x%016" PRIx64 "\n"
	         "\t regs = 0x%016" PRIx64 "\n",
	         reinterpret_cast<uint64_t>(cmd), reinterpret_cast<uint64_t>(regs));

	EXIT_NOT_IMPLEMENTED(cmd == nullptr);
	EXIT_NOT_IMPLEMENTED(regs == nullptr);

	auto vaddr = reinterpret_cast<uint64_t>(regs);

	return reg_indirect_patch_set_address(cmd, vaddr, RegIndirectPacket::Uc);
}

int KYTY_SYSV_ABI AgcSetCxRegIndirectPatchSetNumRegisters(uint32_t* cmd, uint32_t num_regs) {
	PRINT_NAME();

	AgcTrace("\t cmd      = 0x%016" PRIx64 "\n"
	         "\t num_regs = %" PRIu32 "\n",
	         reinterpret_cast<uint64_t>(cmd), num_regs);

	EXIT_NOT_IMPLEMENTED(cmd == nullptr);

	return reg_indirect_patch_set_num_registers(cmd, num_regs, RegIndirectPacket::Cx);
}

int KYTY_SYSV_ABI AgcSetShRegIndirectPatchSetNumRegisters(uint32_t* cmd, uint32_t num_regs) {
	PRINT_NAME();

	AgcTrace("\t cmd      = 0x%016" PRIx64 "\n"
	         "\t num_regs = %" PRIu32 "\n",
	         reinterpret_cast<uint64_t>(cmd), num_regs);

	EXIT_NOT_IMPLEMENTED(cmd == nullptr);

	return reg_indirect_patch_set_num_registers(cmd, num_regs, RegIndirectPacket::Sh);
}

int KYTY_SYSV_ABI AgcSetUcRegIndirectPatchSetNumRegisters(uint32_t* cmd, uint32_t num_regs) {
	PRINT_NAME();

	AgcTrace("\t cmd      = 0x%016" PRIx64 "\n"
	         "\t num_regs = %" PRIu32 "\n",
	         reinterpret_cast<uint64_t>(cmd), num_regs);

	EXIT_NOT_IMPLEMENTED(cmd == nullptr);

	return reg_indirect_patch_set_num_registers(cmd, num_regs, RegIndirectPacket::Uc);
}

int KYTY_SYSV_ABI AgcSetCxRegIndirectPatchAddRegisters(uint32_t* cmd, uint32_t num_regs) {
	PRINT_NAME();

	AgcTrace("\t cmd      = 0x%016" PRIx64 "\n"
	         "\t num_regs = %" PRIu32 "\n",
	         reinterpret_cast<uint64_t>(cmd), num_regs);

	EXIT_NOT_IMPLEMENTED(cmd == nullptr);

	return reg_indirect_patch_add_registers(cmd, num_regs, RegIndirectPacket::Cx);
}

int KYTY_SYSV_ABI AgcSetShRegIndirectPatchAddRegisters(uint32_t* cmd, uint32_t num_regs) {
	PRINT_NAME();

	AgcTrace("\t cmd      = 0x%016" PRIx64 "\n"
	         "\t num_regs = %" PRIu32 "\n",
	         reinterpret_cast<uint64_t>(cmd), num_regs);

	EXIT_NOT_IMPLEMENTED(cmd == nullptr);

	return reg_indirect_patch_add_registers(cmd, num_regs, RegIndirectPacket::Sh);
}

int KYTY_SYSV_ABI AgcSetUcRegIndirectPatchAddRegisters(uint32_t* cmd, uint32_t num_regs) {
	PRINT_NAME();

	AgcTrace("\t cmd      = 0x%016" PRIx64 "\n"
	         "\t num_regs = %" PRIu32 "\n",
	         reinterpret_cast<uint64_t>(cmd), num_regs);

	EXIT_NOT_IMPLEMENTED(cmd == nullptr);

	return reg_indirect_patch_add_registers(cmd, num_regs, RegIndirectPacket::Uc);
}

static uint32_t GraphicsPrimitiveTypeToGsOut(uint32_t prim_type) {
	switch (static_cast<Prospero::PrimitiveType>(prim_type)) {
		case Prospero::PrimitiveType::kPointList:
			return static_cast<uint32_t>(Prospero::GsOutputPrimitiveType::kPoints);
		case Prospero::PrimitiveType::kLineList:
		case Prospero::PrimitiveType::kLineStrip:
		case Prospero::PrimitiveType::kLineListAdjacency:
		case Prospero::PrimitiveType::kLineStripAdjacency:
		case Prospero::PrimitiveType::kLineLoop:
			return static_cast<uint32_t>(Prospero::GsOutputPrimitiveType::kLines);
		case Prospero::PrimitiveType::kRectList:
			return static_cast<uint32_t>(Prospero::GsOutputPrimitiveType::k2dRectangle);
		case Prospero::PrimitiveType::kRectListLegacy:
			return static_cast<uint32_t>(Prospero::GsOutputPrimitiveType::kRectList);
		default: return static_cast<uint32_t>(Prospero::GsOutputPrimitiveType::kTriangles);
	}
}

int KYTY_SYSV_ABI AgcCreatePrimState(ShaderRegister* cx_regs, ShaderRegister* uc_regs,
                                     const Shader* hs, const Shader* gs, uint32_t prim_type) {
	PRINT_NAME();

	AgcTrace("\t cx_regs   = 0x%016" PRIx64 "\n"
	         "\t uc_regs   = 0x%016" PRIx64 "\n"
	         "\t hs        = 0x%016" PRIx64 "\n"
	         "\t gs        = 0x%016" PRIx64 "\n"
	         "\t prim_type = %" PRIu32 "\n",
	         reinterpret_cast<uint64_t>(cx_regs), reinterpret_cast<uint64_t>(uc_regs),
	         reinterpret_cast<uint64_t>(hs), reinterpret_cast<uint64_t>(gs), prim_type);

	if (cx_regs == nullptr && uc_regs == nullptr) {
		return OK;
	}

	EXIT_NOT_IMPLEMENTED(gs == nullptr);

	EXIT_NOT_IMPLEMENTED(hs != nullptr && static_cast<Prospero::ShaderBinaryType>(hs->type) !=
	                                          Prospero::ShaderBinaryType::kHs);
	EXIT_NOT_IMPLEMENTED(static_cast<Prospero::ShaderBinaryType>(gs->type) !=
	                     Prospero::ShaderBinaryType::kGs);

	if (cx_regs != nullptr) {
		EXIT_NOT_IMPLEMENTED(hs != nullptr && hs->specials->vgt_shader_stages_en.offset !=
		                                          Pm4::VGT_SHADER_STAGES_EN);
		EXIT_NOT_IMPLEMENTED(hs != nullptr && hs->specials->vgt_gs_out_prim_type.offset !=
		                                          Pm4::VGT_GS_OUT_PRIM_TYPE);
		EXIT_NOT_IMPLEMENTED(gs->specials->vgt_shader_stages_en.offset !=
		                     Pm4::VGT_SHADER_STAGES_EN);
		EXIT_NOT_IMPLEMENTED(gs->specials->vgt_gs_out_prim_type.offset !=
		                     Pm4::VGT_GS_OUT_PRIM_TYPE);

		cx_regs[0] = gs->specials->vgt_shader_stages_en;
		if ((cx_regs[0].value & 0x20u) != 0) {
			cx_regs[1] = gs->specials->vgt_gs_out_prim_type;
		} else {
			cx_regs[1].offset = Pm4::VGT_GS_OUT_PRIM_TYPE;
			cx_regs[1].value  = GraphicsPrimitiveTypeToGsOut(prim_type);
		}

		if (hs != nullptr) {
			cx_regs[0].value |= hs->specials->vgt_shader_stages_en.value;
			if ((cx_regs[0].value & 0x20u) == 0) {
				cx_regs[1] = hs->specials->vgt_gs_out_prim_type;
			}
		}
	}

	if (uc_regs != nullptr) {
		EXIT_NOT_IMPLEMENTED(gs->specials->ge_cntl.offset != Pm4::GE_CNTL);
		EXIT_NOT_IMPLEMENTED(gs->specials->ge_user_vgpr_en.offset != Pm4::GE_USER_VGPR_EN);
		EXIT_NOT_IMPLEMENTED(hs != nullptr &&
		                     hs->specials->ge_user_vgpr_en.offset != Pm4::GE_USER_VGPR_EN);

		uc_regs[0]        = gs->specials->ge_cntl;
		uc_regs[1]        = gs->specials->ge_user_vgpr_en;
		uc_regs[2].offset = Pm4::VGT_PRIMITIVE_TYPE;
		uc_regs[2].value  = prim_type;

		if (hs != nullptr) {
			uc_regs[1] = hs->specials->ge_user_vgpr_en;
		}
	}

	return OK;
}

int KYTY_SYSV_ABI AgcUpdatePrimState(ShaderRegister* cx_regs, ShaderRegister* uc_regs,
                                     uint32_t prim_type) {
	PRINT_NAME();

	AgcTrace("\t cx_regs   = 0x%016" PRIx64 "\n"
	         "\t uc_regs   = 0x%016" PRIx64 "\n"
	         "\t prim_type = %" PRIu32 "\n",
	         reinterpret_cast<uint64_t>(cx_regs), reinterpret_cast<uint64_t>(uc_regs), prim_type);

	if (cx_regs != nullptr && (cx_regs[0].value & 0x24u) == 0) {
		cx_regs[1].value &= ~0x7u;
		cx_regs[1].value |= GraphicsPrimitiveTypeToGsOut(prim_type);
	}

	if (uc_regs != nullptr) {
		uc_regs[2].value &= ~0x1fu;
		uc_regs[2].value |= prim_type;
	}

	return OK;
}

struct GsOccupancyLimits {
	uint32_t vertex;
	uint32_t export_count;
};

static GsOccupancyLimits get_gs_occupancy_limits(const Shader* gs, uint32_t vertex_capacity,
                                                 uint32_t export_capacity) {
	const auto* onchip =
	    find_shader_register(gs->cx_registers, gs->num_cx_registers, Pm4::VGT_GS_ONCHIP_CNTL);
	const auto* subgroup =
	    find_shader_register(gs->cx_registers, gs->num_cx_registers, Pm4::GE_NGG_SUBGRP_CNTL);
	const auto* vs_out =
	    find_shader_register(gs->cx_registers, gs->num_cx_registers, Pm4::SPI_VS_OUT_CONFIG);
	const auto* cl_out =
	    find_shader_register(gs->cx_registers, gs->num_cx_registers, Pm4::PA_CL_VS_OUT_CNTL);
	const auto* max_output = find_shader_register(gs->cx_registers, gs->num_cx_registers,
	                                              Pm4::GE_MAX_OUTPUT_PER_SUBGROUP);

	const uint32_t output_words = ((max_output->value & 0x3ffu) + 31u) >> 5u;
	const uint32_t subgroup_work =
	    ((((onchip->value >> 11u) & 0x7ffu) * (subgroup->value & 0x1ffu)) + 31u) >> 5u;
	uint32_t waves = std::max(subgroup_work, output_words);
	if ((gs->specials->vgt_shader_stages_en.value & 0x00400000u) == 0) {
		waves >>= 1u;
	}
	waves = std::max(waves, 1u);

	const uint32_t exports = 1u + ((cl_out->value >> 21u) & 1u) + ((cl_out->value >> 22u) & 1u) +
	                         ((cl_out->value >> 23u) & 1u);
	const uint32_t export_limit = (export_capacity / exports) * 4u;
	const uint32_t vertex_limit = (vs_out->value & 0x80u) != 0
	                                  ? 2048u
	                                  : vertex_capacity / (((vs_out->value >> 2u) & 0xfu) + 1u);

	return {waves * (vertex_limit / output_words), waves * (export_limit / output_words)};
}

int KYTY_SYSV_ABI AgcGetGsOversubscription(ShaderRegister* regs, const Shader* gs, uint32_t budget,
                                           float factor) {
	PRINT_NAME();

	constexpr uint32_t FULL_PC_OVERSUBSCRIPTION = 0x7ffu;
	constexpr uint32_t FULL_SH_OVERSUBSCRIPTION = 0x007f0000u;

	regs[0] = {Pm4::UC_PARAMETER_OVERSUBSCRIPTION, 0u};
	regs[1] = {Pm4::SPI_SHADER_PGM_RSRC4_GS, 0u};

	if (budget == 0u) {
		return OK;
	}
	if (budget == UINT32_MAX) {
		regs[0].value |= FULL_PC_OVERSUBSCRIPTION;
		regs[1].value |= FULL_SH_OVERSUBSCRIPTION;
		return OK;
	}

	const auto base     = get_gs_occupancy_limits(gs, 1024u, 128u);
	const auto expanded = get_gs_occupancy_limits(gs, 2048u, 382u);
	const auto base_min = std::min(base.vertex, base.export_count);
	const auto limit_shift =
	    (gs->specials->vgt_shader_stages_en.value & 0x00400000u) != 0 ? 5u : 6u;
	const auto expanded_limit =
	    std::min({expanded.vertex, expanded.export_count, budget >> limit_shift, 1024u});
	const auto headroom = expanded_limit > base_min ? expanded_limit - base_min : 0u;
	const auto target   = static_cast<uint32_t>(
	    std::fma(factor, static_cast<float>(headroom), static_cast<float>(base_min)));

	if (target <= base_min) {
		return OK;
	}
	if (target < base.export_count) {
		const auto range = std::max(expanded.vertex - base.vertex, 1u);
		auto       value = static_cast<uint32_t>(
		    std::min<uint64_t>((static_cast<uint64_t>(target - base.vertex) << 10u) / range, 1024));
		value         = std::max(value, 1u);
		regs[0].value = (regs[0].value & ~FULL_PC_OVERSUBSCRIPTION) |
		                (((value << 1u) - 1u) & FULL_PC_OVERSUBSCRIPTION);
		regs[1].value |= FULL_SH_OVERSUBSCRIPTION;
	} else {
		const auto range = std::max(expanded.export_count - base.export_count, 1u);
		const auto value = static_cast<uint32_t>(std::min<uint64_t>(
		    (static_cast<uint64_t>(target - base.export_count) * 127u) / range, 127));
		regs[0].value |= FULL_PC_OVERSUBSCRIPTION;
		regs[1].value = (regs[1].value & ~FULL_SH_OVERSUBSCRIPTION) | (value << 16u);
	}

	return OK;
}

static uint32_t shader_semantic_word(const ShaderSemantic& semantic) {
	return ((semantic.semantic & 0xffu) << 0u) | ((semantic.hardware_mapping & 0xffu) << 8u) |
	       ((semantic.size_in_elements & 0xfu) << 16u) | ((semantic.is_f16 & 0x3u) << 20u) |
	       ((semantic.is_flat_shaded & 0x1u) << 22u) | ((semantic.is_linear & 0x1u) << 23u) |
	       ((semantic.is_custom & 0x1u) << 24u) | ((semantic.static_vb_index & 0x1u) << 25u) |
	       ((semantic.static_attribute & 0x1u) << 26u) | ((semantic.reserved & 0x1u) << 27u) |
	       ((semantic.default_value & 0x3u) << 28u) | ((semantic.default_value_hi & 0x3u) << 30u);
}

static uint32_t apply_interpolant_default_value(uint32_t value, uint32_t ps_word) {
	value &= ~0x00000300u;
	value |= ((ps_word >> 28u) & 0x3u) << 8u;
	return value;
}

static uint32_t apply_interpolant_default_value_hi(uint32_t value, uint32_t ps_word) {
	value &= ~0x00600000u;
	value |= ((ps_word >> 30u) & 0x3u) << 21u;
	return value;
}

static uint32_t create_interpolant_mapping_value(uint32_t value, uint32_t ps_word,
                                                 uint32_t gs_word) {
	const uint32_t flat_shade =
	    ((ps_word & 0x00400000u) != 0 || (ps_word & 0x01000000u) != 0 ? 0x00000400u : 0u);

	value &= ~0x0000001fu;
	value |= (gs_word >> 8u) & 0x1fu;
	value &= ~0x00000400u;
	value |= flat_shade;

	return apply_interpolant_default_value(value, ps_word);
}

static uint32_t create_interpolant_default_value(uint32_t value, uint32_t ps_word) {
	value &= ~0x0000001fu;
	value &= ~0x00000400u;

	return apply_interpolant_default_value(value, ps_word);
}

static uint32_t create_interpolant_f16_value(uint32_t ps_word, const ShaderSemantic* gs_semantic) {
	uint32_t value = (ps_word << 4u) & 0x03000000u;

	if (gs_semantic == nullptr) {
		value |= 0x00180020u;
	} else {
		const uint32_t common_word = ps_word & shader_semantic_word(*gs_semantic);

		value &= 0xfff7ffdfu;
		value |= (common_word >> 15u) & 0x20u;
		value ^= 0x00080020u;
		value &= ~0x00100000u;
		value |= (~common_word >> 1u) & 0x00100000u;
	}

	return apply_interpolant_default_value_hi(value, ps_word);
}

static uint32_t create_interpolant_non_f16_value(uint32_t              ps_word,
                                                 const ShaderSemantic* gs_semantic) {
	uint32_t value = 0;
	if ((ps_word & 0x01000000u) != 0 || gs_semantic == nullptr) {
		value |= 0x20u;
	}

	return value;
}

static const ShaderSemantic* find_interpolant_output_semantic(const Shader* gs, uint32_t semantic) {
	if (gs == nullptr || gs->output_semantics == nullptr) {
		return nullptr;
	}

	for (uint16_t i = 0; i < gs->num_output_semantics; i++) {
		if (gs->output_semantics[i].semantic == semantic) {
			return &gs->output_semantics[i];
		}
	}

	return nullptr;
}

static void set_interpolant_register(ShaderRegister* regs, uint32_t index, uint32_t value) {
	regs[index].offset = Pm4::SPI_PS_INPUT_CNTL_0 + index;
	regs[index].value  = value;
}

static void set_identity_interpolant_registers(ShaderRegister* regs, uint32_t first_index) {
	for (uint32_t i = first_index; i < 32u; i++) {
		set_interpolant_register(regs, i, i);
	}
}

int KYTY_SYSV_ABI AgcCreateInterpolantMapping(ShaderRegister* regs, const Shader* gs,
                                              const Shader* ps) {
	PRINT_NAME();

	AgcTrace("\t regs = 0x%016" PRIx64 "\n"
	         "\t gs   = 0x%016" PRIx64 "\n"
	         "\t ps   = 0x%016" PRIx64 "\n",
	         reinterpret_cast<uint64_t>(regs), reinterpret_cast<uint64_t>(gs),
	         reinterpret_cast<uint64_t>(ps));

	EXIT_NOT_IMPLEMENTED(regs == nullptr);
	EXIT_NOT_IMPLEMENTED(ps != nullptr && ps->num_input_semantics != 0 &&
	                     ps->input_semantics == nullptr);

	if (ps == nullptr || ps->num_input_semantics == 0) {
		set_identity_interpolant_registers(regs, 0);
		return OK;
	}

	EXIT_NOT_IMPLEMENTED(gs == nullptr);
	EXIT_NOT_IMPLEMENTED(gs->num_output_semantics != 0 && gs->output_semantics == nullptr);

	for (uint32_t ps_index = 0; ps_index < ps->num_input_semantics; ps_index++) {
		const auto& ps_semantic = ps->input_semantics[ps_index];
		const auto* gs_semantic = find_interpolant_output_semantic(gs, ps_semantic.semantic);
		const auto  ps_word     = shader_semantic_word(ps_semantic);

		auto value =
		    ((ps_word & 0x00300000u) != 0 ? create_interpolant_f16_value(ps_word, gs_semantic)
		                                  : create_interpolant_non_f16_value(ps_word, gs_semantic));
		value = (gs_semantic == nullptr ? create_interpolant_default_value(value, ps_word)
		                                : create_interpolant_mapping_value(
		                                      value, ps_word, shader_semantic_word(*gs_semantic)));

		set_interpolant_register(regs, ps_index, value);
	}

	set_identity_interpolant_registers(regs, ps->num_input_semantics);

	return OK;
}

static uint32_t apply_interpolant_two_bit_field(uint32_t value, uint32_t field,
                                                uint32_t shift) {
	const auto mask = 0x3u << shift;
	return (value & ~mask) | ((field & 0x3u) << shift);
}

static uint32_t apply_interpolant_final_mask(uint32_t flags, uint32_t source,
                                             uint32_t mask) {
	flags = (flags & 0xffffffe0u) | ((mask >> 8u) & 0x1fu);
	flags = (flags & 0xfffffbffu) |
	        ((source & 0x400000u) != 0 ? 0x400u : ((source >> 14u) & 0x400u));
	return flags;
}

int KYTY_SYSV_ABI AgcCreateInterpolantMapping2(ShaderRegister* regs, const Shader* gs,
                                               const Shader* ps) {
	PRINT_NAME();

	AgcTrace("\t regs = 0x%016" PRIx64 "\n"
	         "\t gs   = 0x%016" PRIx64 "\n"
	         "\t ps   = 0x%016" PRIx64 "\n",
	         reinterpret_cast<uint64_t>(regs), reinterpret_cast<uint64_t>(gs),
	         reinterpret_cast<uint64_t>(ps));

	EXIT_NOT_IMPLEMENTED(regs == nullptr);
	EXIT_NOT_IMPLEMENTED(ps != nullptr && ps->num_input_semantics != 0 &&
	                     ps->input_semantics == nullptr);

	if (ps == nullptr || ps->num_input_semantics == 0) {
		set_identity_interpolant_registers(regs, 0);
		return OK;
	}

	EXIT_NOT_IMPLEMENTED(gs == nullptr);
	EXIT_NOT_IMPLEMENTED(gs->num_output_semantics != 0 && gs->output_semantics == nullptr);

	for (uint32_t i = 0; i < ps->num_input_semantics; i++) {
		const auto source     = shader_semantic_word(ps->input_semantics[i]);
		auto       mask_index = static_cast<uint32_t>(gs->num_output_semantics);

		for (uint32_t j = 0; j < gs->num_output_semantics; j++) {
			if (gs->output_semantics[j].semantic == static_cast<uint8_t>(source)) {
				mask_index = j;
				break;
			}
		}

		const bool has_mask = mask_index < gs->num_output_semantics;
		const auto mask     = has_mask ? shader_semantic_word(gs->output_semantics[mask_index]) : 0u;
		const auto mode     = (source >> 20u) & 0x3u;
		auto       flags    = 0u;

		if (mode == 0) {
			flags = (((source >> 24u) & 0x1u) | (has_mask ? 0u : 1u)) << 5u;
			flags = apply_interpolant_two_bit_field(flags, source >> 28u, 8u);
		} else {
			flags = ((source << 4u) & 0x03000000u) + 0x80000u;

			if (mode == 2) {
				flags &= 0xffefffdfu;
				flags |= has_mask ? ((~(mask & source) >> 16u) & 0x20u) : 0x20u;
				flags = apply_interpolant_two_bit_field(flags, source >> 30u, 8u);
				flags = apply_interpolant_two_bit_field(flags, source >> 30u, 21u);
			} else {
				if (has_mask) {
					const auto masked = mask & source;
					flags = (flags & 0xffffffdfu) | ((masked >> 15u) & 0x20u);
					flags ^= 0x20u;
					flags = (flags & 0xffefffffu) | ((~masked >> 1u) & 0x100000u);
					flags = apply_interpolant_two_bit_field(flags, source >> 28u, 8u);
				} else {
					flags |= 0x100020u;
					flags = apply_interpolant_two_bit_field(flags, source >> 28u, 8u);
				}
				flags = apply_interpolant_two_bit_field(flags, source >> 30u, 21u);
			}
		}

		flags = has_mask ? apply_interpolant_final_mask(flags, source, mask)
		                 : (flags & 0xfffffbe0u);
		set_interpolant_register(regs, i, flags);
	}

	if (ps->num_input_semantics < 32u) {
		set_identity_interpolant_registers(regs, ps->num_input_semantics);
	}

	return OK;
}

int KYTY_SYSV_ABI AgcGetDataPacketPayloadAddress(uint32_t** addr, uint32_t* cmd, int type) {
	PRINT_NAME();

	EXIT_NOT_IMPLEMENTED(addr == nullptr);

	if (type != 0) {
		*addr = cmd + 2;
		return OK;
	}

	auto cmd_id = cmd[0];
	*addr       = ((~cmd_id & 0x3fff0000u) != 0 ? cmd + 1 : nullptr);

	return OK;
}

int KYTY_SYSV_ABI AgcGetDataPacketPayloadRange(MemoryRange* range, uint32_t* cmd, int type) {
	PRINT_NAME();

	EXIT_NOT_IMPLEMENTED(range == nullptr);
	EXIT_NOT_IMPLEMENTED(cmd == nullptr);

	const auto cmd_id = cmd[0];

	if (type != 0) {
		range->m_base = cmd + 2;
		range->m_size = static_cast<uint64_t>((cmd_id >> 14u) & 0xfffcu);
	} else {
		if ((~cmd_id & 0x3fff0000u) == 0) {
			range->m_base = nullptr;
			range->m_size = 0;
		} else {
			range->m_base = cmd + 1;
			range->m_size = static_cast<uint64_t>((cmd_id >> 14u) & 0xfffcu) + sizeof(uint32_t);
		}
	}

	return OK;
}

int KYTY_SYSV_ABI AgcWriteDataPatchSetAddressOrOffset(uint32_t* cmd, uint64_t address_or_offset) {
	EXIT_NOT_IMPLEMENTED(cmd == nullptr);

	auto op = (cmd[0] >> 8u) & 0xffu;
	if (op == Pm4::IT_WRITE_DATA) {
		cmd[2] = static_cast<uint32_t>(address_or_offset & 0xffffffffu);
		cmd[3] = static_cast<uint32_t>((address_or_offset >> 32u) & 0xffffffffu);
		return OK;
	}

	return GRAPHICS5_ERROR_INVALID_PACKET;
}

int KYTY_SYSV_ABI AgcJumpPatchSetTarget(uint32_t* cmd, const volatile uint32_t* target,
                                        uint32_t size_in_dwords) {
	PRINT_NAME();

	AgcTrace("\t cmd            = 0x%016" PRIx64 "\n"
	         "\t target         = 0x%016" PRIx64 "\n"
	         "\t size_in_dwords = %" PRIu32 "\n",
	         reinterpret_cast<uint64_t>(cmd), reinterpret_cast<uint64_t>(target), size_in_dwords);

	EXIT_NOT_IMPLEMENTED(cmd == nullptr);

	auto cmd_id = cmd[0];
	auto op     = (cmd_id >> 8u) & 0xffu;

	AgcTrace("\t cmd_id         = 0x%08" PRIx32 ", op = 0x%02" PRIx32 ", len = %" PRIu32 "\n",
	         cmd_id, op, KYTY_PM4_LEN(cmd_id));

	if (op != Pm4::IT_INDIRECT_BUFFER) {
		return GRAPHICS5_ERROR_INVALID_PACKET;
	}

	auto vaddr = reinterpret_cast<uint64_t>(target);

	// As libSceAgc: bits 1:0 of the low dword kept, the whole high dword written.
	cmd[1] = (cmd[1] & 0x3u) | (static_cast<uint32_t>(vaddr) & ~0x3u);
	cmd[2] = static_cast<uint32_t>(vaddr >> 32u);
	cmd[3] = (cmd[3] & 0xfff00000u) | (size_in_dwords & 0xfffffu);

	return OK;
}

struct AgcStateSlot;
static AgcStateSlot* agc_current_slot();
static constexpr int AGC_ERROR_NOT_INITIALIZED = static_cast<int>(0x8a6c002fu);

// Before the title's AgcInit libSceAgc refuses the point. After it, libSceAgc submits the slot's suspend point DCB
// through the driver's suspend path; here the point is Kyty's frame boundary.
int KYTY_SYSV_ABI AgcSuspendPoint() {
	PRINT_NAME();

	if (agc_current_slot() == nullptr) {
		return AGC_ERROR_NOT_INITIALIZED;
	}
	g_renderer->GetGpu().SuspendPoint();

	return OK;
}

[[nodiscard]] static constexpr uint32_t context_state_op_size_dw(uint32_t operation) {
	switch (static_cast<ContextStateOperation>(operation)) {
		case ContextStateOperation::Clear: return 5;
		case ContextStateOperation::Push:
		case ContextStateOperation::Pop: return 27;
		case ContextStateOperation::PushClear: return 32;
		default: return 0;
	}
}

static uint32_t* set_registers_direct(CommandBuffer* buf, const volatile ShaderRegister* regs, uint32_t num_regs, uint32_t op);

// libSceAgc's register state, as AgcInit builds it: two version slots, each with the default context table (the gfx10
// clear state, then the public and internal context defaults over it, sorted by register; the count stops at the
// first unused entry), the SH and UCONFIG tables (public then internal as they are, SH sorted, UCONFIG sorted but for a
// tail of the 8 registers of one named state moved to its end), an ACB blob with the compute SH defaults, and the
// suspend point's DCB. The tables are guest memory the GPU reads. The push/pop flags are 8 bytes, {0, 1} at the start.
struct AgcStateSlot {
	uint32_t        version    = 0;
	bool            from_title = false;
	ShaderRegister* cx         = nullptr;
	uint32_t        cx_count   = 0;
	ShaderRegister* sh         = nullptr;
	uint32_t        sh_count   = 0;
	ShaderRegister* uc         = nullptr;
	uint32_t        uc_count   = 0;
	uint32_t        uc_tail    = 0;
	uint32_t*       acb        = nullptr;
	uint32_t        acb_bytes  = 0;
	uint32_t*       suspend    = nullptr;
	uint32_t        suspend_dw = 0;
	// Which registers the context, SH and UCONFIG tables carry (AgcIsDefaultTableRegister).
	std::bitset<0x10000> present[3];
};

static constexpr int      AGC_ERROR_INIT                = static_cast<int>(0x8a6c0001u);
static constexpr int      AGC_ERROR_VERSION_SLOTS       = static_cast<int>(0x8a6c0004u);
static constexpr uint32_t CONTEXT_STATE_TABLE_PAIRS     = 0x400u;
static constexpr uint32_t AGC_ACB_DEFAULTS_BYTES        = 0x180u;
static constexpr uint32_t AGC_SUSPEND_DCB_BYTES         = 0x200u;
static constexpr uint32_t AGC_UC_TAIL_STATE_HASH        = 0x4cc673a0u;
static constexpr uint64_t AGC_SUSPEND_FLAGS_ADDRESS     = 0xfe0040010ull;
static constexpr uint64_t AGC_SUSPEND_FLAGS_ADDRESS_HI  = 0xfe0040018ull;

static std::mutex                   g_agc_state_mutex;
static AgcStateSlot                 g_agc_slots[2];
static std::atomic<AgcStateSlot*>   g_agc_current_slot {nullptr};
static uint32_t*                    g_agc_context_flags = nullptr;

static AgcStateSlot* agc_current_slot() {
	return g_agc_current_slot.load(std::memory_order_acquire);
}

static void* agc_state_alloc(uint64_t bytes, const char* name) {
	const uint64_t addr = LibKernel::Memory::AllocateRuntimeMemory(0, bytes, Common::VirtualMemory::Mode::ReadWrite, name);
	return reinterpret_cast<void*>(addr);
}

// The first register of a named state of the register defaults (a type: {hash, descriptor, 0}; the descriptor's low two
// bits name the table, the next eight the pointer index into it), UINT32_MAX if there is none.
static uint32_t named_state_first_register(const CompactRegisterDefaults* d, uint32_t hash) {
	for (uint32_t i = 0; d->types != nullptr && i < d->count; i++) { // count: triplets
		if (d->types[3u * i] != hash) {
			continue;
		}
		const uint32_t desc  = d->types[3u * i + 1u];
		const uint32_t table = desc & 0x3u;
		const uint32_t index = (desc >> 2u) & 0xffu;
		const ShaderRegister* regs[] = {d->tbl0_regs, d->tbl1_regs, d->tbl2_regs, d->tbl3_regs};
		const uint16_t*       ptrs[] = {d->tbl0_pointer_offsets, d->tbl1_pointer_offsets, d->tbl2_pointer_offsets, d->tbl3_pointer_offsets};
		const uint32_t        nptr[] = {d->tbl0_pointer_count, d->tbl1_pointer_count, d->tbl2_pointer_count, d->tbl3_pointer_count};
		if (regs[table] == nullptr || ptrs[table] == nullptr || index >= nptr[table]) {
			return UINT32_MAX;
		}
		return regs[table][ptrs[table][index]].offset;
	}
	return UINT32_MAX;
}

static void sort_registers(ShaderRegister* regs, uint32_t count) {
	std::stable_sort(regs, regs + count, [](const ShaderRegister& a, const ShaderRegister& b) { return a.offset < b.offset; });
}

// The ACB blob: SET_SH_REG of the public then internal SH defaults above 0x200 (the compute registers), sorted, in a
// 0x180-byte buffer padded with a NOP; the size kept is that of the SET_SH_REG packets.
static bool build_acb_defaults(AgcStateSlot* slot, const CompactRegisterDefaults* pub, const CompactRegisterDefaults* intl) {
	std::vector<ShaderRegister> regs;
	for (const auto* d: {pub, intl}) {
		for (uint32_t i = 0; d->tbl1_regs != nullptr && i < d->tbl1_register_count; i++) {
			if (d->tbl1_regs[i].offset > 0x200u) {
				regs.push_back(d->tbl1_regs[i]);
			}
		}
	}
	sort_registers(regs.data(), static_cast<uint32_t>(regs.size()));
	uint32_t bytes = 0;
	for (size_t i = 0; i < regs.size();) {
		size_t j = i + 1;
		while (j < regs.size() && regs[j].offset == regs[j - 1].offset + 1u) {
			j++;
		}
		bytes += static_cast<uint32_t>(j - i + 2u) * 4u;
		i = j;
	}
	if (bytes >= AGC_ACB_DEFAULTS_BYTES) {
		return false;
	}
	auto* blob = static_cast<uint32_t*>(agc_state_alloc(AGC_ACB_DEFAULTS_BYTES, "agc acb defaults"));
	if (blob == nullptr) {
		return false;
	}
	CommandBuffer cb {};
	cb.bottom      = blob;
	cb.top         = blob + AGC_ACB_DEFAULTS_BYTES / 4u;
	cb.cursor_up   = blob;
	cb.cursor_down = cb.top;
	if (!regs.empty()) {
		set_registers_direct(&cb, regs.data(), static_cast<uint32_t>(regs.size()), Pm4::IT_SET_SH_REG);
	}
	if (static_cast<uint32_t>(cb.cursor_up - blob) * 4u != bytes) {
		return false;
	}
	if (bytes < AGC_ACB_DEFAULTS_BYTES) {
		AgcCbNop(&cb, (AGC_ACB_DEFAULTS_BYTES - bytes) / 4u);
	}
	slot->acb       = blob;
	slot->acb_bytes = bytes;
	return true;
}

static uint32_t* agc_context_save_restore(CommandBuffer* buf, uint32_t operation, bool with_atomic);
static uint32_t* agc_reset_queue(CommandBuffer* buf, uint32_t op, const AgcStateSlot* rec, bool outside);

// The suspend point's DCB: the push's save piece without its flag swap, every reset but the context pop
// (0x7ff), and, for a process with register shadowing, a COPY_DATA of the suspend flags word to the one after it.
static bool build_suspend_dcb(AgcStateSlot* slot) {
	auto* dcb = static_cast<uint32_t*>(agc_state_alloc(AGC_SUSPEND_DCB_BYTES, "agc suspend point"));
	if (dcb == nullptr) {
		return false;
	}
	CommandBuffer cb {};
	cb.bottom      = dcb;
	cb.top         = dcb + AGC_SUSPEND_DCB_BYTES / 4u;
	cb.cursor_up   = dcb;
	cb.cursor_down = cb.top;
	agc_context_save_restore(&cb, 1, false);
	agc_reset_queue(&cb, 0x7ffu, slot, slot->from_title);
	AgcDcbCopyData(&cb, 5, 0, AGC_SUSPEND_FLAGS_ADDRESS_HI, 5, 2, AGC_SUSPEND_FLAGS_ADDRESS, 1, 1);
	slot->suspend    = dcb;
	slot->suspend_dw = static_cast<uint32_t>(cb.cursor_up - dcb);
	return true;
}

static int build_state_slot(AgcStateSlot* slot, uint32_t ver, bool from_title) {
	const auto                     index = normalize_register_defaults_version(ver);
	const CompactRegisterDefaults* pub   = g_agc_public_reg_defaults_by_version[index];
	const CompactRegisterDefaults* intl  = g_agc_internal_reg_defaults_by_version[index];

	slot->version    = ver;
	slot->from_title = from_title;

	auto* cx = static_cast<ShaderRegister*>(agc_state_alloc(8ull * CONTEXT_STATE_TABLE_PAIRS, "agc context defaults"));
	if (cx == nullptr) {
		return AGC_ERROR_INIT;
	}
	// libSceAgc fills the table with the gfx10 clear state first (921 pairs with the defaults). Here only the defaults: the
	// whole clear state loaded on a context clear breaks rendering on this backend (the GPU push/pop through the CP shadow
	// and the forwarder's copy do not follow it yet), so the clear state stays out until the forwarder handles it.
	for (uint32_t i = 0; i < CONTEXT_STATE_TABLE_PAIRS; i++) {
		cx[i] = ShaderRegister {0xffffffffu, 0u};
	}
	for (const auto* d: {pub, intl}) {
		for (uint32_t i = 0; d->tbl0_regs != nullptr && i < d->tbl0_register_count; i++) {
			const ShaderRegister& r = d->tbl0_regs[i];
			if (r.offset >= CONTEXT_STATE_TABLE_PAIRS) {
				printf("[libSceAgc] Encountered illegal context register: 0x%04x.\n", r.offset);
				return AGC_ERROR_INIT;
			}
			cx[r.offset] = r;
		}
	}
	sort_registers(cx, CONTEXT_STATE_TABLE_PAIRS);
	uint32_t cx_count = 0;
	while (cx_count < CONTEXT_STATE_TABLE_PAIRS && cx[cx_count].offset != 0xffffffffu) {
		cx_count++;
	}
	if ((ver == 12 || ver < 11) && is_trinity_mode()) {
		auto* it = std::find_if(cx, cx + cx_count, [](const ShaderRegister& r) { return r.offset == 0x212u; });
		if (it != cx + cx_count) {
			it->value = 0x2400u;
		} else {
			puts("[libSceAgc] Default context state is incomplete. CxDepthEqaaControl::NumPsIterSamples will not work.");
		}
	}
	slot->cx       = cx;
	slot->cx_count = cx_count;

	const uint32_t n_sh = pub->tbl1_register_count + intl->tbl1_register_count;
	const uint32_t n_uc = pub->tbl2_register_count + intl->tbl2_register_count;
	auto*          sh   = static_cast<ShaderRegister*>(agc_state_alloc(8ull * std::max(n_sh, 1u), "agc sh defaults"));
	auto*          uc   = static_cast<ShaderRegister*>(agc_state_alloc(8ull * std::max(n_uc, 1u), "agc uconfig defaults"));
	if (sh == nullptr || uc == nullptr) {
		return AGC_ERROR_INIT;
	}
	uint32_t k = 0;
	for (const auto* d: {pub, intl}) {
		for (uint32_t i = 0; d->tbl1_regs != nullptr && i < d->tbl1_register_count; i++) {
			sh[k++] = d->tbl1_regs[i];
		}
	}
	k = 0;
	for (const auto* d: {pub, intl}) {
		for (uint32_t i = 0; d->tbl2_regs != nullptr && i < d->tbl2_register_count; i++) {
			uc[k++] = d->tbl2_regs[i];
		}
	}
	const uint32_t tail_reg = named_state_first_register(pub, AGC_UC_TAIL_STATE_HASH);
	uint32_t       uc_tail  = 0;
	for (uint32_t i = 0; tail_reg != UINT32_MAX && i < n_uc; i++) {
		if (uc[i].offset == tail_reg) {
			uc_tail = 8;
			for (uint32_t j = 0; j < 8u && i + j < n_uc && j < n_uc; j++) {
				std::swap(uc[i + j], uc[n_uc - 1u - j]);
			}
			break;
		}
	}
	if (!build_acb_defaults(slot, pub, intl)) {
		return AGC_ERROR_INIT;
	}
	sort_registers(sh, n_sh);
	sort_registers(uc, n_uc - std::min(uc_tail, n_uc));
	slot->sh       = sh;
	slot->sh_count = n_sh;
	slot->uc       = uc;
	slot->uc_count = n_uc;
	slot->uc_tail  = uc_tail;

	for (uint32_t i = 0; i < cx_count; i++) {
		slot->present[0].set(cx[i].offset & 0xffffu);
	}
	for (uint32_t i = 0; i < n_sh; i++) {
		slot->present[1].set(sh[i].offset & 0xffffu);
	}
	for (uint32_t i = 0; i < n_uc; i++) {
		slot->present[2].set(uc[i].offset & 0xffffu);
	}
	// The table's (0xa2, 0) pairs: 0xC0A2 is not a register the stock GPU names, and no SET of it from an IB has been
	// tried. They become a repeat of the table's first other pair: the ResetQueue packet keeps libSceAgc's words (address,
	// count), the table keeps its size, and AgcIsDefaultTableRegister still answers from the defaults above.
	static_assert(sizeof(ShaderRegister) == 8);
	NativeGpu::SafeForms::ReplaceUnnamedUconfig(reinterpret_cast<uint32_t*>(uc), n_uc);
	if (!build_suspend_dcb(slot)) {
		return AGC_ERROR_INIT;
	}
	return OK;
}

// AgcInit's body: the push/pop flags, a slot for the version (one of two; a third version is an error), the tables of a
// new slot. The first call from the title makes its slot the current one. libSceAgc then submits the suspend point's
// DCB and the ACB blob to every compute queue (0x20..0x57); here the native path loads the same start state itself
// (LoadAgcStartState), and a compute queue gets its blob from the title's own AcbResetQueue.
static int agc_init(uint32_t ver, bool from_title) {
	std::lock_guard lock(g_agc_state_mutex);
	if (g_agc_context_flags == nullptr) {
		g_agc_context_flags = static_cast<uint32_t*>(agc_state_alloc(8, "agc context flags"));
		if (g_agc_context_flags == nullptr) {
			return AGC_ERROR_INIT;
		}
		g_agc_context_flags[0] = 0;
		g_agc_context_flags[1] = 1;
	}
	AgcStateSlot* slot    = nullptr;
	bool          created = true;
	if (g_agc_slots[0].version == ver) {
		slot = &g_agc_slots[0];
	} else if (g_agc_slots[1].version == ver) {
		slot = &g_agc_slots[1];
	} else if (g_agc_slots[0].version == 0) {
		slot    = &g_agc_slots[0];
		created = false;
	} else if (g_agc_slots[1].version != 0) {
		return AGC_ERROR_VERSION_SLOTS;
	} else {
		slot    = &g_agc_slots[1];
		created = false;
	}
	if (created) {
		if (from_title) {
			slot->from_title = true;
		}
	} else if (const int r = build_state_slot(slot, ver, from_title); r != OK) {
		return r;
	}
	if (from_title && agc_current_slot() == nullptr) {
		g_agc_current_slot.store(slot, std::memory_order_release);
		g_register_defaults_version = ver;
	}
	return OK;
}

bool AgcIsDefaultTableRegister(uint32_t space, uint32_t offset) {
	const AgcStateSlot* slot = agc_current_slot();
	if (slot == nullptr) {
		return false;
	}
	return space < 3 && offset < 0x10000u && slot->present[space].test(offset);
}

// libSceAgc's 22-dword piece around a push (1, 3) or pop (2): a COND_EXEC on its flag (the low dword for a push, the
// high one for a pop) over a RELEASE_MEM that tells the kernel of a second push or pop in a row (INT_SEL 4, context id
// 0x08100000 | operation), then, with_atomic, an ATOMIC_MEM that swaps the flags. Returns the COND_EXEC.
static uint32_t* agc_context_save_restore(CommandBuffer* buf, uint32_t operation, bool with_atomic) {
	if (operation == 0 || !buf->ReserveDW(22)) {
		return nullptr;
	}
	const bool push  = operation == 1 || operation == 3;
	auto*      flags = g_agc_context_flags;
	auto*      cond  = AgcDcbCondExec(buf, flags + (push ? 0 : 1), 8);
	auto*      rel   = AgcCbReleaseMem(buf, 0x28, 0, 1, 3, nullptr, 0, 0, 0, 0, 4, 0);
	if (rel != nullptr) {
		rel[7] = (rel[7] & 0xf0000000u) + (operation & 0xfffffu) + 0x08100000u;
	}
	if (with_atomic) {
		const auto addr = reinterpret_cast<uint64_t>(flags);
		auto*      cmd  = buf->AllocateDW(9);
		if (cmd != nullptr) {
			cmd[0] = 0xc0071e00u;                      // ATOMIC_MEM
			cmd[1] = (1u << 30u) | (2u << 8u) | 0x67u; // libSceAgc's engine, command and atomic
			cmd[2] = static_cast<uint32_t>(addr);
			cmd[3] = static_cast<uint32_t>(addr >> 32u);
			cmd[4] = push ? 1u : 0u;
			cmd[5] = push ? 0u : 1u;
			cmd[6] = 0;
			cmd[7] = 0;
			cmd[8] = 0x190u >> 6u; // loop interval
		}
	}
	return cond;
}

static uint32_t* context_state_load_defaults(CommandBuffer* buf) {
	const AgcStateSlot* t = agc_current_slot();
	if (t == nullptr) {
		return nullptr;
	}
	auto* cmd = buf->AllocateDW(5);
	if (cmd == nullptr) {
		return nullptr;
	}
	const auto addr = reinterpret_cast<uint64_t>(t->cx);
	cmd[0]          = KYTY_PM4(5, Pm4::IT_SET_CONTEXT_REG_INDIRECT, 0u);
	cmd[1]          = static_cast<uint32_t>(addr) & ~0x3u;
	cmd[2]          = static_cast<uint32_t>(addr >> 32u);
	cmd[3]          = 0x80000000u;
	cmd[4]          = t->cx_count & 0x3fffu;
	return cmd;
}

// CONTEXT_CONTROL with shadowing of the context (and global config, for a push) as libSceAgc enables it.
static uint32_t* context_state_control(CommandBuffer* buf, uint32_t shadow) {
	auto* cmd = buf->AllocateDW(3);
	if (cmd != nullptr) {
		cmd[0] = 0xc0012800u;
		cmd[1] = 0;
		cmd[2] = shadow;
	}
	return cmd;
}

// libSceAgc's context-state ops: 0 clear (the default context loaded), 1 push, 2 pop (CONTEXT_CONTROL with shadowing,
// CLEAR_STATE with the operation: the CP's PUSH_STATE / POP_STATE), 3 push then clear (then the default context
// loaded), 4 and up a CLEAR_STATE of the operation alone (NULL back). `save` adds the save/restore piece (the export
// that tells the kernel).
static uint32_t* agc_context_state_op(CommandBuffer* buf, uint32_t operation, bool save) {
	if (buf == nullptr) {
		return nullptr;
	}
	if (operation >= 4) {
		AgcDcbClearState(buf, operation);
		return nullptr;
	}
	if (operation == 0) {
		return context_state_load_defaults(buf);
	}
	uint32_t* first = nullptr;
	if (operation == 2) {
		first = context_state_control(buf, 0x80018003u);
		if (first == nullptr || (save && agc_context_save_restore(buf, 2, true) == nullptr) || AgcDcbClearState(buf, 2) == nullptr) {
			return nullptr;
		}
		return first;
	}
	if (save) {
		first = agc_context_save_restore(buf, operation, true);
		if (first == nullptr) {
			return nullptr;
		}
	}
	auto* control = context_state_control(buf, 0x80018001u);
	if (control == nullptr || AgcDcbClearState(buf, 1) == nullptr) {
		return nullptr;
	}
	if (operation == 3 && context_state_load_defaults(buf) == nullptr) {
		return nullptr;
	}
	return save ? first : control;
}

uint32_t* KYTY_SYSV_ABI AgcDcbContextStateOp(CommandBuffer* buf, uint32_t operation) {
	PRINT_NAME();
	agc_note_dcb(buf);
	AgcTrace("\t operation = 0x%08" PRIx32 "\n", operation);
	return agc_context_state_op(buf, operation, true);
}

uint32_t* KYTY_SYSV_ABI AgcDcbContextStateOpNoSave(CommandBuffer* buf, uint32_t operation) {
	PRINT_NAME();
	agc_note_dcb(buf);
	AgcTrace("\t operation = 0x%08" PRIx32 "\n", operation);
	return agc_context_state_op(buf, operation, false);
}

uint64_t KYTY_SYSV_ABI AgcDcbContextStateOpGetSize(uint32_t operation) {
	PRINT_NAME();
	return static_cast<uint64_t>(context_state_op_size_dw(operation)) * sizeof(uint32_t);
}

void KYTY_SYSV_ABI AgcGetIsTrinityMode(uint8_t* result) {
	*result = is_trinity_mode();
}

static constexpr int      GRAPHICS5_DRIVER_ERROR_INVALID_VALUE    = static_cast<int>(0x8a6c0033u);
static constexpr int      GRAPHICS5_DRIVER_ERROR_INVALID_ARGUMENT = static_cast<int>(0x8a6c0035u);
static constexpr uint32_t WORKLOAD_STREAM_RECORD_SIZE             = 32;
static constexpr uint32_t WORKLOAD_ACTIVE_PACKET_SIZE_DW          = 18;
static constexpr uint32_t WORKLOAD_COMPLETE_PACKET_SIZE_DW        = 12;
static constexpr uint32_t WORKLOAD_STREAM_MIN_ID                  = 1;
static constexpr uint32_t WORKLOAD_STREAM_MAX_ID                  = 31;
static constexpr uint32_t WORKLOAD_ID_MAX                         = 63;
static constexpr uint32_t WORKLOAD_ACTIVE_COUNT_MAX               = 63;

static std::mutex g_workload_stream_mutex;
static uint32_t   g_workload_stream_mask = 0;
static uint8_t    g_workload_streams[WORKLOAD_STREAM_MAX_ID + 1][WORKLOAD_STREAM_RECORD_SIZE] {};

// The active-workload mask of each stream in driver DMEM, which SetWorkloadsActive and
// SetWorkloadComplete update with ATOMIC_MEM.
static uint64_t workload_mask_address(uint32_t stream_id) {
	return Gen5Driver::DriverDmemBase + Gen5Driver::WorkloadDmemOffset + 8ull * stream_id;
}

// Driver start: stream 0 ("System") is registered, as libSceAgcDriver does at init.
static void workload_streams_init() {
	static constexpr char system_name[] = "System";
	static_assert(sizeof(system_name) <= WORKLOAD_STREAM_RECORD_SIZE);

	std::lock_guard lock(g_workload_stream_mutex);
	std::memset(g_workload_streams[0], 0, WORKLOAD_STREAM_RECORD_SIZE);
	std::memcpy(g_workload_streams[0], system_name, sizeof(system_name));
	g_workload_stream_mask |= 1u;
}

uint32_t KYTY_SYSV_ABI AgcDriverGetDefaultOwner() {
	PRINT_NAME();

	return 0x8a6c9018u;
}

uint32_t KYTY_SYSV_ABI AgcDriverGetResourceRegistrationMaxNameLength() {
	PRINT_NAME();

	return 0x8a6c9018u;
}

uint32_t KYTY_SYSV_ABI AgcDriverInitResourceRegistration() {
	PRINT_NAME();

	return 0x8a6c9018u;
}

uint32_t KYTY_SYSV_ABI
AgcDriverQueryResourceRegistrationUserMemoryRequirements(uint64_t* size_in_bytes) {
	PRINT_NAME();

	if (size_in_bytes != nullptr) {
		*size_in_bytes = 0;
	}

	return 0x8a6c9018u;
}

int KYTY_SYSV_ABI AgcDriverRegisterOwner() {
	PRINT_NAME();

	return static_cast<int>(0x8a6c9018u);
}

int KYTY_SYSV_ABI AgcDriverRegisterResource() {
	PRINT_NAME();

	return static_cast<int>(0x8a6c9018u);
}

int KYTY_SYSV_ABI AgcDriverUnregisterOwnerAndResources(uint32_t owner_handle) {
	PRINT_NAME();

	(void)owner_handle;

	return static_cast<int>(0x8a6c9018u);
}

int KYTY_SYSV_ABI AgcDriverUnregisterResource() {
	PRINT_NAME();

	return static_cast<int>(0x8a6c9018u);
}

int KYTY_SYSV_ABI AgcDriverRegisterWorkloadStream(uint32_t stream_id, const void* stream) {
	PRINT_NAME();

	AgcTrace("\t stream_id = %" PRIu32 "\n"
	         "\t stream    = 0x%016" PRIx64 "\n",
	         stream_id, reinterpret_cast<uint64_t>(stream));

	if (stream_id < WORKLOAD_STREAM_MIN_ID || stream_id > WORKLOAD_STREAM_MAX_ID) {
		return GRAPHICS5_DRIVER_ERROR_INVALID_VALUE;
	}

	if (stream == nullptr) {
		return GRAPHICS5_DRIVER_ERROR_INVALID_ARGUMENT;
	}

	std::lock_guard lock(g_workload_stream_mutex);

	const uint32_t stream_bit = 1u << stream_id;
	if ((g_workload_stream_mask & stream_bit) != 0) {
		return GRAPHICS5_DRIVER_ERROR_INVALID_VALUE;
	}

	std::memset(g_workload_streams[stream_id], 0, WORKLOAD_STREAM_RECORD_SIZE);
	std::memcpy(g_workload_streams[stream_id], stream, WORKLOAD_STREAM_RECORD_SIZE);
	g_workload_stream_mask |= stream_bit;

	return OK;
}

int KYTY_SYSV_ABI AgcDriverUnregisterWorkloadStream(uint32_t stream_id) {
	PRINT_NAME();

	LOGF("\t stream_id = %" PRIu32 "\n", stream_id);

	if (stream_id < WORKLOAD_STREAM_MIN_ID || stream_id > WORKLOAD_STREAM_MAX_ID) {
		return GRAPHICS5_DRIVER_ERROR_INVALID_VALUE;
	}

	std::lock_guard lock(g_workload_stream_mutex);

	const uint32_t stream_bit = 1u << stream_id;
	if ((g_workload_stream_mask & stream_bit) == 0) {
		return GRAPHICS5_DRIVER_ERROR_INVALID_VALUE;
	}

	g_workload_stream_mask &= ~stream_bit;
	std::memset(g_workload_streams[stream_id], 0, WORKLOAD_STREAM_RECORD_SIZE);

	return OK;
}

// The stream's record (up to 32 bytes) and its active-workload mask from driver DMEM.
int KYTY_SYSV_ABI AgcDriverGetWorkloadStreamInfo(uint32_t stream_id, void* info, size_t info_size,
                                                 uint64_t* active_mask) {
	PRINT_NAME();

	LOGF("\t stream_id = %" PRIu32 "\n"
	     "\t info      = 0x%016" PRIx64 "\n"
	     "\t info_size = %" PRIu64 "\n",
	     stream_id, reinterpret_cast<uint64_t>(info), static_cast<uint64_t>(info_size));

	if (stream_id > WORKLOAD_STREAM_MAX_ID) {
		return GRAPHICS5_DRIVER_ERROR_INVALID_VALUE;
	}

	std::lock_guard lock(g_workload_stream_mutex);

	if ((g_workload_stream_mask & (1u << stream_id)) == 0) {
		return GRAPHICS5_DRIVER_ERROR_INVALID_VALUE;
	}

	if (info != nullptr) {
		std::memcpy(info, g_workload_streams[stream_id],
		            std::min(info_size, static_cast<size_t>(WORKLOAD_STREAM_RECORD_SIZE)));
	}
	if (active_mask != nullptr) {
		*active_mask = *reinterpret_cast<const volatile uint64_t*>(workload_mask_address(stream_id));
	}

	return OK;
}

uint32_t* KYTY_SYSV_ABI AgcCbNop(CommandBuffer* buf, uint32_t size_in_dwords) {
	if (buf == nullptr || size_in_dwords == 0) {
		return nullptr;
	}

	auto* cmd = buf->AllocateDW(size_in_dwords);

	if (cmd == nullptr) {
		return nullptr;
	}

	cmd[0] = KYTY_PM4(size_in_dwords, Pm4::IT_NOP, Pm4::R_ZERO);

	return cmd;
}

uint32_t KYTY_SYSV_ABI AgcCbNopGetSize(uint32_t size_in_dwords) {
	return 4u * size_in_dwords;
}

uint32_t* KYTY_SYSV_ABI AgcCbDispatch(CommandBuffer* buf, uint32_t thread_group_x,
                                      uint32_t thread_group_y, uint32_t thread_group_z,
                                      uint32_t modifier) {
	PRINT_NAME();

	if (buf == nullptr) {
		return nullptr;
	}
	// Before the allocation: a grow callback moves the buffer's note with it.
	const bool acb = agc_noted_acb(buf, buf->bottom);

	auto* cmd = buf->AllocateDW(5);

	if (cmd == nullptr) {
		return nullptr;
	}

	const uint32_t initiator = (modifier & 0xa038u) | 0x41u;
	cmd[0] = KYTY_PM4(5, Pm4::IT_DISPATCH_DIRECT, 0u);
	cmd[1] = thread_group_x;
	cmd[2] = thread_group_y;
	cmd[3] = thread_group_z;
	cmd[4] = acb ? NativeGpu::SafeForms::ComputeInitiator(initiator) : initiator;

	return cmd;
}

uint32_t KYTY_SYSV_ABI AgcCbDispatchGetSize() {
	PRINT_NAME();

	return 20;
}

static constexpr uint32_t BranchPacketSizeDw = 14;

static void write_branch_target(uint32_t* words, uint64_t address, uint8_t cache_policy,
                                 uint32_t size_in_dwords) {
	// No target (libSceAgc): address, size and cache policy all 0, so the CP never runs an IB at VA 0.
	if (address == 0) {
		words[0] = words[0] & 0x3u;
		words[1] = 0;
		words[2] = words[2] & 0xcff00000u;
		return;
	}
	words[0] = (words[0] & 0x3u) | (static_cast<uint32_t>(address) & ~0x3u);
	words[1] = static_cast<uint32_t>(address >> 32u);
	words[2] = (words[2] & 0xcff00000u) | (size_in_dwords & 0xfffffu) |
	           ((static_cast<uint32_t>(cache_policy) & 0x3u) << 28u);
}

uint64_t KYTY_SYSV_ABI AgcCbBranchGetSize() {
	PRINT_NAME();
	return BranchPacketSizeDw * sizeof(uint32_t);
}

int KYTY_SYSV_ABI AgcBranchPatchSetThenTarget(uint32_t* cmd, uint8_t cache_policy,
                                               const volatile uint32_t* target,
                                               uint32_t size_in_dwords) {
	PRINT_NAME();
	EXIT_NOT_IMPLEMENTED(cmd == nullptr);
	if (((cmd[0] >> 8u) & 0xffu) != Pm4::IT_INDIRECT_BUFFER) {
		return GRAPHICS5_ERROR_INVALID_PACKET;
	}
	write_branch_target(cmd + 8, reinterpret_cast<uint64_t>(target), cache_policy, size_in_dwords);
	return OK;
}

uint32_t* KYTY_SYSV_ABI AgcCbBranch(CommandBuffer* buf, uint8_t mode, uint8_t compare_function,
                                    const volatile uint64_t* compare_addr, uint64_t mask,
                                    uint64_t reference, uint8_t cache_policy1,
                                    const volatile uint32_t* buffer1, uint32_t size_in_dwords1,
                                    uint8_t cache_policy2, const volatile uint32_t* buffer2,
                                    uint32_t size_in_dwords2) {
	PRINT_NAME();

	AgcTrace("\t mode             = 0x%02" PRIx8 "\n"
	         "\t compare_function = 0x%02" PRIx8 "\n"
	         "\t compare_addr     = 0x%016" PRIx64 "\n"
	         "\t mask             = 0x%016" PRIx64 "\n"
	         "\t reference        = 0x%016" PRIx64 "\n"
	         "\t cache_policy1    = 0x%02" PRIx8 "\n"
	         "\t buffer1          = 0x%016" PRIx64 "\n"
	         "\t size_in_dwords1  = %" PRIu32 "\n"
	         "\t cache_policy2    = 0x%02" PRIx8 "\n"
	         "\t buffer2          = 0x%016" PRIx64 "\n"
	         "\t size_in_dwords2  = %" PRIu32 "\n",
	         mode, compare_function, reinterpret_cast<uint64_t>(compare_addr), mask, reference,
	         cache_policy1, reinterpret_cast<uint64_t>(buffer1), size_in_dwords1, cache_policy2,
	         reinterpret_cast<uint64_t>(buffer2), size_in_dwords2);

	EXIT_NOT_IMPLEMENTED(buf == nullptr);

	auto* cmd = buf->AllocateDW(BranchPacketSizeDw);

	if (cmd == nullptr) {
		LOGF_COLOR(Log::Color::Red, "\t failed to allocate branch packet\n");
		return nullptr;
	}

	const auto compare_vaddr = reinterpret_cast<uint64_t>(compare_addr);
	const auto then_vaddr    = reinterpret_cast<uint64_t>(buffer1);
	const auto else_vaddr    = reinterpret_cast<uint64_t>(buffer2);

	cmd[0]  = KYTY_PM4(BranchPacketSizeDw, Pm4::IT_INDIRECT_BUFFER, 0u);
	cmd[1]  = (mode & 0x3u) | ((static_cast<uint32_t>(compare_function) & 0x7u) << 8u);
	cmd[2]  = static_cast<uint32_t>(compare_vaddr & 0xfffffff8u);
	cmd[3]  = static_cast<uint32_t>((compare_vaddr >> 32u) & 0xffffffffu);
	cmd[4]  = static_cast<uint32_t>(mask & 0xffffffffu);
	cmd[5]  = static_cast<uint32_t>((mask >> 32u) & 0xffffffffu);
	cmd[6]  = static_cast<uint32_t>(reference & 0xffffffffu);
	cmd[7]  = static_cast<uint32_t>((reference >> 32u) & 0xffffffffu);
	std::fill(cmd + 8, cmd + BranchPacketSizeDw, 0u);
	write_branch_target(cmd + 8, then_vaddr, cache_policy1, size_in_dwords1);
	write_branch_target(cmd + 11, else_vaddr, cache_policy2, size_in_dwords2);

	return cmd;
}

uint32_t* KYTY_SYSV_ABI AgcCbSetShRegisterRangeDirect(CommandBuffer* buf, uint32_t offset,
                                                      const uint32_t* values, uint32_t num_values) {
	PRINT_NAME();

	EXIT_NOT_IMPLEMENTED(buf == nullptr);

	auto* cmd = buf->AllocateDW(num_values + 2);

	if (cmd == nullptr) {
		LOGF_COLOR(Log::Color::Red, "\t failed to allocate set-register-range command\n");
		return nullptr;
	}

	cmd[0] = KYTY_PM4(num_values + 2, Pm4::IT_SET_SH_REG, 0u);
	cmd[1] = offset & 0xffffu;
	if (NativeGpu::CmdTrapHleArmed() && values != nullptr && (offset & 0xffffu) <= 0x08u && (offset & 0xffffu) + num_values > 0x08u) {
		const uint32_t first[2] = {offset, num_values};
		NativeGpu::CmdTrapHleRecord(values[0x08u - (offset & 0xffffu)], 5, 0, first, 2);
	}

	if (values != nullptr) {
		memcpy(cmd + 2, values, static_cast<size_t>(num_values) * 4);
	}

	return cmd;
}

uint32_t KYTY_SYSV_ABI AgcCbSetShRegisterRangeDirectGetSize(uint32_t num_values) {
	PRINT_NAME();

	AgcTrace("\t num_values = %" PRIu32 "\n", num_values);

	return 4u * num_values + 8u;
}

// Emits one packet per run of consecutive offsets. A run's values are read after the previous
// run is allocated; a run that cannot be allocated is skipped.
static uint32_t* set_registers_direct(CommandBuffer* buf, const volatile ShaderRegister* regs,
                                      uint32_t num_regs, uint32_t op) {
	if (num_regs == 0) {
		return nullptr;
	}

	EXIT_NOT_IMPLEMENTED(buf == nullptr);
	EXIT_NOT_IMPLEMENTED(regs == nullptr);

	auto* values = static_cast<uint32_t*>(__builtin_alloca(num_regs * sizeof(uint32_t)));
	values[0]    = regs[0].value;

	uint32_t* first_cmd        = nullptr;
	uint32_t  run_start_index  = 0;
	uint32_t  run_start_offset = regs[0].offset;
	uint32_t  prev_offset      = run_start_offset;
	uint32_t  i                = 1;

	for (;;) {
		if (i < num_regs) {
			const auto offset = regs[i].offset;
			if (offset == prev_offset + 1u) {
				values[i]   = regs[i].value;
				prev_offset = offset;
				i++;
				continue;
			}
		}

		const auto run_count = i - run_start_index;
		auto*      cmd       = buf->AllocateDW(run_count + 2u);

		if (cmd != nullptr) {
			if (first_cmd == nullptr) {
				first_cmd = cmd;
			}

			cmd[0] = KYTY_PM4(run_count + 2u, op, 0u);
			cmd[1] = run_start_offset & 0xffffu;
			memcpy(cmd + 2, values + run_start_index,
			       static_cast<size_t>(run_count) * sizeof(uint32_t));
		}

		if (i == num_regs) {
			return first_cmd;
		}

		run_start_index  = i;
		run_start_offset = regs[i].offset;
		prev_offset      = run_start_offset;
		values[i]        = regs[i].value;
		i++;
	}
}

uint32_t* KYTY_SYSV_ABI AgcCbSetShRegistersDirect(CommandBuffer*                 buf,
                                                  const volatile ShaderRegister* regs,
                                                  uint32_t                       num_regs) {
	TrapShPairs(regs, num_regs, 3);
	return set_registers_direct(buf, regs, num_regs, Pm4::IT_SET_SH_REG);
}

uint32_t* KYTY_SYSV_ABI AgcCbSetUcRegistersDirect(CommandBuffer*                 buf,
                                                  const volatile ShaderRegister* regs,
                                                  uint32_t                       num_regs) {
	PRINT_NAME();

	AgcTrace("\t regs     = 0x%016" PRIx64 "\n"
	         "\t num_regs = %" PRIu32 "\n",
	         reinterpret_cast<uint64_t>(regs), num_regs);

	return set_registers_direct(buf, regs, num_regs, Pm4::IT_SET_UCONFIG_REG);
}

int KYTY_SYSV_ABI AgcDebugRaiseException(uint32_t exception_id) {
	PRINT_NAME();

	AgcTrace("\t exception_id = 0x%08" PRIx32 "\n", exception_id);

	// libSceAgc's driver raises a kernel debug exception for id 1 and returns an error either way (0x8a6d0003 after
	// a raised one); no debugger here, so nothing is raised.
	return static_cast<int>(0x8a6d0003u);
}

uint32_t* KYTY_SYSV_ABI AgcCbReleaseMem(CommandBuffer* buf, uint8_t action, uint16_t gcr_cntl,
                                        uint8_t dst, uint8_t cache_policy,
                                        const volatile Label* address, uint8_t data_sel,
                                        uint64_t data, uint16_t gds_offset, uint16_t gds_size,
                                        uint8_t interrupt, uint32_t interrupt_ctx_id) {
	PRINT_NAME();

	EXIT_NOT_IMPLEMENTED(buf == nullptr);

	auto* cmd = buf->AllocateDW(8);

	if (cmd == nullptr) {
		LOGF_COLOR(Log::Color::Red, "\t failed to allocate release_mem packet\n");
		return nullptr;
	}

	auto packet_gcr_cntl = static_cast<uint32_t>(gcr_cntl);
	if ((packet_gcr_cntl & 0x300u) == 0x100u) {
		packet_gcr_cntl |= 0x200u;
	}

	auto address_value = reinterpret_cast<uint64_t>(address);
	auto packet_data   = data;
	if ((interrupt & 0x7u) == 4u) {
		address_value = 0;
		packet_data   = 0;
	} else if ((data_sel & 0x7u) == 5u) {
		packet_data = static_cast<uint64_t>(gds_offset) | (static_cast<uint64_t>(gds_size) << 16u);
	}

	const uint32_t packet_action      = static_cast<uint32_t>(action) & 0x3fu;
	const uint32_t packet_event_index = (action >= 0x2fu ? 6u : 5u);

	// A hardware RELEASE_MEM, as libSceAgc writes it (Kyty used to wrap the body in a NOP marker).
	cmd[0] = KYTY_PM4(8, Pm4::IT_RELEASE_MEM, 0u);
	cmd[1] = packet_action | (packet_event_index << 8u) | ((packet_gcr_cntl & 0xfffu) << 12u) |
	         ((static_cast<uint32_t>(cache_policy) & 0x3u) << 25u);
	cmd[2] = ((static_cast<uint32_t>(dst) & 0x3u) << 16u) |
	         ((static_cast<uint32_t>(interrupt) & 0x7u) << 24u) |
	         ((static_cast<uint32_t>(data_sel) & 0x7u) << 29u);
	cmd[3] = static_cast<uint32_t>(address_value & 0xfffffffcu);
	cmd[4] = static_cast<uint32_t>((address_value >> 32u) & 0xffffffffu);
	cmd[5] = static_cast<uint32_t>(packet_data & 0xffffffffu);
	cmd[6] = static_cast<uint32_t>((packet_data >> 32u) & 0xffffffffu);
	cmd[7] = interrupt_ctx_id & 0x07ffffffu;
	return cmd;
}

uint32_t KYTY_SYSV_ABI AgcCbQueueEndOfPipeActionGetSize() {
	PRINT_NAME();

	return 32;
}

// libSceAgc's queue resets: a NOP, a start marker (SQ_THREAD_TRACE_USERDATA_2 0x342) with 0xce000000 | op (bit 21: the
// slot was not set up by the title, bit 22: the call is not the title's) and the slot's version, each op bit's block
// in a fixed order, each allocated on its own, then an end marker. Other op bits only reach the marker.
static uint32_t agc_reset_marker(uint32_t op, const AgcStateSlot* rec, bool outside) {
	return 0xce000000u | (op & 0xffffu) | ((rec->from_title ? 0u : 1u) << 21u) | ((outside ? 0u : 1u) << 22u);
}

static uint32_t* put_indirect(CommandBuffer* buf, uint32_t header, const void* table, uint32_t count) {
	auto* cmd = buf->AllocateDW(5);
	if (cmd == nullptr) {
		return nullptr;
	}
	const auto addr = reinterpret_cast<uint64_t>(table);
	cmd[0]          = header;
	cmd[1]          = static_cast<uint32_t>(addr) & ~0x3u;
	cmd[2]          = static_cast<uint32_t>(addr >> 32u);
	cmd[3]          = 0x80000000u;
	cmd[4]          = count & 0x3fffu;
	return cmd;
}

static bool put_words(CommandBuffer* buf, std::initializer_list<uint32_t> words) {
	auto* cmd = buf->AllocateDW(static_cast<uint32_t>(words.size()));
	if (cmd == nullptr) {
		return false;
	}
	std::copy(words.begin(), words.end(), cmd);
	return true;
}

static uint32_t* agc_reset_queue(CommandBuffer* buf, uint32_t op, const AgcStateSlot* rec, bool outside) {
	op &= 0xffffu;
	if ((op & 0x8000u) != 0) {
		rec = agc_current_slot();
	}
	if (buf == nullptr || rec == nullptr) {
		return nullptr;
	}
	auto* first = AgcCbNop(buf, 1);
	if (first == nullptr) {
		return nullptr;
	}
	const uint32_t marker = agc_reset_marker(op, rec, outside);
	if (!put_words(buf, {0xc0027904u, 0x342u, marker, rec->version})) {
		return nullptr;
	}
	if ((op & 0x80u) != 0 && !put_words(buf, {0xc0004600u, 0x00000407u})) { // CS_PARTIAL_FLUSH
		return nullptr;
	}
	if ((op & 0x100u) != 0 && !put_words(buf, {0xc0004600u, 0x00000410u})) { // VS_PARTIAL_FLUSH
		return nullptr;
	}
	if ((op & 0x400u) != 0 && buf->ReserveDW(16)) {
		// A pushed context popped: COND_EXEC on the push flag, CLEAR_STATE 2, the flags back to {0, 1}. Left out silently
		// when there is no room.
		const auto flags = reinterpret_cast<uint64_t>(g_agc_context_flags);
		put_words(buf, {0xc0032200u, static_cast<uint32_t>(flags) & ~3u, static_cast<uint32_t>(flags >> 32u), 0u, 0x0000000bu,
		                0xc0001200u, 0x00000002u, 0xc0071e00u, 0x40000267u, static_cast<uint32_t>(flags),
		                static_cast<uint32_t>(flags >> 32u), 0u, 1u, 0u, 0u, 6u});
	}
	if ((op & 0x1u) != 0 && put_indirect(buf, 0xc0039f00u, rec->cx, rec->cx_count) == nullptr) {
		return nullptr;
	}
	if ((op & 0x2u) != 0 && put_indirect(buf, 0xc0036300u, rec->sh, rec->sh_count) == nullptr) {
		return nullptr;
	}
	if ((op & 0x804u) != 0) { // 4: all but the tail, 0x800: the tail
		const ShaderRegister* table = rec->uc;
		uint32_t              count = rec->uc_count;
		if ((op & 0x804u) == 0x4u) {
			count = rec->uc_count - rec->uc_tail;
		} else if ((op & 0x804u) == 0x800u) {
			table = rec->uc + (rec->uc_count - rec->uc_tail);
			count = rec->uc_tail;
		}
		const uint32_t header = KYTY_PM4(5, Pm4::IT_SET_UCONFIG_REG_INDIRECT, reg_indirect_pm4_r(RegIndirectPacket::Uc));
		if (put_indirect(buf, header, table, count) == nullptr) {
			return nullptr;
		}
	}
	if ((op & 0x8u) != 0 && !put_words(buf, {0xc0002f00u, 0x00000001u})) { // NUM_INSTANCES 1
		return nullptr;
	}
	if ((op & 0x10u) != 0) { // the index buffer: VGT_INDEX_TYPE 16-bit, INDEX_BASE 0, INDEX_BUFFER_SIZE 0xffffffff
		if (!put_words(buf, {0xc0017a00u, 0x20000243u, 0x00000480u}) || !put_words(buf, {0xc0012600u, 0u, 0u}) ||
		    AgcDcbSetIndexCount(buf, 0xffffffffu) == nullptr) {
			return nullptr;
		}
	}
	if ((op & 0x20u) != 0) { // the indirect-argument base (SET_BASE 1) to 0, compute then graphics
		if (AgcDcbSetBaseIndirectArgs(buf, 1, nullptr) == nullptr || AgcDcbSetBaseIndirectArgs(buf, 0, nullptr) == nullptr) {
			return nullptr;
		}
	}
	if ((op & 0x40u) != 0) { // caches: ACQUIRE_MEM, then the CB/DB meta flushes 0x2e and 0x2c
		if (!put_words(buf, {0xc0065800u, 0x86007fc0u, 0xfffffffeu, 0x000000ffu, 0x00000001u, 0u, 0x00000019u, 0x0000c3e1u}) ||
		    AgcDcbEventWrite(buf, 0x2e, nullptr) == nullptr || AgcDcbEventWrite(buf, 0x2c, nullptr) == nullptr) {
			return nullptr;
		}
	}
	// PIXEL_PIPE_STAT_CONTROL: 0x07fffc00 is the gfx10 control word (COUNTER_ID 0, STRIDE 2, INSTANCE_EN_LO 0xffff for the
	// 16 RBs), not an address.
	if ((op & 0x200u) != 0 && AgcDcbEventWrite(buf, 0x38, reinterpret_cast<const volatile void*>(0x07fffc00ull)) == nullptr) {
		return nullptr;
	}
	if (!put_words(buf, {0xc0017904u, 0x342u, 0xce800000u | (marker & 0x00600000u)})) {
		return nullptr;
	}
	return first;
}

static const AgcStateSlot* agc_state_slot(uint32_t idx) {
	return idx < 2 ? &g_agc_slots[idx] : nullptr;
}

uint32_t* KYTY_SYSV_ABI AgcDcbResetQueue(CommandBuffer* buf, uint32_t op, uint32_t idx) {
	PRINT_NAME();
	agc_note_dcb(buf);
	AgcTrace("\t op    = 0x%08" PRIx32 "\n"
	         "\t idx   = %" PRIu32 "\n",
	         op, idx);
	return agc_reset_queue(buf, op, agc_state_slot(idx), true);
}

// Every reset but the context pop (0x0bff) on the current slot; NULL before the title's AgcInit.
uint32_t* KYTY_SYSV_ABI AgcDcbResetQueueCurrent(CommandBuffer* buf) {
	PRINT_NAME();
	agc_note_dcb(buf);
	return agc_reset_queue(buf, 0x0bffu, agc_current_slot(), true);
}

// The ACB reset: start marker at the cursor (room for 4, the callback's result not checked), CS_PARTIAL_FLUSH (0x80),
// the slot's compute SH defaults blob (2; none built is NULL), the caches (0x40, 0x100), end marker.
uint32_t* KYTY_SYSV_ABI AgcAcbResetQueue(CommandBuffer* buf, uint32_t op, uint32_t idx) {
	PRINT_NAME();
	agc_note_acb(buf);
	AgcTrace("\t op    = 0x%08" PRIx32 "\n"
	         "\t idx   = %" PRIu32 "\n",
	         op, idx);

	op &= 0xffffu;
	const AgcStateSlot* e = (op & 0x8000u) != 0 ? agc_current_slot() : agc_state_slot(idx);
	if (buf == nullptr || e == nullptr || !buf->ReserveSoftDW(4)) {
		return nullptr;
	}
	const uint32_t m     = agc_reset_marker(op, e, true);
	auto*          start = buf->cursor_up;
	start[0]             = 0xc0027900u;
	start[1]             = 0x342u;
	start[2]             = m;
	start[3]             = e->version;
	agc_tag_in(start, true);
	buf->cursor_up += 4;
	if ((op & 0x80u) != 0 && !put_words(buf, {0xc0004600u, 0x00000407u})) {
		return nullptr;
	}
	if ((op & 0x2u) != 0) {
		if (e->acb_bytes == 0) {
			return nullptr;
		}
		auto* cmd = buf->AllocateDW((e->acb_bytes + 3u) >> 2u);
		if (cmd == nullptr) {
			return nullptr;
		}
		memcpy(cmd, e->acb, e->acb_bytes);
	}
	if ((op & 0x140u) != 0 && AgcAcbAcquireMem(buf, (op & 0x100u) != 0 ? 0xc3a1u : 0xc1u, nullptr, 0, 0) == nullptr) {
		return nullptr;
	}
	if (!buf->ReserveSoftDW(3)) {
		return nullptr;
	}
	auto* end = buf->cursor_up;
	end[0]    = 0xc0017900u;
	end[1]    = 0x342u;
	end[2]    = (m & 0xcf600000u) | 0x800000u;
	agc_tag_in(end, true);
	buf->cursor_up += 3;
	return start;
}

// The current slot's compute SH defaults blob alone; NULL before the title's AgcInit or without a blob.
uint32_t* KYTY_SYSV_ABI AgcAcbResetComputeDefaults(CommandBuffer* buf) {
	PRINT_NAME();
	agc_note_acb(buf);
	const AgcStateSlot* e = agc_current_slot();
	if (buf == nullptr || e == nullptr || e->acb_bytes == 0) {
		return nullptr;
	}
	auto* cmd = buf->AllocateDW((e->acb_bytes + 3u) >> 2u);
	if (cmd != nullptr) {
		memcpy(cmd, e->acb, e->acb_bytes);
	}
	return cmd;
}

uint32_t* KYTY_SYSV_ABI AgcDcbClearState(CommandBuffer* buf, uint32_t mode) {
	PRINT_NAME();
	agc_note_dcb(buf);
	if (buf == nullptr) {
		return nullptr;
	}
	auto* cmd = buf->AllocateDW(2);
	if (cmd == nullptr) {
		return nullptr;
	}
	cmd[0] = KYTY_PM4(2, Pm4::IT_CLEAR_STATE, 0u);
	cmd[1] = mode & 0xfu;
	return cmd;
}

// SET_CONFIG_REG (0x68), as SetCxRegisterDirect with its opcode.
uint32_t* KYTY_SYSV_ABI AgcDcbSetCfRegisterDirect(CommandBuffer* buf, ShaderRegister reg) {
	PRINT_NAME();
	agc_note_dcb(buf);
	if (buf == nullptr) {
		return nullptr;
	}
	auto* cmd = buf->AllocateDW(3);
	if (cmd == nullptr) {
		return nullptr;
	}
	cmd[0] = 0xc0016800u;
	cmd[1] = reg.offset & 0xffffu;
	cmd[2] = reg.value;
	return cmd;
}

// SET_CONFIG_REG on a range: room for num_values + 2 (the callback's result is not checked), the header with the
// first value, then the other values in a second allocation. The length field is not masked; a failed second
// allocation still returns the header.
uint32_t* KYTY_SYSV_ABI AgcDcbSetCfRegisterRangeDirect(CommandBuffer* buf, uint32_t offset, const uint32_t* values,
                                                       uint32_t num_values) {
	PRINT_NAME();
	agc_note_dcb(buf);
	if (buf == nullptr || !buf->ReserveSoftDW(num_values + 2u)) {
		return nullptr;
	}
	auto* cmd = buf->AllocateDW(3);
	if (cmd == nullptr) {
		return nullptr;
	}
	cmd[0] = 0xc0006800u | (num_values << 16u);
	cmd[1] = offset & 0xffffu;
	cmd[2] = values[0];
	if (num_values >= 2) {
		if (auto* rest = buf->AllocateDW(num_values - 1u); rest != nullptr) {
			memcpy(rest, values + 1, static_cast<size_t>(num_values - 1u) * 4u);
		}
	}
	return cmd;
}

uint32_t* KYTY_SYSV_ABI AgcDcbSetShRegisterDirect(CommandBuffer* buf, ShaderRegister reg) {
	PRINT_NAME();
	agc_note_dcb(buf);

	EXIT_NOT_IMPLEMENTED(buf == nullptr);

	auto* cmd = buf->AllocateDW(3);

	if (cmd == nullptr) {
		LOGF_COLOR(Log::Color::Red, "\t failed to allocate set-sh-register-direct command\n");
		return nullptr;
	}

	cmd[0] = KYTY_PM4(3, Pm4::IT_SET_SH_REG, 0u);
	cmd[1] = reg.offset & 0xffffu;
	cmd[2] = reg.value;
	TrapShPairs(&reg, 1, 4);

	return cmd;
}

uint32_t* KYTY_SYSV_ABI AgcDcbSetCxRegisterDirect(CommandBuffer* buf, ShaderRegister reg) {
	PRINT_NAME();
	agc_note_dcb(buf);

	EXIT_NOT_IMPLEMENTED(buf == nullptr);

	auto* cmd = buf->AllocateDW(3);

	if (cmd == nullptr) {
		LOGF_COLOR(Log::Color::Red, "\t failed to allocate set-cx-register-direct command\n");
		return nullptr;
	}

	cmd[0] = KYTY_PM4(3, Pm4::IT_SET_CONTEXT_REG, 0u);
	cmd[1] = reg.offset & 0xffffu;
	cmd[2] = reg.value;

	return cmd;
}

uint32_t KYTY_SYSV_ABI AgcDcbSetCxRegisterDirectGetSize() {
	PRINT_NAME();

	return 12;
}

uint32_t* KYTY_SYSV_ABI AgcDcbSetUcRegisterDirect(CommandBuffer* buf, ShaderRegister reg) {
	PRINT_NAME();
	agc_note_dcb(buf);

	EXIT_NOT_IMPLEMENTED(buf == nullptr);

	auto* cmd = buf->AllocateDW(3);

	if (cmd == nullptr) {
		LOGF_COLOR(Log::Color::Red, "\t failed to allocate set-uc-register-direct command\n");
		return nullptr;
	}

	cmd[0] = KYTY_PM4(3, Pm4::IT_SET_UCONFIG_REG, 0u);
	cmd[1] = reg.offset & 0xffffu;
	cmd[2] = reg.value;

	return cmd;
}

uint32_t* KYTY_SYSV_ABI AgcDcbSetCxRegistersIndirect(CommandBuffer*                 buf,
                                                     const volatile ShaderRegister* regs,
                                                     uint32_t                       num_regs) {
	PRINT_NAME();
	agc_note_dcb(buf);

	AgcTrace("\t regs     = 0x%016" PRIx64 "\n"
	         "\t num_regs = %" PRIu32 "\n",
	         reinterpret_cast<uint64_t>(regs), num_regs);

	EXIT_NOT_IMPLEMENTED(buf == nullptr);

	auto* cmd = buf->AllocateDW(RegIndirectPacketSizeDw);

	if (cmd == nullptr) {
		return nullptr;
	}

	auto vaddr = reinterpret_cast<uint64_t>(regs);

	reg_indirect_write_packet(cmd, vaddr, num_regs, RegIndirectPacket::Cx);

	return cmd;
}

uint64_t KYTY_SYSV_ABI AgcDcbSetCxRegistersIndirectGetSize() {
	PRINT_NAME();
	return RegIndirectPacketSizeDw * sizeof(uint32_t);
}

uint32_t* KYTY_SYSV_ABI AgcDcbSetShRegistersIndirect(CommandBuffer*                 buf,
                                                     const volatile ShaderRegister* regs,
                                                     uint32_t                       num_regs) {
	PRINT_NAME();
	agc_note_dcb(buf);

	AgcTrace("\t regs     = 0x%016" PRIx64 "\n"
	         "\t num_regs = %" PRIu32 "\n",
	         reinterpret_cast<uint64_t>(regs), num_regs);

	EXIT_NOT_IMPLEMENTED(buf == nullptr);

	auto* cmd = buf->AllocateDW(RegIndirectPacketSizeDw);

	if (cmd == nullptr) {
		return nullptr;
	}

	auto vaddr = reinterpret_cast<uint64_t>(regs);

	TrapShPairs(regs, num_regs, 2);
	reg_indirect_write_packet(cmd, vaddr, num_regs, RegIndirectPacket::Sh);

	return cmd;
}

uint64_t KYTY_SYSV_ABI AgcDcbSetShRegistersIndirectGetSize() {
	PRINT_NAME();

	return RegIndirectPacketSizeDw * sizeof(uint32_t);
}

uint32_t* KYTY_SYSV_ABI AgcDcbSetUcRegistersIndirect(CommandBuffer*                 buf,
                                                     const volatile ShaderRegister* regs,
                                                     uint32_t                       num_regs) {
	PRINT_NAME();
	agc_note_dcb(buf);

	AgcTrace("\t regs     = 0x%016" PRIx64 "\n"
	         "\t num_regs = %" PRIu32 "\n",
	         reinterpret_cast<uint64_t>(regs), num_regs);

	EXIT_NOT_IMPLEMENTED(buf == nullptr);

	auto* cmd = buf->AllocateDW(RegIndirectPacketSizeDw);

	if (cmd == nullptr) {
		return nullptr;
	}

	auto vaddr = reinterpret_cast<uint64_t>(regs);

	reg_indirect_write_packet(cmd, vaddr, num_regs, RegIndirectPacket::Uc);

	return cmd;
}

uint32_t* KYTY_SYSV_ABI AgcDcbSetIndexSize(CommandBuffer* buf, uint8_t index_size,
                                           uint8_t cache_policy) {
	PRINT_NAME();
	agc_note_dcb(buf);

	AgcTrace("\t index_size   = 0x%" PRIx8 "\n"
	         "\t cache_policy = 0x%" PRIx8 "\n",
	         index_size, cache_policy);

	EXIT_NOT_IMPLEMENTED(buf == nullptr);
	auto* cmd = buf->AllocateDW(3);

	if (cmd == nullptr) {
		return nullptr;
	}

	cmd[0] = KYTY_PM4(3, Pm4::IT_SET_UCONFIG_REG_INDEX, 0u);
	cmd[1] = 0x20000000u | Pm4::VGT_INDEX_TYPE;
	cmd[2] = 0x400u | (index_size & 0x3u) | ((cache_policy & 0x3u) << 6u);

	return cmd;
}

uint32_t* KYTY_SYSV_ABI AgcDcbSetIndexBuffer(CommandBuffer* buf, uint64_t index_addr) {
	PRINT_NAME();
	agc_note_dcb(buf);

	AgcTrace("\t index_addr = 0x%016" PRIx64 "\n", index_addr);

	EXIT_NOT_IMPLEMENTED(buf == nullptr);

	auto* cmd = buf->AllocateDW(3);

	if (cmd == nullptr) {
		return nullptr;
	}

	cmd[0] = KYTY_PM4(3, Pm4::IT_INDEX_BASE, 0u);
	cmd[1] = static_cast<uint32_t>(index_addr & 0xfffffffeu);
	cmd[2] = static_cast<uint32_t>((index_addr >> 32u) & 0xffffffffu);

	return cmd;
}

uint32_t* KYTY_SYSV_ABI AgcDcbSetIndexCount(CommandBuffer* buf, uint32_t index_count) {
	PRINT_NAME();
	agc_note_dcb(buf);

	AgcTrace("\t index_count = 0x%" PRIx32 "\n", index_count);

	EXIT_NOT_IMPLEMENTED(buf == nullptr);

	auto* cmd = buf->AllocateDW(2);

	if (cmd == nullptr) {
		return nullptr;
	}

	cmd[0] = KYTY_PM4(2, Pm4::IT_INDEX_BUFFER_SIZE, 0u);
	cmd[1] = index_count != 0 ? index_count : 1u; // libSceAgc never writes a size of 0 (agc diff)

	return cmd;
}

uint32_t* KYTY_SYSV_ABI AgcDcbSetNumInstances(CommandBuffer* buf, uint32_t num_instances) {
	PRINT_NAME();
	agc_note_dcb(buf);

	AgcTrace("\t num_instances = 0x%" PRIx32 "\n", num_instances);

	if (buf == nullptr) {
		return nullptr;
	}

	auto* cmd = buf->AllocateDW(2);

	if (cmd == nullptr) {
		return nullptr;
	}

	cmd[0] = KYTY_PM4(2, Pm4::IT_NUM_INSTANCES, 0u);
	cmd[1] = num_instances;

	return cmd;
}

uint32_t KYTY_SYSV_ABI AgcDcbSetNumInstancesGetSize() {
	PRINT_NAME();

	return 8;
}

static uint32_t extract_modifier_bits(uint32_t modifier, uint32_t start, uint32_t count) {
	return (modifier >> start) & ((1u << count) - 1u);
}

static uint32_t indirect_modifier_sgpr_base(uint32_t modifier) {
	const auto stage = modifier >> 29u;
	return ((stage == 3u || stage == 5u) ? 0x80u : 0u) + 0x8cu;
}

static uint64_t decode_indirect_modifier_patch_offsets(uint64_t modifier, bool indexed) {
	const auto low       = static_cast<uint32_t>(modifier);
	const auto sgpr_base = indirect_modifier_sgpr_base(low);

	uint64_t base_vtx_loc = 0x280u;
	if ((low & 0x1u) != 0) {
		base_vtx_loc = sgpr_base + extract_modifier_bits(low, 9u, 5u);
	}

	uint64_t start_inst_loc = 0x280u;
	if ((low & 0x4u) != 0) {
		start_inst_loc = sgpr_base + extract_modifier_bits(low, 19u, 5u);
	}

	if (indexed && (low & 0x2u) != 0) {
		base_vtx_loc |= static_cast<uint64_t>(sgpr_base + extract_modifier_bits(low, 14u, 5u))
		                << 16u;
	}

	return base_vtx_loc | (start_inst_loc << 32u);
}

static uint32_t decode_indirect_draw_initiator(uint64_t modifier) {
	const auto low       = static_cast<uint32_t>(modifier);
	uint32_t   initiator = 2u;

	if ((modifier & (1ull << 32u)) == 0) {
		initiator = ((low >> 3u) & 0x20u) | 2u;
	}

	return initiator;
}

static uint32_t decode_draw_index_initiator(uint64_t modifier) {
	if ((modifier & (1ull << 32u)) != 0) {
		return 0;
	}

	return (static_cast<uint32_t>(modifier) >> 3u) & 0x20u;
}

static constexpr uint32_t AGC_MARKER_SET_TAG                    = 0xc0000000u; // debug markers (agc_marker_write)
static constexpr uint32_t AGC_MARKER_PUSH_TAG                   = 0xc1000000u;
static constexpr uint32_t AGC_MARKER_POP_TAG                    = 0xc2000000u;
static constexpr uint32_t AGC_DRAW_INDIRECT_MULTI_BEGIN_TAG     = 0xc6000008u;
static constexpr uint32_t AGC_DRAW_INDEX_INDIRECT_MULTI_BEGIN_TAG = 0xc6000005u;
static constexpr uint32_t AGC_DRAW_INDEX_MULTI_INSTANCED_BEGIN_TAG = 0xc6000006u;
static constexpr uint32_t AGC_DRAW_INDIRECT_MULTI_END_TAG       = 0xc6000000u;
static constexpr uint32_t AGC_WAIT_USER_DATA_BEGIN_32_TAG       = 0xc8010000u;
static constexpr uint32_t AGC_WAIT_USER_DATA_BEGIN_64_TAG       = 0xc8020000u;
static constexpr uint32_t AGC_WAIT_USER_DATA_END_TAG            = 0xc8000000u;
static constexpr uint32_t AGC_MEM_SEMAPHORE_SIGNAL_BEGIN_TAG    = 0xc9010000u;
static constexpr uint32_t AGC_MEM_SEMAPHORE_WAIT_BEGIN_TAG      = 0xc9020000u;
static constexpr uint32_t AGC_MEM_SEMAPHORE_END_TAG             = 0xc9000000u;
// libSceAgcDriver's markers (agc_write_marker), tag in the top byte: SetFlip (with a payload),
// WaitUntilSafeForRendering (begin and end), SetWorkloadsActive (with a payload), SetWorkloadComplete.
static constexpr uint32_t AGC_FLIP_TAG                          = 0xc7000000u;
static constexpr uint32_t AGC_WAIT_UNTIL_SAFE_TAG               = 0xcb000000u;
static constexpr uint32_t AGC_WORKLOADS_ACTIVE_TAG              = 0xcc000000u;
static constexpr uint32_t AGC_WORKLOAD_COMPLETE_TAG             = 0xcd000000u;
static constexpr uint32_t AGC_WAIT_USER_DATA_BEGIN_DW           = 4u;
static constexpr uint32_t AGC_INTERNAL_DATA_PACKET_SIZE_DW      = 3u;

// libSceAgc writes these with the header's bit 2 set in DCBs and clear in ACBs (agc diff against
// the real library).
static thread_local bool g_agc_internal_data_in_acb = false;

static void write_agc_internal_data_packet(uint32_t* cmd, uint32_t tag) {
	cmd[0] = KYTY_PM4(AGC_INTERNAL_DATA_PACKET_SIZE_DW, Pm4::IT_SET_UCONFIG_REG, g_agc_internal_data_in_acb ? 0u : 1u);
	cmd[1] = Pm4::SQ_THREAD_TRACE_USERDATA_2;
	cmd[2] = tag;
	agc_tag_in(cmd, g_agc_internal_data_in_acb);
}

// The register libSceAgcDriver's markers write their payload to: SQ_THREAD_TRACE_USERDATA_3.
static constexpr uint32_t AGC_INTERNAL_DATA_PAYLOAD_REGISTER = 0x343u;

// The dwords agc_write_marker writes for a payload of payload_dw dwords.
static constexpr uint32_t agc_marker_payload_size_dw(uint32_t payload_dw) {
	return payload_dw == 0 ? AGC_INTERNAL_DATA_PACKET_SIZE_DW : payload_dw == 1 ? 4u : payload_dw + 7u;
}

// libSceAgcDriver's marker: one SET_UCONFIG_REG of SQ_THREAD_TRACE_USERDATA_2 (0x342) with the value;
// with a payload the same packet also sets SQ_THREAD_TRACE_USERDATA_3 (0x343) to its first dword, and
// the rest goes to 0x343 through a WRITE_DATA to the register (DST_SEL 0, WR_CONFIRM). The headers'
// bit 2 is set in a DCB and clear in an ACB. Returns the dwords written.
static uint32_t agc_write_marker(uint32_t* p, bool acb, uint32_t value, const uint32_t* payload, uint32_t dwords) {
	const uint32_t r = acb ? 0u : 1u;
	if (payload == nullptr || dwords == 0) {
		p[0] = KYTY_PM4(AGC_INTERNAL_DATA_PACKET_SIZE_DW, Pm4::IT_SET_UCONFIG_REG, r);
		p[1] = Pm4::SQ_THREAD_TRACE_USERDATA_2;
		p[2] = value;
		agc_tag_in(p, acb);
		return AGC_INTERNAL_DATA_PACKET_SIZE_DW;
	}
	p[0] = KYTY_PM4(4, Pm4::IT_SET_UCONFIG_REG, r);
	p[1] = Pm4::SQ_THREAD_TRACE_USERDATA_2;
	p[2] = value;
	p[3] = payload[0];
	agc_tag_in(p, acb);
	if (dwords == 1) {
		return 4;
	}
	const uint32_t rest  = dwords - 1u;
	auto*          write = p + 4;
	write[0]             = KYTY_PM4(rest + 4u, Pm4::IT_WRITE_DATA, r);
	write[1]             = 0x06010000u;
	write[2]             = 0xc000u | AGC_INTERNAL_DATA_PAYLOAD_REGISTER;
	write[3]             = 0;
	std::memcpy(write + 4, payload + 1, static_cast<size_t>(rest) * sizeof(uint32_t));
	agc_tag_in(write, acb);
	return 8u + rest;
}

uint32_t* KYTY_SYSV_ABI AgcDcbDrawIndex(CommandBuffer* buf, uint32_t index_count,
                                        const volatile void* index_addr, uint64_t modifier) {
	PRINT_NAME();
	agc_note_dcb(buf);

	AgcTrace("\t index_count = 0x%" PRIx32 "\n"
	         "\t index_addr  = 0x%016" PRIx64 "\n"
	         "\t modifier    = 0x%016" PRIx64 "\n",
	         index_count, reinterpret_cast<uint64_t>(index_addr), modifier);

	EXIT_NOT_IMPLEMENTED(buf == nullptr);

	auto* cmd = buf->AllocateDW(6);

	if (cmd == nullptr) {
		return nullptr;
	}

	auto vaddr = reinterpret_cast<uint64_t>(index_addr);

	cmd[0] = KYTY_PM4(6, Pm4::IT_DRAW_INDEX_2, 0u);
	cmd[1] = (index_count == 0 ? 1u : index_count);
	cmd[2] = static_cast<uint32_t>(vaddr & 0xffffffffu);
	cmd[3] = static_cast<uint32_t>((vaddr >> 32u) & 0xffffffffu);
	cmd[4] = index_count;
	cmd[5] = decode_draw_index_initiator(modifier);

	return cmd;
}

uint32_t KYTY_SYSV_ABI AgcDcbDrawIndexGetSize() {
	PRINT_NAME();

	return 6u * 4u;
}

// DRAW_INDEX_MULTI_INST (0x3A): instance_count draws of index_count indices from index_addr, each with VGT_OBJECT_ID
// from the next dword of object_ids (instance_count dwords). The body is libSceAgc's: N, the table, MAX_SIZE
// (index_count, at least 1), the index buffer, index_count, the initiator with UNROLLED_INST. libSceAgc checks none of
// the arguments; the packet's first dword is the instance count, not an index count.
uint32_t* KYTY_SYSV_ABI AgcDcbDrawIndexMultiInstanced(CommandBuffer* buf, uint32_t instance_count,
                                                      const volatile void* object_ids,
                                                      const volatile void* index_addr,
                                                      uint32_t index_count, uint64_t modifier) {
	PRINT_NAME();
	agc_note_dcb(buf);

	AgcTrace("\t instance_count = 0x%" PRIx32 "\n"
	         "\t object_ids     = 0x%016" PRIx64 "\n"
	         "\t index_addr     = 0x%016" PRIx64 "\n"
	         "\t index_count    = 0x%" PRIx32 "\n"
	         "\t modifier       = 0x%016" PRIx64 "\n",
	         instance_count, reinterpret_cast<uint64_t>(object_ids),
	         reinterpret_cast<uint64_t>(index_addr), index_count, modifier);

	EXIT_NOT_IMPLEMENTED(buf == nullptr);

	// libSceAgc brackets the packet with internal-data tags (0xc6000006 ... 0xc6000000).
	auto* start = buf->AllocateDW(AGC_INTERNAL_DATA_PACKET_SIZE_DW + 9u + AGC_INTERNAL_DATA_PACKET_SIZE_DW);

	if (start == nullptr) {
		return nullptr;
	}
	write_agc_internal_data_packet(start, AGC_DRAW_INDEX_MULTI_INSTANCED_BEGIN_TAG);
	auto* cmd = start + AGC_INTERNAL_DATA_PACKET_SIZE_DW;
	write_agc_internal_data_packet(cmd + 9u, AGC_DRAW_INDIRECT_MULTI_END_TAG);

	auto object_vaddr = reinterpret_cast<uint64_t>(object_ids);
	auto index_vaddr  = reinterpret_cast<uint64_t>(index_addr);

	cmd[0] = KYTY_PM4(9, Pm4::IT_DRAW_INDEX_MULTI_INST, 0u);
	cmd[1] = instance_count;
	cmd[2] = static_cast<uint32_t>(object_vaddr & 0xffffffffu);
	cmd[3] = static_cast<uint32_t>((object_vaddr >> 32u) & 0xffffffffu);
	cmd[4] = (index_count == 0 ? 1u : index_count);
	cmd[5] = static_cast<uint32_t>(index_vaddr & 0xffffffffu);
	cmd[6] = static_cast<uint32_t>((index_vaddr >> 32u) & 0xffffffffu);
	cmd[7] = index_count;
	cmd[8] = decode_draw_index_initiator(modifier) | 0x80u; // UNROLLED_INST

	return start;
}

uint32_t KYTY_SYSV_ABI AgcDcbDrawIndexMultiInstancedGetSize() {
	PRINT_NAME();

	return (AGC_INTERNAL_DATA_PACKET_SIZE_DW + 9u + AGC_INTERNAL_DATA_PACKET_SIZE_DW) * 4u;
}

int KYTY_SYSV_ABI AgcJumpPatchSetTarget_0300(uint32_t* cmd, uint64_t arg1,
                                       const volatile uint32_t* target, uint32_t size_in_dwords,
                                       uint64_t arg4, uint64_t arg5) {
	PRINT_NAME();

	AgcTrace("\t cmd            = 0x%016" PRIx64 "\n"
	         "\t arg1           = 0x%016" PRIx64 "\n"
	         "\t target         = 0x%016" PRIx64 "\n"
	         "\t size_in_dwords = %" PRIu32 "\n"
	         "\t arg4           = 0x%016" PRIx64 "\n"
	         "\t arg5           = 0x%016" PRIx64 "\n",
	         reinterpret_cast<uint64_t>(cmd), arg1, reinterpret_cast<uint64_t>(target),
	         size_in_dwords, arg4, arg5);

	EXIT_NOT_IMPLEMENTED(cmd == nullptr);

	auto op = (cmd[0] >> 8u) & 0xffu;
	if (op != Pm4::IT_INDIRECT_BUFFER) {
		return GRAPHICS5_ERROR_INVALID_PACKET;
	}

	auto vaddr        = reinterpret_cast<uint64_t>(target);
	auto cache_policy = static_cast<uint32_t>(arg1) & 0x3u;

	cmd[1] = (cmd[1] & 0x3u) | (static_cast<uint32_t>(vaddr) & 0xfffffffcu);
	cmd[2] = static_cast<uint32_t>(vaddr >> 32u);
	cmd[3] = (cmd[3] & 0xcff00000u) | (cache_policy << 28u) | (size_in_dwords & 0xfffffu);

	return OK;
}

uint32_t* KYTY_SYSV_ABI AgcDcbDrawIndexAuto(CommandBuffer* buf, uint32_t index_count,
                                            uint64_t modifier) {
	PRINT_NAME();
	agc_note_dcb(buf);

	AgcTrace("\t index_count = 0x%" PRIx32 "\n"
	         "\t modifier    = 0x%016" PRIx64 "\n",
	         index_count, modifier);

	EXIT_NOT_IMPLEMENTED(buf == nullptr);

	auto* cmd = buf->AllocateDW(3);

	if (cmd == nullptr) {
		return nullptr;
	}

	cmd[0] = KYTY_PM4(3, Pm4::IT_DRAW_INDEX_AUTO, 0u);
	cmd[1] = index_count;
	cmd[2] = decode_draw_index_initiator(modifier) | 0x2u;

	return cmd;
}

uint32_t KYTY_SYSV_ABI AgcDcbDrawIndexAutoGetSize() {
	PRINT_NAME();

	return 3u * 4u;
}

uint32_t* KYTY_SYSV_ABI AgcDcbDrawIndexOffset(CommandBuffer* buf, uint32_t index_offset,
                                              uint32_t index_count, uint64_t modifier) {
	PRINT_NAME();
	agc_note_dcb(buf);

	AgcTrace("\t index_offset = 0x%" PRIx32 "\n"
	         "\t index_count  = 0x%" PRIx32 "\n"
	         "\t modifier     = 0x%016" PRIx64 "\n",
	         index_offset, index_count, modifier);

	EXIT_NOT_IMPLEMENTED(buf == nullptr);

	auto* cmd = buf->AllocateDW(5);

	if (cmd == nullptr) {
		return nullptr;
	}

	cmd[0] = KYTY_PM4(5, Pm4::IT_DRAW_INDEX_OFFSET_2, 0u);
	cmd[1] = (index_count == 0 ? 1u : index_count); // MAX_SIZE: the indices left from INDEX_OFFSET
	cmd[2] = index_offset;
	cmd[3] = index_count;
	cmd[4] = decode_draw_index_initiator(modifier);

	return cmd;
}

uint32_t KYTY_SYSV_ABI AgcDcbDrawIndexOffsetGetSize() {
	PRINT_NAME();

	return 5u * 4u;
}

uint32_t* KYTY_SYSV_ABI AgcDcbSetBaseIndirectArgs(CommandBuffer* buf, uint32_t shader_type,
                                                  const volatile void* indirect_base_addr) {
	PRINT_NAME();
	agc_note_dcb(buf);

	AgcTrace("\t shader_type        = %" PRIu32 "\n"
	         "\t indirect_base_addr = 0x%016" PRIx64 "\n",
	         shader_type, reinterpret_cast<uint64_t>(indirect_base_addr));

	EXIT_NOT_IMPLEMENTED(buf == nullptr);

	auto* cmd = buf->AllocateDW(4);

	if (cmd == nullptr) {
		return nullptr;
	}

	const auto addr = reinterpret_cast<uint64_t>(indirect_base_addr);

	cmd[0] = KYTY_PM4(4, Pm4::IT_SET_BASE, 0u) | (shader_type << 1u);
	cmd[1] = 1u;
	cmd[2] = static_cast<uint32_t>(addr) & ~0x7u;
	cmd[3] = static_cast<uint32_t>(addr >> 32u);

	return cmd;
}

uint32_t* KYTY_SYSV_ABI AgcDcbDrawIndexIndirect(CommandBuffer* buf, uint32_t data_offset_in_bytes,
                                                uint64_t modifier) {
	PRINT_NAME();
	agc_note_dcb(buf);

	AgcTrace("\t data_offset = 0x%" PRIx32 "\n"
	         "\t modifier    = 0x%016" PRIx64 "\n",
	         data_offset_in_bytes, modifier);

	EXIT_NOT_IMPLEMENTED(buf == nullptr);

	auto* cmd = buf->AllocateDW(5);

	if (cmd == nullptr) {
		return nullptr;
	}

	// Single indexed draws store the index-offset enable in word 3, bit 28.
	const auto patch_offsets = decode_indirect_modifier_patch_offsets(modifier, true) |
	                           ((modifier & 0x2ull) << 59u);

	cmd[0] = KYTY_PM4(5, Pm4::IT_DRAW_INDEX_INDIRECT, 0u);
	cmd[1] = data_offset_in_bytes;
	cmd[2] = static_cast<uint32_t>(patch_offsets);
	cmd[3] = static_cast<uint32_t>(patch_offsets >> 32u);
	cmd[4] = decode_draw_index_initiator(modifier);

	return cmd;
}

uint32_t* KYTY_SYSV_ABI AgcDcbDrawIndirect(CommandBuffer* buf, uint32_t data_offset_in_bytes,
                                           uint64_t modifier) {
	PRINT_NAME();
	agc_note_dcb(buf);

	AgcTrace("\t data_offset = 0x%" PRIx32 "\n"
	         "\t modifier    = 0x%016" PRIx64 "\n",
	         data_offset_in_bytes, modifier);

	EXIT_NOT_IMPLEMENTED(buf == nullptr);

	auto* cmd = buf->AllocateDW(5);

	if (cmd == nullptr) {
		return nullptr;
	}

	const auto patch_offsets = decode_indirect_modifier_patch_offsets(modifier, false);

	cmd[0] = KYTY_PM4(5, Pm4::IT_DRAW_INDIRECT, 0u);
	cmd[1] = data_offset_in_bytes;
	cmd[2] = static_cast<uint32_t>(patch_offsets);
	cmd[3] = static_cast<uint32_t>(patch_offsets >> 32u);
	cmd[4] = decode_indirect_draw_initiator(modifier);

	return cmd;
}

uint32_t* KYTY_SYSV_ABI AgcDcbDrawIndirectMulti(CommandBuffer*       buf,
                                                uint32_t             data_offset_in_bytes,
                                                uint32_t             count_indirect,
                                                uint32_t             max_count_or_count,
                                                const volatile void* count_addr,
                                                uint32_t stride_in_bytes, uint64_t modifier) {
	PRINT_NAME();
	agc_note_dcb(buf);

	AgcTrace("\t data_offset        = 0x%" PRIx32 "\n"
	         "\t count_indirect     = 0x%" PRIx32 "\n"
	         "\t max_count_or_count = 0x%" PRIx32 "\n"
	         "\t count_addr         = 0x%016" PRIx64 "\n"
	         "\t stride_in_bytes    = 0x%" PRIx32 "\n"
	         "\t modifier           = 0x%016" PRIx64 "\n",
	         data_offset_in_bytes, count_indirect, max_count_or_count,
	         reinterpret_cast<uint64_t>(count_addr), stride_in_bytes, modifier);

	if (buf == nullptr) {
		return nullptr;
	}

	constexpr uint32_t draw_packet_size_dw = 10u;
	constexpr uint32_t total_size_dw =
	    AGC_INTERNAL_DATA_PACKET_SIZE_DW + draw_packet_size_dw +
	    AGC_INTERNAL_DATA_PACKET_SIZE_DW;
	auto* cmd = buf->AllocateDW(total_size_dw);
	if (cmd == nullptr) {
		return nullptr;
	}

	write_agc_internal_data_packet(cmd, AGC_DRAW_INDIRECT_MULTI_BEGIN_TAG);
	auto* draw = cmd + AGC_INTERNAL_DATA_PACKET_SIZE_DW;
	auto* end  = draw + draw_packet_size_dw;
	write_agc_internal_data_packet(end, AGC_DRAW_INDIRECT_MULTI_END_TAG);

	const auto low           = static_cast<uint32_t>(modifier);
	const auto sgpr_base     = indirect_modifier_sgpr_base(low);
	const auto patch_offsets = decode_indirect_modifier_patch_offsets(modifier, false);
	const auto count_vaddr   = reinterpret_cast<uint64_t>(count_addr);

	uint32_t draw_index_location = 0x280u;
	if ((low & 0x8u) != 0) {
		draw_index_location = sgpr_base + extract_modifier_bits(low, 24u, 5u);
	}
	const auto draw_control = draw_index_location | ((low & 0x10u) << 23u) |
	                          ((count_indirect & 0x1u) << 30u) | ((low & 0x8u) << 28u);

	draw[0] = KYTY_PM4(draw_packet_size_dw, Pm4::IT_DRAW_INDIRECT_MULTI, 0u);
	draw[1] = data_offset_in_bytes;
	draw[2] = static_cast<uint32_t>(patch_offsets);
	draw[3] = static_cast<uint32_t>(patch_offsets >> 32u);
	draw[4] = draw_control;
	draw[5] = max_count_or_count;
	draw[6] = static_cast<uint32_t>(count_vaddr) & ~0x3u;
	draw[7] = static_cast<uint32_t>(count_vaddr >> 32u);
	draw[8] = stride_in_bytes;
	draw[9] = decode_indirect_draw_initiator(modifier);

	return cmd;
}

uint32_t* KYTY_SYSV_ABI AgcDcbDrawIndexIndirectMulti(CommandBuffer*       buf,
                                                     uint32_t             data_offset_in_bytes,
                                                     uint32_t             count_indirect,
                                                     uint32_t             max_count_or_count,
                                                     const volatile void* count_addr,
                                                     uint32_t stride_in_bytes, uint64_t modifier) {
	PRINT_NAME();
	agc_note_dcb(buf);

	AgcTrace("\t data_offset        = 0x%" PRIx32 "\n"
	         "\t count_indirect     = 0x%" PRIx32 "\n"
	         "\t max_count_or_count = 0x%" PRIx32 "\n"
	         "\t count_addr         = 0x%016" PRIx64 "\n"
	         "\t stride_in_bytes    = 0x%" PRIx32 "\n"
	         "\t modifier           = 0x%016" PRIx64 "\n",
	         data_offset_in_bytes, count_indirect, max_count_or_count,
	         reinterpret_cast<uint64_t>(count_addr), stride_in_bytes, modifier);

	EXIT_NOT_IMPLEMENTED(buf == nullptr);

	// libSceAgc brackets the packet with internal-data tags (0xc6000005 ... 0xc6000000).
	auto* start = buf->AllocateDW(AGC_INTERNAL_DATA_PACKET_SIZE_DW + 10u + AGC_INTERNAL_DATA_PACKET_SIZE_DW);
	if (start == nullptr) {
		return nullptr;
	}
	write_agc_internal_data_packet(start, AGC_DRAW_INDEX_INDIRECT_MULTI_BEGIN_TAG);
	auto* cmd = start + AGC_INTERNAL_DATA_PACKET_SIZE_DW;
	write_agc_internal_data_packet(cmd + 10u, AGC_DRAW_INDIRECT_MULTI_END_TAG);

	if (cmd == nullptr) {
		return nullptr;
	}

	const auto low           = static_cast<uint32_t>(modifier);
	const auto sgpr_base     = indirect_modifier_sgpr_base(low);
	const auto patch_offsets = decode_indirect_modifier_patch_offsets(modifier, true);
	const auto count_vaddr   = reinterpret_cast<uint64_t>(count_addr);

	uint32_t draw_index_location = 0x280u;
	if ((low & 0x8u) != 0) {
		draw_index_location = sgpr_base + extract_modifier_bits(low, 24u, 5u);
	}
	// Multi indexed draws store the index-offset enable in word 4, bit 28.
	const auto draw_control = draw_index_location | ((low & 0x10u) << 23u) |
	                          ((low & 0x2u) << 27u) | ((count_indirect & 0x1u) << 30u) |
	                          ((low & 0x8u) << 28u);

	cmd[0] = KYTY_PM4(10, Pm4::IT_DRAW_INDEX_INDIRECT_MULTI, 0u);
	cmd[1] = data_offset_in_bytes;
	cmd[2] = static_cast<uint32_t>(patch_offsets);
	cmd[3] = static_cast<uint32_t>(patch_offsets >> 32u);
	cmd[4] = draw_control;
	cmd[5] = max_count_or_count;
	cmd[6] = static_cast<uint32_t>(count_vaddr) & ~0x3u;
	cmd[7] = static_cast<uint32_t>(count_vaddr >> 32u);
	cmd[8] = stride_in_bytes;
	cmd[9] = decode_draw_index_initiator(modifier);

	return start;
}

uint32_t KYTY_SYSV_ABI AgcDcbDrawIndirectGetSize() {
	PRINT_NAME();

	return 5u * 4u;
}

uint32_t* KYTY_SYSV_ABI AgcDcbDispatchIndirect(CommandBuffer* buf, uint32_t data_offset_in_bytes,
                                               uint32_t flags) {
	PRINT_NAME();
	agc_note_dcb(buf);

	AgcTrace("\t data_offset = 0x%" PRIx32 "\n"
	         "\t flags       = 0x%08" PRIx32 "\n",
	         data_offset_in_bytes, flags);

	EXIT_NOT_IMPLEMENTED(buf == nullptr);

	auto* cmd = buf->AllocateDW(3);

	if (cmd == nullptr) {
		return nullptr;
	}

	cmd[0] = KYTY_PM4(3, Pm4::IT_DISPATCH_INDIRECT, 0u);
	cmd[1] = data_offset_in_bytes;
	cmd[2] = (flags & 0xa038u) | 0x41u;

	return cmd;
}

uint32_t KYTY_SYSV_ABI AgcDcbDispatchIndirectGetSize() {
	PRINT_NAME();

	return 3u * 4u;
}

uint32_t* KYTY_SYSV_ABI AgcDcbEventWrite(CommandBuffer* buf, uint8_t event_type,
                                         const volatile void* address) {
	PRINT_NAME();
	agc_note_dcb(buf);

	EXIT_NOT_IMPLEMENTED(buf == nullptr);

	const bool addressed_event = ((event_type & 0xfeu) == 0x38u);
	auto*      cmd             = buf->AllocateDW(addressed_event ? 4u : 2u);

	if (cmd == nullptr) {
		return nullptr;
	}

	cmd[0] = KYTY_PM4(addressed_event ? 4u : 2u, Pm4::IT_EVENT_WRITE, 0u);

	if (event_type == 7u || event_type == 15u || event_type == 16u) {
		cmd[1] = 0x400u | event_type;
	} else if (addressed_event) {
		auto addr = reinterpret_cast<uint64_t>(address);

		// PIXEL_PIPE_STAT_DUMP (0x39) as libSceAgc writes it: with libSceAgc's PIXEL_PIPE_STAT_CONTROL
		// from the context start state (the forwarder's preamble) the BC-250's DB writes the 16 RB
		// counters, as the PS5's does. KYTY_NATIVE_GPU_ZPASS_DUMP=1 writes ZPASS_DONE (0x15) instead when
		// the native path draws, which writes the same counters.
		static const bool zpass_dump = [] {
			const char* e = std::getenv("KYTY_NATIVE_GPU_ZPASS_DUMP");
			return e != nullptr && e[0] == '1';
		}();
		// For PIXEL_PIPE_STAT_CONTROL (0x38) the "address" is the control word (COUNTER_ID, STRIDE, INSTANCE_EN), which
		// libSceAgc masks the same way.
		const uint8_t type = event_type == 0x39u && zpass_dump && Libs::Graphics::NativeGpu::PrimaryRendering() ? 0x15u : event_type;
		cmd[1] = 0x100u | type;
		cmd[2] = static_cast<uint32_t>(addr) & 0xfffffff8u;
		cmd[3] = static_cast<uint32_t>(addr >> 32u);
	} else {
		cmd[1] = event_type & 0x3fu;
	}

	return cmd;
}

uint64_t KYTY_SYSV_ABI AgcDcbEventWriteGetSize(uint8_t event_type) {
	PRINT_NAME();

	return (event_type & 0xfeu) == 0x38u ? 16u : 8u;
}

uint32_t* KYTY_SYSV_ABI AgcAcbEventWrite(CommandBuffer* buf, uint8_t event_type,
                                         const volatile void* /*address*/) {
	agc_note_acb(buf);
	if (buf == nullptr) {
		return nullptr;
	}

	auto* cmd = buf->AllocateDW(2);

	if (cmd == nullptr) {
		return nullptr;
	}

	cmd[0] = KYTY_PM4(2, Pm4::IT_EVENT_WRITE, 0u);
	cmd[1] = (static_cast<uint32_t>(event_type) & 0x3fu) | (event_type == 7u ? 0x400u : 0u);

	return cmd;
}

uint32_t* KYTY_SYSV_ABI AgcDcbAcquireMem(CommandBuffer* buf, uint8_t engine, uint32_t cb_db_op,
                                         uint32_t gcr_cntl, const volatile void* base,
                                         uint64_t size_bytes, uint32_t poll_cycles) {
	PRINT_NAME();
	agc_note_dcb(buf);

	EXIT_NOT_IMPLEMENTED(buf == nullptr);

	auto* cmd = buf->AllocateDW(8);

	if (cmd == nullptr) {
		LOGF_COLOR(Log::Color::Red, "\t failed to allocate acquire_mem packet\n");
		return nullptr;
	}

	constexpr uint64_t address_mask = 0xffffffffffffull;
	const auto vaddr = reinterpret_cast<uint64_t>(base);
	// Cover the byte range in 256-byte units, bounded by the 48-bit address space.
	const auto size = std::min((((vaddr & 0xffu) + size_bytes) & address_mask) + 0xffu,
	                           (address_mask & ~uint64_t {0xff}) - vaddr) >> 8u;
	cmd[0] = KYTY_PM4(8, Pm4::IT_ACQUIRE_MEM, 0u);
	cmd[1] = (static_cast<uint32_t>(engine) << 31u) | (cb_db_op & 0x06007fc0u);
	cmd[2] = static_cast<uint32_t>(size);
	cmd[3] = static_cast<uint32_t>((size >> 32u) & 0xffu);
	cmd[4] = static_cast<uint32_t>(vaddr >> 8u);
	cmd[5] = static_cast<uint32_t>(vaddr >> 40u);
	cmd[6] = std::min(poll_cycles >> 4u, 0xffffu);
	// libSceAgc never invalidates GL2 without writing it back: GL2_INV (bit 14) alone gets GL2_WB
	// (bit 15) added, as AgcCbReleaseMem does for GLM.
	auto packet_gcr_cntl = gcr_cntl;
	if ((packet_gcr_cntl & 0xc000u) == 0x4000u) {
		packet_gcr_cntl |= 0x8000u;
	}
	// A DB action (cb_db_op bit 26): DB_DEST_BASE_ENA, the whole address range, the GL1 and GL2 actions on all of it
	// instead of a range, and GLI_INV 2 or 3 as 1 (all).
	if ((cb_db_op & (1u << 26u)) != 0) {
		cmd[1] |= 0x4000u;
		cmd[2] = 0xfffffffeu;
		cmd[3] = 0xffu;
		cmd[4] = 1u;
		cmd[5] = 0u;
		packet_gcr_cntl &= ~((1u << 3u) | (1u << 12u));
		if ((packet_gcr_cntl & 0x2u) != 0) {
			packet_gcr_cntl = (packet_gcr_cntl & ~0x3u) | 0x1u;
		}
	}
	cmd[7] = packet_gcr_cntl & 0x7ffffu;

	return cmd;
}

uint32_t KYTY_SYSV_ABI AgcDcbAcquireMemGetSize() {
	PRINT_NAME();

	return 8u * 4u;
}

uint32_t* KYTY_SYSV_ABI AgcAcbAcquireMem(CommandBuffer* buf, uint32_t gcr_cntl,
                                         const volatile void* base, uint64_t size_bytes,
                                         uint32_t poll_cycles) {
	auto* cmd = AgcDcbAcquireMem(buf, 0, 0, gcr_cntl, base, size_bytes, poll_cycles);
	agc_note_acb(buf); // after the DCB builder, which drops the note
	return cmd;
}

uint32_t KYTY_SYSV_ABI AgcAcbAcquireMemGetSize() {
	PRINT_NAME();

	return AgcDcbAcquireMemGetSize();
}

uint32_t* KYTY_SYSV_ABI AgcDcbCondExec(CommandBuffer* buf, const volatile uint32_t* address,
                                       uint32_t num_dwords) {
	PRINT_NAME();
	agc_note_dcb(buf);

	AgcTrace("\t address    = 0x%016" PRIx64 "\n"
	         "\t num_dwords = %" PRIu32 "\n",
	         reinterpret_cast<uint64_t>(address), num_dwords);

	// No checks, as libSceAgc: a zero address is the title's to fill in later (CondExecPatchSetCommandAddress).
	if (buf == nullptr) {
		return nullptr;
	}
	auto* cmd = buf->AllocateDW(5);
	if (cmd == nullptr) {
		return nullptr;
	}

	auto addr = reinterpret_cast<uint64_t>(address);

	cmd[0] = KYTY_PM4(5, Pm4::IT_COND_EXEC, 0u);
	cmd[1] = static_cast<uint32_t>(addr) & 0xfffffffcu;
	cmd[2] = static_cast<uint32_t>(addr >> 32u);
	cmd[3] = 0;
	cmd[4] = num_dwords & 0x3fffu;

	return cmd;
}

uint32_t KYTY_SYSV_ABI AgcDcbCondExecGetSize() {
	PRINT_NAME();

	return 20;
}

// libSceAgc checks nothing here (the DCB form does): the packet is written with the address and count masked, so the
// guarded dwords stay guarded whatever the arguments.
uint32_t* KYTY_SYSV_ABI AgcAcbCondExec(CommandBuffer* buf, const volatile uint32_t* address,
                                       uint32_t num_dwords) {
	agc_note_acb(buf);
	if (buf == nullptr) {
		return nullptr;
	}
	auto* cmd = buf->AllocateDW(5);
	if (cmd == nullptr) {
		return nullptr;
	}
	const auto addr = reinterpret_cast<uint64_t>(address);
	cmd[0]          = 0xc0032200u;
	cmd[1]          = static_cast<uint32_t>(addr) & ~0x3u;
	cmd[2]          = static_cast<uint32_t>(addr >> 32u);
	cmd[3]          = 0;
	cmd[4]          = num_dwords & 0x3fffu;
	return cmd;
}

uint32_t KYTY_SYSV_ABI AgcAcbCondExecGetSize() {
	PRINT_NAME();

	return AgcDcbCondExecGetSize();
}

uint32_t* KYTY_SYSV_ABI AgcAcbJump(CommandBuffer* buf, uint8_t cache_policy,
                                   const uint32_t* target, uint32_t size_in_dwords) {
	agc_note_acb(buf);
	if (buf == nullptr) {
		return nullptr;
	}

	auto* cmd = buf->AllocateDW(4);
	if (cmd == nullptr) {
		return nullptr;
	}

	auto target_address = reinterpret_cast<uint64_t>(target);
	cmd[0]              = KYTY_PM4(4, Pm4::IT_INDIRECT_BUFFER, 0u);
	cmd[1]              = static_cast<uint32_t>(target_address) & ~0x3u;
	cmd[2]              = static_cast<uint32_t>(target_address >> 32u);
	cmd[3] = 0x0f900000u | ((static_cast<uint32_t>(cache_policy) & 0x3u) << 28u) |
	         (size_in_dwords & 0xfffffu);

	return cmd;
}

uint32_t KYTY_SYSV_ABI AgcAcbJumpGetSize() {
	return 0x10u;
}

uint32_t* KYTY_SYSV_ABI AgcAcbRewind(CommandBuffer* buf, uint8_t initial_state, uint8_t offload) {
	auto* cmd = AgcDcbRewind(buf, initial_state);
	agc_note_acb(buf); // after the DCB builder, which drops the note
	if (cmd != nullptr) {
		cmd[1] |= (static_cast<uint32_t>(offload & 0x1u) << 24u);
	}
	return cmd;
}

uint32_t* KYTY_SYSV_ABI AgcAcbWaitRegMem(CommandBuffer* buf, uint8_t size, uint8_t compare_function,
                                         uint8_t cache_policy, const volatile void* address,
                                         uint64_t reference, uint64_t mask, uint32_t poll_cycles) {
	g_agc_internal_data_in_acb = true;
	auto* cmd = AgcDcbWaitRegMem(buf, size, compare_function, 0, cache_policy, address, reference, mask, poll_cycles);
	g_agc_internal_data_in_acb = false;
	agc_note_acb(buf); // after the DCB builder, which drops the note
	return cmd;
}

// MEM_SEMAPHORE between libSceAgc's markers: a start marker (header bit 2 clear in both command buffer types; tag
// 0xc901 for a signal, 0xc902 otherwise), a NOP of 3 for op 6, the packet, an end marker for op 7. Any other op is
// written too, without a tail: 8 of the 11 reserved dwords.
static uint32_t* agc_mem_semaphore(CommandBuffer* buf, const volatile void* address, uint8_t mailbox,
                                   uint8_t signal_type, int32_t op, bool acb) {
	constexpr uint32_t reserve = AGC_WAIT_USER_DATA_BEGIN_DW + 4u + AGC_INTERNAL_DATA_PACKET_SIZE_DW;
	if (buf == nullptr || !buf->ReserveDW(reserve)) {
		return nullptr;
	}
	const bool signal = (op == 6);
	const bool wait   = (op == 7);
	auto*      cmd    = buf->AllocateDW(AGC_WAIT_USER_DATA_BEGIN_DW + 4u + (signal || wait ? AGC_INTERNAL_DATA_PACKET_SIZE_DW : 0u));
	if (cmd == nullptr) {
		return nullptr;
	}

	const auto address_value = reinterpret_cast<uint64_t>(address);
	cmd[0] = KYTY_PM4(AGC_WAIT_USER_DATA_BEGIN_DW, Pm4::IT_SET_UCONFIG_REG, 0u);
	cmd[1] = Pm4::SQ_THREAD_TRACE_USERDATA_2;
	cmd[2] = (static_cast<uint8_t>(op) == 6u ? AGC_MEM_SEMAPHORE_SIGNAL_BEGIN_TAG : AGC_MEM_SEMAPHORE_WAIT_BEGIN_TAG) |
	         static_cast<uint32_t>((address_value >> 32u) & 0xffffu);
	cmd[3] = static_cast<uint32_t>(address_value);
	agc_tag_in(cmd, acb);

	auto* semaphore = cmd + AGC_WAIT_USER_DATA_BEGIN_DW;
	if (signal) {
		semaphore[0] = KYTY_PM4(AGC_INTERNAL_DATA_PACKET_SIZE_DW, Pm4::IT_NOP, 0u);
		semaphore += AGC_INTERNAL_DATA_PACKET_SIZE_DW;
	}
	semaphore[0] = KYTY_PM4(4, Pm4::IT_MEM_SEMAPHORE, 0u);
	semaphore[1] = static_cast<uint32_t>(address_value) & ~0x7u;
	semaphore[2] = static_cast<uint32_t>(address_value >> 32u);
	semaphore[3] = (static_cast<uint32_t>(op) << 29u) | ((signal_type & 0x1u) << 20u) |
	               ((mailbox & 0x1u) << 16u);
	if (wait) {
		const bool was_acb         = g_agc_internal_data_in_acb;
		g_agc_internal_data_in_acb = acb;
		write_agc_internal_data_packet(semaphore + 4, AGC_MEM_SEMAPHORE_END_TAG);
		g_agc_internal_data_in_acb = was_acb;
	}

	return cmd;
}

uint32_t* KYTY_SYSV_ABI AgcAcbMemSemaphore(CommandBuffer* buf, const volatile void* address,
                                           uint8_t mailbox, uint8_t signal_type, int32_t op) {
	agc_note_acb(buf);
	return agc_mem_semaphore(buf, address, mailbox, signal_type, op, true);
}

uint32_t* KYTY_SYSV_ABI AgcDcbMemSemaphore(CommandBuffer* buf, const volatile void* address,
                                           uint8_t mailbox, uint8_t signal_type, int32_t op) {
	agc_note_dcb(buf);
	return agc_mem_semaphore(buf, address, mailbox, signal_type, op, false);
}

uint64_t KYTY_SYSV_ABI AgcAcbWaitOnAddressGetSize(uint8_t size) {
	PRINT_NAME();

	return AgcDcbWaitOnAddressGetSize(size);
}

uint32_t* KYTY_SYSV_ABI AgcAcbDmaData(CommandBuffer* buf, uint8_t dst, uint8_t dst_cache_policy,
                                      uint64_t dst_address_or_offset, uint8_t src,
                                      uint8_t  src_cache_policy,
                                      uint64_t src_address_or_offset_or_immediate,
                                      uint32_t num_bytes, uint8_t wait_for_previous,
                                      uint8_t write_confirm) {
	agc_note_acb(buf);
	if (buf == nullptr) {
		return nullptr;
	}

	auto src_address = src_address_or_offset_or_immediate;
	switch (src) {
		case 0x14: src_address = 0x30174u; break;
		case 0x24: src_address = 0x3017cu; break;
		case 0x25: src_address = 0x30184u; break;
		default: break;
	}

	auto* cmd = buf->AllocateDW(7);

	if (cmd == nullptr) {
		return nullptr;
	}

	cmd[0] = KYTY_PM4(7, Pm4::IT_DMA_DATA, 0u);
	cmd[1] = ((static_cast<uint32_t>(src_cache_policy) & 0x3u) << 13u) |
	         ((static_cast<uint32_t>(dst) & 0x3u) << 20u) |
	         ((static_cast<uint32_t>(dst_cache_policy) & 0x3u) << 25u) |
	         ((static_cast<uint32_t>(src) & 0x3u) << 29u);
	cmd[2] = static_cast<uint32_t>(src_address & 0xffffffffu);
	cmd[3] = static_cast<uint32_t>((src_address >> 32u) & 0xffffffffu);
	cmd[4] = static_cast<uint32_t>(dst_address_or_offset & 0xffffffffu);
	cmd[5] = static_cast<uint32_t>((dst_address_or_offset >> 32u) & 0xffffffffu);
	cmd[6] = (num_bytes & 0x03ffffffu) | ((static_cast<uint32_t>(src) & 0x4u) << 24u) |
	         ((static_cast<uint32_t>(dst) & 0x4u) << 25u) |
	         ((static_cast<uint32_t>(src) & 0x8u) << 25u) |
	         ((static_cast<uint32_t>(dst) & 0x8u) << 26u) |
	         ((static_cast<uint32_t>(wait_for_previous) & 0x1u) << 30u) |
	         ((static_cast<uint32_t>(write_confirm) & 0x1u) << 31u);

	return cmd;
}

uint32_t* KYTY_SYSV_ABI AgcAcbCopyData(CommandBuffer* buf, uint8_t dst, uint8_t dst_cache_policy,
                                       uint64_t dst_address, uint8_t src, uint8_t src_cache_policy,
                                       uint64_t src_address_or_immediate, uint8_t item_size,
                                       uint8_t write_confirm) {
	agc_note_acb(buf);
	if (buf == nullptr) {
		return nullptr;
	}

	auto* cmd = buf->AllocateDW(6);

	if (cmd == nullptr) {
		return nullptr;
	}

	cmd[0] = KYTY_PM4(6, Pm4::IT_COPY_DATA, 0u);
	cmd[1] = (static_cast<uint32_t>(src) & 0xfu) | ((static_cast<uint32_t>(dst) & 0xfu) << 8u) |
	         ((static_cast<uint32_t>(src_cache_policy) & 0x3u) << 13u) |
	         ((static_cast<uint32_t>(item_size) & 0x1u) << 16u) |
	         ((static_cast<uint32_t>(write_confirm) & 0x1u) << 20u) |
	         ((static_cast<uint32_t>(dst_cache_policy) & 0x3u) << 25u);
	cmd[2] = static_cast<uint32_t>(src_address_or_immediate & 0xffffffffu);
	cmd[3] = static_cast<uint32_t>((src_address_or_immediate >> 32u) & 0xffffffffu);
	cmd[4] = static_cast<uint32_t>(dst_address & 0xffffffffu);
	cmd[5] = static_cast<uint32_t>((dst_address >> 32u) & 0xffffffffu);

	return cmd;
}

uint64_t KYTY_SYSV_ABI AgcAcbCopyDataGetSize() {
	PRINT_NAME();

	return AgcDcbCopyDataGetSize();
}

uint32_t* KYTY_SYSV_ABI AgcAcbDispatchIndirect(CommandBuffer*       buf,
                                               const volatile void* indirect_args,
                                               uint32_t             modifier) {
	PRINT_NAME();
	agc_note_acb(buf);

	AgcTrace("\t indirect_args = 0x%016" PRIx64 "\n"
	         "\t modifier      = 0x%08" PRIx32 "\n",
	         reinterpret_cast<uint64_t>(indirect_args), modifier);

	if (buf == nullptr) {
		return nullptr;
	}

	auto* cmd = buf->AllocateDW(4);

	if (cmd == nullptr) {
		return nullptr;
	}

	const auto args_addr = reinterpret_cast<uint64_t>(indirect_args);

	cmd[0] = KYTY_PM4(4, Pm4::IT_DISPATCH_INDIRECT, 0u);
	cmd[1] = static_cast<uint32_t>(args_addr & 0xffffffffu);
	cmd[2] = static_cast<uint32_t>((args_addr >> 32u) & 0xffffffffu);
	cmd[3] = NativeGpu::SafeForms::ComputeInitiator((modifier & 0xa038u) | 0x41u);

	return cmd;
}

uint32_t* KYTY_SYSV_ABI AgcAcbWriteData(CommandBuffer* buf, uint8_t dst, uint8_t cache_policy,
                                        uint64_t address_or_offset, const void* data,
                                        uint32_t num_dwords, uint8_t increment,
                                        uint8_t write_confirm) {
	agc_note_acb(buf);
	if (buf == nullptr || data == nullptr || num_dwords == 0u || num_dwords > 0x3ffdu) {
		return nullptr;
	}

	auto* cmd = buf->AllocateDW(4u + num_dwords);

	if (cmd == nullptr) {
		return nullptr;
	}

	cmd[0] = KYTY_PM4(4u + num_dwords, Pm4::IT_WRITE_DATA, 0u);
	cmd[1] = ((static_cast<uint32_t>(dst) & 0xfu) << 8u) |
	         ((static_cast<uint32_t>(increment) & 0x1u) << 16u) |
	         ((dst == 0u ? 0u : static_cast<uint32_t>(write_confirm) & 0x1u) << 20u) |
	         ((static_cast<uint32_t>(cache_policy) & 0x3u) << 25u);
	cmd[2] = static_cast<uint32_t>(address_or_offset);
	cmd[3] = static_cast<uint32_t>(address_or_offset >> 32u);

	memcpy(cmd + 4, data, static_cast<size_t>(num_dwords) * 4u);

	return cmd;
}

uint32_t* KYTY_SYSV_ABI AgcDcbStallCommandBufferParser(CommandBuffer* buf) {
	PRINT_NAME();
	agc_note_dcb(buf);

	EXIT_NOT_IMPLEMENTED(buf == nullptr);

	auto* cmd = buf->AllocateDW(2);

	if (cmd == nullptr) {
		return nullptr;
	}

	cmd[0] = KYTY_PM4(2, Pm4::IT_PFP_SYNC_ME, 0u);
	cmd[1] = 0;

	return cmd;
}

uint32_t* KYTY_SYSV_ABI AgcDcbCopyData(CommandBuffer* buf, uint8_t dst, uint8_t dst_cache_policy,
                                       uint64_t dst_address, uint8_t src, uint8_t src_cache_policy,
                                       uint64_t src_address_or_immediate, uint8_t item_size,
                                       uint8_t write_confirm) {
	PRINT_NAME();
	agc_note_dcb(buf);

	AgcTrace("\t dst                      = 0x%02" PRIx8 "\n"
	         "\t dst_cache_policy         = 0x%02" PRIx8 "\n"
	         "\t dst_address              = 0x%016" PRIx64 "\n"
	         "\t src                      = 0x%02" PRIx8 "\n"
	         "\t src_cache_policy         = 0x%02" PRIx8 "\n"
	         "\t src_address_or_immediate = 0x%016" PRIx64 "\n"
	         "\t item_size                = 0x%02" PRIx8 "\n"
	         "\t write_confirm            = 0x%02" PRIx8 "\n",
	         dst, dst_cache_policy, dst_address, src, src_cache_policy, src_address_or_immediate,
	         item_size, write_confirm);

	if (buf == nullptr) {
		return nullptr;
	}

	auto* cmd = buf->AllocateDW(6);

	if (cmd == nullptr) {
		return nullptr;
	}

	cmd[0] = KYTY_PM4(6, Pm4::IT_COPY_DATA, 0u);
	cmd[1] = ((static_cast<uint32_t>(src) >> 1u) & 0xfu) |
	         (((static_cast<uint32_t>(dst) >> 1u) & 0xfu) << 8u) |
	         ((static_cast<uint32_t>(src_cache_policy) & 0x3u) << 13u) |
	         ((static_cast<uint32_t>(item_size) & 0x1u) << 16u) |
	         ((static_cast<uint32_t>(write_confirm) & 0x1u) << 20u) |
	         ((static_cast<uint32_t>(dst_cache_policy) & 0x3u) << 25u) |
	         ((static_cast<uint32_t>(src) & 0x1u) << 30u);
	cmd[2] = static_cast<uint32_t>(src_address_or_immediate & 0xffffffffu);
	cmd[3] = static_cast<uint32_t>((src_address_or_immediate >> 32u) & 0xffffffffu);
	cmd[4] = static_cast<uint32_t>(dst_address & 0xffffffffu);
	cmd[5] = static_cast<uint32_t>((dst_address >> 32u) & 0xffffffffu);

	return cmd;
}

uint64_t KYTY_SYSV_ABI AgcDcbCopyDataGetSize() {
	PRINT_NAME();

	return 6 * sizeof(uint32_t);
}

uint32_t* KYTY_SYSV_ABI AgcDcbDmaData(CommandBuffer* buf, uint8_t engine, uint8_t dst,
                                      uint8_t dst_cache_policy, uint64_t dst_address_or_offset,
                                      uint8_t src, uint8_t src_cache_policy,
                                      uint64_t src_address_or_offset_or_immediate,
                                      uint32_t num_bytes, uint8_t wait_for_previous,
                                      uint8_t write_confirm, uint8_t block_engine) {
	agc_note_dcb(buf);
	if (buf == nullptr) {
		return nullptr;
	}

	auto src_address = src_address_or_offset_or_immediate;
	switch (src) {
		case 0x14: src_address = (engine == 1u ? 0x30148u : 0x30174u); break;
		case 0x24: src_address = (engine == 1u ? 0x30150u : 0x3017cu); break;
		case 0x64: src_address = (engine == 1u ? 0x30158u : 0x30184u); break;
		default: break;
	}

	auto* cmd = buf->AllocateDW(7);

	if (cmd == nullptr) {
		return nullptr;
	}

	cmd[0] = KYTY_PM4(7, Pm4::IT_DMA_DATA, 0u);
	cmd[1] = (static_cast<uint32_t>(engine) & 0x1u) |
	         ((static_cast<uint32_t>(src_cache_policy) & 0x3u) << 13u) |
	         ((static_cast<uint32_t>(dst) & 0x3u) << 20u) |
	         ((static_cast<uint32_t>(dst_cache_policy) & 0x3u) << 25u) |
	         ((static_cast<uint32_t>(src) & 0x3u) << 29u) |
	         ((static_cast<uint32_t>(block_engine) & 0x1u) << 31u);
	cmd[2] = static_cast<uint32_t>(src_address & 0xffffffffu);
	cmd[3] = static_cast<uint32_t>((src_address >> 32u) & 0xffffffffu);
	cmd[4] = static_cast<uint32_t>(dst_address_or_offset & 0xffffffffu);
	cmd[5] = static_cast<uint32_t>((dst_address_or_offset >> 32u) & 0xffffffffu);
	cmd[6] = (num_bytes & 0x03ffffffu) | ((static_cast<uint32_t>(src) & 0x4u) << 24u) |
	         ((static_cast<uint32_t>(dst) & 0x4u) << 25u) |
	         ((static_cast<uint32_t>(src) & 0x8u) << 25u) |
	         ((static_cast<uint32_t>(dst) & 0x8u) << 26u) |
	         ((static_cast<uint32_t>(wait_for_previous) & 0x1u) << 30u) |
	         ((static_cast<uint32_t>(write_confirm) & 0x1u) << 31u);

	return cmd;
}

uint32_t* KYTY_SYSV_ABI AgcDcbJump(CommandBuffer* buf, uint8_t mode, uint8_t cache_policy,
                                   const uint32_t* target, uint32_t size_in_dwords) {
	PRINT_NAME();
	agc_note_dcb(buf);

	AgcTrace("\t mode           = 0x%02" PRIx8 "\n"
	         "\t cache_policy   = 0x%02" PRIx8 "\n"
	         "\t target         = 0x%016" PRIx64 "\n"
	         "\t size_in_dwords = %" PRIu32 "\n",
	         mode, cache_policy, reinterpret_cast<uint64_t>(target), size_in_dwords);

	if (buf == nullptr) {
		return nullptr;
	}

	auto* cmd = buf->AllocateDW(4);

	if (cmd == nullptr) {
		return nullptr;
	}

	auto vaddr = reinterpret_cast<uint64_t>(target);

	cmd[0] = KYTY_PM4(4, Pm4::IT_INDIRECT_BUFFER, 0u);
	cmd[1] = static_cast<uint32_t>(vaddr) & ~0x3u;
	cmd[2] = static_cast<uint32_t>(vaddr >> 32u);
	cmd[3] = 0x0f200000u | ((static_cast<uint32_t>(cache_policy) & 0x3u) << 28u) |
	         ((static_cast<uint32_t>(mode) & 0x1u) << 20u) | (size_in_dwords & 0xfffffu);

	return cmd;
}

uint32_t KYTY_SYSV_ABI AgcDcbJumpGetSize() {
	PRINT_NAME();

	return 16;
}

uint32_t KYTY_SYSV_ABI AgcDcbRewindGetSize() {
	PRINT_NAME();

	return 8;
}

uint32_t* KYTY_SYSV_ABI AgcDcbRewind(CommandBuffer* buf, uint32_t initial_state) {
	PRINT_NAME();
	agc_note_dcb(buf);

	AgcTrace("\t initial_state = 0x%08" PRIx32 "\n", initial_state);

	if (buf == nullptr) {
		return nullptr;
	}

	auto* cmd = buf->AllocateDW(2);

	if (cmd == nullptr) {
		return nullptr;
	}

	cmd[0] = KYTY_PM4(2, Pm4::IT_REWIND, 0u);
	cmd[1] = (initial_state & 0x1u) << 31u;

	return cmd;
}

uint32_t* KYTY_SYSV_ABI AgcDcbSetPredication(CommandBuffer* buf, uint8_t condition, uint8_t op,
                                             uint8_t wait_op, const volatile void* address,
                                             uint32_t count_in_dwords) {
	PRINT_NAME();
	agc_note_dcb(buf);

	AgcTrace("\t condition       = 0x%02" PRIx8 "\n"
	         "\t op              = 0x%02" PRIx8 "\n"
	         "\t wait_op         = 0x%02" PRIx8 "\n"
	         "\t address         = 0x%016" PRIx64 "\n"
	         "\t count_in_dwords = %" PRIu32 "\n",
	         condition, op, wait_op, reinterpret_cast<uint64_t>(address), count_in_dwords);

	if (buf == nullptr) {
		return nullptr;
	}

	auto* cmd = buf->AllocateDW(4);

	if (cmd == nullptr) {
		return nullptr;
	}

	auto addr = reinterpret_cast<uint64_t>(address);

	cmd[0] = KYTY_PM4(4, Pm4::IT_SET_PREDICATION, 0u);
	cmd[1] = ((static_cast<uint32_t>(condition) & 0x1u) << 8u) |
	         ((static_cast<uint32_t>(wait_op) & 0x1u) << 12u) |
	         ((static_cast<uint32_t>(op) & 0x7u) << 16u);
	cmd[2] = static_cast<uint32_t>(addr) & ~0xfu;
	cmd[3] = static_cast<uint32_t>(addr >> 32u);

	(void)count_in_dwords;

	return cmd;
}

uint32_t* KYTY_SYSV_ABI AgcDcbSetIndexSize_0600(CommandBuffer* buf, uint32_t arg1, uint32_t arg2,
                                             uint32_t arg3) {
	PRINT_NAME();
	agc_note_dcb(buf);

	AgcTrace("\t arg0 = 0x%016" PRIx64 "\n"
	         "\t arg1 = 0x%08" PRIx32 "\n"
	         "\t arg2 = 0x%08" PRIx32 "\n"
	         "\t arg3 = 0x%08" PRIx32 "\n",
	         reinterpret_cast<uint64_t>(buf), arg1, arg2, arg3);

	if (buf == nullptr) {
		return nullptr;
	}

	auto* cmd = buf->AllocateDW(3);

	if (cmd == nullptr) {
		return nullptr;
	}

	cmd[0] = 0xc0017a00u;
	cmd[1] = 0x20000243u;

	uint32_t word8 = 0x400u;
	word8 |= (arg1 & 0x3u);
	word8 |= (arg2 & 0x3u) << 6u;
	word8 |= (arg3 & 0x1u) << 14u;

	cmd[2] = word8;

	return cmd;
}

int KYTY_SYSV_ABI AgcDmaDataPatchSetDstAddressOrOffset(uint32_t* cmd,
                                                       uint64_t  dst_address_or_offset) {
	EXIT_NOT_IMPLEMENTED(cmd == nullptr);

	auto op = (cmd[0] >> 8u) & 0xffu;
	if (op == Pm4::IT_DMA_DATA) {
		cmd[4] = static_cast<uint32_t>(dst_address_or_offset & 0xffffffffu);
		cmd[5] = static_cast<uint32_t>((dst_address_or_offset >> 32u) & 0xffffffffu);
		return OK;
	}

	return GRAPHICS5_ERROR_INVALID_PACKET;
}

int KYTY_SYSV_ABI AgcDmaDataPatchSetSrcAddressOrOffsetOrImmediate(
    uint32_t* cmd, uint64_t src_address_or_offset_or_immediate) {
	EXIT_NOT_IMPLEMENTED(cmd == nullptr);

	auto op = (cmd[0] >> 8u) & 0xffu;
	if (op == Pm4::IT_DMA_DATA) {
		cmd[2] = static_cast<uint32_t>(src_address_or_offset_or_immediate & 0xffffffffu);
		cmd[3] = static_cast<uint32_t>((src_address_or_offset_or_immediate >> 32u) & 0xffffffffu);
		return OK;
	}

	return GRAPHICS5_ERROR_INVALID_PACKET;
}

uint32_t KYTY_SYSV_ABI AgcGetPacketSize(uint32_t* packet) {
	return Pm4::PacketSizeDw(packet[0]);
}

int KYTY_SYSV_ABI AgcSetPacketPredication(uint32_t* packet, uint32_t predication) {
	PRINT_NAME();

	AgcTrace("\t packet      = 0x%016" PRIx64 "\n"
	         "\t predication = 0x%08" PRIx32 "\n",
	         reinterpret_cast<uint64_t>(packet), predication);

	AgcTrace("\t packet0     = 0x%08" PRIx32 ", op = 0x%02" PRIx32 ", r = 0x%02" PRIx32
	         ", len = %" PRIu32 "\n",
	         packet[0], (packet[0] >> 8u) & 0xffu, KYTY_PM4_R(packet[0]), AgcGetPacketSize(packet));

	packet[0] = (packet[0] & ~1u) | (static_cast<uint8_t>(predication) == 1 ? 1u : 0u);

	return OK;
}

int KYTY_SYSV_ABI AgcSetNop(uint32_t* packet) {
	PRINT_NAME();

	packet[0] = (packet[0] & 0xffff0003u) | (Pm4::IT_NOP << 8u);

	return OK;
}

int KYTY_SYSV_ABI AgcSetRangePredication(uint32_t* start, const volatile uint32_t* end,
                                         uint32_t predication) {
	PRINT_NAME();

	AgcTrace("\t start       = 0x%016" PRIx64 "\n"
	         "\t end         = 0x%016" PRIx64 "\n"
	         "\t predication = 0x%08" PRIx32 "\n",
	         reinterpret_cast<uint64_t>(start), reinterpret_cast<uint64_t>(end), predication);

	auto* packet    = start;
	auto* range_end = const_cast<uint32_t*>(reinterpret_cast<const volatile uint32_t*>(end));
	auto  packet_va = reinterpret_cast<uintptr_t>(packet);
	auto  end_va    = reinterpret_cast<uintptr_t>(range_end);

	if (packet_va >= end_va) {
		return OK;
	}

	const uint32_t predication_bit = (static_cast<uint8_t>(predication) == 1 ? 1u : 0u);
	while (packet_va < end_va) {
		const auto cmd_id = packet[0];
		packet[0]         = (cmd_id & ~1u) | predication_bit;

		packet_va += Pm4::PacketSizeDw(cmd_id) * sizeof(uint32_t);
		packet = reinterpret_cast<uint32_t*>(packet_va);
	}

	return OK;
}

int KYTY_SYSV_ABI AgcRewindPatchSetRewindState(uint32_t* cmd, uint8_t state) {
	if (((cmd[0] >> 8u) & 0xffu) != Pm4::IT_REWIND) {
		return GRAPHICS5_ERROR_INVALID_PACKET;
	}

	cmd[1] = (cmd[1] & 0x7fffffffu) | (static_cast<uint32_t>(state) << 31u);
	if (state != 0) {
		NativeGpu::ShadowRewindSet(cmd);
	}
	return OK;
}

int KYTY_SYSV_ABI AgcCondExecPatchSetEnd(uint32_t* cmd, const volatile uint32_t* buffer) {
	PRINT_NAME();

	AgcTrace("\t cmd    = 0x%016" PRIx64 "\n"
	         "\t buffer = 0x%016" PRIx64 "\n",
	         reinterpret_cast<uint64_t>(cmd), reinterpret_cast<uint64_t>(buffer));

	if (cmd == nullptr || buffer == nullptr) {
		return GRAPHICS5_ERROR_INVALID_PACKET;
	}

	auto op = (cmd[0] >> 8u) & 0xffu;
	if (op != Pm4::IT_COND_EXEC) {
		return GRAPHICS5_ERROR_INVALID_PACKET;
	}

	auto* packet_end = cmd + 5;
	auto* range_end  = const_cast<uint32_t*>(reinterpret_cast<const volatile uint32_t*>(buffer));
	if (range_end < packet_end) {
		return GRAPHICS5_ERROR_INVALID_PACKET;
	}

	auto num_dwords = static_cast<uint64_t>(range_end - packet_end);
	if (num_dwords > 0x3fffu) {
		return GRAPHICS5_ERROR_INVALID_PACKET;
	}

	cmd[4] = (cmd[4] & ~0x3fffu) | static_cast<uint32_t>(num_dwords);
	return OK;
}

int KYTY_SYSV_ABI AgcCondExecPatchSetCommandAddress(uint32_t*                cmd,
                                                    const volatile uint32_t* command) {
	PRINT_NAME();

	AgcTrace("\t cmd     = 0x%016" PRIx64 "\n"
	         "\t command = 0x%016" PRIx64 "\n",
	         reinterpret_cast<uint64_t>(cmd), reinterpret_cast<uint64_t>(command));

	if (cmd == nullptr || command == nullptr) {
		return GRAPHICS5_ERROR_INVALID_PACKET;
	}

	auto op = (cmd[0] >> 8u) & 0xffu;
	if (op != Pm4::IT_COND_EXEC || (reinterpret_cast<uintptr_t>(command) & 0x3u) != 0) {
		return GRAPHICS5_ERROR_INVALID_PACKET;
	}

	auto addr = reinterpret_cast<uint64_t>(command);
	cmd[1]    = (cmd[1] & 0x3u) | (static_cast<uint32_t>(addr) & 0xfffffffcu);
	cmd[2]    = static_cast<uint32_t>(addr >> 32u);

	return OK;
}

uint32_t* KYTY_SYSV_ABI AgcDcbWriteData(CommandBuffer* buf, uint8_t dst, uint8_t cache_policy,
                                        uint64_t address_or_offset, const void* data,
                                        uint32_t num_dwords, uint8_t increment,
                                        uint8_t write_confirm) {
	PRINT_NAME();
	agc_note_dcb(buf);

	AgcTrace("\t dst               = 0x%02" PRIx8 "\n"
	         "\t cache_policy      = 0x%02" PRIx8 "\n"
	         "\t address_or_offset = 0x%016" PRIx64 "\n"
	         "\t data              = 0x%016" PRIx64 "\n"
	         "\t num_dwords        = %" PRIu32 "\n"
	         "\t increment         = 0x%02" PRIx8 "\n"
	         "\t write_confirm     = 0x%02" PRIx8 "\n",
	         dst, cache_policy, address_or_offset, reinterpret_cast<uint64_t>(data), num_dwords,
	         increment, write_confirm);

	if (buf == nullptr || data == nullptr) {
		LOGF_COLOR(Log::Color::Red, "\t invalid arguments\n");
		return nullptr;
	}
	if ((4 + num_dwords - 2u) > 0x3fffu) {
		LOGF_COLOR(Log::Color::Red, "\t packet is too large\n");
		return nullptr;
	}

	auto* cmd = buf->AllocateDW(4 + num_dwords);

	if (cmd == nullptr) {
		LOGF_COLOR(Log::Color::Red, "\t failed to allocate command\n");
		return nullptr;
	}

	const auto dst_value = static_cast<uint32_t>(dst);
	const auto write_confirm_value =
	    (dst == 0u ? 0u : (static_cast<uint32_t>(write_confirm) & 0x1u));

	cmd[0] = KYTY_PM4(4 + num_dwords, Pm4::IT_WRITE_DATA, 0u);
	cmd[1] = ((dst_value & 0x1u) << 30u) | ((dst_value & 0x1eu) << 7u) |
	         ((static_cast<uint32_t>(increment) & 0x1u) << 16u) | (write_confirm_value << 20u) |
	         ((static_cast<uint32_t>(cache_policy) & 0x3u) << 25u);
	cmd[2] = static_cast<uint32_t>(address_or_offset) & ~0x3u;
	cmd[3] = static_cast<uint32_t>(address_or_offset >> 32u);

	memcpy(cmd + 4, data, static_cast<size_t>(num_dwords) * 4);

	return cmd;
}

uint32_t KYTY_SYSV_ABI AgcDcbWriteDataGetSize(uint32_t num_dwords) {
	PRINT_NAME();

	AgcTrace("\t num_dwords = %" PRIu32 "\n", num_dwords);

	return 4u * num_dwords + 16u;
}

uint32_t* KYTY_SYSV_ABI AgcDcbGetLodStats(CommandBuffer* buf, uint8_t cache_policy,
                                          const volatile void* buffer,
                                          uint32_t buffer_size_in_bytes, uint32_t reset_count,
                                          uint8_t force_reset, uint8_t report_and_reset,
                                          uint32_t reporting_interval_in_100k_clocks) {
	PRINT_NAME();
	agc_note_dcb(buf);

	AgcTrace("\t cache_policy                      = 0x%02" PRIx8 "\n"
	         "\t buffer                            = 0x%016" PRIx64 "\n"
	         "\t buffer_size_in_bytes              = %" PRIu32 "\n"
	         "\t reset_count                       = %" PRIu32 "\n"
	         "\t force_reset                       = 0x%02" PRIx8 "\n"
	         "\t report_and_reset                  = 0x%02" PRIx8 "\n"
	         "\t reporting_interval_in_100k_clocks = %" PRIu32 "\n",
	         cache_policy, reinterpret_cast<uint64_t>(buffer), buffer_size_in_bytes, reset_count,
	         force_reset, report_and_reset, reporting_interval_in_100k_clocks);

	if (buf == nullptr) {
		return nullptr;
	}

	auto* cmd = buf->AllocateDW(5);

	if (cmd == nullptr) {
		return nullptr;
	}

	const auto buffer_addr = reinterpret_cast<uint64_t>(buffer);

	cmd[0] = KYTY_PM4(5, Pm4::IT_GET_LOD_STATS, 0u);
	cmd[1] = buffer_size_in_bytes;
	cmd[2] = static_cast<uint32_t>(buffer_addr & 0xffffffc0u);
	cmd[3] = static_cast<uint32_t>((buffer_addr >> 32u) & 0xffffffffu);
	cmd[4] = ((static_cast<uint32_t>(cache_policy) & 0x3u) << 28u) |
	         ((static_cast<uint32_t>(report_and_reset) & 0x1u) << 19u) |
	         ((static_cast<uint32_t>(force_reset) & 0x1u) << 18u) | ((reset_count & 0xffu) << 10u) |
	         ((reporting_interval_in_100k_clocks & 0xffu) << 2u);

	return cmd;
}

// The WaitRegMemPatch* functions get the begin tag the wait builder returned. libSceAgc checks it is a 4-dword
// SET_UCONFIG_REG; in a compute buffer HLE writes that tag as its NOP stand-in of the same size and body, so either
// header is the tag here (AgcIsInternalDataPacket) and the patch lands on the same dwords.
static uint32_t* get_agc_wait_packet(uint32_t* cmd) {
	if (cmd == nullptr || KYTY_PM4_LEN(cmd[0]) != AGC_WAIT_USER_DATA_BEGIN_DW ||
	    !AgcIsInternalDataPacket(cmd[0], cmd + 1)) {
		return nullptr;
	}

	auto*      wait = cmd + AGC_WAIT_USER_DATA_BEGIN_DW;
	const auto op   = (wait[0] >> 8u) & 0xffu;
	const auto len  = KYTY_PM4_LEN(wait[0]);
	const auto tag  = cmd[2] & 0xffff0000u;
	if (KYTY_PM4_R(wait[0]) != 0u ||
	    !((op == Pm4::IT_WAIT_REG_MEM && len == 7u && tag == AGC_WAIT_USER_DATA_BEGIN_32_TAG) ||
	      (op == Pm4::IT_WAIT_REG_MEM_64 && len == 9u &&
	       tag == AGC_WAIT_USER_DATA_BEGIN_64_TAG))) {
		return nullptr;
	}

	return wait;
}

int KYTY_SYSV_ABI AgcWaitRegMemPatchAddress(uint32_t* cmd, const volatile void* address) {
	PRINT_NAME();

	AgcTrace("\t cmd     = 0x%016" PRIx64 "\n"
	         "\t address = 0x%016" PRIx64 "\n",
	         reinterpret_cast<uint64_t>(cmd), reinterpret_cast<uint64_t>(address));

	auto* wait = get_agc_wait_packet(cmd);
	if (wait == nullptr) {
		return GRAPHICS5_ERROR_INVALID_PACKET;
	}

	const auto vaddr = reinterpret_cast<uint64_t>(address);
	const auto op    = (wait[0] >> 8u) & 0xffu;
	const auto align_mask = (op == Pm4::IT_WAIT_REG_MEM ? 0x3u : 0x7u);
	cmd[2]           = (cmd[2] & 0xffff0000u) | static_cast<uint32_t>((vaddr >> 32u) & 0xffffu);
	cmd[3]           = static_cast<uint32_t>(vaddr);
	wait[2]          = (wait[2] & align_mask) | (static_cast<uint32_t>(vaddr) & ~align_mask);
	wait[3]          = (wait[3] & 0xfffc0000u) |
	          (static_cast<uint32_t>(vaddr >> 32u) & 0x3ffffu);

	return OK;
}

int KYTY_SYSV_ABI AgcWaitRegMemPatchReference(uint32_t* cmd, uint64_t reference) {
	PRINT_NAME();

	AgcTrace("\t cmd       = 0x%016" PRIx64 "\n"
	         "\t reference = 0x%016" PRIx64 "\n",
	         reinterpret_cast<uint64_t>(cmd), reference);

	auto* wait = get_agc_wait_packet(cmd);
	if (wait == nullptr) {
		return GRAPHICS5_ERROR_INVALID_PACKET;
	}

	// The native patch helper changes only the low reference DWORD for both packet sizes.
	wait[4] = static_cast<uint32_t>(reference);

	return OK;
}

int KYTY_SYSV_ABI AgcQueueEndOfPipeActionPatchAddress(uint32_t*             cmd,
                                                      const volatile Label* address) {
	PRINT_NAME();

	AgcTrace("\t cmd     = 0x%016" PRIx64 "\n"
	         "\t address = 0x%016" PRIx64 "\n",
	         reinterpret_cast<uint64_t>(cmd), reinterpret_cast<uint64_t>(address));

	EXIT_NOT_IMPLEMENTED(cmd == nullptr);

	if (((cmd[0] >> 8u) & 0xffu) != Pm4::IT_RELEASE_MEM) {
		return GRAPHICS5_ERROR_INVALID_PACKET;
	}

	// A kSendIntCtx release has no address.
	if (((cmd[2] >> 24u) & 0x7u) != 4u) {
		const auto vaddr = reinterpret_cast<uint64_t>(address);
		cmd[3]           = (cmd[3] & 0x3u) | (static_cast<uint32_t>(vaddr) & ~0x3u);
		cmd[4]           = static_cast<uint32_t>(vaddr >> 32u);
	}

	return OK;
}

int KYTY_SYSV_ABI AgcQueueEndOfPipeActionPatchData(uint32_t* cmd, uint64_t data) {
	PRINT_NAME();

	AgcTrace("\t cmd  = 0x%016" PRIx64 "\n"
	         "\t data = 0x%016" PRIx64 "\n",
	         reinterpret_cast<uint64_t>(cmd), data);

	EXIT_NOT_IMPLEMENTED(cmd == nullptr);

	if (((cmd[0] >> 8u) & 0xffu) != Pm4::IT_RELEASE_MEM) {
		return GRAPHICS5_ERROR_INVALID_PACKET;
	}

	const auto interrupt = (cmd[2] >> 24u) & 0x7u;
	const auto data_sel  = (cmd[2] >> 29u) & 0x7u;
	if (interrupt != 4u && data_sel != 5u) {
		cmd[5] = static_cast<uint32_t>(data & 0xffffffffu);
		cmd[6] = static_cast<uint32_t>((data >> 32u) & 0xffffffffu);
	}

	return OK;
}

static uint32_t wait_reg_mem_poll_cycles_to_packet(uint32_t poll_cycles) {
	return std::min(poll_cycles >> 4u, 0xffffu);
}

static uint32_t wait_reg_mem32_control(uint8_t compare_function, uint8_t op, uint8_t cache_policy) {
	return 0x10u | (static_cast<uint32_t>(compare_function) & 0x7u) |
	       ((static_cast<uint32_t>(op) & 0x3u) << 8u) | ((static_cast<uint32_t>(op) & 0xcu) << 4u) |
	       ((static_cast<uint32_t>(cache_policy) & 0x3u) << 25u);
}

static uint32_t wait_reg_mem64_control(uint8_t compare_function, uint8_t op, uint8_t cache_policy) {
	return 0x10u | (static_cast<uint32_t>(compare_function) & 0x7u) |
	       ((static_cast<uint32_t>(op) & 0x1u) << 8u) | ((static_cast<uint32_t>(op) & 0x6u) << 5u) |
	       ((static_cast<uint32_t>(cache_policy) & 0x3u) << 25u);
}

// As written (SET_UCONFIG_REG of 0x342) or, in a compute buffer, as its NOP stand-in of the same size and body.
bool AgcIsInternalDataPacket(uint32_t cmd_id, const uint32_t* payload) {
	if (payload == nullptr || (((cmd_id >> 8u) & 0xffu) != Pm4::IT_SET_UCONFIG_REG && !NativeGpu::SafeForms::PlainNop(cmd_id)) ||
	    payload[0] != Pm4::SQ_THREAD_TRACE_USERDATA_2) {
		return false;
	}
	// Debug markers (agc_marker_write), in DCBs and ACBs.
	if (const uint32_t tag = payload[1] & 0xff000000u;
	    (tag == AGC_MARKER_SET_TAG || tag == AGC_MARKER_PUSH_TAG || tag == AGC_MARKER_POP_TAG) && KYTY_PM4_LEN(cmd_id) <= 4u) {
		return true;
	}
	// libSceAgcDriver's flip, WaitUntilSafeForRendering and workload markers (agc_write_marker), in
	// DCBs and ACBs: the 3-dword form, or the 4-dword one whose second register (0x343) holds the
	// payload's first dword.
	if (const uint32_t tag = payload[1] & 0xff000000u;
	    (tag == AGC_FLIP_TAG || tag == AGC_WAIT_UNTIL_SAFE_TAG || tag == AGC_WORKLOADS_ACTIVE_TAG ||
	     tag == AGC_WORKLOAD_COMPLETE_TAG) &&
	    (KYTY_PM4_LEN(cmd_id) == AGC_INTERNAL_DATA_PACKET_SIZE_DW || KYTY_PM4_LEN(cmd_id) == 4u)) {
		return true;
	}
	// The wait and semaphore markers, with or without header bit 2 (libSceAgc sets it on some of them in a DCB).
	const auto size_dw = KYTY_PM4_LEN(cmd_id);
	if (size_dw == AGC_WAIT_USER_DATA_BEGIN_DW) {
		const auto tag = payload[1] & 0xffff0000u;
		return tag == AGC_WAIT_USER_DATA_BEGIN_32_TAG || tag == AGC_WAIT_USER_DATA_BEGIN_64_TAG ||
		       tag == AGC_MEM_SEMAPHORE_SIGNAL_BEGIN_TAG || tag == AGC_MEM_SEMAPHORE_WAIT_BEGIN_TAG;
	}

	return size_dw == AGC_INTERNAL_DATA_PACKET_SIZE_DW &&
	       (payload[1] == AGC_WAIT_USER_DATA_END_TAG || payload[1] == AGC_MEM_SEMAPHORE_END_TAG ||
	        payload[1] == AGC_DRAW_INDIRECT_MULTI_BEGIN_TAG || payload[1] == AGC_DRAW_INDEX_INDIRECT_MULTI_BEGIN_TAG ||
	        payload[1] == AGC_DRAW_INDEX_MULTI_INSTANCED_BEGIN_TAG || payload[1] == AGC_DRAW_INDIRECT_MULTI_END_TAG);
}

uint32_t* KYTY_SYSV_ABI AgcDcbWaitRegMem(CommandBuffer* buf, uint8_t size, uint8_t compare_function,
                                         uint8_t op, uint8_t cache_policy,
                                         const volatile void* address, uint64_t reference,
                                         uint64_t mask, uint32_t poll_cycles) {
	PRINT_NAME();
	agc_note_dcb(buf);

	AgcTrace("\t size             = 0x%02" PRIx8 "\n"
	     "\t compare_function = 0x%02" PRIx8 "\n"
	     "\t op               = 0x%02" PRIx8 "\n"
	     "\t cache_policy     = 0x%02" PRIx8 "\n"
	     "\t address          = 0x%016" PRIx64 "\n"
	     "\t reference        = 0x%016" PRIx64 "\n"
	     "\t mask             = 0x%016" PRIx64 "\n"
	     "\t poll_cycles      = %" PRIu32 "\n",
	     size, compare_function, op, cache_policy, reinterpret_cast<uint64_t>(address), reference,
	     mask, poll_cycles);
	// KYTY_AGC_TRACE_WAITS=1: the first 64 GPU waits the title builds, with the guest caller.
	static const bool trace_waits = std::getenv("KYTY_AGC_TRACE_WAITS") != nullptr;
	static std::atomic<uint32_t> traced_waits {0};
	if (trace_waits && traced_waits.fetch_add(1) < 64) {
		std::fprintf(stderr,
		             "agc wait: size %u func %u addr 0x%016" PRIx64 " ref 0x%" PRIx64 " mask 0x%" PRIx64
		             " now 0x%" PRIx64 " caller %p\n",
		             size, compare_function, reinterpret_cast<uint64_t>(address), reference, mask,
		             size == 1 ? *reinterpret_cast<const volatile uint64_t*>(address)
		                       : *reinterpret_cast<const volatile uint32_t*>(address),
		             __builtin_return_address(0));
	}

	EXIT_NOT_IMPLEMENTED(buf == nullptr);
	if (size != 0 && size != 1) {
		LOGF_COLOR(Log::Color::Red,
		           "\t warning: unsupported size 0x%02" PRIx8 ", expected 0 (32b) or 1 (64b)\n",
		           size);
		return nullptr;
	}
	if (cache_policy > 3) {
		LOGF_COLOR(Log::Color::Red,
		           "\t warning: unsupported cache_policy 0x%02" PRIx8 ", expected 0..3\n",
		           cache_policy);
	}

	auto address_value = reinterpret_cast<uint64_t>(address);
	bool wait32        = (size == 0);
	auto poll          = wait_reg_mem_poll_cycles_to_packet(poll_cycles);
	const auto wait_dw  = wait32 ? 7u : 9u;
	const auto total_dw =
	    AGC_WAIT_USER_DATA_BEGIN_DW + wait_dw + AGC_INTERNAL_DATA_PACKET_SIZE_DW;

	auto* cmd = buf->AllocateDW(total_dw);

	if (cmd == nullptr) {
		return nullptr;
	}

	cmd[0] = KYTY_PM4(AGC_WAIT_USER_DATA_BEGIN_DW, Pm4::IT_SET_UCONFIG_REG, g_agc_internal_data_in_acb ? 0u : 1u);
	cmd[1] = Pm4::SQ_THREAD_TRACE_USERDATA_2;
	cmd[2] = (wait32 ? AGC_WAIT_USER_DATA_BEGIN_32_TAG : AGC_WAIT_USER_DATA_BEGIN_64_TAG) |
	         static_cast<uint32_t>((address_value >> 32u) & 0xffffu);
	cmd[3] = static_cast<uint32_t>(address_value);
	agc_tag_in(cmd, g_agc_internal_data_in_acb);

	auto* wait = cmd + AGC_WAIT_USER_DATA_BEGIN_DW;
	auto* end  = wait + wait_dw;
	write_agc_internal_data_packet(end, AGC_WAIT_USER_DATA_END_TAG);

	if (wait32) {
		wait[0] = KYTY_PM4(7, Pm4::IT_WAIT_REG_MEM, 0u);
		wait[1] = wait_reg_mem32_control(compare_function, op, cache_policy);
		wait[2] = static_cast<uint32_t>(address_value) & ~0x3u;
		wait[3] = static_cast<uint32_t>(address_value >> 32u) & 0x3ffffu;
		wait[4] = static_cast<uint32_t>(reference);
		wait[5] = static_cast<uint32_t>(mask);
		wait[6] = poll;

		return cmd;
	}

	wait[0] = KYTY_PM4(9, Pm4::IT_WAIT_REG_MEM_64, 0u);
	wait[1] = wait_reg_mem64_control(compare_function, op, cache_policy);
	wait[2] = static_cast<uint32_t>(address_value) & ~0x7u;
	wait[3] = static_cast<uint32_t>(address_value >> 32u) & 0x3ffffu;
	wait[4] = static_cast<uint32_t>(reference);
	wait[5] = static_cast<uint32_t>(reference >> 32u);
	wait[6] = static_cast<uint32_t>(mask);
	wait[7] = static_cast<uint32_t>(mask >> 32u);
	wait[8] = poll;

	return cmd;
}

uint64_t KYTY_SYSV_ABI AgcDcbWaitOnAddressGetSize(uint32_t size) {
	PRINT_NAME();

	switch (size) {
		case 0: return 14u * 4u;
		case 1: return 16u * 4u;
		default: return 0;
	}
}

// Debug markers as libSceAgcDriver writes them (its helpers +b34-CLWc0s, zmw2uVSEj94, LEnn-4ARRJM,
// VhLnEiTuuWo): SQ_THREAD_TRACE_USERDATA_2 (0x342) takes a tag (0xC0 set, 0xC1 push, 0xC2 pop) with the
// string's length and the color as RGB555, plus the first 4 characters; the rest of the string goes to
// SQ_THREAD_TRACE_USERDATA_3 (0xc343) with a WRITE_DATA to that register, one address. DCB packets have
// header bit 2 set, ACB packets not.

static uint32_t agc_marker_size_dw(uint32_t len) {
	if (len == 0) {
		return 3;
	}
	const uint32_t n = (len + 3u) / 4u;
	return n == 1 ? 4u : n + 7u;
}

static uint32_t agc_marker_write(uint32_t* cmd, bool acb, uint32_t tag, const char* str, uint32_t len, uint32_t color) {
	const uint32_t r      = acb ? 0u : 4u;
	const bool     inline4 = str != nullptr && len != 0;
	const uint32_t rgb555 = ((color >> 1u) & 0x7c00u) | ((color >> 14u) & 0x3e0u) | (color >> 27u);
	cmd[0] = (inline4 ? 0xc0027900u : 0xc0017900u) | r;
	cmd[1] = Pm4::SQ_THREAD_TRACE_USERDATA_2;
	cmd[2] = tag + ((((len << 13u) + 0x6000u) & 0x7f8000u) + rgb555);
	uint32_t* out = cmd + 3;
	if (inline4) {
		const uint32_t first = std::min(len, 4u);
		out[0]               = 0;
		memcpy(out, str, first);
		out++;
		str += first;
		len -= first;
	}
	if (str != nullptr && len != 0) {
		const uint32_t data_dw = (len + 3u) / 4u;
		out[0]                 = 0xc0003700u | ((data_dw + 2u) << 16u) | r;
		out[1]                 = 0x06010000u; // WR_ONE_ADDR, to a register
		out[2]                 = 0xc343u;     // SQ_THREAD_TRACE_USERDATA_3
		out[3]                 = 0;
		memset(out + 4, 0, static_cast<size_t>(data_dw) * 4u);
		memcpy(out + 4, str, len);
		agc_tag_in(out, acb);
		out += 4 + data_dw;
	}
	agc_tag_in(cmd, acb);
	return static_cast<uint32_t>(out - cmd);
}

// libSceAgc's markers with an explicit length: room for the packet size of `len` (the callback's result is not
// checked), the driver writes the marker at the cursor; only when it wrote that size does the cursor move and the
// start come back. A null string with a length writes 3 dwords, so that is NULL with the cursor unmoved.
static uint32_t* agc_marker_span(CommandBuffer* buf, bool acb, uint32_t tag, const char* str, uint32_t len, uint32_t color) {
	if (buf == nullptr) {
		return nullptr;
	}
	const uint32_t size = agc_marker_size_dw(len);
	if (!buf->ReserveSoftDW(size)) {
		return nullptr;
	}
	auto* cmd = buf->cursor_up;
	if (agc_marker_write(cmd, acb, tag, str, len, color) != size) {
		return nullptr;
	}
	buf->cursor_up += size;
	return cmd;
}

static uint32_t* agc_marker(CommandBuffer* buf, bool acb, uint32_t tag, const char* str, uint32_t color) {
	const auto len = static_cast<uint32_t>(str != nullptr ? strlen(str) : 0);
	return agc_marker_span(buf, acb, tag, str, len, color);
}

uint32_t* KYTY_SYSV_ABI AgcDcbSetMarkerSpan(CommandBuffer* buf, const char* str, uint32_t len, uint32_t color) {
	agc_note_dcb(buf);
	return agc_marker_span(buf, false, AGC_MARKER_SET_TAG, str, len, color);
}

uint32_t* KYTY_SYSV_ABI AgcDcbPushMarkerSpan(CommandBuffer* buf, const char* str, uint32_t len, uint32_t color) {
	agc_note_dcb(buf);
	return agc_marker_span(buf, false, AGC_MARKER_PUSH_TAG, str, len, color);
}

uint32_t* KYTY_SYSV_ABI AgcAcbSetMarkerSpan(CommandBuffer* buf, const char* str, uint32_t len, uint32_t color) {
	agc_note_acb(buf);
	return agc_marker_span(buf, true, AGC_MARKER_SET_TAG, str, len, color);
}

uint32_t* KYTY_SYSV_ABI AgcAcbPushMarkerSpan(CommandBuffer* buf, const char* str, uint32_t len, uint32_t color) {
	agc_note_acb(buf);
	return agc_marker_span(buf, true, AGC_MARKER_PUSH_TAG, str, len, color);
}

uint32_t* KYTY_SYSV_ABI AgcDcbPushMarker(CommandBuffer* buf, const char* str, uint32_t color) {
	agc_note_dcb(buf);
	return agc_marker(buf, false, AGC_MARKER_PUSH_TAG, str, color);
}

uint32_t* KYTY_SYSV_ABI AgcDcbSetMarker(CommandBuffer* buf, const char* str, uint32_t color) {
	agc_note_dcb(buf);
	return agc_marker(buf, false, AGC_MARKER_SET_TAG, str, color);
}

uint32_t* KYTY_SYSV_ABI AgcAcbSetMarker(CommandBuffer* buf, const char* str, uint32_t color) {
	agc_note_acb(buf);
	return agc_marker(buf, true, AGC_MARKER_SET_TAG, str, color);
}

uint32_t* KYTY_SYSV_ABI AgcAcbPushMarker(CommandBuffer* buf, const char* str, uint32_t color) {
	agc_note_acb(buf);
	return agc_marker(buf, true, AGC_MARKER_PUSH_TAG, str, color);
}

static uint32_t* agc_pop_marker(CommandBuffer* buf, bool acb) {
	if (buf == nullptr) {
		return nullptr;
	}
	auto* cmd = buf->AllocateDW(3);
	if (cmd == nullptr) {
		return nullptr;
	}
	cmd[0] = 0xc0017900u | (acb ? 0u : 4u);
	cmd[1] = Pm4::SQ_THREAD_TRACE_USERDATA_2;
	cmd[2] = AGC_MARKER_POP_TAG;
	agc_tag_in(cmd, acb);
	return cmd;
}

uint32_t* KYTY_SYSV_ABI AgcDcbPopMarker(CommandBuffer* buf) {
	agc_note_dcb(buf);
	return agc_pop_marker(buf, false);
}

uint32_t* KYTY_SYSV_ABI AgcAcbPopMarker(CommandBuffer* buf) {
	agc_note_acb(buf);
	return agc_pop_marker(buf, true);
}

static constexpr uint32_t AGC_SET_FLIP_PACKET_SIZE_DW            = 64;
static constexpr uint32_t AGC_WAIT_UNTIL_SAFE_PACKET_SIZE_DW     = 32;
static constexpr int32_t  AGC_DISPLAY_BUFFER_INDEX_MIN           = -2;
static constexpr int32_t  AGC_DISPLAY_BUFFER_INDEX_MAX           = 15;

// The display buffer's VideoOut label (u64, 1 while the buffer is or will be on screen), 0 for the
// special indices. False when VideoOut has no labels for the handle.
static bool agc_display_buffer_label(int handle, int32_t display_buffer_index, uint64_t* label) {
	*label = 0;
	if (display_buffer_index < 0) {
		return true;
	}
	uint64_t* labels = nullptr;
	if (g_renderer->GetVideoOut().GetBufferLabelAddress(handle, &labels) < 0 || labels == nullptr) {
		return false;
	}
	*label = reinterpret_cast<uint64_t>(labels + display_buffer_index);
	return true;
}

// The words of sceAgcDriverSetFlip's 64-dword block once the flip is reserved (`ctx`, from sceVideoOutSubmitEopFlip) and
// the display buffer's label (0 for a negative index) and the port's bus are known: the marker with its 12-byte payload
// (bus, flip argument), the RELEASE_MEM that writes 1 into the label and raises the interrupt with the flip's context,
// and the header of the padding NOP. The padding's body is not written.
uint32_t* AgcWriteSetFlipBlock(uint32_t* cmd, bool acb, int32_t display_buffer_index, uint32_t flip_mode, int64_t flip_arg, uint32_t ctx,
                               uint64_t label, uint32_t bus) {
	const bool has_label = display_buffer_index >= 0;
	const auto index     = static_cast<uint32_t>(display_buffer_index);
	const auto arg       = static_cast<uint64_t>(flip_arg);
	// Two fields libSceAgcDriver derives from the interrupt context (their meaning is unknown); Kyty's
	// flip contexts (0x08000000 | request) give p = 0 and t = 0.
	const bool     kernel = (ctx & 0x0bffc000u) == 0x08000000u;
	const bool     plain  = ((ctx >> 12u) & 0x3u) == 0 && (ctx & 0xf00u) <= 0x600u;
	const uint32_t p      = kernel && plain ? (ctx >> 8u) & 0x7u : 7u;
	const uint32_t t      = kernel && !plain ? (ctx >> 12u) & 0x3u : 0u;
	const uint32_t value  = AGC_FLIP_TAG | 0x00010000u | (t << 12u) | ((flip_mode & 0xfu) << 8u) | ((index & 0x1fu) << 3u) | p;
	const uint32_t payload[3] = {bus, static_cast<uint32_t>(arg), static_cast<uint32_t>(arg >> 32u)};
	uint32_t       n          = agc_write_marker(cmd, acb, value, payload, 3);

	// RELEASE_MEM: CACHE_FLUSH_TS at end of pipe in a DCB, CS_DONE at end of shader in an ACB, GL2
	// write-back; DST_SEL TC_L2, INT_SEL 2 (after write confirm), DATA_SEL 2 (64-bit 1 into the label)
	// for a buffer index.
	auto* release = cmd + n;
	release[0]    = KYTY_PM4(8, Pm4::IT_RELEASE_MEM, 0u);
	release[1]    = acb ? 0x0620062fu : 0x06200504u;
	release[2]    = 0x02010000u | (has_label ? 1u << 30u : 0u);
	release[3]    = static_cast<uint32_t>(label) & ~0x3u;
	release[4]    = static_cast<uint32_t>(label >> 32u);
	release[5]    = has_label ? 1u : 0u;
	release[6]    = 0;
	release[7]    = ctx & 0x0fffffffu;
	n += 8;

	cmd[n] = KYTY_PM4(AGC_SET_FLIP_PACKET_SIZE_DW - n, Pm4::IT_NOP, Pm4::R_ZERO);
	return cmd;
}

// sceAgcDriverSetFlip, which libSceAgc's DcbSetFlip and AcbSetFlip call (64 dwords). libSceAgcDriver
// answers 0x8029000a for an index outside [-2, 15] and the VideoOut error when the flip cannot be
// submitted; libSceAgc then returns nullptr. In libSceAgcDriver's order: the flip is reserved first, while the
// buffer is recorded (sceVideoOutSubmitEopFlip), then the label is looked up (an error there leaves the flip
// reserved). The RELEASE_MEM writes 1 into the buffer's label and raises the interrupt with the flip's kernel
// context (bit 27), on which the kernel performs the flip.
static uint32_t* agc_set_flip(CommandBuffer* buf, bool acb, uint32_t video_out_handle, int32_t display_buffer_index,
                              uint32_t flip_mode, int64_t flip_arg) {
	if (buf == nullptr || display_buffer_index < AGC_DISPLAY_BUFFER_INDEX_MIN ||
	    display_buffer_index > AGC_DISPLAY_BUFFER_INDEX_MAX || !buf->ReserveDW(AGC_SET_FLIP_PACKET_SIZE_DW)) {
		return nullptr;
	}

	const auto handle = static_cast<int>(video_out_handle);
	uint32_t   ctx    = 0;
	if (g_renderer->GetVideoOut().SubmitEopFlip(handle, display_buffer_index, static_cast<int>(flip_mode), flip_arg,
	                                            &ctx, true) < 0) {
		return nullptr;
	}
	uint64_t label = 0;
	if (!agc_display_buffer_label(handle, display_buffer_index, &label)) {
		return nullptr;
	}
	// The first payload dword is the port's bus (sceVideoOutSysGetBus), then the flip argument.
	int bus = 0;
	if (Libs::VideoOut::VideoOutGetBufferLabels(handle, &bus) == nullptr) {
		bus = 0;
	}

	auto* cmd = buf->AllocateDW(AGC_SET_FLIP_PACKET_SIZE_DW);
	if (cmd == nullptr) {
		return nullptr;
	}
	return AgcWriteSetFlipBlock(cmd, acb, display_buffer_index, flip_mode, flip_arg, ctx, label, static_cast<uint32_t>(bus));
}

uint32_t* KYTY_SYSV_ABI AgcDcbSetFlip(CommandBuffer* buf, uint32_t video_out_handle,
                                      int32_t display_buffer_index, uint32_t flip_mode,
                                      int64_t flip_arg) {
	PRINT_NAME();
	agc_note_dcb(buf);

	AgcTrace("\t video_out_handle     = %" PRIu32 "\n"
	         "\t display_buffer_index = %" PRId32 "\n"
	         "\t flip_mode            = %" PRIu32 "\n"
	         "\t flip_arg             = %" PRId64 "\n",
	         video_out_handle, display_buffer_index, flip_mode, flip_arg);

	return agc_set_flip(buf, false, video_out_handle, display_buffer_index, flip_mode, flip_arg);
}

uint32_t* KYTY_SYSV_ABI AgcAcbSetFlip(CommandBuffer* buf, uint32_t video_out_handle,
                                      int32_t display_buffer_index, uint32_t flip_mode,
                                      int64_t flip_arg) {
	PRINT_NAME();
	agc_note_acb(buf);

	AgcTrace("\t video_out_handle     = %" PRIu32 "\n"
	     "\t display_buffer_index = %" PRId32 "\n"
	     "\t flip_mode            = %" PRIu32 "\n"
	     "\t flip_arg             = %" PRId64 "\n",
	     video_out_handle, display_buffer_index, flip_mode, flip_arg);

	return agc_set_flip(buf, true, video_out_handle, display_buffer_index, flip_mode, flip_arg);
}

// The words of sceAgcDriverWaitUntilSafeForRendering's 32-dword block: between two markers (0xcb000000 | index and
// 0xcb000020 | index), a WAIT_REG_MEM_64 on the PFP until the display buffer's 64-bit label is 0 (the buffer is no
// longer shown and no flip to it is pending); for a negative index the header of a 9-dword NOP instead. Then the header
// of the padding NOP. Neither NOP's body is written: Kyty's command processor and the native forwarder
// know the wait by this form (the markers around a WAIT_REG_MEM_64 on a display buffer's label).
uint32_t* AgcWriteWaitUntilSafeBlock(uint32_t* cmd, bool acb, int32_t display_buffer_index, uint64_t label) {
	const auto index = static_cast<uint32_t>(display_buffer_index);
	uint32_t   n     = agc_write_marker(cmd, acb, AGC_WAIT_UNTIL_SAFE_TAG | (index & 0x1fu), nullptr, 0);

	auto* wait = cmd + n;
	if (display_buffer_index >= 0) {
		// EQUAL, memory, PFP: the 64-bit label against 0 under a full mask.
		wait[0] = KYTY_PM4(9, Pm4::IT_WAIT_REG_MEM_64, 0u);
		wait[1] = 0x06000113u;
		wait[2] = static_cast<uint32_t>(label) & ~0x7u;
		wait[3] = static_cast<uint32_t>(label >> 32u) & 0x3ffffu;
		wait[4] = 0;
		wait[5] = 0;
		wait[6] = 0xffffffffu;
		wait[7] = 0xffffffffu;
		wait[8] = 0x40u;
	} else {
		wait[0] = KYTY_PM4(9, Pm4::IT_NOP, Pm4::R_ZERO);
	}
	n += 9;
	n += agc_write_marker(cmd + n, acb, AGC_WAIT_UNTIL_SAFE_TAG | 0x20u | (index & 0x1fu), nullptr, 0);

	cmd[n] = KYTY_PM4(AGC_WAIT_UNTIL_SAFE_PACKET_SIZE_DW - n, Pm4::IT_NOP, Pm4::R_ZERO);
	return cmd;
}

// sceAgcDriverWaitUntilSafeForRendering (32 dwords). Errors as agc_set_flip's.
static uint32_t* agc_wait_until_safe_for_rendering(CommandBuffer* buf, bool acb, uint32_t video_out_handle,
                                                   int32_t display_buffer_index) {
	if (buf == nullptr || display_buffer_index < AGC_DISPLAY_BUFFER_INDEX_MIN ||
	    display_buffer_index > AGC_DISPLAY_BUFFER_INDEX_MAX || !buf->ReserveDW(AGC_WAIT_UNTIL_SAFE_PACKET_SIZE_DW)) {
		return nullptr;
	}

	uint64_t label = 0;
	if (!agc_display_buffer_label(static_cast<int>(video_out_handle), display_buffer_index, &label)) {
		return nullptr;
	}

	auto* cmd = buf->AllocateDW(AGC_WAIT_UNTIL_SAFE_PACKET_SIZE_DW);
	if (cmd == nullptr) {
		return nullptr;
	}
	return AgcWriteWaitUntilSafeBlock(cmd, acb, display_buffer_index, label);
}

uint32_t* KYTY_SYSV_ABI AgcDcbWaitUntilSafeForRendering(CommandBuffer* buf, uint32_t video_out_handle,
                                                        int32_t display_buffer_index) {
	PRINT_NAME();
	agc_note_dcb(buf);

	AgcTrace("\t video_out_handle     = %" PRIu32 "\n"
	     "\t display_buffer_index = %" PRId32 "\n",
	     video_out_handle, display_buffer_index);

	return agc_wait_until_safe_for_rendering(buf, false, video_out_handle, display_buffer_index);
}

uint32_t* KYTY_SYSV_ABI AgcAcbWaitUntilSafeForRendering(CommandBuffer* buf, uint32_t video_out_handle,
                                                        int32_t display_buffer_index) {
	PRINT_NAME();
	agc_note_acb(buf);

	AgcTrace("\t video_out_handle     = %" PRIu32 "\n"
	     "\t display_buffer_index = %" PRId32 "\n",
	     video_out_handle, display_buffer_index);

	return agc_wait_until_safe_for_rendering(buf, true, video_out_handle, display_buffer_index);
}

// The workload packets' ATOMIC_MEM on the stream's mask in driver DMEM: TC_OP 0x67 (64-bit swap) or
// 0x75 (64-bit AND), command 2; the DCB form sets engine bit 30.
static void agc_write_workload_atomic(uint32_t* cmd, bool acb, uint32_t op, uint32_t stream_id, uint64_t src) {
	const uint64_t address = workload_mask_address(stream_id);

	cmd[0] = KYTY_PM4(9, Pm4::IT_ATOMIC_MEM, 0u);
	cmd[1] = (acb ? 0u : 1u << 30u) | 0x200u | op;
	cmd[2] = static_cast<uint32_t>(address);
	cmd[3] = static_cast<uint32_t>(address >> 32u);
	cmd[4] = static_cast<uint32_t>(src);
	cmd[5] = static_cast<uint32_t>(src >> 32u);
	cmd[6] = 0;
	cmd[7] = 0;
	cmd[8] = 0;
}

static bool workload_stream_registered(uint32_t stream_id) {
	std::lock_guard lock(g_workload_stream_mutex);
	return (g_workload_stream_mask & (1u << stream_id)) != 0;
}

// sceAgcDriverSetWorkloadsActive (18 dwords): the marker with the mask as payload, then the mask
// swapped into the stream's slot.
static uint32_t* agc_set_workloads_active(CommandBuffer* buf, bool acb, uint32_t stream_id,
                                          const uint32_t* workload_ids, uint32_t workload_count) {
	if (buf == nullptr || workload_ids == nullptr || workload_count == 0 ||
	    workload_count > WORKLOAD_ACTIVE_COUNT_MAX || stream_id < WORKLOAD_STREAM_MIN_ID ||
	    stream_id > WORKLOAD_STREAM_MAX_ID) {
		return nullptr;
	}

	uint64_t workload_mask = 0;
	for (uint32_t i = 0; i < workload_count; i++) {
		const auto workload_id = workload_ids[i];
		if (workload_id > WORKLOAD_ID_MAX) {
			return nullptr;
		}

		const uint64_t workload_bit = 1ull << workload_id;
		if ((workload_mask & workload_bit) != 0) {
			return nullptr;
		}
		workload_mask |= workload_bit;
	}

	if (!workload_stream_registered(stream_id)) {
		return nullptr;
	}

	auto* cmd = buf->AllocateDW(WORKLOAD_ACTIVE_PACKET_SIZE_DW);
	if (cmd == nullptr) {
		return nullptr;
	}

	const uint32_t mask[2] = {static_cast<uint32_t>(workload_mask), static_cast<uint32_t>(workload_mask >> 32u)};
	const uint32_t n       = agc_write_marker(cmd, acb, AGC_WORKLOADS_ACTIVE_TAG | stream_id, mask, 2);
	agc_write_workload_atomic(cmd + n, acb, 0x67u, stream_id, workload_mask);
	static_assert(agc_marker_payload_size_dw(2) + 9u == WORKLOAD_ACTIVE_PACKET_SIZE_DW);

	return cmd;
}

uint32_t* KYTY_SYSV_ABI AgcDcbSetWorkloadsActive(CommandBuffer* buf, uint32_t stream_id,
                                                 const uint32_t* workload_ids,
                                                 uint32_t        workload_count) {
	PRINT_NAME();
	agc_note_dcb(buf);

	LOGF("\t stream_id      = %" PRIu32 "\n"
	     "\t workload_ids   = 0x%016" PRIx64 "\n"
	     "\t workload_count = %" PRIu32 "\n",
	     stream_id, reinterpret_cast<uint64_t>(workload_ids), workload_count);

	return agc_set_workloads_active(buf, false, stream_id, workload_ids, workload_count);
}

uint32_t* KYTY_SYSV_ABI AgcAcbSetWorkloadsActive(CommandBuffer* buf, uint32_t stream_id,
                                                 const uint32_t* workload_ids,
                                                 uint32_t        workload_count) {
	PRINT_NAME();
	agc_note_acb(buf);

	LOGF("\t stream_id      = %" PRIu32 "\n"
	     "\t workload_ids   = 0x%016" PRIx64 "\n"
	     "\t workload_count = %" PRIu32 "\n",
	     stream_id, reinterpret_cast<uint64_t>(workload_ids), workload_count);

	return agc_set_workloads_active(buf, true, stream_id, workload_ids, workload_count);
}

// sceAgcDriverSetWorkloadComplete (12 dwords): the marker, then the workload's bit cleared in the
// stream's slot.
static uint32_t* agc_set_workload_complete(CommandBuffer* buf, bool acb, uint32_t stream_id, uint32_t workload_id) {
	if (buf == nullptr || stream_id < WORKLOAD_STREAM_MIN_ID || stream_id > WORKLOAD_STREAM_MAX_ID ||
	    workload_id > WORKLOAD_ID_MAX || !workload_stream_registered(stream_id)) {
		return nullptr;
	}

	auto* cmd = buf->AllocateDW(WORKLOAD_COMPLETE_PACKET_SIZE_DW);
	if (cmd == nullptr) {
		return nullptr;
	}

	const uint32_t n = agc_write_marker(cmd, acb, AGC_WORKLOAD_COMPLETE_TAG | (workload_id << 5u) | stream_id, nullptr, 0);
	agc_write_workload_atomic(cmd + n, acb, 0x75u, stream_id, ~(1ull << workload_id));
	static_assert(agc_marker_payload_size_dw(0) + 9u == WORKLOAD_COMPLETE_PACKET_SIZE_DW);

	return cmd;
}

uint32_t* KYTY_SYSV_ABI AgcDcbSetWorkloadComplete(CommandBuffer* buf, uint32_t stream_id,
                                                  uint32_t workload_id) {
	PRINT_NAME();
	agc_note_dcb(buf);

	LOGF("\t stream_id   = %" PRIu32 "\n"
	     "\t workload_id = %" PRIu32 "\n",
	     stream_id, workload_id);

	return agc_set_workload_complete(buf, false, stream_id, workload_id);
}

uint32_t* KYTY_SYSV_ABI AgcAcbSetWorkloadComplete(CommandBuffer* buf, uint32_t stream_id,
                                                  uint32_t workload_id) {
	PRINT_NAME();
	agc_note_acb(buf);

	LOGF("\t stream_id   = %" PRIu32 "\n"
	     "\t workload_id = %" PRIu32 "\n",
	     stream_id, workload_id);

	return agc_set_workload_complete(buf, true, stream_id, workload_id);
}

// sceAgcDriverSetWorkloadStreamInactive (9 dwords): the workloads-active marker with a zero mask, no ATOMIC_MEM.
static uint32_t* agc_set_workload_stream_inactive(CommandBuffer* buf, bool acb, uint32_t stream_id) {
	if (buf == nullptr || stream_id < WORKLOAD_STREAM_MIN_ID || stream_id > WORKLOAD_STREAM_MAX_ID ||
	    !workload_stream_registered(stream_id)) {
		return nullptr;
	}
	constexpr uint32_t size = agc_marker_payload_size_dw(2);
	static_assert(size == 9u);
	auto* cmd = buf->AllocateDW(size);
	if (cmd == nullptr) {
		return nullptr;
	}
	const uint32_t zero[2] = {0, 0};
	agc_write_marker(cmd, acb, AGC_WORKLOADS_ACTIVE_TAG | stream_id, zero, 2);
	return cmd;
}

uint32_t* KYTY_SYSV_ABI AgcDcbSetWorkloadStreamInactive(CommandBuffer* buf, uint32_t stream_id) {
	PRINT_NAME();
	agc_note_dcb(buf);
	return agc_set_workload_stream_inactive(buf, false, stream_id);
}

uint32_t* KYTY_SYSV_ABI AgcAcbSetWorkloadStreamInactive(CommandBuffer* buf, uint32_t stream_id) {
	PRINT_NAME();
	agc_note_acb(buf);
	return agc_set_workload_stream_inactive(buf, true, stream_id);
}

// ATOMIC_MEM as libSceAgc writes it: the DCB form also takes the engine (bits 31:30), the loop
// interval is in units of 64 clocks, at most 0xfff.
static uint32_t* agc_atomic_mem(CommandBuffer* buf, uint32_t engine, uint8_t op, uint8_t command,
                                uint8_t cache_policy, uint64_t address, uint64_t src,
                                uint64_t cmp, uint32_t loop_interval) {
	if (buf == nullptr) {
		return nullptr;
	}
	auto* cmd = buf->AllocateDW(9);
	if (cmd == nullptr) {
		return nullptr;
	}
	cmd[0] = KYTY_PM4(9, Pm4::IT_ATOMIC_MEM, 0u);
	cmd[1] = (engine << 30u) | ((cache_policy & 0x3u) << 25u) | ((command & 0xfu) << 8u) |
	         (op & 0x7fu);
	cmd[2] = static_cast<uint32_t>(address);
	cmd[3] = static_cast<uint32_t>(address >> 32u);
	cmd[4] = static_cast<uint32_t>(src);
	cmd[5] = static_cast<uint32_t>(src >> 32u);
	cmd[6] = static_cast<uint32_t>(cmp);
	cmd[7] = static_cast<uint32_t>(cmp >> 32u);
	cmd[8] = std::min(loop_interval >> 6u, 0xfffu);
	return cmd;
}

uint32_t* KYTY_SYSV_ABI AgcDcbAtomicMem(CommandBuffer* buf, uint8_t engine, uint8_t op,
                                        uint8_t command, uint8_t cache_policy,
                                        volatile void* address, uint64_t src, uint64_t cmp,
                                        uint32_t loop_interval) {
	PRINT_NAME();
	agc_note_dcb(buf);

	return agc_atomic_mem(buf, engine, op, command, cache_policy, reinterpret_cast<uint64_t>(address),
	                      src, cmp, loop_interval);
}

uint32_t* KYTY_SYSV_ABI AgcAcbAtomicMem(CommandBuffer* buf, uint8_t op, uint8_t command,
                                        volatile void* address, uint8_t cache_policy, uint64_t src,
                                        uint64_t cmp, uint32_t loop_interval) {
	PRINT_NAME();
	agc_note_acb(buf);

	return agc_atomic_mem(buf, 0, op, command, cache_policy, reinterpret_cast<uint64_t>(address),
	                      src, cmp, loop_interval);
}

uint32_t KYTY_SYSV_ABI AgcDcbAtomicMemGetSize() {
	return 9u * 4u;
}

uint32_t KYTY_SYSV_ABI AgcAcbAtomicMemGetSize() {
	return 9u * 4u;
}

// COND_WRITE polling memory (POLL_SPACE 1): writes write_data where reference compares with the
// masked poll value by function.
uint32_t* KYTY_SYSV_ABI AgcCbCondWrite(CommandBuffer* buf, uint8_t function, uint8_t write_space,
                                       volatile void* write_address, uint32_t write_data,
                                       const volatile void* poll_address, uint32_t reference,
                                       uint32_t mask) {
	PRINT_NAME();

	if (buf == nullptr) {
		return nullptr;
	}
	auto* cmd = buf->AllocateDW(9);
	if (cmd == nullptr) {
		return nullptr;
	}
	const auto poll  = reinterpret_cast<uint64_t>(poll_address);
	const auto write = reinterpret_cast<uint64_t>(write_address);
	cmd[0]           = KYTY_PM4(9, Pm4::IT_COND_WRITE, 0u);
	cmd[1]           = ((write_space & 0x3u) << 8u) | 0x10u | (function & 0x7u);
	cmd[2]           = static_cast<uint32_t>(poll);
	cmd[3]           = static_cast<uint32_t>(poll >> 32u);
	cmd[4]           = reference;
	cmd[5]           = mask;
	cmd[6]           = static_cast<uint32_t>(write);
	cmd[7]           = static_cast<uint32_t>(write >> 32u);
	cmd[8]           = write_data;
	return cmd;
}

uint32_t KYTY_SYSV_ABI AgcCbCondWriteGetSize() {
	return 9u * 4u;
}

// The sizes libSceAgc answers for builders whose GetSize the titles import.
uint32_t KYTY_SYSV_ABI AgcAcbRewindGetSize() {
	return 2u * 4u;
}

uint32_t KYTY_SYSV_ABI AgcDcbDmaDataGetSize() {
	return 7u * 4u;
}

uint32_t KYTY_SYSV_ABI AgcAcbDmaDataGetSize() {
	return 7u * 4u;
}

uint32_t KYTY_SYSV_ABI AgcAcbDispatchIndirectGetSize() {
	return 4u * 4u;
}

uint32_t KYTY_SYSV_ABI AgcAcbEventWriteGetSize() {
	return 2u * 4u;
}

uint32_t KYTY_SYSV_ABI AgcDcbSetIndexSizeGetSize() {
	return 3u * 4u;
}

uint32_t KYTY_SYSV_ABI AgcDcbSetIndexBufferGetSize() {
	return 3u * 4u;
}

uint32_t KYTY_SYSV_ABI AgcDcbSetIndexCountGetSize() {
	return 2u * 4u;
}

uint32_t KYTY_SYSV_ABI AgcDcbDrawIndexIndirectGetSize() {
	return 5u * 4u;
}

uint32_t KYTY_SYSV_ABI AgcDcbAtomicGdsGetSize() { return 11u * 4u; }
uint32_t KYTY_SYSV_ABI AgcAcbAtomicGdsGetSize() { return 11u * 4u; }
uint32_t KYTY_SYSV_ABI AgcDcbPrimeUtcl2GetSize() { return 5u * 4u; }
uint32_t KYTY_SYSV_ABI AgcAcbPrimeUtcl2GetSize() { return 5u * 4u; }
uint32_t KYTY_SYSV_ABI AgcDcbQueueEndOfShaderActionGetSize() { return 8u * 4u; }
uint32_t KYTY_SYSV_ABI AgcAcbQueueEndOfShaderActionGetSize() { return 8u * 4u; }
uint32_t KYTY_SYSV_ABI AgcDcbSetBaseDispatchIndirectArgsGetSize() { return 4u * 4u; }
uint32_t KYTY_SYSV_ABI AgcDcbSetBaseDrawIndirectArgsGetSize() { return 4u * 4u; }
uint32_t KYTY_SYSV_ABI AgcDcbSetBoolPredicationEnableGetSize() { return 4u * 4u; }
uint32_t KYTY_SYSV_ABI AgcDcbSetZPassPredicationEnableGetSize() { return 4u * 4u; }
uint32_t KYTY_SYSV_ABI AgcDcbSetIndexIndirectArgsGetSize() { return 4u * 4u; }
uint32_t KYTY_SYSV_ABI AgcDcbSetShRegisterDirectGetSize() { return 3u * 4u; }
uint32_t KYTY_SYSV_ABI AgcDcbSetUcRegisterDirectGetSize() { return 3u * 4u; }
uint32_t KYTY_SYSV_ABI AgcDcbSetUcRegistersIndirectGetSize() { return 5u * 4u; }
uint32_t KYTY_SYSV_ABI AgcDcbStallCommandBufferParserGetSize() { return 2u * 4u; }
uint32_t KYTY_SYSV_ABI AgcCbSetShRegistersDirectGetSize(uint32_t num_regs) { return num_regs * 3u * 4u; }
uint32_t KYTY_SYSV_ABI AgcCbSetUcRegistersDirectGetSize(uint32_t num_regs) { return num_regs * 3u * 4u; }
uint32_t KYTY_SYSV_ABI AgcCbSetUcRegisterRangeDirectGetSize(uint32_t num_values) { return (num_values + 2u) * 4u; }
uint32_t KYTY_SYSV_ABI AgcDcbDrawIndexIndirectMultiGetSize() {
	return (2u * AGC_INTERNAL_DATA_PACKET_SIZE_DW + 10u) * 4u;
}

// ATOMIC_GDS as libSceAgc writes it. The original builders put op[6:0] in the low byte; the variants
// without a public name (one for each command buffer type) put op[7:0] there. Bit 17 only for command 1
// without op bit 5.
static uint32_t* agc_atomic_gds(CommandBuffer* buf, uint32_t engine, uint32_t low, uint32_t op, uint32_t command, uint32_t write_confirm,
                                uint32_t gds_base, uint16_t offset0, uint16_t offset1, uint32_t mask, uint32_t data0, uint64_t data1,
                                uint64_t data2) {
	if (buf == nullptr) {
		return nullptr;
	}
	auto* cmd = buf->AllocateDW(11);
	if (cmd == nullptr) {
		return nullptr;
	}
	cmd[0]  = KYTY_PM4(11, 0x1du /* ATOMIC_GDS */, 0u);
	cmd[1]  = (engine << 30u) | low | ((op & 0x40u) << 14u) | ((op & 0x20u) << 13u) |
	          (command == 1u && (op & 0x20u) == 0 ? 1u << 17u : 0u);
	cmd[2]  = (gds_base & 0x3fu) | ((write_confirm & 0x1u) << 8u);
	cmd[3]  = offset0;
	cmd[4]  = offset1;
	cmd[5]  = mask & 0xff00ffu;
	cmd[6]  = data0;
	cmd[7]  = static_cast<uint32_t>(data1);
	cmd[8]  = static_cast<uint32_t>(data1 >> 32u);
	cmd[9]  = static_cast<uint32_t>(data2);
	cmd[10] = static_cast<uint32_t>(data2 >> 32u);
	return cmd;
}

static uint32_t atomic_gds_low(uint32_t op) {
	return (op | (op << 7u)) & 0x1007fu;
}

static uint32_t atomic_gds_low_v2(uint32_t op) {
	return (op & 0xffu) | ((op & 0x200u) << 7u);
}

uint32_t* KYTY_SYSV_ABI AgcDcbAtomicGds(CommandBuffer* buf, uint32_t engine, uint32_t op, uint32_t command, uint32_t write_confirm, uint32_t gds_base,
                                        uint16_t offset0, uint16_t offset1, uint32_t mask, uint32_t data0, uint64_t data1, uint64_t data2) {
	agc_note_dcb(buf);
	return agc_atomic_gds(buf, engine, atomic_gds_low(op), op, command, write_confirm, gds_base, offset0, offset1, mask, data0, data1, data2);
}

uint32_t* KYTY_SYSV_ABI AgcDcbAtomicGds_v2(CommandBuffer* buf, uint32_t engine, uint32_t op, uint32_t command, uint32_t write_confirm,
                                           uint32_t gds_base, uint16_t offset0, uint16_t offset1, uint32_t mask, uint32_t data0, uint64_t data1,
                                           uint64_t data2) {
	agc_note_dcb(buf);
	return agc_atomic_gds(buf, engine, atomic_gds_low_v2(op), op, command, write_confirm, gds_base, offset0, offset1, mask, data0, data1,
	                      data2);
}

uint32_t* KYTY_SYSV_ABI AgcAcbAtomicGds(CommandBuffer* buf, uint32_t op, uint32_t command, uint32_t write_confirm, uint32_t gds_base, uint16_t offset0,
                                        uint16_t offset1, uint32_t mask, uint32_t data0, uint64_t data1, uint64_t data2) {
	agc_note_acb(buf);
	return agc_atomic_gds(buf, 0, atomic_gds_low(op), op, command, write_confirm, gds_base, offset0, offset1, mask, data0, data1, data2);
}

uint32_t* KYTY_SYSV_ABI AgcAcbAtomicGds_v2(CommandBuffer* buf, uint32_t op, uint32_t command, uint32_t write_confirm, uint32_t gds_base,
                                           uint16_t offset0, uint16_t offset1, uint32_t mask, uint32_t data0, uint64_t data1, uint64_t data2) {
	agc_note_acb(buf);
	return agc_atomic_gds(buf, 0, atomic_gds_low_v2(op), op, command, write_confirm, gds_base, offset0, offset1, mask, data0, data1, data2);
}

// PRIME_UTCL2: the DCB form sets bit 30 of word 1, the ACB form does not.
static uint32_t* agc_prime_utcl2(CommandBuffer* buf, bool acb, uint32_t permission, uint32_t prime_mode, uint64_t address, uint32_t num_pages) {
	if (buf == nullptr) {
		return nullptr;
	}
	auto* cmd = buf->AllocateDW(5);
	if (cmd == nullptr) {
		return nullptr;
	}
	cmd[0] = KYTY_PM4(5, 0x5du /* PRIME_UTCL2 */, 0u);
	cmd[1] = (permission & 0x7u) | ((prime_mode & 0x1u) << 3u) | (acb ? 0u : 1u << 30u);
	cmd[2] = static_cast<uint32_t>(address) & ~0x3fffu;
	cmd[3] = static_cast<uint32_t>(address >> 32u);
	cmd[4] = num_pages & 0x3fffu;
	return cmd;
}

uint32_t* KYTY_SYSV_ABI AgcDcbPrimeUtcl2(CommandBuffer* buf, uint32_t permission, uint32_t prime_mode, uint64_t address,
                                         uint32_t num_pages) {
	agc_note_dcb(buf);
	return agc_prime_utcl2(buf, false, permission, prime_mode, address, num_pages);
}

uint32_t* KYTY_SYSV_ABI AgcAcbPrimeUtcl2(CommandBuffer* buf, uint32_t permission, uint32_t prime_mode, uint64_t address,
                                         uint32_t num_pages) {
	agc_note_acb(buf);
	return agc_prime_utcl2(buf, true, permission, prime_mode, address, num_pages);
}

uint32_t* KYTY_SYSV_ABI AgcDcbSetIndexIndirectArgs(CommandBuffer* buf, uint64_t address, uint16_t mode) {
	agc_note_dcb(buf);
	if (buf == nullptr) {
		return nullptr;
	}
	auto* cmd = buf->AllocateDW(4);
	if (cmd == nullptr) {
		return nullptr;
	}
	cmd[0] = KYTY_PM4(4, 0x91u /* INDEX_ATTRIBUTES_INDIRECT */, 0u);
	cmd[1] = static_cast<uint32_t>(address) & ~0xfu;
	cmd[2] = static_cast<uint32_t>(address >> 32u);
	cmd[3] = mode;
	return cmd;
}

uint32_t* KYTY_SYSV_ABI AgcCbSetUcRegisterRangeDirect(CommandBuffer* buf, uint32_t offset, const volatile uint32_t* values,
                                                      uint32_t num_values) {
	if (buf == nullptr) {
		return nullptr;
	}
	auto* cmd = buf->AllocateDW(num_values + 2u);
	if (cmd == nullptr) {
		return nullptr;
	}
	cmd[0] = KYTY_PM4(num_values + 2u, Pm4::IT_SET_UCONFIG_REG, 0u);
	cmd[1] = offset & 0xffffu;
	if (values != nullptr) {
		memcpy(cmd + 2, const_cast<const uint32_t*>(values), static_cast<size_t>(num_values) * 4u);
	}
	return cmd;
}

int KYTY_SYSV_ABI AgcAcquireMemSetEngine(uint32_t* cmd, uint8_t engine) {
	if (((cmd[0] >> 8u) & 0xffu) != Pm4::IT_ACQUIRE_MEM) {
		return GRAPHICS5_ERROR_INVALID_PACKET;
	}
	cmd[1] = (cmd[1] & 0x7fffffffu) | (static_cast<uint32_t>(engine) << 31u);
	return OK;
}

int KYTY_SYSV_ABI AgcBranchPatchSetCompareAddress(uint32_t* cmd, uint64_t address) {
	if (((cmd[0] >> 8u) & 0xffu) != Pm4::IT_INDIRECT_BUFFER) {
		return GRAPHICS5_ERROR_INVALID_PACKET;
	}
	cmd[2] = (cmd[2] & 0x7u) | (static_cast<uint32_t>(address) & ~0x7u);
	cmd[3] = static_cast<uint32_t>(address >> 32u);
	return OK;
}

int KYTY_SYSV_ABI AgcBranchPatchSetThenTargetAddress(uint32_t* cmd, uint64_t target, uint32_t size_in_dwords) {
	if (((cmd[0] >> 8u) & 0xffu) != Pm4::IT_INDIRECT_BUFFER) {
		return GRAPHICS5_ERROR_INVALID_PACKET;
	}
	cmd[8]  = (cmd[8] & 0x3u) | (static_cast<uint32_t>(target) & ~0x3u);
	cmd[9]  = static_cast<uint32_t>(target >> 32u);
	cmd[10] = (cmd[10] & 0xfff00000u) | (size_in_dwords & 0xfffffu);
	return OK;
}

int KYTY_SYSV_ABI AgcBranchPatchSetElseTargetAddress(uint32_t* cmd, uint64_t target, uint32_t size_in_dwords) {
	if (((cmd[0] >> 8u) & 0xffu) != Pm4::IT_INDIRECT_BUFFER) {
		return GRAPHICS5_ERROR_INVALID_PACKET;
	}
	cmd[11] = (cmd[11] & 0x3u) | (static_cast<uint32_t>(target) & ~0x3u);
	cmd[12] = static_cast<uint32_t>(target >> 32u);
	cmd[13] = (cmd[13] & 0xfff00000u) | (size_in_dwords & 0xfffffu);
	return OK;
}

int KYTY_SYSV_ABI AgcBranchPatchSetElseTarget(uint32_t* cmd, uint8_t cache_policy, uint64_t target, uint32_t size_in_dwords) {
	if (((cmd[0] >> 8u) & 0xffu) != Pm4::IT_INDIRECT_BUFFER) {
		return GRAPHICS5_ERROR_INVALID_PACKET;
	}
	cmd[11] = (cmd[11] & 0x3u) | (static_cast<uint32_t>(target) & ~0x3u);
	cmd[12] = static_cast<uint32_t>(target >> 32u);
	cmd[13] = (cmd[13] & 0xcff00000u) | (size_in_dwords & 0xfffffu) | ((static_cast<uint32_t>(cache_policy) & 0x3u) << 28u);
	return OK;
}

int KYTY_SYSV_ABI AgcQueueEndOfPipeActionPatchGcrCntl(uint32_t* cmd, uint32_t gcr_cntl) {
	if (((cmd[0] >> 8u) & 0xffu) != Pm4::IT_RELEASE_MEM) {
		return GRAPHICS5_ERROR_INVALID_PACKET;
	}
	cmd[1] = (cmd[1] & ~(0xfffu << 12u)) | ((gcr_cntl & 0xfffu) << 12u);
	return OK;
}

// EVENT_INDEX follows the type: 6 for the CS_DONE and PS_DONE family (0x2f and up), 5 for the rest.
int KYTY_SYSV_ABI AgcQueueEndOfPipeActionPatchType(uint32_t* cmd, uint8_t type) {
	if (((cmd[0] >> 8u) & 0xffu) != Pm4::IT_RELEASE_MEM) {
		return GRAPHICS5_ERROR_INVALID_PACKET;
	}
	cmd[1] = (cmd[1] & ~0xf3fu) | (type & 0x3fu) | ((type >= 0x2fu ? 6u : 5u) << 8u);
	return OK;
}

int KYTY_SYSV_ABI AgcWaitRegMemPatchCompareFunction(uint32_t* cmd, uint8_t compare_function) {
	auto* wait = get_agc_wait_packet(cmd);
	if (wait == nullptr) {
		return GRAPHICS5_ERROR_INVALID_PACKET;
	}
	wait[1] = (wait[1] & ~0x7u) | (compare_function & 0x7u);
	return OK;
}

int KYTY_SYSV_ABI AgcWaitRegMemPatchMask(uint32_t* cmd, uint32_t mask) {
	auto* wait = get_agc_wait_packet(cmd);
	if (wait == nullptr) {
		return GRAPHICS5_ERROR_INVALID_PACKET;
	}
	wait[((wait[0] >> 8u) & 0xffu) == Pm4::IT_WAIT_REG_MEM ? 5u : 6u] = mask;
	return OK;
}

// The rest of a WRITE_DATA's fields, as AgcDcbWriteData packs them.
int KYTY_SYSV_ABI AgcWriteDataPatchCachePolicy(uint32_t* cmd, uint8_t cache_policy) {
	if (((cmd[0] >> 8u) & 0xffu) != Pm4::IT_WRITE_DATA) {
		return GRAPHICS5_ERROR_INVALID_PACKET;
	}
	cmd[1] = (cmd[1] & 0xf9ffffffu) | ((static_cast<uint32_t>(cache_policy) & 0x3u) << 25u);
	return OK;
}

int KYTY_SYSV_ABI AgcWriteDataPatchDst(uint32_t* cmd, uint8_t dst) {
	if (((cmd[0] >> 8u) & 0xffu) != Pm4::IT_WRITE_DATA) {
		return GRAPHICS5_ERROR_INVALID_PACKET;
	}
	const uint32_t value = dst;
	cmd[1] = (cmd[1] & 0x3ffff0ffu) | (((value << 30u) | (value << 7u)) & 0x40000f00u);
	return OK;
}

int KYTY_SYSV_ABI AgcWriteDataPatchDstSel(uint32_t* cmd, uint8_t dst_sel) {
	if (((cmd[0] >> 8u) & 0xffu) != Pm4::IT_WRITE_DATA) {
		return GRAPHICS5_ERROR_INVALID_PACKET;
	}
	cmd[1] = (cmd[1] & 0xfffff0ffu) | ((static_cast<uint32_t>(dst_sel) & 0xfu) << 8u);
	return OK;
}

int KYTY_SYSV_ABI AgcWriteDataPatchAddress(uint32_t* cmd, uint64_t address) {
	if (((cmd[0] >> 8u) & 0xffu) != Pm4::IT_WRITE_DATA) {
		return GRAPHICS5_ERROR_INVALID_PACKET;
	}
	cmd[2] = static_cast<uint32_t>(address);
	cmd[3] = static_cast<uint32_t>(address >> 32u);
	return OK;
}

int KYTY_SYSV_ABI AgcGetDataPacketPayloadStart(const uint32_t** payload, const uint32_t* cmd, uint32_t has_offset) {
	*payload = cmd + (has_offset != 0 ? 2 : 1);
	return OK;
}

uint32_t KYTY_SYSV_ABI AgcDcbDrawIndirectMultiGetSize() {
	return (2u * AGC_INTERNAL_DATA_PACKET_SIZE_DW + 10u) * 4u;
}

uint32_t KYTY_SYSV_ABI AgcDcbGetLodStatsGetSize() {
	return 5u * 4u;
}

uint32_t KYTY_SYSV_ABI AgcDcbSetPredicationDisableGetSize() {
	return 4u * 4u;
}

uint64_t KYTY_SYSV_ABI AgcDcbBeginOcclusionQueryGetSize(uint32_t type) {
	return type == 1 ? 0x120u : (type == 0 ? 0x10u : 0u);
}

uint32_t KYTY_SYSV_ABI AgcDcbEndOcclusionQueryGetSize() {
	return 4u * 4u;
}

// The semaphore memory a title gives the library once: 16 KiB aligned, at most 1 GiB, cleared;
// GetSemaphoreLabel hands out its 32-byte slots.
static std::mutex g_semaphore_memory_mutex;
static uint64_t   g_semaphore_memory      = 0;
static uint64_t   g_semaphore_memory_size = 0;

int KYTY_SYSV_ABI AgcSetSemaphoreMemory(void* address, uint64_t size) {
	PRINT_NAME();

	const auto addr = reinterpret_cast<uint64_t>(address);
	std::lock_guard lock(g_semaphore_memory_mutex);
	if (g_semaphore_memory_size != 0) {
		return static_cast<int>(0x8a6c0048u);
	}
	if ((size & 0x3fffu) != 0 || (addr & 0x3fffu) != 0) {
		return static_cast<int>(0x8a6c0002u);
	}
	if (size > 0x40000000u) {
		return static_cast<int>(0x8a6c000bu);
	}
	g_semaphore_memory      = addr;
	g_semaphore_memory_size = size;
	std::memset(address, 0, size);
	return OK;
}

int KYTY_SYSV_ABI AgcGetSemaphoreLabel(uint32_t index, void** label) {
	PRINT_NAME();

	std::lock_guard lock(g_semaphore_memory_mutex);
	if (g_semaphore_memory_size == 0) {
		return static_cast<int>(0x8a6c0049u);
	}
	const uint64_t offset = static_cast<uint64_t>(index) << 5u;
	if (offset + 0x20u > g_semaphore_memory_size) {
		return static_cast<int>(0x8a6c000bu);
	}
	*label = reinterpret_cast<void*>(g_semaphore_memory + offset);
	return OK;
}

namespace AgcDiff {

thread_local sigjmp_buf* t_reference_jmp = nullptr;
thread_local uint64_t    t_fault_pc      = 0;
thread_local uint64_t    t_fault_addr    = 0;

namespace {

struct Export {
	const char*           nid  = nullptr;
	const char*           name = nullptr;
	std::atomic<void*>    ref {nullptr};
	std::atomic<uint64_t> calls {0};
	std::atomic<uint64_t> faults {0};
	std::atomic<uint64_t> markers {0};
	std::atomic<uint64_t> mismatches {0};
	std::atomic<uint64_t> skipped {0};
	std::atomic<uint64_t> stubbed {0};
	std::atomic<uint32_t> logged {0};
};

std::vector<std::unique_ptr<Export>>&           Exports() {
	static std::vector<std::unique_ptr<Export>> v;
	return v;
}
std::unordered_map<const void*, Export*>&       ByKey() {
	static std::unordered_map<const void*, Export*> m;
	return m;
}
constexpr uint32_t kUnwritten = 0xa5a5a5a5u; // reference dwords still holding it were not written
std::once_flag     g_load_once;
bool               g_loaded = false;
std::mutex       g_log_mutex;
std::FILE*       g_out = stderr; // KYTY_AGC_DIFF_FILE, default agc-diff.log in the working directory

void Emit(const std::string& text) {
	std::lock_guard lock(g_log_mutex);
	std::fwrite(text.data(), 1, text.size(), g_out);
	std::fflush(g_out);
}

uint32_t LogLimit() {
	static const uint32_t limit = [] {
		const char* v = std::getenv("KYTY_AGC_DIFF_LOG");
		return v != nullptr ? static_cast<uint32_t>(std::strtoul(v, nullptr, 0)) : 4u;
	}();
	return limit;
}

void Summary() {
	if (!g_loaded) {
		return;
	}
	std::lock_guard lock(g_log_mutex);
	std::fprintf(g_out, "agc diff: summary (export, calls, mismatches, Kyty markers, skipped, reference hit a stub, faults)\n");
	for (const auto& e: Exports()) {
		if (e->calls.load() == 0) {
			continue;
		}
		std::fprintf(g_out, "agc diff:   %-48s %s calls %llu mismatches %llu markers %llu skipped %llu stubbed %llu faults %llu\n",
		             e->name, e->nid, static_cast<unsigned long long>(e->calls.load()),
		             static_cast<unsigned long long>(e->mismatches.load()), static_cast<unsigned long long>(e->markers.load()),
		             static_cast<unsigned long long>(e->skipped.load()), static_cast<unsigned long long>(e->stubbed.load()),
		             static_cast<unsigned long long>(e->faults.load()));
	}
}

void Load() {
	const char* path = std::getenv("KYTY_AGC_REFERENCE");
	if (path == nullptr || path[0] == '\0') {
		return;
	}
	// KYTY_AGC_REFERENCE: comma-separated ELFs, e.g. the real libSceAgcDriver and libSceAgc.
	std::vector<std::filesystem::path> paths;
	for (const char* p = path; *p != '\0';) {
		const char* comma = std::strchr(p, ',');
		paths.emplace_back(comma != nullptr ? std::string(p, comma) : std::string(p));
		p = comma != nullptr ? comma + 1 : p + std::strlen(p);
	}
	auto*          rt       = Common::Singleton<Loader::RuntimeLinker>::Instance();
	const auto     programs = rt->LoadReferencePrograms(paths);
	// module_start sets up what the libraries' own allocators and state hand out (libSceAgc's
	// AgcInit allocates from an arena module_start places). In load order: the driver first.
	const char* init_env = std::getenv("KYTY_AGC_REFERENCE_INIT");
	for (auto* program: programs) {
		// Only with KYTY_AGC_REFERENCE_INIT=1 (see InitState); never the driver's, which opens its device.
		if (init_env == nullptr || init_env[0] != '1' || program->file_name.string().find("Driver") != std::string::npos) {
			continue;
		}
		sigjmp_buf jb;
		int        result = 0;
		if (sigsetjmp(jb, 1) == 0) {
			t_reference_jmp = &jb;
			Loader::g_reference_fault_hook = [](uint64_t pc, uint64_t addr) {
				if (t_reference_jmp != nullptr) {
					t_fault_pc   = pc;
					t_fault_addr = addr;
					siglongjmp(*t_reference_jmp, 1);
				}
			};
			result = rt->StartModule(program, 0, nullptr, nullptr);
			t_reference_jmp = nullptr;
			std::fprintf(stderr, "agc diff: module_start of %s returned %d\n", program->file_name.string().c_str(), result);
		} else {
			t_reference_jmp = nullptr;
			std::fprintf(stderr, "agc diff: module_start of %s faulted at pc %#llx (address %#llx)\n",
			             program->file_name.string().c_str(), static_cast<unsigned long long>(t_fault_pc),
			             static_cast<unsigned long long>(t_fault_addr));
		}
	}
	uint32_t       found    = 0;
	for (auto& e: Exports()) {
		// AgcSuspendPoint suspends the title's submission through the driver.
		if (std::strstr(e->name, "AgcSuspendPoint") != nullptr) {
			continue;
		}
		for (auto* program: programs) {
			if (const uint64_t addr = Loader::RuntimeLinker::FindExportByNid(program, e->nid); addr != 0) {
				e->ref = reinterpret_cast<void*>(addr);
				break;
			}
		}
		found += e->ref.load() != nullptr ? 1u : 0u;
	}
	const char* out = std::getenv("KYTY_AGC_DIFF_FILE");
	if (std::FILE* f = std::fopen(out != nullptr ? out : "agc-diff.log", "w"); f != nullptr) {
		std::setvbuf(f, nullptr, _IOLBF, 0); // the emulator may stop before a buffer flush
		g_out = f;
	}
	g_loaded = true;
	Loader::g_reference_fault_hook = [](uint64_t pc, uint64_t addr) {
		if (t_reference_jmp != nullptr) {
			t_fault_pc   = pc;
			t_fault_addr = addr;
			siglongjmp(*t_reference_jmp, 1);
		}
	};
	std::atexit(Summary);
	std::at_quick_exit(Summary);
	std::fprintf(stderr, "agc diff: reference %s loaded, %u of %zu wrapped exports found in it; report in %s\n", path, found,
	             Exports().size(), out != nullptr ? out : "agc-diff.log");
	std::fprintf(g_out, "agc diff: reference %s loaded, %u of %zu wrapped exports found in it\n", path, found, Exports().size());
	for (auto& e: Exports()) {
		if (e->ref.load() == nullptr) {
			std::fprintf(g_out, "agc diff:   not in the reference: %s %s\n", e->name, e->nid);
		}
	}
}

Export* Find(const void* key) {
	std::call_once(g_load_once, Load);
	auto it = ByKey().find(key);
	return it != ByKey().end() ? it->second : nullptr;
}

// A dword pair or dword that differs exactly by where the two buffers live is the same address.
bool SameRelocated(const uint32_t* h, const uint32_t* r, size_t n, size_t i, const int64_t* deltas, size_t num_deltas) {
	for (size_t k = 0; k < num_deltas; k++) {
		const auto d = static_cast<uint64_t>(deltas[k]);
		for (size_t lo = (i > 0 ? i - 1 : i); lo <= i && lo + 1 < n; lo++) {
			const uint64_t hv = h[lo] | (static_cast<uint64_t>(h[lo + 1]) << 32u);
			const uint64_t rv = r[lo] | (static_cast<uint64_t>(r[lo + 1]) << 32u);
			if (hv - rv == d) {
				return true;
			}
		}
		if (h[i] - r[i] == static_cast<uint32_t>(d)) {
			return true;
		}
	}
	return false;
}

std::string Dump(const char* what, const uint32_t* p, size_t n) {
	std::string text = fmt::format("agc diff:     {} ({} dw):", what, n);
	for (size_t i = 0; i < n && i < 40; i++) {
		text += fmt::format(" {:08x}", p[i]);
	}
	text += n > 40 ? " ...\n" : "\n";
	return text;
}

// Compares one region; returns the first differing index or SIZE_MAX.
// What HLE writes differently in a compute buffer on purpose: a tag packet's NOP stand-in of the same size and body, and
// a dispatch initiator without bit 13 (nativeSafeForms.h).
bool ComputeBufferForm(const uint32_t* h, const uint32_t* r, size_t n, size_t i) {
	namespace SF      = NativeGpu::SafeForms;
	const uint32_t op = (r[i] >> 8u) & 0xffu;
	if ((r[i] >> 30u) == 3u && (op == 0x79u || op == 0x37u) && h[i] == SF::TagStandInHeader(r[i]) && i + 1 < n && h[i + 1] == r[i + 1] &&
	    (r[i + 1] == SF::kTagRegister || r[i + 1] == SF::kTagPayloadControl)) {
		return true;
	}
	if ((r[i] & SF::kDispatchTunnel) != 0 && h[i] == SF::ComputeInitiator(r[i])) {
		return (i >= 4 && h[i - 4] == 0xc0031500u) || (i >= 3 && h[i - 3] == 0xc0021600u);
	}
	return false;
}

size_t Compare(const uint32_t* h, size_t hn, const uint32_t* r, size_t rn, const int64_t* deltas, size_t num_deltas) {
	const size_t n = std::min(hn, rn);
	for (size_t i = 0; i < n; i++) {
		if (h[i] != r[i] && r[i] != kUnwritten && !SameRelocated(h, r, n, i, deltas, num_deltas) && !ComputeBufferForm(h, r, n, i)) {
			return i;
		}
	}
	return hn == rn ? SIZE_MAX : n;
}

// Counts the mismatch; returns the report head, empty once the export has logged enough.
std::string Report(Export* e, const char* what, uint64_t stubs0, const std::string& detail) {
	// A reference that went through a stubbed import produced what the stub let it; that is
	// counted as stubbed, not as a mismatch.
	if (StubCalls() != stubs0) {
		return {};
	}
	e->mismatches++;
	if (e->logged.fetch_add(1) >= LogLimit()) {
		return {};
	}
	return fmt::format("agc diff: MISMATCH {} {} ({}): {}", e->name, e->nid, what, detail);
}

bool KYTY_SYSV_ABI ShadowGrow(CommandBuffer* /*buf*/, uint32_t /*size_dw*/, void* /*user_data*/) {
	return false;
}

constexpr size_t kShadowDw = size_t {1} << 20u;

struct alignas(16) Shadow {
	uint8_t               cb[256];
	std::vector<uint32_t> mem;
	uint32_t              patch[64];
	uint32_t              patch_pre[64];
};
thread_local Shadow t_shadow;

} // namespace

bool Requested() {
	static const bool on = [] {
		const char* p = std::getenv("KYTY_AGC_REFERENCE");
		return p != nullptr && p[0] != '\0';
	}();
	return on;
}

void Register(const void* key, const char* nid, const char* name) {
	auto e  = std::make_unique<Export>();
	e->nid  = nid;
	e->name = name;
	ByKey()[key] = e.get();
	Exports().push_back(std::move(e));
}

void* Reference(const void* key) {
	Export* e = Find(key);
	return e != nullptr ? e->ref.load() : nullptr;
}

void Faulted(const void* key) {
	Export* e = Find(key);
	if (e == nullptr) {
		return;
	}
	e->faults++;
	e->ref = nullptr;
	Emit(fmt::format("agc diff: the reference {} {} faulted at pc {:#x} (address {:#x}); not called again\n", e->name, e->nid,
	                 t_fault_pc, t_fault_addr));
}

uint32_t* InitState(const void* key) {
	static std::atomic<bool> done {false};
	// KYTY_AGC_REFERENCE_INIT=1: also run the reference's AgcInit (needed for its shader and context
	// state exports; it hung the GPU once while the reference patched the title's shader code).
	static const bool init = [] {
		const char* v = std::getenv("KYTY_AGC_REFERENCE_INIT");
		return v != nullptr && v[0] == '1';
	}();
	Export* e = Find(key);
	if (!init || e == nullptr || std::strcmp(e->name, "Gen5::AgcInit") != 0 || done.exchange(true)) {
		return nullptr;
	}
	static std::vector<uint32_t> state(16384, 0u);
	return state.data();
}

uint64_t StubCalls() {
	return Loader::UnresolvedImportStubCalls();
}

CommandBuffer* CbBegin(CbCall* c, const void* hle, CommandBuffer* buf) {
	Export* e = Find(hle);
	if (e == nullptr || buf == nullptr || buf->cursor_down < buf->cursor_up) {
		return nullptr;
	}
	e->calls++;
	auto& sh = t_shadow;
	if (sh.mem.size() != kShadowDw) {
		sh.mem.resize(kShadowDw);
	}
	const auto avail = static_cast<size_t>(buf->cursor_down - buf->cursor_up);
	const auto size  = std::min(avail, kShadowDw);
	std::memcpy(sh.cb, buf, sizeof(sh.cb));
	auto* s        = reinterpret_cast<CommandBuffer*>(sh.cb);
	s->bottom      = sh.mem.data();
	s->top         = sh.mem.data() + size;
	s->cursor_up   = sh.mem.data();
	s->cursor_down = sh.mem.data() + size;
	s->callback    = ShadowGrow;
	s->user_data   = nullptr;
	c->hle         = hle;
	c->buf         = buf;
	c->shadow      = s;
	c->up0         = buf->cursor_up;
	c->down0       = buf->cursor_down;
	c->bottom0     = buf->bottom;
	c->stubs0      = StubCalls();
	return s;
}

void CbBeforeReference(CbCall* c) {
	auto*        s      = c->shadow;
	auto*        b      = c->buf;
	const size_t margin = 64;
	if (b->cursor_up >= c->up0 && b->cursor_up <= c->down0) {
		const size_t n = std::min(static_cast<size_t>(b->cursor_up - c->up0) + margin, static_cast<size_t>(s->top - s->bottom));
		std::fill_n(s->bottom, n, kUnwritten);
	}
	if (b->cursor_down >= c->up0 && b->cursor_down <= c->down0) {
		const size_t n = std::min(static_cast<size_t>(c->down0 - b->cursor_down) + margin, static_cast<size_t>(s->top - s->bottom));
		std::fill_n(s->top - n, n, kUnwritten);
	}
}

void CbEnd(CbCall* c, bool has_ret, bool ret_is_ptr, uint64_t hle_ret, uint64_t ref_ret) {
	Export* e = Find(c->hle);
	auto*   b = c->buf;
	auto*   s = c->shadow;
	if (StubCalls() != c->stubs0) {
		e->stubbed++;
	}
	if (b->bottom != c->bottom0 || b->cursor_up < c->up0 || b->cursor_down > c->down0 || s->cursor_up < s->bottom ||
	    s->cursor_down > s->top) {
		e->skipped++; // the title's buffer grew (or the reference ran out of room): nothing to line up
		return;
	}
	const uint32_t* h_up   = c->up0;
	const size_t    h_upn  = static_cast<size_t>(b->cursor_up - c->up0);
	const uint32_t* r_up   = s->bottom;
	const size_t    r_upn  = static_cast<size_t>(s->cursor_up - s->bottom);
	const uint32_t* h_dn   = b->cursor_down;
	const size_t    h_dnn  = static_cast<size_t>(c->down0 - b->cursor_down);
	const uint32_t* r_dn   = s->cursor_down;
	const size_t    r_dnn  = static_cast<size_t>(s->top - s->cursor_down);
	const int64_t   deltas[] = {(reinterpret_cast<intptr_t>(c->up0) - reinterpret_cast<intptr_t>(s->bottom)),
	                            (reinterpret_cast<intptr_t>(c->down0) - reinterpret_cast<intptr_t>(s->top))};
	if (const size_t i = Compare(h_up, h_upn, r_up, r_upn, deltas, 2); i != SIZE_MAX) {
		// Kyty's command processor markers (a NOP carrying a Kyty packet type) stand in for real
		// packets on purpose; counted apart, logged once.
		auto opcode = [](uint32_t h) { return (h >> 30u) == 3u ? (h >> 8u) & 0xffu : 0x100u; };
		if (i < h_upn && i < r_upn && opcode(h_up[i]) == 0x10u && opcode(r_up[i]) != 0x10u) {
			if (e->markers.fetch_add(1) == 0) {
				Emit(fmt::format("agc diff: marker {} {}: Kyty NOP {:08x} {:08x} where the reference has {:08x}\n", e->name, e->nid,
				                 h_up[i], i + 1 < h_upn ? h_up[i + 1] : 0u, r_up[i]) +
				     Dump("hle", h_up, h_upn) + Dump("ref", r_up, r_upn));
			}
			return;
		}
		if (auto text = Report(e, "command buffer", c->stubs0,
		                       fmt::format("{} dwords vs reference {}, first difference at dword {}\n", h_upn, r_upn, i));
		    !text.empty()) {
			Emit(text + Dump("hle", h_up, h_upn) + Dump("ref", r_up, r_upn));
		}
		return;
	}
	if (const size_t i = Compare(h_dn, h_dnn, r_dn, r_dnn, deltas, 2); i != SIZE_MAX) {
		if (auto text = Report(e, "command buffer tail", c->stubs0,
		                       fmt::format("{} dwords vs reference {}, first difference at dword {}\n", h_dnn, r_dnn, i));
		    !text.empty()) {
			Emit(text + Dump("hle", h_dn, h_dnn) + Dump("ref", r_dn, r_dnn));
		}
		return;
	}
	if (has_ret) {
		uint64_t h = hle_ret;
		uint64_t r = ref_ret;
		if (ret_is_ptr) {
			// A pointer into the buffer: compare where it points.
			const auto hp = reinterpret_cast<const uint32_t*>(hle_ret);
			const auto rp = reinterpret_cast<const uint32_t*>(ref_ret);
			h = hp >= c->up0 && hp <= c->down0 ? static_cast<uint64_t>(hp - c->up0) : hle_ret;
			r = rp >= s->bottom && rp <= s->top ? static_cast<uint64_t>(rp - s->bottom) : ref_ret;
		}
		if (h != r) {
			Emit(Report(e, "return value", c->stubs0, fmt::format("hle {:#x}, reference {:#x}\n", h, r)));
		}
	}
}

uint32_t* PatchBegin(PatchCall* c, const void* hle, uint32_t* cmd) {
	Export* e = Find(hle);
	// Only packet patchers: other exports with a dword pointer first (AgcInit's state) have effects
	// beyond the dwords, such as allocating memory and submitting.
	if (e == nullptr || cmd == nullptr || std::strstr(e->name, "Patch") == nullptr) {
		return nullptr;
	}
	e->calls++;
	auto& sh = t_shadow;
	std::memcpy(sh.patch, cmd, sizeof(sh.patch));
	std::memcpy(sh.patch_pre, cmd, sizeof(sh.patch_pre));
	c->hle    = hle;
	c->cmd    = cmd;
	c->stubs0 = StubCalls();
	return sh.patch;
}

void PatchEnd(PatchCall* c, bool has_ret, uint64_t hle_ret, uint64_t ref_ret) {
	Export* e  = Find(c->hle);
	auto&   sh = t_shadow;
	if (StubCalls() != c->stubs0) {
		e->stubbed++;
	}
	const int64_t delta[] = {reinterpret_cast<intptr_t>(c->cmd) - reinterpret_cast<intptr_t>(sh.patch)};
	const size_t  n       = sizeof(sh.patch) / sizeof(sh.patch[0]);
	// A compute buffer's tag as its NOP stand-in: HLE patches the packet behind it, libSceAgc refuses the NOP.
	const bool stand_in = NativeGpu::SafeForms::TagStandIn(sh.patch_pre[0], sh.patch_pre + 1, n - 1);
	if (const size_t i = Compare(c->cmd, n, sh.patch, n, delta, 1); i != SIZE_MAX) {
		// A Kyty marker NOP in place of the packet the reference expects to patch.
		if ((sh.patch_pre[0] >> 30u) == 3u && ((sh.patch_pre[0] >> 8u) & 0xffu) == 0x10u) {
			if (e->markers.fetch_add(1) == 0) {
				Emit(fmt::format("agc diff: marker {} {}: patches {} {:08x} {:08x}\n", e->name, e->nid,
				                 stand_in ? "a tag's stand-in NOP" : "a Kyty NOP", sh.patch_pre[0], sh.patch_pre[1]) +
				     Dump("before", sh.patch_pre, 16) + Dump("hle", c->cmd, 16) + Dump("ref", sh.patch, 16));
			}
			return;
		}
		if (auto text = Report(e, "patched packet", c->stubs0, fmt::format("first difference at dword {}\n", i)); !text.empty()) {
			Emit(text + Dump("before", sh.patch_pre, 16) + Dump("hle", c->cmd, 16) + Dump("ref", sh.patch, 16));
		}
		return;
	}
	if (has_ret && hle_ret != ref_ret && !stand_in) {
		Emit(Report(e, "return value", c->stubs0, fmt::format("hle {:#x}, reference {:#x}\n", hle_ret, ref_ret)));
	}
}

namespace {
constexpr int kRegsCompared = 64;  // entries compared per array
constexpr int kRegsCopy     = 512; // room for a reference that writes more (detected by a sentinel)
struct RegsShadow {
	ShaderRegister regs[4][kRegsCopy];
};
thread_local RegsShadow t_regs;
} // namespace

ShaderRegister* RegsCopy(RegsCall* c, ShaderRegister* regs) {
	if (regs == nullptr) {
		return nullptr;
	}
	if (c->num >= 4) {
		c->ok = false;
		return regs;
	}
	auto* copy = t_regs.regs[c->num];
	std::memcpy(copy, regs, sizeof(ShaderRegister) * kRegsCompared);
	for (int i = kRegsCompared; i < kRegsCopy; i++) {
		copy[i] = {kUnwritten, kUnwritten};
	}
	c->title[c->num] = regs;
	c->copy[c->num]  = copy;
	c->num++;
	return copy;
}

void RegsEnd(RegsCall* c, bool has_ret, uint64_t hle_ret, uint64_t ref_ret) {
	Export* e = Find(c->hle);
	if (e == nullptr) {
		return;
	}
	e->calls++;
	if (StubCalls() != c->stubs0) {
		e->stubbed++;
	}
	for (int k = 0; k < c->num; k++) {
		const auto* h = reinterpret_cast<const uint32_t*>(c->title[k]);
		const auto* r = reinterpret_cast<const uint32_t*>(c->copy[k]);
		// Titles pass arrays from one structure (AgcCreatePrimState: cx_regs a few entries after
		// uc_regs); each private copy stands alone, so an array is compared up to the next one.
		int entries = kRegsCompared;
		for (int j = 0; j < c->num; j++) {
			if (c->title[j] > c->title[k] && c->title[j] - c->title[k] < entries) {
				entries = static_cast<int>(c->title[j] - c->title[k]);
			}
		}
		for (int i = 0; i < entries * 2; i++) {
			// Without its AgcInit the reference names some registers by a token (0x10000000 | index)
			// instead of their offset; only the value is compared for those.
			if (i % 2 == 0 && h[i] != r[i] && (r[i] & 0xf0000000u) == 0x10000000u) {
				e->markers++;
				continue;
			}
			if (h[i] != r[i]) {
				if (auto text = Report(e, "register array", c->stubs0,
				                       fmt::format("array {} entry {} ({}): hle {{{:#x}, {:#x}}}, reference {{{:#x}, {:#x}}}\n", k,
				                                   i / 2, i % 2 == 0 ? "offset" : "value", h[i & ~1], h[i | 1], r[i & ~1], r[i | 1]));
				    !text.empty()) {
					Emit(text + Dump("hle", h, 32) + Dump("ref", r, 32));
				}
				return;
			}
		}
		if (c->copy[k][kRegsCompared].offset != kUnwritten) {
			Emit(Report(e, "register array", c->stubs0,
			            fmt::format("array {}: the reference wrote past entry {}\n", k, kRegsCompared)));
			return;
		}
	}
	if (has_ret && hle_ret != ref_ret) {
		Emit(Report(e, "return value", c->stubs0, fmt::format("hle {:#x}, reference {:#x}\n", hle_ret, ref_ret)));
	}
}

namespace {
constexpr size_t kBlobMax = size_t {1} << 20u;

// Shader blocks have to be where a title's are: libSceAgc refuses addresses outside the guest's
// (GPU) address space (0x8a6c002f). Two guest buffers per thread, from guest direct memory.
uint8_t* GuestBlobBuffer(int index) {
	static std::mutex          mutex;
	static thread_local uint8_t* buffers[2] {};
	if (buffers[index] == nullptr) {
		std::lock_guard lock(mutex);
		int64_t         phys = 0;
		void*           va   = nullptr;
		if (LibKernel::Memory::KernelAllocateMainDirectMemory(kBlobMax, 0x10000u, 0, &phys) != OK ||
		    LibKernel::Memory::KernelMapDirectMemory(&va, kBlobMax, 0x33, 0, phys, 0x10000u) != OK) {
			return nullptr;
		}
		buffers[index] = static_cast<uint8_t*>(va);
	}
	return buffers[index];
}

void* BlobCopy(BlobCall* c, const void* title, size_t size) {
	if (title == nullptr || size == 0 || size > kBlobMax || c->num >= 2) {
		return nullptr;
	}
	uint8_t* mem = GuestBlobBuffer(c->num);
	if (mem == nullptr) {
		return nullptr;
	}
	std::memcpy(mem, title, size);
	c->title[c->num] = title;
	c->copy[c->num]  = mem;
	c->size[c->num]  = size;
	c->num++;
	return mem;
}
} // namespace

void* ShaderBegin(BlobCall* c, const void* hle, void* header, const volatile void* code, const volatile void** code_copy) {
	Export* e = Find(hle);
	if (e == nullptr || header == nullptr || code == nullptr) {
		return nullptr;
	}
	c->hle    = hle;
	c->stubs0 = StubCalls();
	// The header block: the Shader struct, then what its self-relative pointers lead to.
	const auto* h    = static_cast<const Shader*>(header);
	const auto  size = std::max<size_t>(h->header_size, sizeof(Shader));
	void*       copy = BlobCopy(c, header, size);
	// The code with its trailer (the reference reads a "barefoot" footer before the end).
	*code_copy = BlobCopy(c, const_cast<const void*>(code), h->shader_size);
	return copy;
}

bool FuseBegin(BlobCall* c, const void* hle, Shader* fused, const Shader* front, const Shader* back, void* scratch,
               Shader** fused_copy, void** scratch_copy) {
	Export* e = Find(hle);
	if (e == nullptr || fused == nullptr || front == nullptr || back == nullptr) {
		return false;
	}
	SizeAlign need {};
	if (AgcGetFusedShaderSize(&need, front, back) != OK) {
		return false;
	}
	c->hle        = hle;
	c->stubs0     = StubCalls();
	*fused_copy   = static_cast<Shader*>(BlobCopy(c, fused, sizeof(Shader)));
	*scratch_copy = scratch != nullptr ? BlobCopy(c, scratch, need.m_size) : nullptr;
	return *fused_copy != nullptr && (scratch == nullptr || *scratch_copy != nullptr);
}

void BlobEnd(BlobCall* c, uint64_t hle_ret, uint64_t ref_ret, const void* hle_out, const void* ref_out) {
	Export* e = Find(c->hle);
	if (e == nullptr) {
		return;
	}
	e->calls++;
	if (StubCalls() != c->stubs0) {
		e->stubbed++;
	}
	// The reference refuses shaders until its own AgcInit has run completely (0x8a6c002f, and
	// 0x8a6c0005 when it ran on the stubbed environment); nothing to compare then.
	if (hle_ret == 0 && (static_cast<uint32_t>(ref_ret) >> 16u) == 0x8a6cu) {
		if (e->skipped.fetch_add(1) == 0) {
			Emit(fmt::format("agc diff: the reference {} {} refuses ({:#x}); not compared\n", e->name, e->nid,
			                 static_cast<uint32_t>(ref_ret)));
		}
		return;
	}
	int64_t deltas[4] = {};
	for (int k = 0; k < c->num; k++) {
		deltas[k] = reinterpret_cast<intptr_t>(c->title[k]) - reinterpret_cast<intptr_t>(c->copy[k]);
		// SPI_SHADER_PGM_LO_* hold the code address >> 8.
		deltas[2 + k] = static_cast<int64_t>(reinterpret_cast<uintptr_t>(c->title[k]) >> 8u) -
		                static_cast<int64_t>(reinterpret_cast<uintptr_t>(c->copy[k]) >> 8u);
	}
	for (int k = 0; k < c->num; k++) {
		const auto*  h = static_cast<const uint32_t*>(c->title[k]);
		const auto*  r = static_cast<const uint32_t*>(c->copy[k]);
		const size_t n = c->size[k] / 4;
		if (const size_t i = Compare(h, n, r, n, deltas, 4); i != SIZE_MAX) {
			if (auto text = Report(e, k == 0 ? "shader block" : "second block (code or scratch)", c->stubs0,
			                       fmt::format("{} bytes, first difference at dword {} (returned hle {:#x} -> {}, reference {:#x} -> "
			                                   "{}; copy at {})\n",
			                                   c->size[k], i, hle_ret, hle_out, ref_ret, ref_out, c->copy[0]));
			    !text.empty()) {
				const size_t from = i >= 8 ? i - 8 : 0;
				Emit(text + Dump("hle", h + from, std::min<size_t>(24, n - from)) + Dump("ref", r + from, std::min<size_t>(24, n - from)));
			}
			return;
		}
	}
	if (hle_out != ref_out && !(c->num > 0 && reinterpret_cast<intptr_t>(hle_out) - reinterpret_cast<intptr_t>(ref_out) == deltas[0])) {
		Emit(Report(e, "returned shader", c->stubs0, fmt::format("hle {}, reference {}\n", hle_out, ref_out)));
		return;
	}
	if (hle_ret != ref_ret) {
		Emit(Report(e, "return value", c->stubs0, fmt::format("hle {:#x}, reference {:#x}\n", hle_ret, ref_ret)));
	}
}

void Value(const void* hle, uint64_t stubs0, uint64_t hle_ret, uint64_t ref_ret) {
	Export* e = Find(hle);
	if (e == nullptr) {
		return;
	}
	e->calls++;
	if (StubCalls() != stubs0) {
		e->stubbed++;
	}
	if (hle_ret != ref_ret) {
		Emit(Report(e, "return value", stubs0, fmt::format("hle {:#x}, reference {:#x}\n", hle_ret, ref_ret)));
	}
}

} // namespace AgcDiff

} // namespace Gen5

namespace Gen5Driver {

LIB_NAME("Graphics5Driver", "Graphics5Driver");

int Initialize() {
	std::scoped_lock lock {g_driver_dmem.mutex};
	if (g_driver_dmem.physical_offset >= 0) {
		return OK;
	}
	int64_t physical_offset = -1;
	auto result = LibKernel::Memory::KernelAllocateDirectMemory(
	    0, LibKernel::Memory::KernelGetDirectMemorySize(), DriverDmemSize, DriverDmemSize,
	    12, &physical_offset);
	if (result != OK) {
		return result;
	}
	void* address = reinterpret_cast<void*>(DriverDmemBase);
	result = LibKernel::Memory::KernelMapNamedDirectMemory(
	    &address, DriverDmemSize, 0x33, 0, physical_offset, DriverDmemSize, "SceAgcDriver");
	if (result != OK) {
		EXIT_IF(LibKernel::Memory::KernelCheckedReleaseDirectMemory(physical_offset, DriverDmemSize) != OK);
		return result;
	}
	EXIT_IF(reinterpret_cast<uint64_t>(address) != DriverDmemBase);
	std::memset(address, 0, DriverDmemSize);
	struct FunctionShaderBindings {
		uint64_t code;
		uint32_t user_data[2];
	};
	static_assert(sizeof(FunctionShaderBindings) == 16);
	// Ordered-count queue validator, including its return to the caller.
	static constexpr std::array<uint32_t, 16> validator {
	    0xbeeb03ff, 0x00000021, 0xb96a1818, 0xbf06106a,
	    0xbf800000, 0x8590807e, 0xb96a0a18, 0xbf066a80,
	    0xbf800000, 0x85ea807e, 0x88ea106a, 0xbf870003,
	    0xbefc03ff, 0x8a6ca000, 0xbf920009, 0xbefd210e,
	};
	const auto base = DriverDmemBase + AgcDmemOffset;
	const auto function_table = base + 0x60;
	const auto code_address = base + 0x100; // Shader code requires 256-byte alignment.
	std::array<FunctionShaderBindings, 8> functions {};
	functions[2].code = code_address;
	const std::array<uint32_t, 4> descriptor {
	    static_cast<uint32_t>(function_table),
	    static_cast<uint32_t>(function_table >> 32u) | 0x00100000u,
	    static_cast<uint32_t>(functions.size()), 0x5204u,
	};
	std::memcpy(reinterpret_cast<void*>(function_table), functions.data(), sizeof(functions));
	std::memcpy(reinterpret_cast<void*>(code_address), validator.data(), sizeof(validator));
	std::memcpy(reinterpret_cast<void*>(base), descriptor.data(), sizeof(descriptor));
	// The active-workload masks (WorkloadDmemOffset) start zeroed with the region.
	Gen5::workload_streams_init();
	g_driver_dmem.physical_offset = physical_offset;
	return OK;
}

static void ReleaseDmem() {
	std::scoped_lock lock {g_driver_dmem.mutex};
	if (g_driver_dmem.physical_offset >= 0) {
		EXIT_IF(LibKernel::Memory::KernelCheckedReleaseDirectMemory(
		            g_driver_dmem.physical_offset, DriverDmemSize) != OK);
		g_driver_dmem.physical_offset = -1;
	}
}

struct TessellationDriverState {
	uint64_t tf_ring_base      = 0;
	uint32_t tf_ring_size      = 0;
	uint64_t hs_offchip_value0 = 0;
	uint64_t hs_offchip_value1 = 0;
	uint64_t hs_offchip_value2 = 0;
};

static TessellationDriverState g_tessellation_driver_state {};

// KYTY_LOG_SUBMITS=1: each DCB submission, and the first ACB of each burst (a thread's ACBs more than
// 2 ms apart), go to stderr with the thread and their CLOCK_MONOTONIC time, the time base of
// KYTY_LONG_WAITS and the native flip trace, to line up what a submitting thread waited for.
static void LogSubmit(const char* what, uint32_t queue, uint32_t size_in_dwords) {
	static const bool on = [] {
		const char* v = std::getenv("KYTY_LOG_SUBMITS");
		return v != nullptr && v[0] == '1';
	}();
	if (!on) {
		return;
	}
	struct timespec ts {};
	clock_gettime(CLOCK_MONOTONIC, &ts);
	const double           now  = static_cast<double>(ts.tv_sec) + static_cast<double>(ts.tv_nsec) * 1e-9;
	thread_local double    last = 0.0;
	thread_local uint32_t  run  = 0;
	const bool             acb  = what[0] == 'a';
	if (acb && now - last < 0.002) {
		last = now;
		run++;
		return;
	}
	char name[32] = "?";
	pthread_getname_np(pthread_self(), name, sizeof(name));
	std::fprintf(stderr, "submit: %s %.4f thread %s queue %u dwords %u (%u before in the last burst)\n", what, now, name, queue,
	             size_in_dwords, acb ? run : 0u);
	last = now;
	run  = 1;
}

// `queue`: the guest graphics queue (0 when the call names none, kGuestAgrQueue for the AGR ring); the
// native path gives each one a gfx ring of its own while amdgpu has rings for them, as the PS5 does a
// title's main and AGR rings, else they share one.
static void submit_dcb(uint32_t* dcb, uint32_t size_in_dwords, uint32_t queue = 0) {
	GraphicsDbgDumpDcb("d", size_in_dwords, dcb);
	EXIT_IF(g_renderer == nullptr);
	Libs::Graphics::NativeGpu::ShadowNoteDcbSubmit();
	LogSubmit("dcb", queue, size_in_dwords);
	if (Libs::Graphics::NativeGpu::ShadowThreaded()) {
		// With native labels the continuation gets only what Kyty's command processor still runs. It
		// runs after the DCB's GPU work, when the title may already have requested the next flips: its
		// waits for a flip count only the requests made before this submission.
		const uint64_t flip_watermark = g_renderer->GetVideoOut().NextFlipRequestId();
		Libs::Graphics::NativeGpu::ShadowEnqueue(dcb, size_in_dwords, queue, [flip_watermark](std::span<const uint32_t> commands) {
			g_renderer->GetGpu().Submit(commands, flip_watermark);
		});
		return;
	}
	g_renderer->GetGpu().Submit(std::span {dcb, size_in_dwords});
}

int KYTY_SYSV_ABI AgcDriverSubmitDcb(const Packet* packet) {
	PRINT_NAME();

	EXIT_NOT_IMPLEMENTED(packet == nullptr);

	AgcTrace("\t addr   = 0x%016" PRIx64 "\n"
	         "\t dw_num = 0x%08" PRIx32 "\n"
	         "\t flags  = 0x%02" PRIx8 "\n",
	         reinterpret_cast<uint64_t>(packet->addr), packet->dw_num, packet->flags);

	submit_dcb(packet->addr, packet->dw_num);

	return OK;
}

int KYTY_SYSV_ABI AgcDriverSubmitMultiDcbs(uint32_t* const* dcb_gpu_addrs,
                                           const uint32_t* dcb_sizes_in_dwords, uint32_t count) {
	PRINT_NAME();

	AgcTrace("\t count = %" PRIu32 "\n", count);

	if (count == 0) {
		return static_cast<int>(0x8a6d0109u); // an empty submission, as libSceAgcDriver answers
	}
	if (dcb_gpu_addrs == nullptr || dcb_sizes_in_dwords == nullptr) {
		return LibKernel::KERNEL_ERROR_EINVAL;
	}

	for (uint32_t i = 0; i < count; i++) {
		auto*    dcb            = dcb_gpu_addrs[i];
		uint32_t size_in_dwords = dcb_sizes_in_dwords[i];

		AgcTrace("\t dcb[%" PRIu32 "]  = 0x%016" PRIx64 "\n"
		         "\t size[%" PRIu32 "] = 0x%08" PRIx32 "\n",
		         i, reinterpret_cast<uint64_t>(dcb), i, size_in_dwords);

		if (dcb != nullptr) {
			submit_dcb(dcb, size_in_dwords);
		}
	}

	return OK;
}

// sceAgcDriverAgrSubmitDcb and sceAgcDriverAgrSubmitMultiDcbs. The PS5 kernel runs these on the
// title's second graphics ring, the "AGR" ring: gfx pipe 0 queue 1, with registers of its own and a
// higher queue priority than the main ring. The native path runs them as a guest graphics queue of
// their own (kGuestAgrQueue) next to queue 0. The log notes the first call with its thread, then every
// call whose count is a power of two.
static void NoteAgrSubmit(const char* what, uint32_t dcbs, uint32_t dwords, uint32_t flags) {
	static std::atomic<uint64_t> calls {0};
	const uint64_t               n = calls.fetch_add(1, std::memory_order_relaxed) + 1;
	if ((n & (n - 1)) != 0) {
		return;
	}
	char name[32] = "?";
	pthread_getname_np(pthread_self(), name, sizeof(name));
	std::fprintf(stderr, "agc: AGR %s call %" PRIu64 " (thread %s): %u DCBs, %u dwords, flags 0x%02x\n", what, n, name, dcbs,
	             dwords, flags);
}

int KYTY_SYSV_ABI AgcDriverAgrSubmitDcb(const Packet* packet) {
	PRINT_NAME();

	EXIT_NOT_IMPLEMENTED(packet == nullptr);

	AgcTrace("\t addr   = 0x%016" PRIx64 "\n"
	     "\t dw_num = 0x%08" PRIx32 "\n"
	     "\t flags  = 0x%02" PRIx8 "\n",
	     reinterpret_cast<uint64_t>(packet->addr), packet->dw_num, packet->flags);

	NoteAgrSubmit("SubmitDcb", 1, packet->dw_num, packet->flags);
	submit_dcb(packet->addr, packet->dw_num, Libs::Graphics::NativeGpu::kGuestAgrQueue);

	return OK;
}

int KYTY_SYSV_ABI AgcDriverAgrSubmitMultiDcbs(uint32_t* const* dcb_gpu_addrs,
                                              const uint32_t* dcb_sizes_in_dwords, uint32_t count) {
	PRINT_NAME();

	AgcTrace("\t count = %" PRIu32 "\n", count);

	if (count == 0) {
		return static_cast<int>(0x8a6d0109u); // an empty submission, as libSceAgcDriver answers
	}
	if (dcb_gpu_addrs == nullptr || dcb_sizes_in_dwords == nullptr) {
		return LibKernel::KERNEL_ERROR_EINVAL;
	}

	uint32_t dwords = 0;
	for (uint32_t i = 0; i < count; i++) {
		dwords += dcb_sizes_in_dwords[i];
	}
	NoteAgrSubmit("SubmitMultiDcbs", count, dwords, 0);

	for (uint32_t i = 0; i < count; i++) {
		if (dcb_gpu_addrs[i] != nullptr) {
			submit_dcb(dcb_gpu_addrs[i], dcb_sizes_in_dwords[i], Libs::Graphics::NativeGpu::kGuestAgrQueue);
		}
	}

	return OK;
}

static void submit_acb(uint32_t queue, uint32_t* acb, uint32_t size_in_dwords) {
	if (acb == nullptr || size_in_dwords == 0) {
		return;
	}

	GraphicsDbgDumpDcb("a", size_in_dwords, acb);
	LogSubmit("acb", queue, size_in_dwords);

	EXIT_IF(g_renderer == nullptr);
	if (Libs::Graphics::NativeGpu::ShadowThreaded()) {
		// As a DCB's: its waits for a flip count only the requests made before this submission.
		const uint64_t flip_watermark = g_renderer->GetVideoOut().NextFlipRequestId();
		Libs::Graphics::NativeGpu::ShadowEnqueue(acb, size_in_dwords, queue, [queue, flip_watermark](std::span<const uint32_t> commands) {
			if (!commands.empty()) {
				g_renderer->GetGpu().SubmitCompute(queue, commands, flip_watermark);
			}
		});
		return;
	}
	g_renderer->GetGpu().SubmitCompute(queue, std::span {acb, size_in_dwords});
}

static uint32_t get_driver_queue(const void* queue_context) {
	uint32_t queue = 0;
	std::memcpy(&queue, static_cast<const uint8_t*>(queue_context) + 4, sizeof(queue));
	return queue;
}

static void submit_command_buffer(uint32_t queue, uint32_t* commands, uint32_t size_in_dwords) {
	if (commands == nullptr || size_in_dwords == 0) {
		return;
	}

	if (queue >= 0x20 && queue < 0x58) {
		submit_acb(queue, commands, size_in_dwords);
	} else {
		submit_dcb(commands, size_in_dwords, queue);
	}
}

int KYTY_SYSV_ABI AgcDriverSubmitCommandBuffer(void* queue_context, const Packet* packet) {
	PRINT_NAME();

	AgcTrace("\t queue_context = 0x%016" PRIx64 "\n"
	         "\t packet        = 0x%016" PRIx64 "\n",
	         reinterpret_cast<uint64_t>(queue_context), reinterpret_cast<uint64_t>(packet));

	if (queue_context == nullptr || packet == nullptr) {
		return LibKernel::KERNEL_ERROR_EINVAL;
	}

	const uint32_t queue = get_driver_queue(queue_context);
	AgcTrace("\t queue = 0x%08" PRIx32 "\n"
	         "\t addr  = 0x%016" PRIx64 "\n"
	         "\t size  = 0x%08" PRIx32 "\n"
	         "\t flags = 0x%02" PRIx8 "\n",
	         queue, reinterpret_cast<uint64_t>(packet->addr), packet->dw_num, packet->flags);

	submit_command_buffer(queue, packet->addr, packet->dw_num);
	return OK;
}

int KYTY_SYSV_ABI AgcDriverSubmitMultiCommandBuffers(void*            queue_context,
                                                     uint32_t* const* command_buffers,
                                                     const uint32_t*  sizes_in_dwords,
                                                     uint32_t         count) {
	PRINT_NAME();

	AgcTrace("\t queue_context = 0x%016" PRIx64 "\n"
	         "\t count         = %" PRIu32 "\n",
	         reinterpret_cast<uint64_t>(queue_context), count);

	if (count == 0) {
		return static_cast<int>(0x8a6d0109u); // an empty submission, as libSceAgcDriver answers
	}
	if (queue_context == nullptr || command_buffers == nullptr || sizes_in_dwords == nullptr) {
		return LibKernel::KERNEL_ERROR_EINVAL;
	}

	const uint32_t queue = get_driver_queue(queue_context);
	for (uint32_t i = 0; i < count; i++) {
		submit_command_buffer(queue, command_buffers[i], sizes_in_dwords[i]);
	}
	return OK;
}

int KYTY_SYSV_ABI AgcDriverSubmitAcb(uint32_t queue, const Packet* packet) {
	PRINT_NAME();

	AgcTrace("\t queue  = 0x%08" PRIx32 "\n"
	         "\t packet = 0x%016" PRIx64 "\n",
	         queue, reinterpret_cast<uint64_t>(packet));

	if (packet == nullptr) {
		return OK;
	}
	AgcTrace("\t acb   = 0x%016" PRIx64 "\n"
	         "\t size  = 0x%08" PRIx32 "\n"
	         "\t flags = 0x%02" PRIx8 "\n",
	         reinterpret_cast<uint64_t>(packet->addr), packet->dw_num, packet->flags);

	submit_acb(queue, packet->addr, packet->dw_num);
	return OK;
}

int KYTY_SYSV_ABI AgcDriverSubmitMultiAcbs(uint32_t queue, uint32_t* const* acbs,
                                           const uint32_t* sizes_in_dwords, uint32_t count) {
	PRINT_NAME();

	AgcTrace("\t queue = 0x%08" PRIx32 "\n"
	         "\t count = %" PRIu32 "\n",
	         queue, count);

	if (count == 0) {
		return static_cast<int>(0x8a6d0109u); // an empty submission, as libSceAgcDriver answers
	}
	if (acbs == nullptr || sizes_in_dwords == nullptr) {
		return LibKernel::KERNEL_ERROR_EINVAL;
	}

	for (uint32_t i = 0; i < count; i++) {
		submit_acb(queue, acbs[i], sizes_in_dwords[i]);
	}

	return OK;
}

int KYTY_SYSV_ABI AgcDriverAddEqEvent(LibKernel::EventQueue::KernelEqueue eq, int id, void* udata) {
	PRINT_NAME();

	if (eq == LibKernel::EventQueue::KERNEL_EQUEUE_INVALID) {
		return LibKernel::KERNEL_ERROR_EBADF;
	}

	return Sync::AddEqEvent(*g_renderer, eq, id, udata);
}

int KYTY_SYSV_ABI AgcDriverDeleteEqEvent(LibKernel::EventQueue::KernelEqueue eq, int id) {
	PRINT_NAME();

	if (eq == LibKernel::EventQueue::KERNEL_EQUEUE_INVALID) {
		return LibKernel::KERNEL_ERROR_EBADF;
	}

	return Sync::DeleteEqEvent(*g_renderer, eq, id);
}

// libSceAgcDriver reads the event's data: the type is the whole of it, the context id the bits from 16 up.
uint64_t KYTY_SYSV_ABI AgcDriverGetEqEventType(const LibKernel::EventQueue::KernelEvent* ev) {
	PRINT_NAME();
	return ev != nullptr ? static_cast<uint64_t>(ev->data) : 0;
}

uint64_t KYTY_SYSV_ABI AgcDriverGetEqContextId(const LibKernel::EventQueue::KernelEvent* ev) {
	PRINT_NAME();
	return ev != nullptr ? static_cast<uint64_t>(ev->data) >> 16u : 0;
}

int KYTY_SYSV_ABI AgcDriverSetTFRing(const volatile void* base, uint32_t size) {
	PRINT_NAME();

	g_tessellation_driver_state.tf_ring_base = reinterpret_cast<uint64_t>(base);
	g_tessellation_driver_state.tf_ring_size = size;
	Libs::Graphics::NativeGpu::ShadowSetTessellationRings(g_tessellation_driver_state.tf_ring_base, size,
	                                                      g_tessellation_driver_state.hs_offchip_value0,
	                                                      g_tessellation_driver_state.hs_offchip_value1);

	AgcTrace("\t base = 0x%016" PRIx64 "\n"
	         "\t size = 0x%08" PRIx32 "\n",
	         g_tessellation_driver_state.tf_ring_base, g_tessellation_driver_state.tf_ring_size);

	return OK;
}

int KYTY_SYSV_ABI AgcDriverSetHsOffchipParam(uint64_t value0, uint64_t value1, uint64_t value2) {
	PRINT_NAME();

	g_tessellation_driver_state.hs_offchip_value0 = value0;
	g_tessellation_driver_state.hs_offchip_value1 = value1;
	g_tessellation_driver_state.hs_offchip_value2 = value2;
	// value0 is the offchip granularity and value1 the buffering (a title sends 0, 0x1ff, 0x12).
	Libs::Graphics::NativeGpu::ShadowSetTessellationRings(g_tessellation_driver_state.tf_ring_base,
	                                                      g_tessellation_driver_state.tf_ring_size, value0, value1);

	AgcTrace("\t value0 = 0x%016" PRIx64 "\n"
	         "\t value1 = 0x%016" PRIx64 "\n"
	         "\t value2 = 0x%016" PRIx64 "\n",
	         value0, value1, value2);

	return OK;
}

bool KYTY_SYSV_ABI AgcDriverIsCaptureInProgress() {
	PRINT_NAME();

	return false;
}

int KYTY_SYSV_ABI AgcDriverRegisterDefaultOwner() {
	PRINT_NAME();

	return static_cast<int>(0x8a6c9018u);
}

// Um-jkyDy9rI (name unknown): the region the driver maps for libSceAgc at GPU VA 0xFE0040000. The
// real libSceAgc's module_start carves its allocator arena from it (and checks the address); the
// context start buffer's COPY_DATA works inside it. Only the real libSceAgc calls it (agc diff).
int KYTY_SYSV_ABI AgcDriverGetSharedArena(void** addr, uint32_t* size) {
	PRINT_NAME();

	static constexpr uint64_t kAddr  = 0xFE0040000ull;
	static constexpr uint32_t kSize  = 0x100000u;
	static void*              mapped = nullptr;
	if (mapped == nullptr) {
		int64_t phys = 0;
		void*   va   = reinterpret_cast<void*>(kAddr);
		// CPU and GPU read/write, MAP_FIXED.
		if (LibKernel::Memory::KernelAllocateMainDirectMemory(kSize, 0x10000u, 0, &phys) != OK ||
		    LibKernel::Memory::KernelMapDirectMemory(&va, kSize, 0x33, 0x10, phys, 0) != OK) {
			return -1;
		}
		mapped = va;
	}
	if (addr != nullptr) {
		*addr = mapped;
	}
	if (size != nullptr) {
		*size = kSize;
	}
	return OK;
}

} // namespace Gen5Driver

} // namespace Libs::Graphics
