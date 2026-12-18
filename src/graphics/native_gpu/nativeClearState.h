#ifndef EMULATOR_SRC_GRAPHICS_NATIVE_GPU_NATIVECLEARSTATE_H_
#define EMULATOR_SRC_GRAPHICS_NATIVE_GPU_NATIVECLEARSTATE_H_

#include <algorithm>
#include <cstdint>
#include <iterator>
#include <utility>

namespace Libs::Graphics::NativeGpu {

// amdgpu's clear state for gfx10 (clearstate_gfx10.h, gfx10_cs_data, MIT): the context registers a CLEAR_STATE resets,
// as [first, end) offsets from 0xa000, and the ones it sets to something other than 0. S holds these for every register
// nothing has written, so LOADs of them give what a CLEAR_STATE and the LOADs give (EmitShadowPreamble).
inline constexpr std::pair<uint32_t, uint32_t> kClearStateExtents[] = {{0x000u, 0x0d7u}, {0x0d8u, 0x1e8u}, {0x1f5u, 0x1f9u},
                                                                {0x1ffu, 0x29du}, {0x2a0u, 0x2a2u}, {0x2a3u, 0x2a4u},
                                                                {0x2a5u, 0x2e7u}, {0x2f5u, 0x3c0u}};
inline constexpr std::pair<uint32_t, uint32_t> kClearStateValues[] = {
    {0x00du, 0x40004000u}, // PA_SC_SCREEN_SCISSOR_BR
    {0x01fu, 0x00150055u}, // DB_RMI_L2_CACHE_CONTROL
    {0x081u, 0x80000000u}, // PA_SC_WINDOW_SCISSOR_TL
    {0x082u, 0x40004000u}, // PA_SC_WINDOW_SCISSOR_BR
    {0x083u, 0x0000ffffu}, // PA_SC_CLIPRECT_RULE
    {0x085u, 0x40004000u}, // PA_SC_CLIPRECT_0_BR
    {0x087u, 0x40004000u}, // PA_SC_CLIPRECT_1_BR
    {0x089u, 0x40004000u}, // PA_SC_CLIPRECT_2_BR
    {0x08bu, 0x40004000u}, // PA_SC_CLIPRECT_3_BR
    {0x08cu, 0xaa99aaaau}, // PA_SC_EDGERULE
    {0x08eu, 0xffffffffu}, // CB_TARGET_MASK
    {0x08fu, 0xffffffffu}, // CB_SHADER_MASK
    {0x090u, 0x80000000u}, // PA_SC_GENERIC_SCISSOR_TL
    {0x091u, 0x40004000u}, // PA_SC_GENERIC_SCISSOR_BR
    {0x094u, 0x80000000u}, // PA_SC_VPORT_SCISSOR_0_TL
    {0x095u, 0x40004000u}, // PA_SC_VPORT_SCISSOR_0_BR
    {0x096u, 0x80000000u}, // PA_SC_VPORT_SCISSOR_1_TL
    {0x097u, 0x40004000u}, // PA_SC_VPORT_SCISSOR_1_BR
    {0x098u, 0x80000000u}, // PA_SC_VPORT_SCISSOR_2_TL
    {0x099u, 0x40004000u}, // PA_SC_VPORT_SCISSOR_2_BR
    {0x09au, 0x80000000u}, // PA_SC_VPORT_SCISSOR_3_TL
    {0x09bu, 0x40004000u}, // PA_SC_VPORT_SCISSOR_3_BR
    {0x09cu, 0x80000000u}, // PA_SC_VPORT_SCISSOR_4_TL
    {0x09du, 0x40004000u}, // PA_SC_VPORT_SCISSOR_4_BR
    {0x09eu, 0x80000000u}, // PA_SC_VPORT_SCISSOR_5_TL
    {0x09fu, 0x40004000u}, // PA_SC_VPORT_SCISSOR_5_BR
    {0x0a0u, 0x80000000u}, // PA_SC_VPORT_SCISSOR_6_TL
    {0x0a1u, 0x40004000u}, // PA_SC_VPORT_SCISSOR_6_BR
    {0x0a2u, 0x80000000u}, // PA_SC_VPORT_SCISSOR_7_TL
    {0x0a3u, 0x40004000u}, // PA_SC_VPORT_SCISSOR_7_BR
    {0x0a4u, 0x80000000u}, // PA_SC_VPORT_SCISSOR_8_TL
    {0x0a5u, 0x40004000u}, // PA_SC_VPORT_SCISSOR_8_BR
    {0x0a6u, 0x80000000u}, // PA_SC_VPORT_SCISSOR_9_TL
    {0x0a7u, 0x40004000u}, // PA_SC_VPORT_SCISSOR_9_BR
    {0x0a8u, 0x80000000u}, // PA_SC_VPORT_SCISSOR_10_TL
    {0x0a9u, 0x40004000u}, // PA_SC_VPORT_SCISSOR_10_BR
    {0x0aau, 0x80000000u}, // PA_SC_VPORT_SCISSOR_11_TL
    {0x0abu, 0x40004000u}, // PA_SC_VPORT_SCISSOR_11_BR
    {0x0acu, 0x80000000u}, // PA_SC_VPORT_SCISSOR_12_TL
    {0x0adu, 0x40004000u}, // PA_SC_VPORT_SCISSOR_12_BR
    {0x0aeu, 0x80000000u}, // PA_SC_VPORT_SCISSOR_13_TL
    {0x0afu, 0x40004000u}, // PA_SC_VPORT_SCISSOR_13_BR
    {0x0b0u, 0x80000000u}, // PA_SC_VPORT_SCISSOR_14_TL
    {0x0b1u, 0x40004000u}, // PA_SC_VPORT_SCISSOR_14_BR
    {0x0b2u, 0x80000000u}, // PA_SC_VPORT_SCISSOR_15_TL
    {0x0b3u, 0x40004000u}, // PA_SC_VPORT_SCISSOR_15_BR
    {0x0b5u, 0x3f800000u}, // PA_SC_VPORT_ZMAX_0
    {0x0b7u, 0x3f800000u}, // PA_SC_VPORT_ZMAX_1
    {0x0b9u, 0x3f800000u}, // PA_SC_VPORT_ZMAX_2
    {0x0bbu, 0x3f800000u}, // PA_SC_VPORT_ZMAX_3
    {0x0bdu, 0x3f800000u}, // PA_SC_VPORT_ZMAX_4
    {0x0bfu, 0x3f800000u}, // PA_SC_VPORT_ZMAX_5
    {0x0c1u, 0x3f800000u}, // PA_SC_VPORT_ZMAX_6
    {0x0c3u, 0x3f800000u}, // PA_SC_VPORT_ZMAX_7
    {0x0c5u, 0x3f800000u}, // PA_SC_VPORT_ZMAX_8
    {0x0c7u, 0x3f800000u}, // PA_SC_VPORT_ZMAX_9
    {0x0c9u, 0x3f800000u}, // PA_SC_VPORT_ZMAX_10
    {0x0cbu, 0x3f800000u}, // PA_SC_VPORT_ZMAX_11
    {0x0cdu, 0x3f800000u}, // PA_SC_VPORT_ZMAX_12
    {0x0cfu, 0x3f800000u}, // PA_SC_VPORT_ZMAX_13
    {0x0d1u, 0x3f800000u}, // PA_SC_VPORT_ZMAX_14
    {0x0d3u, 0x3f800000u}, // PA_SC_VPORT_ZMAX_15
    {0x100u, 0xffffffffu}, // VGT_MAX_VTX_INDX
    {0x104u, 0x00550055u}, // CB_RMI_GL2_CACHE_CONTROL
    {0x10cu, 0x01000000u}, // DB_STENCILREFMASK
    {0x10du, 0x01000000u}, // DB_STENCILREFMASK_BF
    {0x1b6u, 0x00000002u}, // SPI_PS_IN_CONTROL
    {0x204u, 0x00090000u}, // PA_CL_CLIP_CNTL
    {0x205u, 0x00000004u}, // PA_SU_SC_MODE_CNTL
    {0x295u, 0x00000100u}, // VGT_GS_PER_ES
    {0x296u, 0x00000080u}, // VGT_ES_PER_GS
    {0x297u, 0x00000002u}, // VGT_GS_PER_VS
    {0x2aau, 0x000000ffu}, // IA_MULTI_VGT_PARAM
    {0x2f7u, 0x00001000u}, // PA_SC_LINE_CNTL
    {0x2f9u, 0x00000005u}, // PA_SU_VTX_CNTL
    {0x2fau, 0x3f800000u}, // PA_CL_GB_VERT_CLIP_ADJ
    {0x2fbu, 0x3f800000u}, // PA_CL_GB_VERT_DISC_ADJ
    {0x2fcu, 0x3f800000u}, // PA_CL_GB_HORZ_CLIP_ADJ
    {0x2fdu, 0x3f800000u}, // PA_CL_GB_HORZ_DISC_ADJ
    {0x30eu, 0xffffffffu}, // PA_SC_AA_MASK_X0Y0_X1Y0
    {0x30fu, 0xffffffffu}, // PA_SC_AA_MASK_X0Y1_X1Y1
    {0x311u, 0x00000003u}, // PA_SC_BINNER_CNTL_0
    {0x313u, 0x00100000u}, // PA_SC_CONSERVATIVE_RASTERIZATION_CNTL
    {0x316u, 0x0000001eu}, // VGT_VERTEX_REUSE_BLOCK_CNTL
    {0x317u, 0x00000020u}, // VGT_OUT_DEALLOC_CNTL
};

inline bool InClearState(uint32_t off) {
	return std::any_of(std::begin(kClearStateExtents), std::end(kClearStateExtents),
	                   [&](const auto& e) { return off >= e.first && off < e.second; });
}
inline uint32_t ClearStateValue(uint32_t off) {
	const auto* it = std::find_if(std::begin(kClearStateValues), std::end(kClearStateValues), [&](const auto& v) { return v.first == off; });
	return it != std::end(kClearStateValues) ? it->second : 0u;
}

} // namespace Libs::Graphics::NativeGpu

#endif /* EMULATOR_SRC_GRAPHICS_NATIVE_GPU_NATIVECLEARSTATE_H_ */
