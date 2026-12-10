# Patch provenance

The patches in this folder are applied, in byte order, on top of the
[bc250-steamos toolkit](https://github.com/keyboardspecialist/bc250-steamos)'s own patched amdgpu tree
(`bc250-audio-fix/valve-kernel`, the exact source of the stock BC-250 driver installed on
the machine). They are kernel code and are licensed **GPL-2.0-only**, like the kernel.

| Patch | Author | Origin | What it does |
|---|---|---|---|
| `0011-bc250-40cu-unlock.patch` | duggasco | MastaG/linux-cachyos-bc250 | Re-enables all 40 CUs (`bc250_cc_write_mode`, off by default) |
| `0023-bc250-gfx10-second-gfx-ring.patch` | MastaG | MastaG/linux-cachyos-bc250 | The PS5's second gfx ring on pipe 0 (`bc250_gfx_queues`, 1 by default) |
| `0024-bc250-kfd-eop-events.patch` | MastaG | MastaG/linux-cachyos-bc250 | EOP interrupts of render-node submissions reach KFD events (`bc250_gfx_eop_events`, off by default) |
| `0024a-steamos-7.2-signal-page-slots.patch` | this repository | local | SteamOS 7.2 compatibility for 0024: `p->signal_page` is a `struct kfd_signal_page`, its slots come from `page_slots()` |
| `0025-bc250-kfd-nohws-vmid-flush.patch` | MastaG | MastaG/linux-cachyos-bc250 | Without HWS, flush the compute queue's static VMID |
| `0026-bc250-gmc-flush-type-knob.patch` | MastaG | MastaG/linux-cachyos-bc250 | `bc250_tlb_flush_type` (-1 = as requested by default, 0 = legacy) |
| `0027-bc250-mtype-rw-c-rw-s.patch` | MastaG | MastaG/linux-cachyos-bc250 | `AMDGPU_VM_MTYPE_RW` maps `C_RW_S`, as the PS5 kernel maps a title's shared memory |
| `0028-bc250-gmc-kfd-vmid-mmio-flush.patch` | MastaG | MastaG/linux-cachyos-bc250 | KFD VMID TLB flushes over MMIO instead of the KIQ |
| `0029-bc250-cc-wgp-mask.patch` | ForceConstant | MastaG/linux-cachyos-bc250 | Per-shader-array WGP mask (`bc250_cc_wgp_mask`) |

Upstream: <https://github.com/MastaG/linux-cachyos-bc250>, `patches/linux-cachyos/`, commit
`0bf08ce6bc1bb6f751a5d8e938511617cfceeea6` (2026-11-27). The same changes are described in
KytyPS5-Native's `tools/bc250-amdgpu/README.md` (Superkeka, TeeTee fork).

Not included: `0030`/`0031` (explicit sync for PRT unmaps, from the mailing list) do not
apply to the 7.2 tree; KytyPS5 documents `KYTY_AMM_PRT_APERTURE=0` for kernels without it.

`SHA256SUMS` pins every file; the build refuses to run if one changes.
