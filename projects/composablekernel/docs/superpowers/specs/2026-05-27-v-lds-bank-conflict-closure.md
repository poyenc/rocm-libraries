# V LDS Bank Conflict Investigation — Closure

**Status:** Closed — structural, unfixable with current GEMM implementation.

## Summary

The 0.42 LDS bank conflicts/access in the CK FMHA D64 bf16 kernel is
structural to the combination of `ds_read_b128` (kKPack=8 bf16 = 16 bytes)
and 32 LDS banks with 4-byte granularity.

## Root cause (verified)

Bank conflicts come **100% from GEMM1 V reads** — confirmed by comment-out
profiling:

| Test | Bank Conflicts/Access |
|------|----------------------|
| Baseline | 0.42 |
| Without V stores (ds_write2_b32) | 0.47 (up — removed conflict-free accesses) |
| Without GEMM1 V reads (ds_read_b128) | **0.00** |

V writes and K reads contribute zero bank conflicts.

## Why it's unfixable

All V read addresses are **16-byte aligned** (kKPack = 8 bf16 = 4 DW):

- `ds_read_b128` reads 4 consecutive DW starting at a 4-DW-aligned address
- 32 LDS banks / 4 DW alignment = **8 possible starting banks**
- 64 lanes / 8 banks = **8 lanes per bank** = 8-way conflict
- V read conflict rate = (8-1) × 4 × 8 / (64 × 4) = **0.875**
- Overall metric: 0.875 × 0.48 (V read fraction) ≈ **0.42**

No padding, XOR swizzle, or distribution change can break the 16-byte
alignment — it's inherent to `ds_read_b128` reading kKPack-aligned data from
the V LDS descriptor.

V is the B operand of `BlockGemmARegBSmemCRegV2` but maps to the A operand of
`mfma_f32_32x32x8_bf16`. The MFMA instruction dictates the per-lane read
pattern, and the kKPack-aligned reads are required by the MFMA operand layout.

## Approaches investigated and ruled out

1. **K-dim stride padding** — Implemented, profiled (still 0.42), reverted.
   Changed the wrong dimension; V writes were already conflict-free.

2. **Row padding changes** — Only changes `high3 * row_bytes` term in the ISA
   address formula. The `bit2 * 64` (half-row stride) is fixed at
   `PixelsPerRow/2 = 32 elements = 64 bytes`, determined by hardware bank width.

3. **XOR swizzle (make_xor_transform)** — All XOR'd addresses remain 4-DW
   aligned. The XOR shifts data within the kKPack-aligned grid but cannot
   produce non-4-DW-aligned starting banks.

4. **Shuffle distribution changes** — Changes which lanes conflict, not the
   total count. The 8-bank limit is from the address alignment, not the
   lane-to-coordinate mapping.

## What SP3 does differently

SP3 achieves 0.06 conflicts/access, likely via:
- Different GEMM implementation with narrower LDS reads
- Or transposed V layout with different kKPack
- Or hand-crafted ds_read patterns that break kKPack alignment

These approaches would require fundamental changes to CK's
`BlockGemmARegBSmemCRegV2` infrastructure.

## Recommendation

Accept 0.42 as structural. The estimated performance cost of the bank
conflicts is ~2-3% (bank conflict stall cycles / total kernel cycles). Move
to lgkmcnt stalls (27% of total stall) as the next optimization target.
