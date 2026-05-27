# V LDS Bank Conflict Fix — D64 bf16 FMHA Forward

## Problem

The CK FMHA forward kernel (QR_async pipeline, D64 bf16) has 0.42 LDS bank
conflicts per access during GEMM1 V reads. SP3 achieves 0.06 on the same
workload (b=1, h=2, s=40000, d=64, MI-300X).

### Root cause

V LDS is laid out as a 5D tensor with per-row padding for bank conflict
avoidance:

```
dims:    (NumKVLdsBuffers, kKPerBlock/kKPack, kNPerBlock/NPerRow, NPerRow, kKPack)
shape:   (3, 4, 8, 8, 8)
strides: (SingleSmemSize, 576, 72, 8, 1)   [in bf16 elements]
```

The K-dim stride (dim 1) is 576 elements = 1152 bytes. Bank offset:
`1152 / 4 % 32 = 0`. All 4 K iterations read from the same bank column.

The existing per-row padding (`PixelsPerRow + kKPack = 64 + 8 = 72`) avoids
intra-row conflicts but does nothing for inter-K-iteration conflicts.

## Solution

Add 16 elements of inter-K-iteration padding to the V descriptor's K-dim
stride, gated to D64 only.

New K-dim stride: `576 + 16 = 592` elements = 1184 bytes.
Bank offsets across 4 K iterations: `[0, 8, 16, 24]` — 4 unique groups with
maximum 8-bank separation.

### Why pad=16

| pad | stride | bank offsets (4 iters) | unique | spread | LDS delta |
|-----|--------|------------------------|--------|--------|-----------|
| 4   | 580    | [0, 2, 4, 6]           | 4      | 2      | +72 B     |
| 8   | 584    | [0, 4, 8, 12]          | 4      | 4      | +144 B    |
| 16  | 592    | [0, 8, 16, 24]         | 4      | 8      | +288 B    |
| 32  | 608    | [0, 16, 0, 16]         | 2      | 16     | +576 B    |

pad=16 gives the best spread without wrap-around. pad=32 wraps back to only 2
unique offsets.

## Changes

**Single file:** `include/ck_tile/ops/fmha/pipeline/block_fmha_pipeline_qx_ks_vs_custom_policy.hpp`

### 1. `MakeVLdsBlockDescriptor()` (line 730)

Add a `kVKIterPad` constant gated behind `kQKHeaddim <= 64`:

```cpp
constexpr index_t kVKIterPad =
    (Problem::BlockFmhaShape::kQKHeaddim <= 64) ? 16 : 0;
```

Change dim-1 stride from:
```cpp
number<(kNPerBlock / NPerRow) * (PixelsPerRow + kKPack)>{}
```
to:
```cpp
number<(kNPerBlock / NPerRow) * (PixelsPerRow + kKPack) + kVKIterPad>{}
```

No other dimensions change. The padding is dead space between K iterations —
never read or written.

### 2. `GetSingleSmemElementSpaceSize()` (line 548)

Mirror the same padded stride in the `SingleVSize` lambda:

```cpp
constexpr index_t kVKIterPad =
    (Problem::BlockFmhaShape::kQKHeaddim <= 64) ? 16 : 0;

return (kKPerBlock / kKPack) *
       ((kNPerBlock / NPerRow) * (PixelsPerRow + kKPack) + kVKIterPad);
```

This is conservative (overestimates by `kVKIterPad` elements vs exact
`element_space_size`), matching the existing code pattern.

### What doesn't change

- **V store path** (`store_tile` in the pipeline) — addresses derived from
  `MakeVLdsBlockDescriptor`, propagates automatically through `tile_window`.
- **V read path** (`load_tile` in GEMM1) — same descriptor, same automatic
  propagation.
- **K LDS descriptors** — use `GetSingleSmemElementSpaceSize()` as buffer
  stride. K buffer offsets adjust automatically when SingleSmemSize increases.
- **`LdsBufferSequence`** — buffer slot selection multiplies by the new
  `SingleSmemSize`. No code change needed.
- **D128 and other hdim variants** — `kVKIterPad` is 0 when
  `kQKHeaddim > 64`, so no change to their layouts.

## Resource impact

|                          | Before     | After      |
|--------------------------|------------|------------|
| V K-dim stride (elems)   | 576        | 592        |
| SingleVSize (elems)      | 2304       | 2368       |
| SingleKSize (elems)      | 2112       | 2112       |
| max(K,V) = buffer stride | 2304       | 2368       |
| Total LDS (3 buffers)    | 13,824 B   | 14,208 B   |
| LDS limit (2 WG/CU)     | 32,768 B   | 32,768 B   |
| Bank offsets (4 K iters) | [0,0,0,0]  | [0,8,16,24]|

LDS increase: +384 bytes (+2.8%). Well under the 32,768 byte limit for 2
WG/CU occupancy.

## Validation

### Stage 1: Correctness — test script

New script: `example/ck_tile/01_fmha/script/test_fwd_d64_correctness.sh`

Runs `tile_example_fmha_fwd -v=2` (validation against CPU reference) across
configs that exercise different LDS buffer cycling patterns:

```
b=1  h=1  s=64    d=64   # minimal, single WG
b=1  h=2  s=128   d=64   # 2 heads, 1 iteration per head
b=1  h=2  s=1024  d=64   # multi-iteration baseline
b=1  h=2  s=4096  d=64   # many iterations
b=2  h=4  s=2048  d=64   # multi-batch
b=8  h=16 s=1024  d=64   # high occupancy
b=1  h=2  s=40000 d=64   # customer workload (odd seqlen)
b=1  h=1  s=37    d=64   # prime seqlen, partial tile
```

Script exits non-zero on first failure.

### Stage 2: Assembly diff

Copy new `.s` file, diff against `ck_d64_kernel.s` baseline. Verify:

- `.amdhsa_group_segment_fixed_size` increased (13824 -> ~14208)
- `.amdhsa_next_free_vgpr` unchanged
- No scratch spill increase (`.private_seg_size` stays 0 or same)
- `ds_write` / `ds_read` offset patterns shifted but structurally identical

### Stage 3: rocprof-compute PMC — bank conflict metric

```bash
rocprof-compute profile -n ck_d64_padded -- ./build/bin/tile_example_fmha_fwd \
  -b=1 -h=2 -s=40000 -d=64 -prec=bf16 -v=0 -warmup=5 -repeat=20
rocprof-compute analyze -p workloads/ck_d64_padded/MI300X_A1 --dispatch 20
```

Compare dispatch 20 against baseline:

| Metric                   | Baseline | Target            |
|--------------------------|----------|-------------------|
| LDS Bank Conflicts/Access| 0.42     | < 0.10            |
| MFMA Utilization         | 34.92%   | >= 34.9% (no reg) |
| IPC                      | 0.55     | >= 0.55           |
| Wavefront Occupancy      | ~405     | ~405 (unchanged)  |

**Clear win criterion:** Bank conflicts drop below 0.10. If they don't, the
root cause analysis was wrong and we re-investigate before proceeding.

### Stage 4: 6-run benchmark

Full sweep via `benchmark_fwd_sp3_compare.sh --d64`. Compare all 8 configs
against baseline table in task status.md.

Expected: +1-3% TFLOPS on the customer workload (b=1 h=2 s=40000). No
regression on any config.

## Files touched

1. `include/ck_tile/ops/fmha/pipeline/block_fmha_pipeline_qx_ks_vs_custom_policy.hpp` — 2 functions modified
2. `example/ck_tile/01_fmha/script/test_fwd_d64_correctness.sh` — new test script
