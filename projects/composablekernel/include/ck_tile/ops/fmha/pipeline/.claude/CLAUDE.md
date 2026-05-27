# FMHA Pipeline — CLAUDE.md

## File map

| File | Purpose |
|------|---------|
| `block_fmha_pipeline_qr_ks_vs_async.hpp` | **Main pipeline** — QR_async (Q in regs, K/V async-copied). FA v2 online softmax. |
| `block_fmha_pipeline_qr_ks_vs_async_default_policy.hpp` | Default policy: QLoadOnce=true, AsyncCopy=true, NumPrefetchK=3, NumPrefetchV=3 |
| `block_fmha_pipeline_qx_ks_vs_custom_policy.hpp` | **Policy** — GEMM implementations, LDS descriptors, tile distributions, LDS buffer sequencing |
| `block_fmha_pipeline_problem.hpp` | Problem definition — data types, tile shape, traits, mask/bias/dropout flags |
| `tile_fmha_shape.hpp` | Tile shape — M0, N0, K0, N1, K1, QKHeaddim, warp tiles |

## QR_async pipeline structure (`operator()` in async.hpp)

### Data flow per main-loop iteration

```
 DRAM Q ──load_tile_raw──> Q regs (loaded once, stays in VGPRs for all iterations)

 DRAM K ──async_load_tile_raw──> K LDS (triple-buffered, buffer_load_dword...lds)
                                   │
                    s_barrier + ds_read_b128
                                   │
                                   ▼
 Q regs × K LDS ──gemm_0──> S_acc regs  (GEMM0: 16 MFMAs for D64)
                                   │
                           cast + softmax
                    (row-max, exp2, row-sum, rescale O_acc)
                                   │
                                   ▼
                               P regs  (bf16, packed from fp32 softmax output)

 DRAM V ──load_tile──> V regs ──shuffle_tile──> V_shuffled ──store_tile──> V LDS
                                                                            │
                                                             s_barrier + ds_read_b128
                                                                            │
                                                                            ▼
 P regs × V LDS ──gemm_1──> O_acc regs  (GEMM1: 16 MFMAs for D64)
```

### sched_barrier placement (controls compiler scheduling)

| Line | Value | Effect | Location in pipeline |
|------|-------|--------|----------------------|
| 272 | 0 | Full fence | After Q load |
| 313 | 0 | Full fence | After accumulator init |
| 407 | 0 | Full fence | After K prefetch |
| 444 | 0 | Full fence | Inside GEMM0 k0 inner loop |
| 464 | 0 | Full fence | Before GEMM0 tail (pins V load + GEMM0 tail) |
| 474 | 1 | Block VALU only | After GEMM0 tail (softmax VALU blocked from moving up) |
| 608 | 0x7F | Block all | Before V LDS store (pins softmax→V store boundary) |
| 649 | 0 | Full fence | After V store + next V prefetch |

**Impact:** sched_barrier(1) at 474 prevents softmax exp from interleaving with GEMM0 MFMAs. sched_barrier(0x7F) at 608 prevents softmax from interleaving with GEMM1. These create the "softmax bulk block" visible in the assembly.

### LDS buffer sequencing

For D64 bf16: `k0_loops=2, k1_loops=2`, `NumPrefetchK=3, NumPrefetchV=3`.
`LdsBufferSequence<3,3,2,2>::type = sequence<1,2, 1,0>`

| Loop | Operation | Buffer | Notes |
|------|-----------|--------|-------|
| k0=0 | K load | buf 1 | prefetched before loop |
| k0=1 | K load | buf 2 | loaded during k0=0 GEMM |
| k1=0 | V store | buf 1 | **shares with K k0=0** → needs barrier between K read and V write |
| k1=1 | V store | buf 0 | |

The K-tail / V-first buffer collision (buf 1) triggers the conditional barrier at pipeline line 611-613.

## V LDS layout (bank conflict relevant)

**`MakeVLdsBlockDescriptor<Problem>()`** in custom_policy.hpp lines 730-768.

For D64 bf16:
```
Banks = 32 (gfx942)
sizeof(bf16) = 2
PixelsPerRow = 32 * 4 * 1 / 2 = 64  (elements per bank row)
kKPack = 8  (vector width)
NPerRow = 64 / 8 = 8
kNPerBlock = 64 (= kN1)
kKPerBlock = 32 (= kK1)
NumKVLdsBuffers = 3

5D shape:  (3, 4, 8, 8, 8)
5D stride: (SingleSmemSize, 576, 72, 8, 1)  [in elements]
           padding = kKPack = 8 elements per row (PixelsPerRow+kKPack = 72)
```

After merge: 2D `(3*8*8, 4*8) = (192, 32)` with padded strides.

**Current bank conflict rate: 0.42/access** — the padding is insufficient for the cross-wave V read pattern during GEMM1.

### V write path (assembly: ds_write2_b32)

V is loaded from DRAM as `buffer_load_dwordx2` (2 bf16 pairs), repacked via `v_perm_b32`, then stored to LDS via `ds_write2_b32` with DW offsets. The thread-to-LDS-address mapping comes from `MakeShuffledVRegBlockDescriptor` (for RowMajor V) combined with `MakeVLdsBlockDescriptor`. `store_tile` maps the shuffle distribution's logical coordinates to LDS physical addresses.

#### V shuffle distribution (D64 bf16, second branch)

`MakeShuffledVRegBlockDescriptor` returns a `tile_distribution_encoding` with:
- N: `(N0=16, N1=4)`, K: `(K0=4, K1=1, K2=4, K3=2)`
- P0 (warp_id 0..3) → K0 (each warp owns one K-iteration)
- P1 (lane_id 0..63): `n0 = lane // 4` (0..15), `k2 = lane % 4` (0..3)
- Y1 (K3, span 2): each lane iterates twice, writing 4 bf16 per iteration (= 8 bf16 total = 4 DW)

#### V write ISA address formula (D64 bf16)

Assembly emits 2× `ds_write2_b32` per lane with offsets 128/132 and 136/140 (DW units):
```
v91 = warp_id * 1152 + v86 + buffer_base
v86 = ((lane>>3)&7) * 144 + ((lane>>2)&1) * 64 + (lane&3) * 4
```
- `((lane>>3)&7) * 144` = n_group × row_stride_bytes (`PixelsPerRow+kKPack` × 2)
- `((lane>>2)&1) * 64` = n_intra_half × 64 bytes (from shuffle distribution, NOT from LDS row stride)
- `(lane&3) * 4` = k_pack_pair × 4 bytes (2 bf16 per DW)

#### V write bank conflict analysis — writes are conflict-free [VERIFIED]

V writes are perfectly balanced: all 32 banks receive exactly 4 DW each per ds_write2_b32 instruction. Zero bank conflicts from writes.

#### V read bank conflict (0.42/access) — confirmed source [VERIFIED]

Verified via comment-out profiling: disabling GEMM1 → bank conflicts drop from 0.42 to 0.00. The conflicts come 100% from GEMM1's `ds_read_b128` reading V from LDS (the B operand of `BlockGemmARegBSmemCRegV2`). The GEMM1 B operand distribution maps lanes to N positions in the V LDS tile, and the padded row stride (72 elements = 36 DW) causes address clustering on 8 of 32 banks.

**Fix:** Apply `make_xor_transform` to `MakeVLdsBlockDescriptor`, following the pattern in `qr_async_trload` policy. Both V store and V read paths use the same descriptor, so the XOR propagates to both automatically.

### V read path (GEMM1: ds_read_b128)

GEMM1 reads V from LDS via `get_slice_tile(v_lds_window, ...)` + `gemm_1()`. Each warp reads `kKPack=8` bf16 elements (= 4 DW = ds_read_b128). The read addresses are computed from the GEMM1 block tile distribution.

## GEMM implementation

Both GEMM0 and GEMM1 use `BlockGemmARegBSmemCRegV2`:
- **A** (Q or P): in VGPRs (distributed tensor)
- **B** (K or V): in LDS (tile_window)
- **C** (S_acc or O_acc): in VGPRs (accumulator)

The GEMM unrolls over the K-dimension. For D64: `k0_loops=2` (GEMM0), `k1_loops=2` (GEMM1). Each loop iteration does 8 MFMAs (4 warps × 2 per warp tile × 1 k-unroll).

**ds_read scheduling issue:** The GEMM issues ds_read_b128 immediately before the consuming MFMA → lgkmcnt(1) stalls 25-128 cy/hit. Need more distance between read and consume.
