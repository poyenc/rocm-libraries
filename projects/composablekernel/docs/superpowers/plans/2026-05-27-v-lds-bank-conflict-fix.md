# V LDS Bank Conflict Fix Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Eliminate V LDS bank conflicts in CK FMHA forward D64 bf16 kernel by adding inter-K-iteration padding to the V LDS descriptor.

**Architecture:** Single-file change to the FMHA pipeline policy. Add 16 elements of padding to the V descriptor's K-dim stride so successive K iterations land on different LDS bank groups ([0,8,16,24] instead of [0,0,0,0]). Guard with `kQKHeaddim <= 64` so D128 is untouched.

**Tech Stack:** C++ templates (CK tile abstraction), HIP, gfx942 (MI-300X)

**Spec:** `docs/superpowers/specs/2026-05-27-v-lds-bank-conflict-fix-design.md`

---

### Task 1: Create correctness test script

**Files:**
- Create: `example/ck_tile/01_fmha/script/test_fwd_d64_correctness.sh`

This script runs `tile_example_fmha_fwd -v=2` (CPU reference validation) across configs that exercise different LDS buffer cycling patterns. We create it first so we can run it before and after the code change.

- [ ] **Step 1: Write the test script**

```bash
#!/bin/bash
# Correctness test for FMHA FWD D64 bf16 across representative configs.
# Runs tile_example_fmha_fwd with -v=2 (CPU reference validation).
# Exits non-zero on first failure.
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

find_root() {
    local dir="$1"
    while [ "$dir" != "/" ]; do
        if [ -f "$dir/.ck-project-root" ]; then
            echo "$dir"
            return
        fi
        dir="$(dirname "$dir")"
    done
    echo ""
}

PROJECT_ROOT="$(find_root "$SCRIPT_DIR")"
if [ -z "$PROJECT_ROOT" ]; then
    echo "ERROR: cannot find .ck-project-root from $SCRIPT_DIR" >&2
    exit 1
fi

EXE="$(find "$PROJECT_ROOT/build" -name tile_example_fmha_fwd -type f 2>/dev/null | head -n 1)"
if [ ! -x "$EXE" ]; then
    echo "ERROR: tile_example_fmha_fwd not found under $PROJECT_ROOT/build" >&2
    echo "Build it first: cd build && ninja tile_example_fmha_fwd" >&2
    exit 1
fi

CONFIGS=(
    "1  1    64"
    "1  2   128"
    "1  2  1024"
    "1  2  4096"
    "2  4  2048"
    "8 16  1024"
    "1  2 40000"
    "1  1    37"
)

echo "FMHA FWD D64 bf16 correctness test: ${#CONFIGS[@]} configs"
echo ""

PASS=0
FAIL=0
for cfg in "${CONFIGS[@]}"; do
    read -r CB CH CS <<< "$cfg"
    printf "b=%-2s h=%-2s s=%-5s d=64 ... " "$CB" "$CH" "$CS"

    set +e
    out=$("$EXE" -b=$CB -h=$CH -s=$CS -d=64 -prec=bf16 -v=2 -warmup=0 -repeat=1 2>&1)
    rc=$?
    set -e

    if [ $rc -eq 0 ]; then
        echo "PASS"
        PASS=$((PASS + 1))
    else
        echo "FAIL (exit $rc)"
        echo "$out" | tail -5
        FAIL=$((FAIL + 1))
        exit 1
    fi
done

echo ""
echo "Results: $PASS passed, $FAIL failed"
```

Write this to `example/ck_tile/01_fmha/script/test_fwd_d64_correctness.sh` and make it executable (`chmod +x`).

- [ ] **Step 2: Run the test script against the unmodified baseline to confirm it passes**

```bash
docker exec poyenc-ck bash -c "cd /root/workspace && bash example/ck_tile/01_fmha/script/test_fwd_d64_correctness.sh"
```

Expected: all 8 configs PASS. This establishes that the test script works and the baseline is correct.

- [ ] **Step 3: Commit the test script**

```bash
git -C /home/poyenc/workspace/repo/rocm-libraries/projects/composablekernel \
  add example/ck_tile/01_fmha/script/test_fwd_d64_correctness.sh && \
git -C /home/poyenc/workspace/repo/rocm-libraries/projects/composablekernel \
  commit -m "fmha: add D64 bf16 correctness test script"
```

---

### Task 2: Add V LDS inter-K-iteration padding

**Files:**
- Modify: `include/ck_tile/ops/fmha/pipeline/block_fmha_pipeline_qx_ks_vs_custom_policy.hpp:548-592` (GetSingleSmemElementSpaceSize)
- Modify: `include/ck_tile/ops/fmha/pipeline/block_fmha_pipeline_qx_ks_vs_custom_policy.hpp:730-756` (MakeVLdsBlockDescriptor)

Both functions need the same padding constant. The padding is applied to the K-dim stride (dim 1 of the 5D V descriptor) and mirrored in the buffer size calculation.

- [ ] **Step 1: Modify `GetSingleSmemElementSpaceSize()` — add padding to SingleVSize**

In the `SingleVSize` lambda (line 578-592), add `kVKIterPad` gated behind `kQKHeaddim <= 64` and incorporate it into the return value.

Current code (lines 578-592):
```cpp
        constexpr index_t SingleVSize = [&]() {
            using VDataType         = remove_cvref_t<typename Problem::VDataType>;
            constexpr index_t Banks = get_n_lds_banks();
            constexpr index_t PixelsPerRow =
                Banks * 4 * numeric_traits<VDataType>::PackedSize / sizeof(VDataType);
            constexpr index_t kKPack = GetSmemKPackK<Problem>();
            static_assert(PixelsPerRow % kKPack == 0);
            constexpr index_t NPerRow    = PixelsPerRow / kKPack;
            constexpr index_t kNPerBlock = Problem::BlockFmhaShape::kN1;
            constexpr index_t kKPerBlock = Problem::BlockFmhaShape::kK1;
            static_assert(kNPerBlock % NPerRow == 0);
            static_assert(kKPerBlock % kKPack == 0);

            return (kKPerBlock / kKPack) * (kNPerBlock / NPerRow) * (PixelsPerRow + kKPack);
        }();
```

Change the return statement to:
```cpp
            constexpr index_t kVKIterPad =
                (Problem::BlockFmhaShape::kQKHeaddim <= 64) ? 16 : 0;

            return (kKPerBlock / kKPack) *
                   ((kNPerBlock / NPerRow) * (PixelsPerRow + kKPack) + kVKIterPad);
```

- [ ] **Step 2: Modify `MakeVLdsBlockDescriptor()` — add padding to K-dim stride**

In the 5D descriptor (lines 730-756), add the same `kVKIterPad` and change dim-1 stride.

Current code (lines 730-756):
```cpp
    CK_TILE_HOST_DEVICE static constexpr auto MakeVLdsBlockDescriptor()
    {
        using VDataType         = remove_cvref_t<typename Problem::VDataType>;
        constexpr index_t Banks = get_n_lds_banks();
        constexpr index_t PixelsPerRow =
            Banks * 4 * numeric_traits<VDataType>::PackedSize / sizeof(VDataType);
        constexpr index_t kKPack = GetSmemKPackV<Problem>();
        static_assert(PixelsPerRow % kKPack == 0);
        constexpr index_t NPerRow    = PixelsPerRow / kKPack;
        constexpr index_t kNPerBlock = Problem::BlockFmhaShape::kN1;
        constexpr index_t kKPerBlock = Problem::BlockFmhaShape::kK1;
        static_assert(kNPerBlock % NPerRow == 0);
        static_assert(kKPerBlock % kKPack == 0);

        constexpr auto v_lds_block_desc_0 = make_naive_tensor_descriptor(
            make_tuple(number<NumKVLdsBuffers>{},
                       number<kKPerBlock / kKPack>{},
                       number<kNPerBlock / NPerRow>{},
                       number<NPerRow>{},
                       number<kKPack>{}),
            make_tuple(number<GetSingleSmemElementSpaceSize<Problem>()>{},
                       number<(kNPerBlock / NPerRow) * (PixelsPerRow + kKPack)>{},
                       number<PixelsPerRow + kKPack>{},
                       number<kKPack>{},
                       number<1>{}),
            number<kKPack>{},
            number<1>{});
```

After `static_assert(kKPerBlock % kKPack == 0);`, add:
```cpp
        constexpr index_t kVKIterPad =
            (Problem::BlockFmhaShape::kQKHeaddim <= 64) ? 16 : 0;
```

Then change the dim-1 stride (line 751) from:
```cpp
                       number<(kNPerBlock / NPerRow) * (PixelsPerRow + kKPack)>{},
```
to:
```cpp
                       number<(kNPerBlock / NPerRow) * (PixelsPerRow + kKPack) + kVKIterPad>{},
```

No other lines in the function change.

- [ ] **Step 3: Build**

```bash
docker exec poyenc-ck bash -c "cd /root/workspace/build && ninja tile_example_fmha_fwd"
```

Expected: clean build, no errors.

- [ ] **Step 4: Run correctness tests**

```bash
docker exec poyenc-ck bash -c "cd /root/workspace && bash example/ck_tile/01_fmha/script/test_fwd_d64_correctness.sh"
```

Expected: all 8 configs PASS. If any fail, the padding broke address computation — revert and investigate.

- [ ] **Step 5: Commit**

```bash
git -C /home/poyenc/workspace/repo/rocm-libraries/projects/composablekernel \
  add include/ck_tile/ops/fmha/pipeline/block_fmha_pipeline_qx_ks_vs_custom_policy.hpp && \
git -C /home/poyenc/workspace/repo/rocm-libraries/projects/composablekernel \
  commit -m "fmha: add V LDS inter-K-iteration padding for D64 bank conflict fix"
```

---

### Task 3: Assembly diff — verify codegen impact

**Files:**
- Read: `ck_d64_kernel.s` (baseline, already at project root on host)
- Read: new `.s` from build

- [ ] **Step 1: Copy new assembly to host**

```bash
docker cp poyenc-ck:/root/workspace/build/fmha_fwd_d64_bf16_batch_b128x64x32x64x32x64_r4x1x1_r4x1x1_w32x32x16_w32x32x16_qr_async_vr_psskddv_nlogits_nbias_nmask_nlse_ndropout_nskip_nqscale_ntrload_nsink_gfx9-hip-amdgcn-amd-amdhsa-gfx942.s ./ck_d64_kernel_padded.s
```

- [ ] **Step 2: Check resource metadata changes**

```bash
diff <(grep -E 'amdhsa_next_free_vgpr|amdhsa_accum_offset|amdhsa_group_segment_fixed_size|private_seg_size' /home/poyenc/workspace/repo/rocm-libraries/projects/composablekernel/ck_d64_kernel.s) \
     <(grep -E 'amdhsa_next_free_vgpr|amdhsa_accum_offset|amdhsa_group_segment_fixed_size|private_seg_size' /home/poyenc/workspace/repo/rocm-libraries/projects/composablekernel/ck_d64_kernel_padded.s)
```

Expected:
- `.amdhsa_group_segment_fixed_size` increases from 13824 to ~14208
- `.amdhsa_next_free_vgpr` unchanged (127 or 128)
- `.amdhsa_accum_offset` unchanged (128)
- `private_seg_size` unchanged (208 or same)

If VGPRs increased or scratch spills appeared, investigate before proceeding.

- [ ] **Step 3: Diff the full assembly for structural changes**

```bash
diff /home/poyenc/workspace/repo/rocm-libraries/projects/composablekernel/ck_d64_kernel.s \
     /home/poyenc/workspace/repo/rocm-libraries/projects/composablekernel/ck_d64_kernel_padded.s \
     > /home/poyenc/workspace/repo/rocm-libraries/projects/composablekernel/asm_diff_v_pad.txt 2>&1 || true
```

Review the diff. Expected: `ds_write` and `ds_read` offset immediates change (reflecting new stride), but the instruction count and structure stay identical.

---

### Task 4: Profile — verify bank conflict reduction

**Files:**
- Read: `compute_analyze_ck_d64.txt` (baseline PMC, already at project root)

- [ ] **Step 1: Run rocprof-compute profile**

```bash
docker exec poyenc-ck bash -c "cd /root/workspace && rocprof-compute profile -n ck_d64_padded -- ./build/bin/tile_example_fmha_fwd -b=1 -h=2 -s=40000 -d=64 -prec=bf16 -v=0 -warmup=5 -repeat=20"
```

- [ ] **Step 2: Analyze dispatch 20**

```bash
docker exec poyenc-ck bash -c "cd /root/workspace && rocprof-compute analyze -p workloads/ck_d64_padded/MI300X_A1 --dispatch 20" > /home/poyenc/workspace/repo/rocm-libraries/projects/composablekernel/compute_analyze_ck_d64_padded.txt 2>&1
```

- [ ] **Step 3: Compare key metrics against baseline**

Read `compute_analyze_ck_d64_padded.txt` and compare against baseline values:

| Metric                    | Baseline | Target            |
|---------------------------|----------|-------------------|
| LDS Bank Conflicts/Access | 0.42     | < 0.10            |
| MFMA Utilization          | 34.92%   | >= 34.9%          |
| IPC                       | 0.55     | >= 0.55           |
| Wavefront Occupancy       | ~405     | ~405              |

**Clear win criterion:** Bank conflicts drop below 0.10. If they remain above 0.10, stop — the root cause analysis was wrong and we need to re-investigate before proceeding.

---

### Task 5: Benchmark — verify TFLOPS impact

- [ ] **Step 1: Run 6-run benchmark sweep**

```bash
docker exec poyenc-ck bash -c "cd /root/workspace && bash example/ck_tile/01_fmha/script/benchmark_fwd_sp3_compare.sh --d64" > /home/poyenc/workspace/repo/rocm-libraries/projects/composablekernel/bench_ck_d64_padded.txt 2>&1
```

- [ ] **Step 2: Compare against baseline**

Compare `bench_ck_d64_padded.txt` against `bench_ck_d64_baseline.txt`. Baseline values:

```
   B   H      S    D |    Avg(ms)    Min(ms)     TFLOPS
---- --- ------ ---- + ---------- ---------- ----------
   8  16   1024   64 |      0.108      0.107     316.75
   4  16   2048   64 |      0.190      0.185     361.89
   2  16   4096   64 |      0.363      0.359     378.66
   1   8   8192   64 |      0.394      0.392     348.63
   1  16   8192   64 |      0.689      0.686     398.70
   1   8  16384   64 |      1.320      1.313     416.52
   1   4  32768   64 |      2.657      2.642     413.88
   1   2  40000   64 |      2.366      2.352     346.27
```

Expected: +1-3% TFLOPS on customer workload (b=1 h=2 s=40000). No regression on any config.
