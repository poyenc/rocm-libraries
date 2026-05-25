#!/bin/bash
# Benchmark CK FMHA FWD with the same configs as fmha_sp3's run-benchmark.sh.
# 6-run framework: run 6x, drop 1st, average runs 2-5.
#
# Usage: benchmark_fwd_sp3_compare.sh [--d64] [--d128]
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

# Walk up to find .ck-project-root marker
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

SWEEP_SIZES=(
    "8 16 1024"
    "4 16 2048"
    "2 16 4096"
    "1  8 8192"
    "1 16 8192"
    "1  8 16384"
    "1  4 32768"
    "1  2 40000"
)
SWEEP_D=""

while [ $# -gt 0 ]; do
    case "$1" in
        --d64)   SWEEP_D="${SWEEP_D} 64"; shift ;;
        --d128)  SWEEP_D="${SWEEP_D} 128"; shift ;;
        *)       echo "Unknown option: $1" >&2; exit 1 ;;
    esac
done

[ -z "$SWEEP_D" ] && SWEEP_D="128 64"

WARMUP=5
ITERS=20
NRUNS=6
DROP=1

WORK=()
for d in $SWEEP_D; do
    for sz in "${SWEEP_SIZES[@]}"; do
        WORK+=("${sz} ${d}")
    done
done

echo "CK Benchmark: ${#WORK[@]} configs (WARMUP=$WARMUP ITERS=$ITERS RUNS=$NRUNS DROP=$DROP)"
echo ""
printf "%4s %3s %6s %4s | %10s %10s %10s\n" \
    "B" "H" "S" "D" "Avg(ms)" "Min(ms)" "TFLOPS"
printf -- "---- --- ------ ---- + ---------- ---------- ----------\n"

for cfg in "${WORK[@]}"; do
    read -r CB CH CS CD <<< "$cfg"

    avg_vals=()
    tf_vals=()
    err=""

    for run_idx in $(seq 1 $NRUNS); do
        set +e
        out=$("$EXE" -b=$CB -h=$CH -s=$CS -d=$CD -prec=bf16 -v=0 \
              -warmup=$WARMUP -repeat=$ITERS 2>&1)
        rc=$?
        set -e

        if [ $rc -ne 0 ]; then
            err=$(echo "$out" | grep -iE "error|not supported" | head -1)
            [ -z "$err" ] && err="exited $rc (run $run_idx)"
            break
        fi

        if [ $run_idx -gt $DROP ]; then
            t=$(echo "$out" | grep -oP '[\d.]+(?= ms,)' | tail -1)
            tf=$(echo "$out" | grep -oP '[\d.]+(?= TFlops)' | tail -1)
            [ -n "$t" ]  && avg_vals+=("$t")
            [ -n "$tf" ] && tf_vals+=("$tf")
        fi
    done

    if [ -z "$err" ] && [ ${#tf_vals[@]} -gt 0 ]; then
        avg=$(printf '%s\n' "${avg_vals[@]}" | awk '{s+=$1} END {printf "%.3f", s/NR}')
        min_ms=$(printf '%s\n' "${avg_vals[@]}" | awk 'BEGIN{m=99999} {if($1+0<m)m=$1} END {printf "%.3f", m}')
        tf=$(printf '%s\n' "${tf_vals[@]}" | awk '{s+=$1} END {printf "%.2f", s/NR}')
    else
        avg="ERROR"; min_ms="ERROR"; tf="ERROR"
    fi

    printf "%4s %3s %6s %4s | %10s %10s %10s\n" \
        "$CB" "$CH" "$CS" "$CD" "$avg" "$min_ms" "$tf"

    if [ -n "$err" ]; then
        printf "  ↳ %s\n" "$err"
    fi
done

echo ""
