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
