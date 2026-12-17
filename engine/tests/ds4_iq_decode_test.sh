#!/usr/bin/env bash
# CPU-only parity test and optional paired benchmark. Needs GCC/binutils,
# a matching ggml CPU build, and a Broadwell or newer AVX2/FMA/F16C CPU.
# GGML_INCLUDE=.../ggml/include GGML_LIB=.../build/ggml/src \
#   taskset -c 0 tests/ds4_iq_decode_test.sh 5af097f [odd repetitions]
set -euo pipefail
cd "$(dirname "$0")/.."
: "${GGML_INCLUDE:?path to ggml headers}" "${GGML_LIB:?directory with libggml-cpu and libggml-base}"
ref=$(git rev-parse --verify "${1:?baseline revision}^{commit}")
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
export OMP_NUM_THREADS=1
flags=(-std=c++20 -O3 -march=broadwell -ffunction-sections -fdata-sections -DMAYA_NATIVE_EXPERTS
       -Iinclude -Ithird_party/ggml -I"$GGML_INCLUDE")
echo "Comparing working tree to $ref"
git show "$ref:src/ds4/ds4_iq_cpu.cpp" >"$tmp/ds4_iq_cpu.cpp"
# Keep just the reference entry points and their private dependencies.
g++ "${flags[@]}" -I"$tmp" -Isrc/ds4 -DREFERENCE_BUILD -c tests/ds4_iq_decode_test.cpp -o "$tmp/ref.o"
ld -r --gc-sections -u reference_rows -u reference_pack "$tmp/ref.o" -o "$tmp/baseline.o"
g++ "${flags[@]}" -Isrc/ds4 tests/ds4_iq_decode_test.cpp "$tmp/baseline.o" \
    -Wl,--gc-sections -L"$GGML_LIB" -Wl,-rpath,"$GGML_LIB" -lggml-cpu -lggml-base -o "$tmp/check"
DS4_IQ_NT8=0 "$tmp/check"
DS4_IQ_NT8=1 "$tmp/check" "${2:-0}"
