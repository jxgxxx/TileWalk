#!/usr/bin/env bash
set -euo pipefail
work="$(cd "$(dirname "$0")" && pwd)"
study="$(dirname "$work")"
online="$(dirname "$study")"
root="$(dirname "$online")"
faiss=/opt/faiss
test "$(uname -m)" = riscv64
cd "$online"
true "$study/budget-frontier-20261215" "$work"
c++ -O3 -std=c++20 -DCOMPILE_SIMD_RISCV_RVV -DFINTEGER=int -I. -I"$faiss" \
    -march=rv64gcv_zvfhmin -mabi=lp64d -ffp-contract=off -fno-tree-vectorize \
    -fno-tree-slp-vectorize -fopenmp "$work/queue_probe.cpp" "$study/compact_ime.o" \
    "$work/queue_hnsw.cpp" replay_scalar.o "$root/build/ime_kernel.o" \
    "$faiss/build-rvv/faiss/libfaiss.a" -lopenblas -Wl,--wrap=_Znwm,--wrap=_ZdlPvm,--wrap=_ZdlPv -o "$work/queue_probe"
