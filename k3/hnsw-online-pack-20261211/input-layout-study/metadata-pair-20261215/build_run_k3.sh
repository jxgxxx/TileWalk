#!/usr/bin/env bash
set -euo pipefail
work="$(cd "$(dirname "$0")" && pwd)"
study="$(dirname "$work")"
online="$(dirname "$study")"
root="$(dirname "$online")"
faiss=/opt/faiss
test "$(uname -m)" = riscv64
cd "$online"
python3 "$work/generate_pair.py" "$study/metadata-ablation-20261215" "$work"
(
    flock 9
    c++ -O3 -std=c++20 -DCOMPILE_SIMD_RISCV_RVV -DFINTEGER=int -I. -I"$faiss" \
        -march=rv64gcv_zvfhmin -mabi=lp64d -ffp-contract=off -fno-tree-vectorize \
        -fno-tree-slp-vectorize -fopenmp "$work/serving_decision.cpp" "$study/compact_ime.o" \
        HNSW.online.o replay_scalar.o "$root/build/ime_kernel.o" \
        "$faiss/build-rvv/faiss/libfaiss.a" -lopenblas -o "$work/serving_decision"
) 9>"$study/cpu8-layout.lock"
python3 "$work/run_pair_k3.py"
