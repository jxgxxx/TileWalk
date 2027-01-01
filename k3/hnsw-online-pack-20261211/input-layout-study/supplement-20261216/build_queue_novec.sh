#!/usr/bin/env bash
set -euo pipefail
work="$(cd "$(dirname "$0")" && pwd)"
study="$(dirname "$work")"
online="$(dirname "$study")"
root="$(dirname "$online")"
faiss=/opt/faiss
cd "$online"
c++ -O3 -DNDEBUG -std=gnu++20 -fPIC -fopenmp -DCOMPILE_SIMD_RISCV_RVV -DFINTEGER=int \
    -I"$faiss" -march=rv64gcv_zvfhmin -mabi=lp64d -fno-tree-vectorize \
    -fno-tree-slp-vectorize -c "$faiss/faiss/impl/hnsw/MinimaxHeap.cpp" \
    -o "$work/MinimaxHeap.novec.o"
c++ -O3 -std=c++20 -DCOMPILE_SIMD_RISCV_RVV -DFINTEGER=int -I. -I"$faiss" \
    -march=rv64gcv_zvfhmin -mabi=lp64d -ffp-contract=off -fno-tree-vectorize \
    -fno-tree-slp-vectorize -fopenmp "$work/queue_native.cpp" "$study/compact_ime.o" \
    HNSW.online.o replay_scalar.o "$root/build/ime_kernel.o" "$work/MinimaxHeap.novec.o" \
    "$faiss/build-rvv/faiss/libfaiss.a" -lopenblas -o "$work/queue_novec"
