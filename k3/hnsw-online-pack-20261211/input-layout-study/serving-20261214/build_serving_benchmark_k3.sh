#!/usr/bin/env bash
set -euo pipefail
root=/opt/tilewalk
online="$root/hnsw-online-pack-20261211"
study="$online/input-layout-study"
work="$study/serving-20261214"
faiss=/opt/faiss
test "$(uname -m)" = riscv64
cd "$online"
sed '/^int main(/,$d' "$study/budget_tile_online.cpp" > "$work/serving_kernels.inc"
c++ -O3 -std=c++20 -DCOMPILE_SIMD_RISCV_RVV -DFINTEGER=int -I. -I"$faiss" \
    -march=rv64gcv_zvfhmin -mabi=lp64d -ffp-contract=off -fno-tree-vectorize \
    -fno-tree-slp-vectorize -fopenmp "$work/serving_benchmark.cpp" "$study/compact_ime.o" \
    HNSW.online.o replay_scalar.o "$root/build/ime_kernel.o" \
    "$faiss/build-rvv/faiss/libfaiss.a" -lopenblas -o "$work/serving_benchmark"

exec 9>"$study/cpu8-layout.lock"
flock 9
sift=/opt/tilewalk/data/sift
deep=/opt/tilewalk/data/deep
run() { sh "$root/run.sh" "$root/build/ai_exec" "$work/serving_benchmark" "$@"; }
mkdir -p "$work/results"
run prepare 128 "$study/graphs/sift-1000000-m16-efc200-t4.faiss" \
    "$sift/sift_base.fvecs" "$sift/sift_query.fvecs" "$work/assets/sift" 8960 \
    2>"$work/results/sift.prepare.log"
run prepare 96 "$study/graphs/deep-1000000-m16-efc200-t4.faiss" \
    "$deep/deep1M_base.fvecs" "$deep/deep1M_query.fvecs" "$work/assets/deep" 8960 \
    2>"$work/results/deep.prepare.log"
