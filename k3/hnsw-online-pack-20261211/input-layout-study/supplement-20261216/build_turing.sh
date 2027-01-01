#!/usr/bin/env bash
set -euo pipefail
work="$(cd "$(dirname "$0")" && pwd)"
faiss=/opt/faiss
test "$(uname -m)" = riscv64
cd "$work"
c++ -O3 -std=c++20 -DCOMPILE_SIMD_RISCV_RVV -DFINTEGER=int -I"$faiss" \
  -march=rv64gcv_zvfhmin -mabi=lp64d -ffp-contract=off -fopenmp \
  build_turing.cpp "$faiss/build-rvv/faiss/libfaiss.a" -lopenblas -o build_turing
exec 9> data/build.lock
flock 9
while [[ ! -s data/download.sha256 ]]; do
  if [[ -f data/download.failed ]]; then exit 1; fi
  sleep 5
done
if [[ ! -s data/graph.faiss ]]; then
  taskset -c 0-3 env OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 FAISS_SIMD_LEVEL=RISCV_RVV \
    stdbuf -oL -eL ./build_turing data
fi
sha256sum data/{graph.faiss,base.fvecs,query.fvecs} > data/built.sha256
