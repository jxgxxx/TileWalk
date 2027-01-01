#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
test "$(uname -m)" = riscv64
corpus=/opt/tilewalk/data/vector-ime/experiments
test "$(git -C hnswlib rev-parse HEAD)" = 3f3429661187e4c24a490a0f148fc6bc89042b3d
g++ -O3 -std=c++20 -march=rv64gcv -mabi=lp64d -ffp-contract=off -I hnswlib hnswlib_bench.cpp -o hnswlib_bench
mkdir -p native
exec 9>../cpu8-layout.lock
flock -x 9
pids=()
if [[ ! -f native/sift.hnsw ]]; then
    taskset -c 1 ./hnswlib_bench build 128 "$corpus/paper1-p3-sift1m-20260911/data/sift_base.fvecs" native/sift.hnsw >native/sift.build.log 2>&1 &
    pids+=("$!")
fi
if [[ ! -f native/deep.hnsw ]]; then
    taskset -c 3 ./hnswlib_bench build 96 "$corpus/paper1-deep1m-external-v1-20260915/data/canonical/deep1M_base.fvecs" native/deep.hnsw >native/deep.build.log 2>&1 &
    pids+=("$!")
fi
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
exit "$status"
