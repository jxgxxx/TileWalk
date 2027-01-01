#!/usr/bin/env bash
# Rebuild in an empty output directory. The archived timing binary stays in place.
set -euo pipefail
root=$(cd -- "$(dirname -- "$0")" && pwd)
faiss=$(realpath "${1:?supply the Faiss source root}")
lib=$(realpath "${2:?supply the absolute path to the RVV libfaiss.a}")
out=$(realpath -m "${3:?supply an unused build directory}")
test "$(uname -m)" = riscv64
test -f "$faiss/faiss/impl/hnsw/MinimaxHeap.cpp"
test -f "$lib"
mkdir "$out"
cd "$root/k3/hnsw-online-pack-20261211"
work=$PWD/input-layout-study/supplement-20261216
flags=(-O3 -std=c++20 -DCOMPILE_SIMD_RISCV_RVV -DFINTEGER=int -I. -I"$faiss")
rvv=(-march=rv64gcv_zvfhmin -mabi=lp64d -fno-tree-vectorize -fno-tree-slp-vectorize)
ime=(-march=rv64gcv_zvfhmin_xsmtvdotii -mabi=lp64d)
c++ "${flags[@]}" -DNDEBUG -fopenmp -c HNSW.online.cpp -o "$out/HNSW.online.o"
# Route the traversal object's allocation calls through the fixed queue workspace.
objcopy --redefine-sym _Znwm=queue_alloc --redefine-sym _ZdlPvm=queue_free --redefine-sym _ZdlPv=queue_unsized "$out/HNSW.online.o" "$out/queue_native.o"
c++ -O3 -march=rv64gc -fno-tree-vectorize -fno-tree-slp-vectorize -c replay_scalar.cpp -o "$out/replay_scalar.o"
c++ -c "${ime[@]}" compact_ime.S -o "$out/compact_ime.o"
c++ -c "${ime[@]}" "$root/k3/src/ime-original/ime_int8_ip_kernel.S" -o "$out/ime_kernel.o"
c++ -O3 -DNDEBUG -std=gnu++20 -fPIC -fopenmp -DCOMPILE_SIMD_RISCV_RVV -DFINTEGER=int \
    -I"$faiss" "${rvv[@]}" -c "$faiss/faiss/impl/hnsw/MinimaxHeap.cpp" -o "$out/MinimaxHeap.novec.o"
c++ "${flags[@]}" "${rvv[@]}" -ffp-contract=off -fopenmp "$work/queue_native.cpp" \
    "$out/compact_ime.o" "$out/queue_native.o" "$out/replay_scalar.o" "$out/ime_kernel.o" \
    "$out/MinimaxHeap.novec.o" "$lib" -lopenblas -o "$out/queue_novec"
cd "$out"
sha256sum queue_novec *.o
if cmp -s queue_novec "$work/queue_novec"; then
    echo 'Rebuilt executable matches the archived executable byte for byte.'
else
    echo 'Executable differs from the recorded binary. Check toolchain, object files and linked library.' >&2
    exit 1
fi
