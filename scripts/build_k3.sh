#!/usr/bin/env bash
# Build on a K3 with the SpacemiT compiler and the patched RVV Faiss checkout.
set -euo pipefail
[[ $(uname -m) == riscv64 ]] || { echo 'K3 required' >&2; exit 1; }
cd "$(dirname "$0")/.."
faiss=$(realpath "${1:?Usage: bash scripts/build_k3.sh /path/to/faiss}")
lib=${FAISS_LIB:-$faiss/build-rvv/faiss/libfaiss.a}
test -f "$lib"
mkdir -p build
online=k3/hnsw-online-pack-20261211
supp=$online/input-layout-study/supplement-20261216
study=k3/ime-study-20261223
results=$study/TileWalk_results
layout=$results/layout_order_20261229
final=$results/check_20270101
flags=(-O3 -std=c++20 -DCOMPILE_SIMD_RISCV_RVV -DFINTEGER=int -I"$online" -I"$faiss" -I"$supp" -fopenmp)
rvv=(-march=rv64gcv_zvfhmin -mabi=lp64d -fno-tree-vectorize -fno-tree-slp-vectorize)
ime=(-march=rv64gcv_zvfhmin_xsmtvdotii -mabi=lp64d)
g++ -O3 -march=rv64gc -fno-tree-vectorize -fno-tree-slp-vectorize -c "$online/replay_scalar.cpp" -o build/replay_scalar.o
g++ -c "${ime[@]}" "$online/compact_ime.S" -o build/compact_ime.o
g++ -c "${ime[@]}" k3/src/ime-original/ime_int8_ip_kernel.S -o build/ime_kernel.o
g++ -c "${ime[@]}" "$study/native.S" -o build/native.o
g++ -c "${ime[@]}" "$final/gist/native.S" -o build/gist.o
g++ -O3 -std=c++20 "${rvv[@]}" k3/src/k3_worker.cpp build/ime_kernel.o -o build/k3_worker
# Archived experiment drivers use the original launcher name.
ln -sfnT k3_worker build/ai_exec
g++ "${flags[@]}" -DNDEBUG -fPIC "${rvv[@]}" -c "$faiss/faiss/impl/hnsw/MinimaxHeap.cpp" -o build/MinimaxHeap.novec.o
for family in generalization external unified; do
    g++ "${flags[@]}" -DNDEBUG -c "$study/$family/traversal.cpp" -o build/traversal.o
    objcopy --redefine-sym _Znwm=queue_alloc --redefine-sym _ZdlPvm=queue_free \
        --redefine-sym _ZdlPv=queue_unsized build/traversal.o "build/$family.o"
done
objects=(build/compact_ime.o build/replay_scalar.o build/ime_kernel.o build/MinimaxHeap.novec.o)
compile() {
    local target=$1 family=$2 source=$3 native=$4
    shift 4
    echo "Building $target"
    g++ "${flags[@]}" "${rvv[@]}" -march=rv64gcv_zvfhmin_zicbop -ffp-contract=off "$@" \
        "$source" "build/$native.o" "build/$family.o" "${objects[@]}" "$lib" -lopenblas -o "build/$target"
}
compile bench generalization "$layout/final_triplet/build/bench.cpp" native -I"$results/scripts" -I"$study/generalization"
compile probe external "$layout/budget_ladder/build/probe.cpp" native -iquote "$study/external"
for main in standard encode; do
    g++ "${flags[@]}" -march=rv64gcv -mabi=lp64d -ffp-contract=off "$study/external/$main.cpp" "$lib" -lopenblas -o "build/$main"
done
compile prepare unified scripts/prepare.cpp native -iquote "$study/unified"
compile multi unified "$final/trial.cpp" native
compile gist unified "$final/gist/trial.cpp" gist
g++ "${flags[@]}" -march=rv64gcv -mabi=lp64d -ffp-contract=off "$final/diag.cpp" "$lib" -lopenblas -o build/diag
compile graphs generalization "$study/generalization/trial.cpp" native -march=rv64gcv_zvfhmin
compile boundary generalization "$study/generalization/boundary.cpp" native -march=rv64gcv_zvfhmin
compile unified unified "$study/unified/trial.cpp" native -march=rv64gcv_zvfhmin
g++ "${flags[@]}" -march=rv64gcv -mabi=lp64d -ffp-contract=off scripts/sq8.cpp "$lib" -lopenblas -o build/sq8
compile strong generalization "$layout/strong32/build/bench.cpp" native -I"$results/scripts" -I"$study/generalization"
compile policy generalization "$results/build/bench.cpp" native -I"$results/scripts" -I"$study/generalization" -march=rv64gcv_zvfhmin
g++ "${flags[@]}" -DNDEBUG -c "$online/HNSW.online.cpp" -o build/online.o
legacy() {
    g++ "${flags[@]}" "${rvv[@]}" -ffp-contract=off "$online/input-layout-study/$2" build/compact_ime.o \
        build/online.o build/replay_scalar.o build/ime_kernel.o "$lib" -lopenblas -o "build/$1"
}
legacy online serving-20261214/serving_benchmark.cpp
legacy metadata metadata-pair-20261215/serving_decision.cpp
legacy large supplement-20261216/serving_decision.cpp
sha256sum build/{online,metadata,large,strong,policy,graphs,boundary,unified,sq8,k3_worker,bench,probe,standard,encode,prepare,multi,gist,diag} "$lib"
