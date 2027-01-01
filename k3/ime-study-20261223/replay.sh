#!/bin/bash
# Running on K3 from a fresh experiment directory with the original data/build tree.
set -euo pipefail
cd -- "$(dirname -- "$0")"
test "$(uname -m)" = riscv64
grep -q K3 /proc/device-tree/model
faiss=/opt/faiss
inputs=../replay/inputs
flags=(-O3 -std=c++20 -DCOMPILE_SIMD_RISCV_RVV -DFINTEGER=int -I"$faiss" -march=rv64gcv_zvfhmin -fopenmp)
# Dedicated folder per binary and fixed training split. Refuse stale caches after changing the data or code.
if compgen -G '*.layout' >/dev/null || [[ -d low || -d records || -d check ]]; then
    echo 'Use a fresh directory for a new run.' >&2
    exit 1
fi
python3 build.py
SERIES=records python3 run.py masks
c++ "${flags[@]}" masks.cpp "$faiss/build-rvv/faiss/libfaiss.a" -lopenblas -o masks
./masks > masks.csv
blocks=sift:5632,deep:5632,sift:6656,deep:6656
python3 measure.py 1,2,3 "$blocks" b4exactime b4priorime b4exactrvv b4priorrvv
python3 measure.py 1,2,3 "$blocks" b4exactime b4roundime b4priorime
python3 measure.py 1,2,3 turing:9216 b4exactime b4priorime b4exactrvv
python3 coverage.py
if [[ ${1:-} == all ]]; then
    c++ "${flags[@]}" pairs.cpp "$faiss/build-rvv/faiss/libfaiss.a" -lopenblas -o pairs
    ../build/ai_exec ./pairs sift "$inputs/sift/graph.faiss" deep "$inputs/deep/graph.faiss" > pairs.csv
    SERIES=check python3 measure.py 1 "$blocks" old native rvv
    SERIES=check python3 measure.py 1 sift:5632,sift:6656,deep:5632 old pairime pairrvv
    SERIES=check python3 measure.py 1 sift:5632,deep:5632 fast vfast old rvv b4fast b4vfast b4old b4rvv
    SERIES=check python3 measure.py 1 sift:5632 fast stream vstream fuse
    SERIES=check python3 measure.py 1 sift:5632,deep:5632 exactime roundime priorime exactrvv priorrvv old
fi
python3 audit.py
