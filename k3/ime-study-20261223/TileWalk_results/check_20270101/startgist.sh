set -eu
cd /opt/tilewalk/ime-study-20261223/TileWalk_results/check_20270101
mkdir -p gist
cxx='-O3 -std=c++20 -march=rv64gcv_zvfhmin -mabi=lp64d'
g++ $cxx cache.cpp -o cache
g++ $cxx -DCOMPILE_SIMD_RISCV_RVV -DFINTEGER=int -I/opt/faiss -fopenmp -ffp-contract=off gist_data.cpp /opt/faiss/build-rvv/faiss/libfaiss.a -lopenblas -o gist_data
echo ready
exec 8>>/opt/tilewalk/hnsw-online-pack-20261211/input-layout-study/cpu8-layout.lock
flock 8
/opt/tilewalk/build/ai_exec ./cache >cache.csv
cd gist
if ! test -e READY; then
    OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 FAISS_SIMD_LEVEL=RISCV_RVV taskset -c 0-7 ../gist_data 50000
    touch READY
fi
