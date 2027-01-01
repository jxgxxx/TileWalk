set -eu
cd /opt/tilewalk/ime-study-20261223/TileWalk_results/check_20270101
exec 8>>/opt/tilewalk/hnsw-online-pack-20261211/input-layout-study/cpu8-layout.lock
flock 8
mkdir -p gist1m
cd gist1m
if ! test -e READY; then
    date -Is
    OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 FAISS_SIMD_LEVEL=RISCV_RVV taskset -c 0-7 stdbuf -oL ../gist_data 1000000
    sha256sum graph.faiss fp32.faiss truth.ids rows rerank.fp16 >assets.sha256
    touch READY
fi
flock -u 8
cd ..
exec taskset -c 4 python3 -Bu million.py
