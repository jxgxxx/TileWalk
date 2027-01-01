set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 OMP_PROC_BIND=close OMP_PLACES=cores
build_set(){
    for m in 8 24 32; do
        if test ! -s "$1-$m/graph.faiss"; then
            date >> builds.log
            taskset -c "$2" ./graph "$1" "$m" > "$1-$m.log" 2>&1
            sha256sum "$1-$m/graph.faiss" >> builds.log
        fi
    done
}
build_set sift 0-3 &
pid=$!
build_set deep 4-7
wait "$pid"
date >> builds.log
