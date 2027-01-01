"""Prepare a separate K3 perf binary without changing the benchmark binary."""
import fcntl
import hashlib
from pathlib import Path
import platform
import subprocess
import run_supplement as bench

WORK = bench.WORK
OUT = WORK/'results'/'query-perf-20261217'
METHODS = ['rvv_row_inline', 'rvv_neighborhood_inline', 'ime_full_tile_inline', 'ime_tile_same_stride',
           'budget-total2-candidates', 'vector:budget-total2-candidates']


def replace_once(source, before, after):
    if source.count(before) != 1:
        raise RuntimeError('Check benchmark version at '+before[:50])
    return source.replace(before, after)


def build():
    kernel = (WORK/'serving_kernels.inc').read_text()
    marker = '        const double prepared = profile ? ns() : 0;'
    kernel = replace_once(kernel, marker, '''        if (auto* model = query_perf::replay) {
            const size_t dim = base.dimension;
            if (tile) model->touch(tile, stored_width * dim);
            else for (size_t i=0; i<count; ++i) model->touch(rows[i], dim);
            for (size_t i=0; i<count; ++i) {
                const auto* pair = (tile && !tile_fields_from_rows)
                    ? tile + stored_width * dim + 16 * slots[i]
                    : (tile ? record(ids[i]) : rows[i]) + dim;
                model->touch(pair, 16, true);
            }
        }
''' + marker)
    (WORK/'perf_kernels.inc').write_text(kernel)
    src = (WORK/'serving_decision.cpp').read_text()
    src = replace_once(src, '#include "serving_kernels.inc"', '#include "query_perf.h"\n#include "perf_kernels.inc"')
    a = src.index('    std::cout << "kind,ef,round,query_id')
    b = src.index('    online_pack::active = nullptr;', a)
    (WORK/'perf_query.cpp').write_text(src[:a] + (WORK/'perf_window.inc').read_text() + src[b:])
    script = (WORK/'build_supplement.sh').read_text()
    script = '\n'.join(line for line in script.splitlines() if 'generate_supplement' not in line)
    (WORK/'build_perf.sh').write_text(script.replace('serving_decision','perf_query')+'\n')
    subprocess.run(['bash', str(WORK/'build_perf.sh')],check=True)


def main():
    if platform.machine()!='riscv64' or b'K3' not in Path('/proc/device-tree/model').read_bytes():
        raise RuntimeError('Requires K3')
    OUT.mkdir(parents=True, exist_ok=True)
    with (bench.STUDY/'cpu8-layout.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        build()
        files = ['query_perf.h','perf_window.inc','perf_query.cpp','perf_kernels.inc','perf_query',
                 'run_query_perf.py','run_supplement.py','supplement_assets.inc','build_perf.sh']
        stamp = '\n'.join(hashlib.sha256((WORK/p).read_bytes()).hexdigest()+'  '+p for p in files)
        fingerprint = OUT/'sha256.txt'
        if fingerprint.exists() and fingerprint.read_text() != stamp:
            raise RuntimeError('Inputs changed')
        fingerprint.write_text(stamp)
        for seed in (1,2,3):
            for ds, widths in [('sift',[64,112]), ('deep',[80,104])]:
                dim, queries, _ = bench.BASESETS[ds]
                methods = METHODS[2*(seed-1):]+METHODS[:2*(seed-1)]
                for name in methods:
                    method = name+'@20'
                    bench.log_run(OUT/f'{ds}-{method.replace(":","--")}-{seed}', bench.execution(
                        WORK/'perf_query','serve',dim,bench.graph(ds),queries,WORK/'assets'/f'{ds}-9216',
                        9216,method,seed,'measure',*(widths[::-1] if seed==2 else widths)))
    print('complete',flush=True)


if __name__ == '__main__':
    main()
