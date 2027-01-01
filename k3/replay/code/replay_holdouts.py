"""Recreate the two held-out blocks per million-vector graph after replay_primary.py."""
from array import array
import argparse
import csv
import hashlib
import mmap
import os
from pathlib import Path
import platform
import random
import shutil
import subprocess
import sys

from replay_primary import ROOT, K3, PROGRAM, SETTINGS, verify_inputs

BUDGET = ROOT/'budget-inputs'
NATIVE = PROGRAM.parent.parent/'stronger-baselines-20261216/hnswlib_bench'
GRIDS = {'sift':[48,64,80,96], 'deep':[64,80,96,112]}


def prepare_blocks(dataset, source, dest):
    dim = SETTINGS[dataset][1]
    stride = 32*(dim+16)
    for suffix, full in [('tiles','full.tiles'), ('rvv','neighborhood.rows')]:
        with (source/full).open('rb') as f, mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as rows:
            if len(rows)!=stride*1000000:
                raise ValueError('Unexpected full layout size')
            for b in (2,4,6):
                name = f'budget-total{b}-candidates'
                mapping = BUDGET/f'{dataset}-{b}.map'
                if suffix=='tiles':
                    (dest/(name+'.map')).symlink_to(mapping)
                entries = array('I',mapping.read_bytes())
                if sys.byteorder!='little':
                    entries.byteswap()
                with (dest/(name+'.'+suffix)).open('xb') as output:
                    for vertex, entry in enumerate(entries):
                        if entry == 0xffffffff:
                            continue
                        if entry & 3 != 3 or (entry >> 2)*128 != output.tell():
                            raise ValueError('Incorrect slot offset')
                        output.write(rows[vertex*stride:(vertex+1)*stride])


def plan(dataset, start, seed):
    grid = GRIDS[dataset]
    widths = grid[::-1] if seed==2 else grid
    single = [1000+grid[1]]
    methods = [('single','rvv_row_inline@20'),('partialrvv','vector:budget-total2-candidates@20'),
               ('partialime','budget-total2-candidates@20'),('fullrvv','rvv_neighborhood_inline@20'),
               ('fullime','ime_full_tile_inline@20'),('native','hnswlib_rvv')]
    random.Random(start+seed).shuffle(methods)
    for label, method in methods:
        yield label,method,widths if label=='native' else single
    yield 'faiss','faiss_fp32',[1000+w for w in widths]
    for b in (4,6):
        methods = [('ime',''), ('rvv','vector:')]
        if (seed+start//1024)%2:
            methods.reverse()
        for label,prefix in methods:
            yield f'b{b}{label}',f'{prefix}budget-total{b}-candidates@20',single


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('inputs',type=Path)
    parser.add_argument('primary',type=Path)
    parser.add_argument('output',type=Path)
    args = parser.parse_args()
    if not __debug__ or platform.machine()!='riscv64' or b'K3' not in Path('/proc/device-tree/model').read_bytes():
        sys.exit('Use K3 with assertions enabled.')
    for var in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
        os.environ[var]='1'
    os.environ['FAISS_SIMD_LEVEL']='RISCV_RVV'
    for line in (ROOT/'BUDGET.sha256').read_text().splitlines():
        digest,name = line.split()
        if hashlib.sha256((BUDGET/name).read_bytes()).hexdigest()!=digest:
            raise ValueError(name)
    out = args.output.resolve()
    for ds in GRIDS:
        verify_inputs(args.inputs,ds)
        if not (args.primary/ds/'audit-summary.csv').is_file():
            sys.exit('Complete replay_primary.py for both collections first.')
    out.mkdir(parents=True,exist_ok=False)
    results = out/'results/holdouts-20261218'
    for ds in GRIDS:
        inputs = args.inputs.resolve()/ds
        source = args.primary.resolve()/ds/'assets'
        blocks = out/'blocks'/ds
        blocks.mkdir(parents=True)
        prepare_blocks(ds,source,blocks)
        for start in (5632,6656):
            assets = out/'assets'/f'{ds}-{start}'
            assets.mkdir(parents=True)
            for name in ['graph.faiss','rows','rerank.fp16','full.tiles','neighborhood.rows']:
                (assets/name).symlink_to(source/name)
            for path in blocks.iterdir():
                (assets/path.name).symlink_to(path)
            (assets/'truth.ids').symlink_to(BUDGET/f'{ds}-isolated-{start}.ids')
            logs = results/str(start)
            logs.mkdir(parents=True,exist_ok=True)
            for seed in (1,2,3):
                for label,method,widths in plan(ds,start,seed):
                    binary = NATIVE if label=='native' else PROGRAM
                    graph = inputs/('native.hnsw' if label=='native' else 'graph.faiss')
                    cmd = [K3/'build/ai_exec',binary,'serve',SETTINGS[ds][1],graph,inputs/'query.fvecs',
                           assets,start,method,seed,'measure',*widths]
                    prefix = logs/f'{ds}-{label}-{seed}'
                    with prefix.with_suffix('.csv').open('xb') as stdout, prefix.with_suffix('.stderr').open('xb') as stderr:
                        subprocess.run(list(map(str,cmd)),check=True,stdout=stdout,stderr=stderr)
    script = shutil.copyfile(ROOT/'recorded/audit_holdouts.py',out/'audit_holdouts.py')
    subprocess.run([sys.executable,script],check=True)
    def signatures(folder):
        with (folder/'process.csv').open() as f:
            return {(r['dataset'],r['start'],r['method'],r['width'],r['seed']):(r['digest'],r['bytes'],r['recall'])
                    for r in csv.DictReader(f)}
    if signatures(results)!=signatures(ROOT/'recorded/results/holdouts-20261218'):
        raise ValueError('Check outputs for mismatched digests, sizes or recall.')
    print('Verified held-out results in',results)


if __name__=='__main__':
    main()
