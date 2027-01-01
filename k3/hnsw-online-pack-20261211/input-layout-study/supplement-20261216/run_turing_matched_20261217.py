"""Replicate paired FP16 rescoring on the independent Turing graph on K3."""
import csv
import fcntl
import hashlib
import platform
from pathlib import Path
from statistics import median
import run_supplement as bench
from summarize_supplement import read_process, write_csv

OUT = bench.WORK / 'results' / 'turing-matched-20261217'
METHODS = ['rvv_neighborhood_inline@20', 'ime_full_tile_inline@20', 'faiss_fp32']
WIDTHS = (160, 640)


def prepare():
    source = bench.WORK / 'assets/turing-9216'
    assets = OUT / 'assets'
    assets.mkdir(exist_ok=True)
    for name in ['graph.faiss', 'rows', 'neighborhood.rows', 'full.tiles', 'truth.ids']:
        bench.link(assets, source / name)
    # The graph stores the same zero-padded 128D rows, in base.fvecs order.
    fp16 = assets / 'rerank.fp16'
    if not fp16.exists():
        import struct
        record = struct.Struct('<I128f')
        encode = struct.Struct('<128e')
        tmp = fp16.with_suffix('.tmp')
        with (bench.WORK / 'data/base.fvecs').open('rb') as base, tmp.open('wb') as target:
            for chunk in iter(lambda: base.read(8192*record.size), b''):
                for row in record.iter_unpack(chunk):
                    if row[0] != 128 or any(row[101:]):
                        raise ValueError('Unexpected vector or padding')
                    target.write(encode.pack(*row[1:]))
        if tmp.stat().st_size != 2_000_000*128*2:
            raise ValueError('Unexpected row count')
        tmp.replace(fp16)
    return assets


def main():
    if platform.machine() != 'riscv64' or b'K3' not in Path('/proc/device-tree/model').read_bytes():
        raise RuntimeError('Requires K3')
    OUT.mkdir(parents=True, exist_ok=True)
    with (bench.STUDY / 'cpu8-layout.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        assets = prepare()
        inputs = [Path(__file__), bench.BINARY, Path(bench.__file__), assets/'rerank.fp16', assets/'truth.ids']
        manifest = '\n'.join(hashlib.file_digest(p.open('rb'), 'sha256').hexdigest()+'  '+p.name for p in inputs)
        fingerprint = OUT/'sha256.txt'
        if fingerprint.exists() and fingerprint.read_text() != manifest:
            raise RuntimeError('Inputs changed since previous execution')
        fingerprint.write_text(manifest)
        results = []
        for seed in (1,2,3):
            checks = {}
            order = METHODS[seed-1:] + METHODS[:seed-1]
            for method in order:
                bench.measure(OUT, 'turing', assets, 9216, method, seed, WIDTHS)
                rows, digests = read_process('turing', OUT/f'turing-{method}-{seed}.csv')
                results.extend(rows)
                checks.update(digests)
            for ef in WIDTHS:
                vector, matrix, faiss = (checks['turing', m, seed, ef] for m in METHODS)
                assert vector == matrix and set(vector) == set(faiss)
                assert set(map(int,vector)) == set(range(9344,9728))
                assert len({r['index_bytes'] for r in rows_for_pair(results, seed, ef)}) == 1
            write_csv(OUT/'process.csv', results)
        summary = []
        for method in METHODS:
            for ef in WIDTHS:
                group = [r for r in results if r['ef']==ef and r['method']==method]
                assert len(group)==3 and len({r['recall_pct'] for r in group})==1
                row = dict(dataset='turing', method=method, ef=ef, repeats=len(group))
                for field in ('recall_pct','qps','p95_us','index_bytes','query_rss_mib','ndis_mean','rerank_us'):
                    row[field] = median(r[field] for r in group)
                summary.append(row)
        write_csv(OUT/'summary.csv', summary)
        print('complete',flush=True)


def rows_for_pair(results, seed, ef):
    return [r for r in results if r['seed']==seed and r['ef']==ef and r['method'] in METHODS[:2]]


if __name__ == '__main__':
    main()
