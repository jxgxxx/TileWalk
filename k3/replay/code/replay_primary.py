"""Prepare K3 layout inputs and rerun the primary table in a new directory."""
from pathlib import Path
import argparse
import csv
import hashlib
import os
import platform
import struct
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
K3 = ROOT / 'k3'
PROGRAM = K3 / 'hnsw-online-pack-20261211/input-layout-study/supplement-20261216/queue_novec'
VARIANTS = ['ime_full_tile_inline@20','rvv_neighborhood_inline@20','faiss_fp32']
SETTINGS = {'sift':(1000000,128,[56,64,88,112,144]),'deep':(1000000,96,[64,80,104,132]),'turing':(2000000,128,[160,640])}

def verify_inputs(inputs, dataset):
    for line in (ROOT/'INPUTS.sha256').read_text().splitlines():
        expected, name = line.split()
        if name.split('/')[0] != dataset:
            continue
        with (inputs/name).open('rb') as f:
            if hashlib.file_digest(f,'sha256').hexdigest() != expected:
                raise ValueError(name+' differs from the recorded input')

def restore_base(graph, base, count, dim):
    # Frozen Faiss HNSWFlat ends with a serialized IndexFlatL2 and the raw float rows.
    size = 4*dim
    with graph.open('rb') as source, base.open('xb') as out:
        source.seek(-size*count-45, os.SEEK_END)
        header = source.read(45)
        if struct.unpack_from('<4sIQ',header) != (b'IxF2',dim,count) or struct.unpack_from('<Q',header,37)[0]!=count*dim:
            raise ValueError('Unexpected IndexFlatL2 serialization')
        prefix = struct.pack('<I',dim)
        for _ in range(count):
            row = source.read(size)
            if len(row) != size:
                raise EOFError('Incomplete vector')
            out.write(prefix+row)

def run(name,*args):
    with name.with_suffix('.csv').open('xb') as out, name.with_suffix('.stderr').open('xb') as err:
        subprocess.run([str(K3/'build/ai_exec'),str(PROGRAM),*map(str,args)],stdout=out,stderr=err,check=True)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('inputs',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('dataset',choices=SETTINGS)
    args = parser.parse_args()
    if platform.machine()!='riscv64' or b'K3' not in Path('/proc/device-tree/model').read_bytes():
        sys.exit('Performance measurements require the K3 board.')
    if not __debug__:
        sys.exit('Run with assertions enabled.')
    verify_inputs(args.inputs,args.dataset)
    count,dim,widths = SETTINGS[args.dataset]
    inputs = args.inputs.resolve()/args.dataset
    out = args.output.resolve()/args.dataset
    out.mkdir(exist_ok=False,parents=True)
    assets = out/'assets'
    assets.mkdir()
    queries = inputs/'query.fvecs'
    graph = out/'graph.faiss'
    graph.symlink_to(inputs/'graph.faiss')
    restore_base(graph,out/'base.fvecs',count,dim)
    for var in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
        os.environ[var]='1'
    os.environ['FAISS_SIMD_LEVEL']='RISCV_RVV'
    for mode in ('large','rerank'):
        run(out/mode,'prepare-supplement',dim,graph,queries,assets,9216,mode)
    for seed in [1,2,3]:
        for label in VARIANTS[seed-1:]+VARIANTS[:seed-1]:
            file = out/f'{args.dataset}-{label}-{seed}'
            run(file,'serve',dim,graph,queries,assets,9216,label,seed,'measure',*[1000+w for w in widths])
    sys.path.insert(0,str(ROOT/'recorded'))
    import audit_queue
    summary=audit_queue.summarize(out,{'scalar':out},len(widths)*9)
    reference=ROOT/'recorded/results/queue-unified-20261218/audit-summary.csv'
    with reference.open() as fp:
        expected={(r['dataset'],r['ef'],r['method']):r for r in csv.DictReader(fp) if r['mode']!='direct'}
    for row in summary:
        fixed=expected[args.dataset,str(row['ef']),row['method']]
        if fixed['digest']!=row['digest'] or int(fixed['index_bytes'])!=row['index_bytes']:
            raise ValueError('Trace or size differs for '+str(row['ef'])+' '+row['method'])
    print('Results written to',out/'audit-summary.csv')

if __name__=='__main__':
    main()
