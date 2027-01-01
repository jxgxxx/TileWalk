"""Prepare matched M16 data for a six-block sensitivity check, on K3 only."""
from pathlib import Path
import hashlib
import json
import os
import struct
import subprocess
from layouts import BASE, WORK, BLOCKS, hw, check, get_lock, freeze
from strong_single import REPLAY

EXTRA=(5632,6656,9216)
ALL_STARTS=BLOCKS+EXTRA
DIR=WORK/'expanded'
TRUTH=BASE.parent/'unified/truth'


def exact_truth(ds,start):
    if start in BLOCKS:
        return WORK/'assets'/f'{ds}-16-{start}'/'truth.ids'
    if start==9216:
        source=REPLAY/'outputs'/ds
        check('query_start=9216 truth_count=512' in (source/'large.stderr').read_text(),ds,'source offset')
        return source/'assets/truth.ids'
    if ds!='turing':
        return REPLAY/'holdouts/assets'/f'{ds}-{start}'/'truth.ids'
    folder=DIR/'truth'/f'{ds}-{start}'
    folder.mkdir(parents=True,exist_ok=True)
    truth=folder/'truth.ids'
    if not (folder/'DONE').exists():
        incoming=REPLAY/'inputs'/ds
        cmd=[hw.LAUNCHER,TRUTH,'prepare-decision',128,incoming/'graph.faiss',incoming/'query.fvecs',folder,start]
        env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
        print(hw.utc_now(),ds,start,'begin exact top ten',flush=True)
        with (folder/'run.log').open('wb') as log:
            subprocess.run(list(map(str,cmd)),env=env,check=True,stdout=log,stderr=subprocess.STDOUT)
        check(truth.stat().st_size==40960,truth,'missing entries')
        freeze(folder/'DONE',hw.sha256(truth).encode())
    check(hw.sha256(truth)==(folder/'DONE').read_text(),truth,'digest')
    return truth


def prepare():
    DIR.mkdir(exist_ok=True)
    splits=[]
    for ds,(dim,ef) in hw.DATASETS.items():
        data=WORK/'assets'/f'{ds}-16-3072'
        payload=(data/'query.fvecs').read_bytes()
        stride=4*(dim+1)
        check(len(payload)==10000*stride,ds,'wrong query set')
        query=[payload[k:k+stride] for k in range(0,len(payload),stride)]
        training=set(query[:2048])
        prior=set()
        for start in ALL_STARTS:
            q=query[start+128:start+512]
            target=DIR/'assets'/f'{ds}-16-{start}'
            target.mkdir(parents=True,exist_ok=True)
            for name in ('graph.faiss','query.fvecs','rows','rerank.fp16'):
                hw.link_file(data/name,target/name)
            truth=exact_truth(ds,start)
            results=list(struct.iter_unpack('<10q',truth.read_bytes()))
            n=2000000 if ds=='turing' else 1000000
            check(len(results)==512 and all(len(set(row))==10 and min(row)>=0 and max(row)<n for row in results),ds,start,'invalid ids')
            hw.link_file(truth,target/'truth.ids')
            splits.append(dict(dataset=ds,first=start+128,last=start+511,unique=len(set(q)),
                               overlap_training=len(set(q)&training),overlap_previous=len(set(q)&prior),
                               query_sha256=hashlib.sha256(b''.join(q)).hexdigest(),truth_sha256=hw.sha256(truth),
                               truth=str(truth.resolve()),ef=ef))
            prior.update(q)
            hw.save_csv(DIR/'queries.csv',splits)
            print(hw.utc_now(),ds,start+128,'distinct seen',len(prior),'training overlap',len(prior&training),flush=True)
    check(len(splits)==18,'query ranges')
    freeze(DIR/'PREPARED',json.dumps(dict(queries=hw.sha256(DIR/'queries.csv'),driver=hw.sha256(Path(__file__)),truth=hw.sha256(TRUTH))).encode())


if __name__=='__main__':
    with get_lock():
        prepare()
