"""K3 fixed-stride validation. Single-copy variants share one executable with both replica controls."""
from collections import defaultdict
import csv
import hashlib
import json
import os
from pathlib import Path
import re
from statistics import median
import subprocess
import time
from layouts import BASE, WORK, check, freeze, get_lock

ROOT = Path('/opt/tilewalk')
REPLAY = ROOT / 'replay'
OUT = WORK / 'strong32'
BENCH = OUT / 'build/bench'
LAUNCHER = ROOT / 'build/ai_exec'
HISTORY = REPLAY / 'code/recorded/results/holdouts-20261218/summary.csv'
SPECS = {'sift':(128,64), 'deep':(96,80)}
SINGLE = ('single', 'prefetch', 'bfs', 'bfs_prefetch')
ALL = SINGLE + ('fullrvv','fullime')
METHODS = {'fullrvv':'rvv_neighborhood_inline@20', 'fullime':'ime_full_tile_inline@20'}
CALIBRATION = 3072
TESTS = (5632,6656)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, rows):
    tmp = path.with_suffix('.tmp')
    with tmp.open('w',newline='') as handle:
        writer = csv.DictWriter(handle,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def assets(ds,start):
    if start != CALIBRATION:
        return REPLAY/'holdouts/assets'/f'{ds}-{start}'
    return BASE/'assets'/f'{ds}-16-{start}'


def jobs():
    # Choose the fastest single-copy baseline on a disjoint, previously observed block.
    for seed in (11,12):
        for ds in SPECS:
            yield ds,CALIBRATION,seed,SINGLE if seed == 11 else SINGLE[::-1]
    # Balance the positions across the two held-out blocks. Seeds match Fig. 6.
    for seed in (1,2,3):
        rotation = 2*(seed-1)
        order = ALL[rotation:]+ALL[:rotation]
        for ds in SPECS:
            yield ds,TESTS[0],seed,order
            yield ds,TESTS[1],seed,order[::-1]


def prepare():
    (OUT/'raw').mkdir(parents=True,exist_ok=True)
    sources = [BENCH,LAUNCHER,HISTORY,Path(__file__)]
    meta={}
    for ds in SPECS:
        for offset in (CALIBRATION, *TESTS):
            folder=assets(ds,offset)
            files=['graph.faiss','rows','rerank.fp16','truth.ids']
            if offset != CALIBRATION:
                files+=['full.tiles','neighborhood.rows']
            if offset != CALIBRATION:
                for filename in ('full.tiles','neighborhood.rows'):
                    check((folder/filename).stat().st_size==32000000*(SPECS[ds][0]+16),folder,'fixed stride')
            for path in [folder/f for f in files]+[REPLAY/'inputs'/ds/'query.fvecs']:
                meta[str(path)]=(str(path.resolve(strict=True)),path.stat().st_size,path.stat().st_mtime_ns)
    design=dict(jobs=list(jobs()),inputs=meta,sha256={str(f):digest(f) for f in sources},specs=SPECS,
                calibration_rule='largest median batch QPS on 3200-3583 for each collection',
                profile='single thread, fixed 32 slots for both replica controls, FP16 rerank 20, queue mode 1')
    freeze(OUT/'design.json',json.dumps(design,indent=2,sort_keys=True).encode())
    with HISTORY.open() as stream:
        return {(r['dataset'],int(r['start']),r['method']):r for r in csv.DictReader(stream)
                if r['method'] in ('single','fullrvv','fullime')}


def parse(ds,start,seed,label,position,csv_path,log,historical):
    width=SPECS[ds][1]
    error=log.read_text()
    bfs=int(label.startswith('bfs'))
    pf=int('prefetch' in label)
    check(f'row_control bfs={bfs} prefetch={pf} map_bytes={bfs*4000000} ' in error,log,'runtime controls')
    check(error.count(f'queue {width} 1 0 4096 0 4096 0 0')==3,log,'queue alignment')
    info={k:int(v) for k,v in re.findall(r'(query_rss_kib|index_bytes|rounds|heldout_count|heldout_start)=(\d+)',error)}
    check(info['rounds']==6 and info['heldout_count']==384 and info['heldout_start']==start+128,log,'sampling')
    answers,diag,batches,latency={},{},{},{}
    order=[]
    with csv_path.open() as stream:
        for r in csv.DictReader(stream):
            q,rep,ns=int(r['query_id']),int(r['round']),int(r['total_ns'])
            check(int(r['ef'])==width,csv_path,'search width')
            if r['kind']=='latency':
                result=(int(r['hits']),r['answer_hash'])
                check(answers.setdefault(q,result)==result and ns>0 and rep in range(6) and (q,rep) not in latency,csv_path,q)
                latency[q,rep]=ns
                order.append((rep,q))
            elif r['kind']=='throughput':
                check(ns>0 and rep not in batches,csv_path,'batch')
                batches[rep]=(ns,r['answer_hash'])
            elif r['kind']=='diagnostic':
                check(q not in diag and answers[q][1]==r['answer_hash'],csv_path,'diagnostic',q)
                diag[q]=tuple(r[k] for k in ('trace_hash','nhops','ndis','candidates'))
            else:
                raise RuntimeError((csv_path,r['kind']))
    ids=set(range(start+128,start+512))
    check(set(diag)==set(answers)==ids and len(latency)==2304 and set(batches)=={0,1,2},csv_path,'missing data')
    trace=hashlib.sha256(str((sorted(answers.items()),sorted(diag.items()))).encode()).hexdigest()
    sample=hashlib.sha256(str((order,[batches[j][1] for j in range(3)])).encode()).hexdigest()
    ref='single' if label in SINGLE else label
    if start in TESTS:
        record=historical[ds,start+128,ref]
        check(trace==record['digest'],csv_path,'differs from original traversal',trace,record['digest'])
        expected=int(record['bytes'])+(4000000 if label.startswith('bfs') else 0)
        check(info['index_bytes']==expected,csv_path,'index bytes',info['index_bytes'],expected)
    p95=sorted(median(latency[q,r] for r in range(6)) for q in ids)[364]/1000
    ns=median(t for t,_ in batches.values())
    return dict(dataset=ds,first=start+128,ef=width,seed=seed,position=position,variant=label,
                qps=384e9/ns,mean_us=ns/384000,p95_us=p95,recall_pct=sum(v[0] for v in answers.values())/38.4,
                index_bytes=info['index_bytes'],rss_kib=info['query_rss_kib'],digest=trace,order_digest=sample,
                raw=csv_path.name,raw_sha256=digest(csv_path))


def measure(ds,start,seed,label,position,historical):
    folder=assets(ds,start)
    inputs=REPLAY/'inputs'/ds
    dim,ef=SPECS[ds]
    cmd=[LAUNCHER,BENCH,'serve',dim,inputs/'graph.faiss',inputs/'query.fvecs',folder,start,
         METHODS.get(label,'rvv_row_inline@20'),seed,'measure',1000+ef]
    env=dict(PATH=os.environ['PATH'],OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',
             BLIS_NUM_THREADS='1',FAISS_SIMD_LEVEL='RISCV_RVV',LC_ALL='C')
    if 'LD_LIBRARY_PATH' in os.environ:
        env['LD_LIBRARY_PATH']=os.environ['LD_LIBRARY_PATH']
    if label.startswith('bfs'):
        env['ROW_BFS']='1'
    if 'prefetch' in label:
        env['ROW_PREFETCH']='1'
    path=OUT/'raw'/f'{ds}-{start}-{seed}-{label}.csv'
    log=path.with_suffix('.stderr')
    if not path.exists():
        check(not (OUT/'COMPLETE').exists(),path,'archive incomplete')
        tmp=path.with_suffix('.tmp')
        with tmp.open('wb') as stdout,log.open('wb') as stderr:
            subprocess.run(list(map(str,cmd)),stdout=stdout,stderr=stderr,env=env,check=True)
        tmp.replace(path)
    return parse(ds,start,seed,label,position,path,log,historical)


def main():
    with get_lock():
        historical=prepare()
        records=[]
        pick={}
        signatures={}
        for ds,start,seed,order in jobs():
            if start in TESTS and not pick:
                for name in SPECS:
                    rates={label:median(r['qps'] for r in records if r['dataset']==name and r['variant']==label) for label in SINGLE}
                    pick[name]=max(rates,key=rates.get)
                freeze(OUT/'selection.json',json.dumps(pick,indent=2,sort_keys=True).encode())
                print('Calibration selection',pick,flush=True)
            group=[]
            for pos,label in enumerate(order):
                row=measure(ds,start,seed,label,pos,historical)
                check(signatures.setdefault((ds,start),row['digest'])==row['digest'],ds,start,label,'changed workload')
                group.append(row)
            check(len({r['order_digest'] for r in group})==1,ds,start,seed,'batch order')
            records.extend(group)
            save(OUT/'runs.csv',records)
            print(time.ctime(),len(records),'of 88',ds,start+128,seed,{r['variant']:round(r['qps'],1) for r in group},flush=True)
        check(len(records)==88,'missing measurements')
        groups=defaultdict(list)
        for r in records:
            groups[r['dataset'],r['first'],r['variant']].append(r)
        summary=[]
        for (ds,first,variant),rows in groups.items():
            entry=dict(dataset=ds,first=first,variant=variant,n=len(rows),selected_single=int(pick[ds]==variant))
            for key in ('qps','mean_us','p95_us','recall_pct','index_bytes','rss_kib'):
                entry[key]=median(r[key] for r in rows)
            summary.append(entry)
        save(OUT/'summary.csv',summary)
        freeze(OUT/'COMPLETE',b'88 processes, 16 calibration and 72 test, 4 historical digests matched\n')
        print('COMPLETE',flush=True)


if __name__=='__main__':
    main()
