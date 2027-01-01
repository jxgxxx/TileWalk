"""Fixed 32-row comparison with full BFS graph renumbering. Allow genuine ID tie changes and count them."""
import csv
import json
from pathlib import Path
import re
from statistics import median
import subprocess
import time
from build_physical import build
from layouts import WORK, get_lock, check, freeze
from strong_single import SPECS, LAUNCHER, REPLAY, TESTS, METHODS, assets, digest, save

DEST=WORK/'physical'
LABELS=('single','physical','prefetch','physical_prefetch','fullrvv','fullime')


def schedule():
    for seed in (1,2):
        for ds in SPECS:
            for start in TESTS:
                reverse = (seed==2) != (start==TESTS[1])
                yield ds,start,seed,LABELS[::-1] if reverse else LABELS


def samples(path,first,width):
    queries=range(first,first+384)
    answers,trace,times,batches={},{},{},{}
    order=[]
    with path.open() as f:
        for r in csv.DictReader(f):
            check(int(r['ef'])==width,path,'width')
            rep,q,ns=int(r['round']),int(r['query_id']),int(r['total_ns'])
            if r['kind']=='latency':
                order.append((rep,q))
                val=(int(r['hits']),r['answer_hash'])
                check(q in queries and rep in range(6) and (rep,q) not in times and ns>0,path,'sample')
                check(answers.setdefault(q,val)==val,path,'answers unstable')
                times[rep,q]=ns
            elif r['kind']=='diagnostic':
                check(q not in trace and q in queries and r['answer_hash']==answers[q][1],path,'trace')
                trace[q]=tuple(r[key] for key in ('trace_hash','nhops','ndis','candidates'))
            elif r['kind']=='throughput':
                check(ns>0 and rep not in batches and rep in range(3),path,'batch')
                batches[rep]=(ns,r['answer_hash'])
            else:
                raise ValueError((path,r['kind']))
    check(len(trace)==384 and len(answers)==384 and len(times)==2304 and len(batches)==3,path,'short run')
    p95=sorted(median(times[p,q] for p in range(6)) for q in queries)[364]/1000
    return answers,trace,order,batches,p95


def run(bench,ds,start,seed,variant,position,reference):
    dim,ef=SPECS[ds]
    is_physical=int(variant.startswith('physical'))
    prefetch=int('prefetch' in variant)
    input_dir=REPLAY/'inputs'/ds
    cmd=[LAUNCHER,bench,'serve',dim,input_dir/'graph.faiss',input_dir/'query.fvecs',assets(ds,start),start,
         METHODS.get(variant,'rvv_row_inline@20'),seed,'measure',1000+ef]
    out=DEST/'raw'/f'{ds}-{start}-{seed}-{variant}.csv'
    log=out.with_suffix('.stderr')
    if not out.exists():
        check(not (DEST/'COMPLETE').exists(),out,'missing archived run')
        env=dict(PATH='/usr/local/bin:/usr/bin:/bin',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
                 MKL_NUM_THREADS='1',BLIS_NUM_THREADS='1',FAISS_SIMD_LEVEL='RISCV_RVV',LC_ALL='C',
                 ROW_PHYSICAL=str(is_physical),ROW_PREFETCH=str(prefetch))
        tmp=out.with_suffix('.tmp')
        with tmp.open('wb') as f, log.open('wb') as err:
            subprocess.run(list(map(str,cmd)),stdout=f,stderr=err,env=env,check=True)
        tmp.replace(out)
    text=log.read_text()
    check(f'physical_control physical={is_physical} map_bytes={4000000*is_physical}' in text,out,'physical switch')
    check(f'row_control bfs={is_physical} prefetch={prefetch} ' in text,out,'prefetch')
    check(text.count(f'queue {ef} 1 0 4096 0 4096 0 0')==3,out,'queue')
    size=int(re.search(r'index_bytes=(\d+)',text)[1])
    expected=(544258321 if ds=='sift' else 448258321) + is_physical*4000000
    if variant in METHODS:
        expected+=32000000*(dim+16)
    check(size==expected,out,'index size',expected,size)
    ans,traces,order,batches,p95=samples(out,start+128,ef)
    ans0,traces0,order0,batches0,_=reference
    check(order==order0,out,'different query order')
    changed_answers=sum(ans[q]!=ans0[q] for q in ans)
    changed_traces=sum(traces[q]!=traces0[q] for q in traces)
    if not is_physical:
        check(changed_answers==changed_traces==0,out,'original-ID control changed')
    if not changed_answers:
        check(all(batches[i][1]==batches0[i][1] for i in batches),out,'batch answers')
    mean_ns=median(ns for ns,_ in batches.values())
    return dict(dataset=ds,first=start+128,seed=seed,position=position,ef=ef,variant=variant,
                qps=384e9/mean_ns,mean_us=mean_ns/384000,p95_us=p95,recall_pct=sum(v[0] for v in ans.values())/38.4,
                changed_answers=changed_answers,changed_traces=changed_traces,index_bytes=size,
                rss_kib=int(re.search(r'query_rss_kib=(\d+)',text)[1]),raw=out.name,raw_sha256=digest(out))


def main():
    with get_lock():
        check((WORK/'strong32/COMPLETE').is_file(),'missing validated fixed 32 controls')
        bench=build()
        (DEST/'raw').mkdir(exist_ok=True)
        sources=[Path(__file__),WORK/'strong_single.py',WORK/'strong32/design.json',bench]
        design=dict(schedule=list(schedule()),sha256={str(f):digest(f) for f in sources},
                    protocol='BFS permutes all HNSW levels and vectors, translating top 20 to original IDs before FP16 reranking')
        freeze(DEST/'design.json',json.dumps(design,sort_keys=True,indent=2).encode())
        results=[]
        for ds,start,seed,order in schedule():
            base=WORK/'strong32/raw'/f'{ds}-{start}-{seed}-single.csv'
            ref=samples(base,start+128,SPECS[ds][1])
            group=[run(bench,ds,start,seed,v,p,ref) for p,v in enumerate(order)]
            for label in ('physical','single'):
                paired=[r for r in group if r['variant'] in (label,label+'_prefetch' if label=='physical' else 'prefetch')]
                check(len(paired)==2 and all(paired[0][k]==paired[1][k] for k in ('changed_traces','changed_answers','recall_pct')),ds,start,'prefetch')
            results.extend(group)
            save(DEST/'runs.csv',results)
            print(time.ctime(),len(results),'of 48',ds,start+128,seed,{r['variant']:(round(r['qps'],1),r['changed_traces'],r['changed_answers']) for r in group},flush=True)
        check(len(results)==48,'incomplete')
        freeze(DEST/'COMPLETE',b'48 processes across four points, canonical IDs compared to original controls\n')
        print('COMPLETE',flush=True)


if __name__=='__main__':
    main()
