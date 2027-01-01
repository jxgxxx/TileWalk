from measure import c, out, cap, record, load
from statistics import median
from pathlib import Path
import os, fcntl, time, subprocess, csv, sys

def getfile(name, cmd,env):
    directory=out/'extra'
    directory.mkdir(exist_ok=True)
    file=directory/(name+'.csv')
    if not file.exists():
        with file.with_suffix('.part').open('w') as f,file.with_suffix('.err').open('w') as err:
            subprocess.run(list(map(str,cmd)),stdout=f,stderr=err,check=True,env=env)
        file.with_suffix('.part').replace(file)
    with file.open() as f:return list(csv.reader(f))

def diagnostic():
    searches=[]; kernels=[]
    for ds,start,*_ in cap.POINTS[:4]:
        hashes=set()
        for b,method in [('faiss','faiss_fp32'),('sq8','faiss_sq8')]:
            data=c.replay/'inputs'/ds
            widths=[cap.REFERENCES[ds,start][v][0] for v in ('faiss','sq8')]
            cmd=[c.root/'build/ai_exec',out/'diag','serve',c.external.settings[ds][0],data/'graph.faiss',data/'query.fvecs',c.work/f'{ds}-{start}',start,method,61,'measure',*widths]
            rows=getfile(f'diag-{ds}-{start+128}-{b}',cmd,c.configured)
            for r in rows:
                if r[0]=='search':
                    hashes.add(r[5]);searches.append(dict(dataset=ds,first=start+128,backend=b,ef=r[1],hits=r[2],ndis_per_q=int(r[3])/384,hops_per_q=int(r[4])/384,graph_hash=r[5]))
            for span in (64,1000000):
                for batch in (1,4):
                    values=[float(r[4]) for r in rows if r[0]=='distance' and int(r[1])==span and int(r[2])==batch]
                    assert len(values)==5
                    kernels.append(dict(dataset=ds,first=start+128,backend=b,span=span,batch=batch,ns_per_distance=median(values)))
            print(time.ctime(),'diag',ds,start,b,searches[-2:],flush=True)
        assert len(hashes)==1
        record('sq8_work.csv',searches);record('sq8_distance.csv',kernels)

def multi():
    records=[]; results={};paths={};served={}
    for seed in (17,29):
        for ds,dim,ef in [('sift',128,64),('deep',96,80)]:
            plans=[(4,'one'),(4,'rvv'),(4,'exact'),(0,'exact'),(0,'rvv')]
            if seed==29:plans.reverse()
            for b,tag in plans:
                folder=c.work.parent/'generalization'/f'{ds}-16'
                cmd=[c.root/'build/ai_exec',out/'multi','serve',dim,folder/'graph.faiss',c.replay/'inputs'/ds/'query.fvecs',folder,5632,'rvv_row_inline@20',seed,'measure',ef,tag,4]
                rows=getfile(f'mt-{ds}-{b}-{tag}-{seed}',cmd,dict(c.configured,SLAB=str(b)))
                assert rows[-1]==['done','4']
                trace=[r[1:4] for r in rows if r[0]=='trace']
                assert len(trace)==384 and paths.setdefault(ds,trace)==trace
                total=sum(int(r[3]) for r in rows if r[0]=='trace'); hit=sum(int(r[4]) for r in rows if r[0]=='trace')
                assert (tag=='one')==(hit==0) and (b!=0 or total==hit)
                if tag!='one':assert served.setdefault((ds,b),(hit,rows[0][1:5]))==(hit,rows[0][1:5])
                for w in (1,2,4):
                    times=[int(r[3]) for r in rows if r[0]=='batch' and int(r[1])==w]
                    latency={}
                    for r in rows:
                        if r[0]=='lat' and int(r[1])==w:
                            key=ds,r[3]
                            assert results.setdefault(key,r[5:])==r[5:]
                            latency.setdefault(r[3],[]).append(int(r[4]))
                    assert len(times)==3 and len(latency)==384 and all(len(t)==3 for t in latency.values())
                    tail=sorted(median(t) for t in latency.values())[364]/1000
                    records.append(dict(dataset=ds,first=5760,budget='One' if tag=='one' else ('4B' if b else 'Full'),backend={'one':'One','rvv':'RVV','exact':'IME'}[tag],seed=seed,workers=w,ef=ef,qps=384e9/median(times),p95_us=tail,recall_pct=sum(int(results[ds,k][1]) for k in latency)/38.4,coverage_pct=100*hit/total,index_bytes=rows[0][2]))
                record('workers_runs.csv',records)
                print(time.ctime(),'multi',ds,b,tag,seed,round(records[-1]['qps'],2),flush=True)
    assert len(records)==60

with (c.study/'cpu8-layout.lock').open('a') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX)
    for task in sys.argv[1:]:
        {'diag':diagnostic,'multi':multi}[task]()
        print(task,'COMPLETE',flush=True)
