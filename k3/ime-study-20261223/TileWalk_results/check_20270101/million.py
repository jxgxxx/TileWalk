from measure import out,c,record
import csv,time,subprocess,os,fcntl
from statistics import median
from pathlib import Path
folder=out/'gist1m'
queries=c.root/'rerun-maver-20261124/assets/gist-recovery/gist_query.clean.fvecs'
fp32=folder/'fp32.faiss'
EF=128

def run(name,start,mode,seed,budget,tag):
    args=[c.root/'build/ai_exec',out/'gist/serve','serve',960,fp32,queries,folder,start,'rvv_row_inline@20',seed,mode,EF]
    if mode=='measure':args.extend([tag,1])
    output=folder/(name+'.csv')
    if not output.exists():
        with output.with_suffix('.part').open('w') as f,output.with_suffix('.err').open('w') as log:
            subprocess.run(list(map(str,args)),stdout=f,stderr=log,env=dict(c.configured,SLAB=str(budget)),check=True)
        output.with_suffix('.part').replace(output)
    with output.open() as f:return list(csv.reader(f))

def bench():
    assert (folder/'READY').exists()
    rank=run('train',0,'train',17,1,'one')
    assert len(rank)>1 and sum(int(r[2]) for r in rank[1:])>0
    records=[];ref=None;tr=None;members={}
    for i,seed in enumerate([17,29,43]):
        plan=[(1,'one'),(1,'rvv'),(1,'exact'),(2,'rvv'),(2,'exact'),(4,'rvv'),(4,'exact')]
        if i==1:plan.reverse()
        if i==2:plan=plan[3:]+plan[:3]
        for b,tag in plan:
            name=f'run-{b}-{tag}-{seed}'
            rows=run(name,488,'measure',seed,b,tag)
            assert rows[-1]==['done','1']
            times=[int(r[3]) for r in rows if r[0]=='batch']
            trace=[r[1:4] for r in rows if r[0]=='trace']
            assert len(times)==3 and len(trace)==384
            if tr is None:tr=trace
            assert tr==trace,(name,'traversal')
            answers={}; latency={}
            for r in rows:
                if r[0]=='lat':
                    assert answers.setdefault(int(r[3]),r[5:])==r[5:]
                    latency.setdefault(int(r[3]),[]).append(int(r[4]))
            if ref is None:ref=answers
            assert ref==answers and set(answers)==set(range(616,1000)) and all(len(t)==3 for t in latency.values())
            total=sum(int(r[3]) for r in rows if r[0]=='trace');hit=sum(int(r[4]) for r in rows if r[0]=='trace')
            assert (tag=='one')==(hit==0)
            if tag!='one':assert members.setdefault(b,(hit,rows[0][1:5]))==(hit,rows[0][1:5])
            B=int(rows[0][1]);F=fp32.stat().st_size;size=int(rows[0][2]);assert size<=(F if b==1 else B*b)
            r=dict(dataset='GIST1M',dim=960,first=616,train_n=488,ef=EF,budget='One' if tag=='one' else ('F' if b==1 else f'{b}B'),backend={'one':'One','rvv':'RVV','exact':'IME'}[tag],seed=seed,F=F,B=B,index_bytes=size,eligible=total,served=hit,coverage_pct=100*hit/total,qps=384e9/median(times),p95_us=sorted(median(x) for x in latency.values())[364]/1000,recall_pct=sum(int(y[1]) for y in answers.values())/38.4)
            records.append(r);record('million_runs.csv',records)
            print(time.ctime(),name,r['coverage_pct'],r['qps'],r['recall_pct'],flush=True)
    print('COMPLETE',flush=True)
with (c.study/'cpu8-layout.lock').open('a') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX)
    bench()

