from pathlib import Path
from collections import defaultdict
from statistics import median
import csv, hashlib, sys, os
os.chdir(Path(__file__).resolve().parent)
counts = {'sift':64,'deep':80,'turing':640}
performance = ['cycles','instructions','l1_reads','l1_misses','backend','frontend','branches','branch_misses']
phases = ['prep_us','dot_us','restore_us','submit_us','rerank_us']
ref_answers = {}
ref_traces = {}
layouts = {}
runs = []
windows = []

def write(name, data):
    with Path(name+'.csv').open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)

def digest(data):
    return hashlib.sha256(repr(sorted(data.items())).encode()).hexdigest()

def audit(file):
    ds,start,b,method,seed = file.stem.split('-')
    start,b,seed = int(start),int(b),int(seed)
    block=(ds,start)
    queries=set(range(start+128,start+512))
    samples=defaultdict(dict)
    batch=defaultdict(dict)
    traces={}
    answers={}
    perf=[]
    phase=[]
    finished=[]
    with file.open() as f:
        for kind,*values in csv.reader(f):
            z=list(map(int,values))
            if kind=='meta':
                base,size,nodes,membership,peak,build=z
                assert not b or size<=b*base
                if not method.startswith('old'):
                    family={'same':'round','rvv':'exact','fixedrvv':'fixedime'}.get(method,method)
                    key=ds,b,family
                    assert layouts.setdefault(key,(membership,nodes))==(membership,nodes)
                    size_key=ds,b,'size',('same' if method=='same' else family)
                    assert layouts.setdefault(size_key,size)==size
            elif kind=='lat':
                w,r,q,t,*answer=z
                assert q in queries and t>0 and (r,q) not in samples[w]
                samples[w][r,q]=t
                assert answers.setdefault(q,answer)==answer
            elif kind=='batch':
                w,r,t,rss=z
                assert t>0 and r not in batch[w]
                batch[w][r]=t,rss
            elif kind=='trace':
                q,h,total,served,rows=z
                assert q not in traces and h and 0<=served<=total
                traces[q]=(h,total,served,rows)
            elif kind=='perf':
                r,n,enabled,running,*events=z
                assert n==len(events)==8 and enabled==running>0 and min(events)>0
                perf.append(events)
                windows.append(dict(file=file.name,repeat=r,enabled_ns=enabled,running_ns=running,**dict(zip(performance,events))))
            elif kind=='stage':
                phase=z
            elif kind=='done':
                finished.append(z[0])
            else:raise ValueError(kind)
    assert set(traces)==set(answers)==queries and sorted(batch)==sorted(samples)==finished
    ah=digest(answers)
    th=digest({q:v[:2] for q,v in traces.items()})
    assert ref_answers.setdefault(block,ah)==ah and ref_traces.setdefault(block,th)==th, file
    is_diag=b==4 and method in ['round','same','exact','rvv']
    assert len(perf)==3*is_diag and len(phase)==5*is_diag
    total,served,rows=[sum(t[i] for t in traces.values()) for i in [1,2,3]]
    if method.startswith('old'):
        assert not b
        served=total
    for w in finished:
        assert set(batch[w])=={0,1,2} and len(samples[w])==1152
        elapsed=median(t for t,rss in batch[w].values())
        lat=sorted(median(samples[w][i,q] for i in range(3))/1000 for q in queries)
        out=dict(ds=ds,first=start+128,budget=b,method=method,workers=w,seed=seed,ef=counts[ds],
            recall_pct=sum(a[1] for a in answers.values())/38.4,base_bytes=base,index_bytes=size,
            rss_kib=median(rss for t,rss in batch[w].values()),load_build_peak_kib=peak,load_build_s=build/1e9,
            qps=384e9/elapsed,p50_us=lat[191],p95_us=lat[364],p99_us=lat[380],
            active_per_q=total/384,covered_pct=served*100/total,fallback_per_q=(total-served)/384,
            ime_rows_per_q=(rows/384 if not method.startswith('old') else ''),
            answer_digest=ah,trace_digest=th)
        for i,key in enumerate(performance):
            out[key]=median(v[i] for v in perf)/384 if perf and w==1 else ''
        for i,key in enumerate(phases):
            out[key]=phase[i]/384000 if phase and w==1 else ''
        runs.append(out)

for file in sorted(Path('raw').glob('*.csv')):
    audit(file)
if '--partial' not in sys.argv:
    import json
    def jobs():return json.loads(Path("jobs.json").read_text())
    expected={(ds,start+128,b,m,seed,w) for ds,start,b,m,seed,maxw in jobs() for w in (1,2,4) if w<=maxw}
    actual={(r['ds'],r['first'],r['budget'],r['method'],r['seed'],r['workers']) for r in runs}
    assert actual==expected,(expected-actual,actual-expected)
write('runs',runs)
write('hardware_windows',windows)
keys=['ds','first','budget','workers','method']
groups=defaultdict(list)
for r in runs:groups[tuple(r[k] for k in keys)].append(r)
summary={}
for key,group in groups.items():
    item=dict(zip(keys,key),processes=len(group))
    for name,value in group[0].items():
        if name in keys or name in ['seed','answer_digest','trace_digest']:continue
        item[name]=median(r[name] for r in group) if value!='' else ''
    summary[key]=item
write('summary',list(summary.values()))
pairs=[]
for key,item in sorted(summary.items()):
    if key[-1]!='exact':continue
    for ref in ['rvv','round','same','fixedime','fixedrvv','oldime','oldrvv']:
        other=key[:-1]+(ref,)
        if other not in summary:continue
        ctrl=summary[other]
        assert item['recall_pct']==ctrl['recall_pct']
        tests={r['seed']:r for r in groups[key]}
        refs={r['seed']:r for r in groups[other]}
        both=sum(tests[s]['qps']>refs[s]['qps'] and tests[s]['p95_us']<refs[s]['p95_us'] for s in tests.keys() & refs.keys())
        pair=dict(zip(keys[:-1],key[:-1]),baseline=ref,qps_gain_pct=100*(item['qps']/ctrl['qps']-1),
             both_improved=both,paired_processes=len(tests.keys() & refs.keys()))
        for metric in ['p50_us','p95_us','p99_us','index_bytes','rss_kib']:
            pair[metric+'_saved_pct']=100*(1-item[metric]/ctrl[metric])
        pairs.append(pair)
if pairs:write('comparisons',pairs)
print('checked files, configurations, blocks, perf windows',len(list(Path('raw').glob('*.csv'))),len(runs),len(ref_traces),len(windows))
