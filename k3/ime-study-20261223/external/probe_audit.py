from pathlib import Path
from collections import defaultdict
from statistics import median
import csv,json,sys,os
root=Path(__file__).resolve().parent
os.chdir(root)

def digest(data):
    h=14695981039346656037
    for key,value in sorted(data.items()):
        h=((h ^ key)*1099511628211)&((1<<64)-1)
        if isinstance(value,tuple):
            for item in value:h=((h^item)*1099511628211)&((1<<64)-1)
        else:h=((h^value)*1099511628211)&((1<<64)-1)
    return h

def write(name,rows):
    if not rows:return
    with Path(name+'.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

jobs=json.loads(Path('extra.json').read_text())
allruns=[];byconfig=defaultdict(list);bytrace={}
for job in jobs:
    ds,start,key,budget,rerank,seed,widths=job
    path=Path('extra')/f'{ds}-{start}-{key}-{budget}-{rerank}-{seed}.csv'
    if '--partial' in sys.argv and not path.exists():continue
    batches=defaultdict(dict);samples=defaultdict(dict);answers=defaultdict(dict);traces=defaultdict(dict);done=[];meta=None
    with path.open() as f:
        for kind,*values in csv.reader(f):
            z=list(map(int,values))
            if kind=='meta':meta=z
            elif kind=='batch':
                ef,r,t,rss=z;assert r not in batches[ef] and t>0 and rss>0;batches[ef][r]=(t,rss)
            elif kind=='lat':
                ef,r,q,t,h,hits=z;assert t>0 and 0<=hits<=10 and (r,q) not in samples[ef]
                samples[ef][r,q]=t;assert answers[ef].setdefault(q,(h,hits))==(h,hits)
            elif kind=='trace':
                ef,q,h,total,served,rows,seen,kept,before,lost,gained,ndis=z
                assert q not in traces[ef] and 0<=served<=total and 0<=before<=kept<=seen<=10
                assert before-lost+gained==answers[ef][q][1]<=kept
                assert rerank or (kept==before and lost==gained==0)
                traces[ef][q]=(h,total,served,rows,seen,kept,before,lost,gained,ndis)
            elif kind=='done':done.append(z[0])
            else:raise ValueError(kind)
    assert meta and done==widths and set(batches)==set(samples)==set(answers)==set(widths)
    assert set(traces)==set(widths)
    for ef in widths:
        qset=set(range(start+128,start+512))
        assert set(answers[ef])==qset and set(traces[ef])==qset
        assert set(batches[ef])=={0,1,2} and len(samples[ef])==1152
        td=digest({q:(v[0],v[1],v[9]) for q,v in traces[ef].items()})
        ad=digest(answers[ef])
        family=(ds,start,key[:-3],ef)
        method=key[-3:]
        identity=(td,ad)
        assert (family,method) not in bytrace
        bytrace[family,method]=identity
        lat=sorted(median(samples[ef][r,q] for r in range(3))/1e3 for q in qset)
        hits=sum(v[1] for v in answers[ef].values())
        basebytes=meta[0];size=meta[1];rss=median(x[1] for x in batches[ef].values())
        row=dict(ds=ds,first=start+128,encoding=key[:-3],method=method,ef=ef,rerank=rerank,seed=seed,
            recall_pct=hits*100/3840,hits=hits,qps=384e9/median(x[0] for x in batches[ef].values()),
            p50_us=lat[191],p95_us=lat[364],p99_us=lat[380],index_bytes=size,rss_kib=rss,
            index_gb=size/1e9,rss_gb=rss*1024/1e9,answer_digest=ad,trace_digest=td,
            scored_hits=sum(v[4] for v in traces[ef].values()),shortlist_hits=sum(v[5] for v in traces[ef].values()),
            pre_rerank_hits=sum(v[6] for v in traces[ef].values()),lost_hits=sum(v[7] for v in traces[ef].values()),
            gained_hits=sum(v[8] for v in traces[ef].values()),mean_ndis=sum(v[9] for v in traces[ef].values())/384)
        row['outside_shortlist']=row['scored_hits']-row['shortlist_hits']
        row['inside_shortlist_missed']=row['shortlist_hits']-hits
        byconfig[ds,start+128,key,budget,rerank,ef].append(row);allruns.append(row)

summary=[]
for key,rows in byconfig.items():
    if '--partial' not in sys.argv:assert sorted(r['seed'] for r in rows)==[17,29]
    r=dict(rows[0]);del r['seed'];r['processes']=len(rows)
    for col in ['recall_pct','qps','p50_us','p95_us','p99_us','index_bytes','rss_kib','index_gb','rss_gb','scored_hits','shortlist_hits','pre_rerank_hits','lost_hits','gained_hits','outside_shortlist','inside_shortlist_missed','mean_ndis']:
        r[col]=median(row[col] for row in rows)
    r['qps_min']=min(x['qps'] for x in rows);r['qps_max']=max(x['qps'] for x in rows)
    summary.append(r)

summary_by={(r['ds'],r['first'],r['encoding'],r['ef']):r for r in summary}
paired=[]
for (ds,first,encoding,ef),ime in summary_by.items():
    rvv=summary_by.get((ds,first,encoding,ef))
    rows=[x for x in allruns if x['ds']==ds and x['first']==first and x['encoding']==encoding and x['ef']==ef]
    imes={r['seed']:r for r in rows if r['method']=='ime'}
    rvvs={r['seed']:r for r in rows if r['method']=='rvv'}
    if set(imes)!=set(rvvs):continue
    assert all(imes[s]['trace_digest']==rvvs[s]['trace_digest'] and imes[s]['answer_digest']==rvvs[s]['answer_digest'] for s in imes),(ds,first,encoding,ef,'IME/RVV changed traversal/result')
    for seed in imes:
        a,b=imes[seed],rvvs[seed]
        paired.append(dict(ds=ds,first=first,encoding=encoding,ef=ef,seed=seed,
            ime_qps=a['qps'],rvv_qps=b['qps'],gain_pct=100*(a['qps']/b['qps']-1),
            ime_p95=a['p95_us'],rvv_p95=b['p95_us'],p95_drop_pct=100*(1-a['p95_us']/b['p95_us']),
            trace_equal=1,answer_equal=1))
write('extra_runs',allruns);write('extra_summary',summary);write('extra_pairs',paired)
print('validated',len(allruns),'process widths; summary rows',len(summary),'paired IME/RVV',len(paired))
