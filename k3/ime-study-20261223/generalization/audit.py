import csv,statistics,sys
from pathlib import Path
from collections import defaultdict
from statistics import median

def read(p):
    with p.open() as f:return list(csv.DictReader(f))

def write(name,rows):
    if not rows:return
    p=Path(name)
    with p.with_suffix('.tmp').open('w',newline='') as f:
        out=csv.DictWriter(f,fieldnames=rows[0]);out.writeheader();out.writerows(rows)
    p.with_suffix('.tmp').replace(p)

def audit(file):
    path=file.parent
    ds,m=path.name.split('-')
    budget=int(file.stem[-1])
    start=9216 if ds=='turing' else 5632
    meta=dict(dataset=ds,M=int(m),budget=budget,ef=int((path/'ef.txt').read_text()))
    sizes={}
    for line in file.with_suffix('.err').read_text().splitlines():
        if line.startswith('layout '):
            _,label,size,nodes=line.split();sizes[label]=(int(size),int(nodes))
    labels=['round','same','exact','rvv'] if budget else ['round','exact','rvv']
    k=len(labels)
    assert set(labels)==set(sizes) and sizes['exact']==sizes['rvv']
    traces={};answers={};served={};batches={};hits={}
    lat=defaultdict(dict);times=defaultdict(dict)
    audit_labels=labels+['base']
    for r in read(file):
        method=r['method'];rep=int(r['repeat']);q=int(r['qid'])-start
        kind=r['kind'];rd=int(r['round']);t=int(r['time_ns']);ans=r['answer']
        assert method in audit_labels
        if kind in ('cal','batch'):
            assert batches.setdefault((kind,rep,rd),ans)==ans
            key=kind,method,rep
            assert rd not in times[key] and t>0
            times[key][rd]=t
            continue
        assert answers.setdefault(q,ans)==ans and hits.setdefault(q,int(r['hits']))==int(r['hits'])
        if kind=='lat':
            assert 128<=q<512 and method in labels and 0<=rep<k and t>0
            key=method,rep,q
            assert rd not in lat[key]
            lat[key][rd]=t
        else:
            assert kind=='trace' and int(r['trace']) and (method,q) not in served
            sig=tuple(int(r[x]) for x in ('trace','hops','ndis','eligible'))
            assert traces.setdefault(q,sig)==sig,(file,method,q)
            served[method,q]=int(r['served'])
    assert len(traces)==512 and len(served)==512*(k+1)
    for q in range(512):
        assert served['exact',q]==served['rvv',q] and served['base',q]==0
        if budget:assert served['round',q]==served['same',q]
    orig=path/'trace.csv' if (path/'trace.csv').exists() else Path('..')/'records'/f'{ds}-{start}-1-capture.csv'
    checked=0
    for r in read(orig):
        if r['kind']!='diagnostic': continue
        q=int(r['query_id'])-start
        assert r['answer_hash']==answers[q] and int(r['trace_hash'])==traces[q][0]
        checked+=1
    assert checked==384
    held=range(128,512);cal=range(128)
    total=sum(traces[q][-1] for q in held)
    recall=100*sum(hits[q] for q in held)/3840
    meta.update(recall_pct=recall)
    structure={int(r['g']):r for r in read(path/'structure.csv') if int(r['budget'])==budget and r['block']==f'{start}.masks'}
    runs=[];results={};cal_us={};cal_hits={};test_hits={}
    for method in audit_labels:
        if budget:
            cal_us[method]=median(median(times['cal',method,i].values()) for i in range(5))/128000
            cal_hits[method]=sum(served[method,q] for q in cal)/128
        if method=='base':continue
        test_hits[method]=sum(served[method,q] for q in held)/384
        model=structure[8 if method in ('same','round') else 1]
        assert int(model['served'])==test_hits[method]*384 and int(model['eligible'])==total
        assert int(model['selected'])==sizes[method][1]
        if method!='same':assert int(model['index_bytes'])==sizes[method][0]
        series=[]
        for rep in range(k):
            delay=sorted(median(lat[method,rep,q].values())/1000 for q in held)
            us=median(times['batch',method,rep].values())/384000
            data=dict(us=us,qps=1e6/us,p95_us=delay[364])
            runs.append(dict(**meta,method=method,repeat=rep,**data))
            series.append(data)
        results[method]={key:median(r[key] for r in series) for key in data}
        results[method]['us']=1e6/results[method]['qps']
    assert all(set(rounds)=={0,1,2} for rounds in list(lat.values())+list(times.values()))
    assert len(times)==k*k+(25 if budget else 0)
    output=[]
    for label in labels:
        s=results[label]
        output.append(dict(**meta,method=label,index_bytes=sizes[label][0],nodes=sizes[label][1],served_pct=100*test_hits[label]*384/total,**s))
    comparisons=[]
    for first,second in [('round','exact'),('rvv','exact')]+([('round','same'),('same','exact')] if budget else []):
        a,b=results[first],results[second]
        pairs=zip([r for r in runs if r['method']==first],[r for r in runs if r['method']==second])
        diffs=[(100*(y['qps']/x['qps']-1),100*(1-y['p95_us']/x['p95_us'])) for x,y in pairs]
        comparisons.append(dict(**meta,baseline=first,method=second,qps_gain_pct=100*(b['qps']/a['qps']-1),p95_drop_pct=100*(1-b['p95_us']/a['p95_us']),qps_wins=sum(x>0 for x,y in diffs),both_wins=sum(x>0 and y>0 for x,y in diffs),repeats=k,min_gain_pct=min(x for x,y in diffs),max_gain_pct=max(x for x,y in diffs)))
    cost=[]
    if budget:
        # Predict with base, same and round on calibration queries only. The exact
        # layout contributes its extra coverage on held-out queries, never its time.
        saving=(cal_us['base']-cal_us['same'])/cal_hits['same']
        overhead=cal_us['same']-cal_us['round']
        delta=test_hits['exact']-test_hits['same']
        expected=delta*saving-overhead
        observed=results['round']['us']-results['exact']['us']
        cost=[dict(**meta,**{f'cal_{key}_us':v for key,v in cal_us.items()},cal_same_hits=cal_hits['same'],effective_ns_per_candidate=saving*1000,overhead_us=overhead,break_even_extra_rows=max(0,overhead/saving) if saving>0 else '',added_per_query=delta,predicted_us_saved=expected,observed_us_saved=observed,error_us=expected-observed,sign_ok=int(expected*observed>0),same_set_us_saved=results['round']['us']-results['same']['us'],added_coverage_us_saved=results['same']['us']-results['exact']['us'])]
    return runs,output,comparisons,cost

if __name__=='__main__':
    tables=[[],[],[],[]]
    for f in sorted(Path('.').glob('*-*/budget?.csv')):
        data=audit(f)
        for lines,items in zip(tables,data):lines.extend(items)
        print(f,*[(r['baseline'],r['method'],round(r['qps_gain_pct'],2),round(r['p95_drop_pct'],2),r['both_wins']) for r in data[2]],flush=True)
    for name,rows in zip(['runs','summary','comparisons','model'],tables):write(name+'.csv',rows)
    write('structure.csv',[row for p in sorted(Path('.').glob('*-*/structure.csv')) for row in read(p)])
