"""Audit the paired K3 observations and score the precommitted decisions."""
from validate import cases, methods, rows, freeze, Path, median, mean, hashlib
from collections import defaultdict
import csv


def write_table(name, data):
    target=Path(name)
    tmp=target.with_suffix('.tmp')
    with tmp.open('w',newline='') as f:
        out=csv.DictWriter(f,fieldnames=data[0])
        out.writeheader()
        out.writerows(data)
    tmp.replace(target)


def check(p, start, stage):
    is_cal=stage=='cal'
    qids=range(start,start+128) if is_cal else range(start+128,start+512)
    timed=['round','same','base'] if is_cal else methods
    scores={}
    seen={}
    served={}
    batch={}
    times=defaultdict(dict)
    lat=defaultdict(dict)
    layouts={}
    for line in (p/(stage+'.err')).read_text().splitlines():
        if line.startswith('layout '):
            _,m,s,n=line.split()
            layouts[m]=(int(s),int(n))
    assert list(layouts)==methods and layouts['round'][1]==layouts['same'][1]
    assert max(s for s,n in layouts.values())<=layouts['round'][0]+256
    for r in rows(p/(stage+'.csv')):
        m=r['method']
        q=int(r['qid'])
        rep=int(r['repeat'])
        j=int(r['round'])
        kind=r['kind']
        elapsed=int(r['time_ns'])
        if kind in ('cal','batch'):
            assert kind==('cal' if is_cal else 'batch') and elapsed>0
            assert batch.setdefault((rep,j),r['answer'])==r['answer']
            assert m in timed and j not in times[m,rep]
            times[m,rep][j]=elapsed/len(qids)/1000
            continue
        assert q in qids and scores.setdefault(q,(r['answer'],r['hits']))==(r['answer'],r['hits'])
        if kind=='lat':
            assert not is_cal and m in methods and elapsed>0 and j not in lat[m,rep,q]
            lat[m,rep,q][j]=elapsed/1000
        else:
            assert kind=='trace' and m in methods+['base'] and (m,q) not in served
            sig=tuple(int(r[k]) for k in ['trace','hops','ndis','eligible'])
            assert sig[0] and seen.setdefault(q,sig)==sig
            served[m,q]=int(r['served'])
    assert len(seen)==len(qids) and len(served)==7*len(qids)
    for q in qids:
        assert served['base',q]==0 and served['round',q]==served['same',q]
        assert all(served['round',q]<=served[m,q]<=seen[q][-1] for m in methods)
    assert len(batch)==18 and len(times)==len(timed)*6
    assert len(lat)==(0 if is_cal else len(qids)*6*len(timed))
    assert all(set(a)=={0,1,2} for a in list(times.values())+list(lat.values()))
    if is_cal:
        return layouts
    report=[]
    quality=sum(int(scores[q][1]) for q in qids)*10/len(qids)
    for m in methods:
        for rep in range(6):
            us=median(times[m,rep].values())
            tail=sorted(median(lat[m,rep,q].values()) for q in qids)[364]
            report.append(dict(block=p.name,method=m,repeat=rep,index_bytes=layouts[m][0],vertices=layouts[m][1],mean_us=us,qps=1e6/us,p95_us=tail,recall_pct=quality,served=mean(served[m,q] for q in qids)))
    return layouts,report


def main():
    assert Path('freeze.sha256').read_text()==hashlib.sha256(Path('choices.csv').read_bytes()).hexdigest()
    choice=rows(Path('choices.csv'))
    assert len(choice)==20 and choice==[{k:str(v) for k,v in d.items()} for ds,start in cases for d in freeze(ds,start)]
    data=[]
    results=[]
    for ds,start in cases:
        p=Path(f'{ds}-{start}')
        cal=check(p,start,'cal')
        layouts,report=check(p,start,'test')
        assert layouts==cal
        data.extend(report)
        def estimate(m,key):
            return median(r[key] for r in report if r['method']==m)
        for c in choice:
            if (c['dataset'],int(c['start']))!=(ds,start):
                continue
            m=c['method']
            a=estimate('round','mean_us')
            b=estimate(m,'mean_us')
            ta=estimate('round','p95_us')
            tb=estimate(m,'p95_us')
            wins=sum(x['mean_us']<y['mean_us'] for x,y in zip([r for r in report if r['method']==m],report[:6]))
            out=dict(**c,test_extra=estimate(m,'served')-estimate('round','served'),whole_us=a,compact_us=b,gain_pct=100*(a/b-1),whole_p95=ta,compact_p95=tb,drop_pct=100*(1-tb/ta),wins=wins,recall_pct=report[0]['recall_pct'])
            for strategy,pick in [('whole','round'),('compact',m),('rule',c['choice'])]:
                t=estimate(pick,'mean_us')
                out[strategy+'_loss_us']=t-min(a,b)
                out[strategy+'_loss_pct']=100*(t/min(a,b)-1)
                out[strategy+'_tail_worse']=int(estimate(pick,'p95_us')>ta)
            results.append(out)
    write_table('measurements.csv',data)
    write_table('pairs.csv',results)
    summary=[]
    for strategy in ['whole','compact','rule']:
        for m in ['all']+methods[1:]:
            sample=[r for r in results if m=='all' or r['method']==m]
            loss=[r[strategy+'_loss_us'] for r in sample]
            summary.append(dict(strategy=strategy,share=m,n=len(sample),faster=sum(v==0 for v in loss),avg_loss_us=mean(loss),avg_loss_pct=mean(r[strategy+'_loss_pct'] for r in sample),max_loss_us=max(loss),p95_worse_vs_whole=sum(r[strategy+'_tail_worse'] for r in sample)))
    write_table('summary.csv',summary)
    for r in summary:
        if r['share']=='all': print(r)
    print('Verified traces, answers, counters, membership sizes, repetitions, and frozen choices.')


if __name__=='__main__':
    main()
