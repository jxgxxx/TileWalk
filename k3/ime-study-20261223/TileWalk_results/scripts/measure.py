from run import *
from itertools import combinations

def analyze(g,b,tag,start,rep,pos):
    timed=run(g,'time',b,tag,start,rep,pos)
    trace=run(g,'trace',b,tag,start)
    meta=rows(timed,'meta')[0]
    assert meta[1]=='8' and int(meta[7])%16384==0 and int(meta[8])-int(meta[7])==4096
    assert meta[2:4]==rows(trace,'meta')[0][2:4]
    lat=defaultdict(dict)
    answers={r[0]:(r[1],r[-1]) for r in rows(trace,'trace')}
    assert len(answers)==384
    for rd,q,ns,ans,hits in rows(timed,'lat'):
        assert answers[q]==(ans,hits),(timed,q,rd)
        lat[q][rd]=int(ns)
    assert len(lat)==384 and all(len(v)==3 for v in lat.values())
    tail=sorted(median(v.values()) for v in lat.values())[364]/1000
    batches=rows(timed,'batch')
    assert len(batches)==3
    avg=median(int(r[1]) for r in batches)/384000
    return dict(config_id=f'{g}-{b}',block_id=start+128,pair_id=rep,variant=tag,position=pos,pid=meta[0],seed=419+rep,index_bytes=meta[3],rss_kib=meta[4],peak_kib=meta[5],load_ns=meta[6],queue0=meta[7],queue1=meta[8],batch_hash='|'.join(r[2] for r in batches),order_hash='|'.join(r[3] for r in batches),mean_us=avg,qps=1e6/avg,p95_us=tail,recall_pct=sum(int(r[1]) for r in answers.values())/38.4,trace=trace,raw=timed,exit_code=0)

def comparisons(tags):
    pairs=[('W','S'),('S','Cplus'),('W','Cplus'),('W','C'),('S','C'),('Cplus','C'),('V','C'),('V0','V32'),('V32','M32'),('V0','M32'),('G','L')]
    for a in ['frequency','C']:
        for c in ['random42','random43','random44','degree','frequency','density','C']:
            if c!=a:pairs.append((a,c))
    return [(a,c) for a,c in pairs if a in tags and c in tags]

def summary(g,b,start,by):
    output=[]
    flipped=False
    for a,c in comparisons(by):
        pairs=list(zip(by[a],by[c]))
        qps=[100*(y['qps']/x['qps']-1) for x,y in pairs]
        p95=[100*(1-y['p95_us']/x['p95_us']) for x,y in pairs]
        delta=[x['mean_us']-y['mean_us'] for x,y in pairs]
        flipped|=min(qps)<0<max(qps) or min(p95)<0<max(p95)
        output.append(dict(config_id=f'{g}-{b}',block_id=start+128,baseline=a,variant=c,rounds=len(pairs),qps_gain_pct=median(qps),min_gain=min(qps),max_gain=max(qps),wins=sum(x>0 for x in qps),p95_drop_pct=median(p95),min_drop=min(p95),max_drop=max(p95),tail_wins=sum(x>0 for x in p95),saved_us=median(delta)))
    save(f'tables/paired-{g}-{b}-{start}.csv',output)
    return flipped

def group(g,b,tags,start):
    key=f'{g}-{b}-{start}'
    build(g,b,tags)
    if start==3072:checks(g,b,tags,'verify',start)
    checks(g,b,tags,'trace',start)
    by=defaultdict(list)
    collected=[]
    for rep in range(10):
        offset=rep%len(tags)
        order=tags[offset:]+tags[:offset]
        if rep>=len(tags) and len(tags)>2:order.reverse()
        results=[analyze(g,b,t,start,rep,i) for i,t in enumerate(order)]
        for field in ['batch_hash','order_hash','recall_pct']:
            assert len({r[field] for r in results})==1,(g,b,rep,field)
        assert len({r['pid'] for r in results})==len(tags)
        for r in results:by[r['variant']].append(r)
        collected.extend(results)
        save(f'tables/runs-{key}.csv',collected)
        save('runs.csv',[r for file in sorted(Path('tables').glob('runs-*.csv')) for r in records(file)])
        if rep==4 and not summary(g,b,start,by):break
    summary(g,b,start,by)
    if start==3072 and b==4:
        pmu=[]
        for rep in range(5):
            tags=['W','S','Cplus']
            for pos,t in enumerate(tags[rep%3:]+tags[:rep%3]):
                p=run(g,'pmu',b,t,start,rep,pos)
                data=rows(p,'pmu')
                if data:
                    values=list(map(int,data[0]))
                    assert values[0]==8 and values[1]==values[2]>0
                for i,k in enumerate(['cycles','instructions','L1D_read','L1D_read_miss','stalled_cycles_backend']):
                    pmu.append(dict(config_id=f'{g}-{b}',block_id=start+128,pair_id=rep,variant=t,event=k,per_query=values[3+i]/384 if data else 'NA',running_ratio=values[2]/values[1] if data else 'NA',reason='' if data else rows(p,'NA')[0][0],raw=p))
        save(f'tables/counters-{g}.csv',pmu)
        save('counters.csv',[r for p in sorted(Path('tables').glob('counters-*.csv')) for r in records(p)])
    save('checks.csv',[r for p in sorted(Path('checks').glob('*.csv')) for r in records(p)])
    print('COMPLETED',key,now(),flush=True)

def p0():
    assert Path('plan/p0.json').exists()
    frozen=json.loads(Path('plan/p0.json').read_text())
    for p,digest in frozen['sha256'].items():assert sha(p)==digest,p
    jobs=json.loads(Path('plan/schedule.json').read_text())
    for g,b,tags in jobs['p0']:
        group(g,b,tags,3072)
    Path('p0.done').write_text(now())

if __name__=='__main__':
    with lock():
        planned()
        p0()
