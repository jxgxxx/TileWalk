from prepare import *
from statistics import median, mean
from collections import defaultdict
from datetime import datetime,timezone
import random

graphs=['sift-16','deep-16','turing-16']+[f'{ds}-{m}' for ds in ['sift','deep'] for m in [8,24,32]]

def now():return datetime.now(timezone.utc).isoformat()

def readings():
    paths=[Path('/sys/devices/system/cpu/cpu8/cpufreq/scaling_cur_freq'),Path('/proc/loadavg'),*sorted(Path('/sys/class/thermal').glob('thermal_zone*/temp'))]
    return {str(p):p.read_text().strip() for p in paths if p.exists()}

def run(g,task,b=4,tag='C',start=3072,rep=0,position=0):
    ds,m=g.split('-')
    dim,ef=sets[ds]
    if m!='16':ef=int((old/g/'ef.txt').read_text())
    key=f'{g}-{b}-{tag}'
    if task in ['rank','plan']:key=g
    if task=='build':start=3072
    raw=Path('raw')/f'{key}-{start}-{task}-{rep}.csv'
    if raw.exists(): return raw
    seed=419+rep
    assets=Path('assets')/f'{g}-{start}'
    query=0 if task=='rank' else start
    cmd=list(map(str,[launcher,work/'build/bench','serve',dim,assets/'graph.faiss',assets/'query.fvecs',assets,query,'rvv_row_inline@20',seed,'measure',ef,g,task,tag]))
    launch=dict(env,SLAB=str(b))
    if task=='rank':launch['RANK']='1'
    begin=time.monotonic()
    detail=dict(timestamp=now(),config_id=f'{g}-{b}',block_id=start+128,pair_id=rep,position=position,variant=tag,phase=task,seed=seed,argv=cmd,slab=b,pre=readings(),output=str(raw))
    print(time.ctime(),raw,flush=True)
    tmp=raw.with_suffix('.part')
    with tmp.open('w') as out, (Path('logs')/(raw.stem+'.log')).open('w') as err:
        result=subprocess.run(cmd,env=launch,stdout=out,stderr=err)
    detail.update(post=readings(),wall_seconds=time.monotonic()-begin,exit_code=result.returncode)
    with open('process.jsonl','a') as f:print(json.dumps(detail),file=f)
    result.check_returncode()
    if task not in ['rank','plan','build']:
        assert tmp.read_text().splitlines()[-1]=='done,'+task,raw
    tmp.replace(raw)
    return raw

def rows(p,kind):
    with p.open() as f:return [r[1:] for r in csv.reader(f) if r[0]==kind]

def checks(g,b,tags,task,start):
    admitted={r['variant']:r for r in records('plan/'+g+'-admission.csv') if int(r['budget'])==b}
    target=128 if task=='verify' else 384
    details=[]
    reference=None
    for tag in tags:
        p=run(g,task,b,tag,start)
        meta=rows(p,'meta')[0]
        trace=rows(p,'trace')
        assert len(trace)==target and int(meta[1])==8
        current=[r[:6]+[r[-1]] for r in trace]
        if reference is None:reference=current
        assert reference==current,(p,next((a,b) for a,b in zip(reference,current) if a!=b))
        totals=[sum(int(r[i]) for r in trace) for i in [5,6,7,8]]
        if tag!='V0':
            a=admitted[tag]
            assert a['index_bytes']==meta[3] and a['layout_hash']==meta[-1],(p,meta,a)
            if task=='verify':assert totals==[int(a[col]) for col in ['eligible','served','matrix_rows','local_expansions']],(p,totals,a)
        details.append(dict(config_id=f'{g}-{b}',block_id=trace[0][0],variant=tag,task=task,queries=target,eligible=totals[0],served=totals[1],rows=totals[2],local=totals[3],coverage=totals[1]/totals[0],index_bytes=meta[3],trace_sha256=hashlib.sha256(json.dumps(current).encode()).hexdigest(),raw=p,check='PASS'))
    if 'S' in tags and 'W' in tags:
        w,s=[next(r for r in details if r['variant']==k) for k in ['W','S']]
        assert all(w[k]==s[k] for k in ['served','rows','local'])
    save(Path('checks')/f'{g}-{b}-{start}-{task}-{tags[0]}.csv',details)
    return details

def history():
    output=[]
    for g,b,a,c in [('deep-8',4,'round','same'),('sift-32',2,'rvv','exact')]:
        src=old/g/f'budget{b}.csv'
        data=records(src)
        costs=defaultdict(list)
        for r in data:
            if r['kind']=='batch':costs[r['method'],int(r['repeat'])].append(int(r['time_ns'])/384000)
        for i in range(4):
            x,y=[median(costs[tag,i]) for tag in [a,c]]
            output.append(dict(graph=g,budget=b,block_id=5760,repeat_in_process=i,baseline=a,variant=c,baseline_us=x,variant_us=y,qps_gain_pct=100*(x/y-1),file=str(src)))
    save('tables/history.csv',output)
    by=[]
    for tag in ['same','exact']:
        for seed in [17,29]:
            p=old.parent/'unified/raw'/f'sift-5632-4-{tag}-{seed}.csv'
            stats=rows(p,'trace')
            assert len(stats)==384
            batch=[int(r[2])/384000 for r in rows(p,'batch') if r[0]=='1']
            by.append(dict(graph='sift-16',budget=4,block_id=5760,variant=tag,seed=seed,fetches=mean(int(r[2])-int(r[3]) for r in stats),matrix_rows=mean(int(r[4]) for r in stats),mean_us=median(batch),file=p))
    save('tables/history_sift.csv',by)
    legacy=records(old.parent/'tilewalk-20261225/pairs.csv')
    assert len(legacy)==20
    save('tables/history_policy.csv',legacy)
    print('history',by,'model hits',sum((float(r['pred_us'])>0)==(float(r['whole_us'])>float(r['compact_us'])) for r in legacy),flush=True)

def freeze(glist):
    for g in glist:
        run(g,'rank')
        run(g,'plan')
        for b in ([2,4,6] if g.endswith('-16') else [2,4]):
            def widths(t):return Path(f'plan/{g}-{b}-{t}.widths').read_bytes()
            w,s,plus,c,v=map(widths,['W','S','Cplus','C','V'])
            assert c==v and all((x==0)==(y==0) and y<=x and (not y or z==y) for x,y,z in zip(w,s,plus))
        save('admission.csv',[r for p in sorted(Path('plan').glob('*-admission.csv')) for r in records(p)])
    token={str(p):sha(p) for g in glist for p in Path('plan').glob(g+'-*') if p.suffix in ['.csv','.bin','.ranking','.widths']}
    token.update({str(p):sha(p) for p in map(Path,['splits.csv','manifest.csv','build/bench'])})
    name=Path('plan')/('p0.json' if len(glist)==3 else 'p1.json')
    if name.exists():assert json.loads(name.read_text())['sha256']==token
    else:name.write_text(json.dumps(dict(time=now(),sha256=token),indent=2))

def build(g,b,tags):
    for tag in tags:
        if tag=='V0':continue
        run(g,'build',b,tag)
        assert Path(f'plan/{g}-{b}-{tag}.payload').exists()

def schedule():
    for g in graphs[:3]:
        yield g,4,['C','frequency','density','degree','random42','random43','random44','W','S','Cplus','V']
    for b in (2,6):
        for g in graphs[:3]:
            yield g,b,['C','frequency','density']+([] if g.startswith('turing') else ['W','V'])
    for b in (0,3,5):
        for g in graphs[:2]:
            yield g,b,['C','W','V']+(['V0','V32','M32'] if not b else [])

def planned():
    history()
    sched=Path('plan/schedule.json')
    config=dict(p0=list(schedule()),p0_start=3072,p1_start=4608,p1=[(g,b) for g in graphs for b in [2,4]],rounds=[5,10],seed=419)
    if not sched.exists():sched.write_text(json.dumps(config,indent=2))
    freeze(graphs[:3])
    g='sift-16'
    tags=['V0','C','W','S','Cplus','V']
    build(g,4,tags)
    checks(g,4,tags,'verify',3072)
    print('P0 calibration checks passed',now(),flush=True)

if __name__=='__main__':
    with lock():planned()
