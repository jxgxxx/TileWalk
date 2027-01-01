from measure import *

def calibration(g,b):
    tags=['V0','W','S','Cplus']
    build(g,b,tags)
    cal={r['variant']:r for r in checks(g,b,tags,'verify',3072)}
    costs=defaultdict(list)
    for rep in range(5):
        same=None
        offset=rep%len(tags)
        for pos,t in enumerate(tags[offset:]+tags[:offset]):
            batches=rows(run(g,'cal',b,t,3072,rep,pos),'batch')
            assert len(batches)==3
            sig=[r[2:] for r in batches]
            if same is not None:assert sig==same
            same=sig
            costs[t].append(median(int(x[1])/128000 for x in batches))
    t={k:median(v) for k,v in costs.items()}
    A=cal['W']['served']/128
    extra=(cal['Cplus']['served']-cal['W']['served'])/128
    c=(t['V0']-t['S'])/A if A else None
    h=t['S']-t['W']
    return dict(graph=g,budget=b,config_id=f'{g}-{b}',block_id=4736,cal_start=3072,t0=t['V0'],tW=t['W'],tS=t['S'],tCplus=t['Cplus'],A=A,delta_A=extra,c=c,h=h,coverage_delta=cal['Cplus']['coverage']-cal['W']['coverage'],paired='Cplus' if t['Cplus']<t['W'] else 'W')

def predict():
    freeze(graphs[3:])
    if Path('predictions.csv').exists():
        assert sha('predictions.csv')==json.loads(Path('predictions.freeze').read_text())['sha256']
        return
    cases=json.loads(Path('plan/schedule.json').read_text())['p1']
    cal={(g,b):calibration(g,b) for g,b in cases}
    result=[]
    for (g,b),r in cal.items():
        for policy,source_g in [('target',g),('transfer','sift-16')]:
            pars=cal[source_g,b]
            gain=pars['c']*r['delta_A']-pars['h'] if pars['c'] is not None else None
            result.append(dict(**r,policy=policy,parameter_graph=source_g,used_c=pars['c'],used_h=pars['h'],predicted_us=gain,choice='Cplus' if gain is not None and gain>0 else 'W',target_trace=True))
    save('predictions.csv',result)
    Path('predictions.freeze').write_text(json.dumps(dict(time=now(),sha256=sha('predictions.csv'),binary=sha('build/bench'),splits=sha('splits.csv'))))
    print('P1 predictions frozen',now(),flush=True)

def score():
    report=[]
    prior=records('predictions.csv')
    for r in prior:
        g=r['graph'];b=int(r['budget']);key=r['config_id']
        path=Path('tables')/f'runs-{key}-4608.csv'
        if not path.exists():continue
        t=records(path)
        controls={v:[x for x in t if x['variant']==v] for v in ('W','Cplus')}
        w,plus=controls.values()
        diff=median(float(x['mean_us'])-float(y['mean_us']) for x,y in zip(w,plus))
        tail=median(float(x['p95_us'])-float(y['p95_us']) for x,y in zip(w,plus))
        opt='Cplus' if diff>0 else 'W'
        check=records(f'checks/{key}-4608-trace-W.csv')
        cov=float(check[1]['coverage'])-float(check[0]['coverage'])
        pred=float(r['predicted_us']) if r['predicted_us'] else None
        decisions={r['policy']:r['choice']}
        if r['policy']=='target':decisions.update(whole='W',compact='Cplus',paired=r['paired'])
        for method,choice in decisions.items():
            miss=0 if choice==opt else abs(diff)
            ref=median(float(x['mean_us']) for x in controls[opt])
            model=method in ['target','transfer']
            report.append(dict(config_id=key,block_id=4736,graph=g,budget=b,decision=method,source_graph=r['parameter_graph'] if model else '',predicted_us=pred if model else '',actual_us=diff,absolute_error_us=abs(diff-pred) if pred is not None and model else '',coverage_error_pp=100*(cov-float(r['coverage_delta'])),choice=choice,optimum=opt,hit=int(choice==opt),loss_us=miss,loss_pct=100*miss/ref,tail_worse=int(choice!=opt and ((tail>0)==(opt=='Cplus'))),recall_pct=w[0]['recall_pct']))
    save('validation.csv',report)

def p1():
    predict()
    for g,b in json.loads(Path('plan/schedule.json').read_text())['p1']:
        group(g,b,['W','Cplus'],4608)
        score()
    Path('p1.done').write_text(now())
if __name__=='__main__':
    with lock():
        assert Path('p0.done').exists()
        p1()
