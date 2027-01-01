from build import root,work,study,source,replay
import subprocess,os,csv,statistics,fcntl,sys,re,hashlib
from collections import defaultdict
os.chdir(work)
folder=work/os.environ.get('SERIES','low')
folder.mkdir(exist_ok=True)
settings={'sift':(128,64),'deep':(96,80),'turing':(128,640)}

def run(ds,offset,seed,label,collect=False):
    dim,ef=settings[ds]
    inputs=replay/'inputs'/ds
    assets=replay/'holdouts/assets'/f'{ds}-{offset or 5632}' if ds!='turing' else source/'assets/turing-9216'
    env=os.environ.copy()
    name=f'{ds}-{offset}-{seed}-{label}'
    mode='train' if offset==0 else 'measure'
    method='rvv_row_inline'
    if label in ('old','native','fast','stream'): method='ime_full_tile_inline'
    if label=='rvv': method='rvv_neighborhood_inline'
    if label.startswith('b'):
        method=f'budget-total{label[1]}-candidates'
        if label.endswith('rvv'): method='vector:'+method
    if label.endswith('native') or label in ['fast','stream']: env['NATIVE32']='1'
    if label in ('fast','stream'): env[label.upper()]='1'
    if label in ('vfast','vstream'): method='rvv_neighborhood_inline'
    if label.endswith(('fast','stream','fuse')):
        env['FUSE']='1'
        if label.endswith('stream'): env['HEAD']='1'
        if label=='fuse': method='ime_full_tile_inline'
        if label.startswith('b'):
            if 'vfast' in label or 'vstream' in label:method='vector:'+method
            else:env['NATIVE32']='1'
    if label.startswith('pair'):
        env['PAIR_FILE']=str(work/f'{ds}.pairs')
        if label=='pairrvv': env['PAIR_RVV']='1'
    layout=label[2:] if label.startswith('b') else label
    if layout.startswith(('round','prior','exact')):
        env['SLAB']=layout
        env['LAYOUT_ID']=ds+'-'+label
        method='rvv_row_inline'
        if label.startswith('b'):
            env['RANK_FILE']=str(work/'records'/f'{ds}-0-1-capture.csv')
            env['LIMIT']=label[1]
    if collect: env['MASK_FILE']=str(work/f'{ds}-{offset}.masks')
    dest=folder/(name+'.csv'); log=dest.with_suffix('.err')
    if not dest.exists():
        cmd=[root/'build/ai_exec',work/'trial','serve',str(dim),inputs/'graph.faiss',inputs/'query.fvecs',assets,str(offset),method+'@20',str(seed),mode,str(ef if not offset else ef+1000)]
        with dest.with_suffix('.part').open('w') as out,log.open('w') as err:
            subprocess.run(cmd,env=env,stdout=out,stderr=err,check=True)
        dest.with_suffix('.part').replace(dest)
    if not offset:
        print('trained',ds,flush=True);return
    with dest.open() as f: data=list(csv.DictReader(f))
    times=defaultdict(list); diag={}; batch=[]; hits={}; scores=[]; answers={}; total=[]
    for r in data:
        q=int(r['query_id'])
        if r['kind']=='throughput':
            batch.append((r['round'],r['answer_hash']));total.append(int(r['total_ns']));continue
        assert answers.setdefault(q,r['answer_hash'])==r['answer_hash']
        if r['kind']=='latency':
            assert hits.setdefault(q,int(r['hits']))==int(r['hits'])
            times[q].append(int(r['total_ns']))
        else:
            assert r['kind']=='diagnostic' and int(r['trace_hash'])
            diag[q]=(r['answer_hash'],r['trace_hash'],r['nhops'],r['ndis'])
            scores.append(int(r['score_ns']))
    assert set(times)==set(diag)==set(range(offset+128,offset+512)) and all(len(a)==6 for a in times.values())
    logs=log.read_text()
    assert len(total)==3 and len(re.findall(r'^queue \d+ 1 0 4096 0 4096 0 0$',logs,re.M))==3
    lat=sorted(statistics.median(t)/1000 for t in times.values())
    digest=hashlib.sha256(repr(sorted(diag.items())).encode()).hexdigest()
    result=dict(ds=ds,start=offset+128,ef=ef,seed=seed,label=label,recall=sum(hits.values())/3840,qps=384e9/statistics.median(total),p50=lat[191],p95=lat[364],p99=lat[380],score_us=statistics.mean(scores)/1e3 if not layout.startswith(('pair','prior','round','exact')) else '',index_bytes=int(re.search('index_bytes=(\\d+)',logs)[1]),rss_kib=int(re.search('query_rss_kib=(\\d+)',logs)[1]),trace=digest)
    print(name,round(result['qps'],1),lat[364],digest[:10],flush=True)
    return result,(diag,batch,hits)

if __name__=='__main__':
    with (study/'cpu8-layout.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if sys.argv[1]=='masks':
            for ds in settings:
                for start in ([0,9216] if ds=='turing' else [0,5632,6656]):run(ds,start,1,'capture',True)
        else:
            for seed in map(int,sys.argv[1].split(',')):
                for spec in sys.argv[2].split(','):
                    ds,offset=spec.split(':'); offset=int(offset)
                    labels=sys.argv[3:]; shift=(seed-1)%len(labels)
                    labels=labels[shift:]+labels[:shift]
                    expected=None
                    for label in labels:
                        result,actual=run(ds,offset,seed,label)
                        if expected is None:expected=actual
                        assert expected==actual,(ds,offset,seed,label)
                    print('verified',ds,offset,seed,flush=True)
