from assets import *
import csv,fcntl,random,time,statistics,sys
out=Path('raw')
out.mkdir(exist_ok=True)
settings={'sift':(128,64),'deep':(96,80),'turing':(128,640)}

def jobs():
    for seed in [17,29]:
        for start,b in [(5632,4),(5632,0),(7680,4),(7680,0),(5632,2),(5632,3),(5632,5),(5632,6),(9216,4),(9216,0)]:
            if seed==29 and (start!=5632 or b not in [0,4]):continue
            for ds in (['turing'] if start==9216 else ['sift','deep']):
                labels=['round','exact','rvv']
                if b==4: labels+=['same']
                if start!=7680:labels+=['fixedime','fixedrvv']
                if not b and start==5632:labels+=['oldime','oldrvv']
                random.Random(start+b+len(ds)).shuffle(labels)
                if seed==29: labels.reverse()
                for label in labels:
                    threads=4 if start==5632 and b in [0,4] and label!='same' else 1
                    yield ds,start,b,label,seed,threads

def run(ds,start,b,label,seed,threads):
    final=out/f'{ds}-{start}-{b}-{label}-{seed}.csv'
    if final.exists():return
    dim,ef=settings[ds]
    path=Path('../generalization')/f'{ds}-16' if start!=7680 else Path(ds+'-7680')
    method='rvv_row_inline'
    if label.startswith('old'):
        path=replay/'holdouts/assets'/f'{ds}-{start}'
        method='ime_full_tile_inline' if label=='oldime' else 'rvv_neighborhood_inline'
    args=[root/'build/ai_exec',work/'bench','serve',dim,path/'graph.faiss',replay/'inputs'/ds/'query.fvecs',path,start,method+'@20',seed,'measure',ef,label,threads]
    tmp=final.with_suffix('.part')
    t=time.time()
    with tmp.open('w') as f,final.with_suffix('.err').open('w') as err:
        subprocess.run(list(map(str,args)),stdout=f,stderr=err,env=dict(os.environ,SLAB=str(b),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'),check=True)
    lines=tmp.read_text().splitlines()
    assert lines[-1]==f'done,{threads}' and sum(r.startswith('trace,') for r in lines)==384
    qps=384e9/statistics.median(int(r.split(',')[3]) for r in lines if r.startswith('batch,1,'))
    tmp.replace(final)
    print(time.ctime(),final.name,round(time.time()-t,2),round(qps,2),flush=True)
if __name__=='__main__':
    with (study/'cpu8-layout.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        print(time.ctime(),len(list(jobs())),flush=True)
        for job in jobs():run(*job)
        print('COMPLETE',flush=True)
