from assets import work, root, study, source, replay, link
from pathlib import Path
import fcntl, json, os, statistics, subprocess, time

out=Path('raw')
out.mkdir(exist_ok=True)
settings={'sift': (128,64), 'deep': (96,80), 'turing': (128,640)}
external={'faiss','queue','native','sq8'}

def prepare(ds,start):
    path=work/f'{ds}-{start}'
    path.mkdir(exist_ok=True)
    origin=source/'assets/turing-9216' if ds=='turing' else replay/'holdouts/assets'/path.name
    for name in ['rows','rerank.fp16','graph.faiss','full.tiles','truth.ids']:
        link(path/name,origin/name)
    if ds!='turing': link(path/'sq8.faiss',source/'assets'/f'{ds}-9216/sq8.faiss')
    link(path/'train.csv',work.parent/'records'/f'{ds}-0-1-capture.csv')
    return path

def grid(ds,label):
    default=settings[ds][1]
    if label in ['faiss','native']:
        return {'sift':[48,52,56,60,64,72,80,96], 'deep':[56,60,64,68,72,76,80,88,96,112], 'turing':[448,512,576,640]}[ds]
    if label=='queue':return {'sift':[48,56,64,80,96], 'deep':[64,72,80,96,112], 'turing':[640]}[ds]
    if label=='sq8':return [default,default+16,default+32]
    return [default]

def jobs():
    stages=[((5632,6656),['faiss','ime','native','old','queue','ime4']),
            ((5632,),['row','row0','rvv','sq8','ime0','ime40','ime2','ime3','ime5','ime6']),
            ((9216,),['faiss','ime','old','ime4','ime0','ime40'])]
    for starts,labels in stages:
        for seed in [17,29]:
            for start in starts:
                for ds in (['turing'] if start==9216 else ['sift','deep']):
                    for tag in (labels if seed==17 else labels[::-1]):
                        label=tag
                        budget=0
                        rerank=0 if tag in external else 20
                        if tag in ('ime0','ime40','row0'):
                            label='ime' if tag.startswith('ime') else 'row'
                            rerank=int(tag[3:])
                        elif tag.startswith('ime') and tag!='ime':
                            budget=int(tag[3:])
                            label='ime'
                        widths=grid(ds,label)
                        if seed==29: widths=widths[::-1]
                        yield ds,start,label,budget,rerank,seed,widths

def run(ds,start,label,budget,rerank,seed,widths):
    final=out/f'{ds}-{start}-{label}-{budget}-{rerank}-{seed}.csv'
    if final.exists():return
    path=prepare(ds,start)
    inputs=replay/'inputs'/ds
    graph=inputs/('native.hnsw' if label=='native' else 'graph.faiss')
    driver={'native':'native','sq8':'standard','faiss':'standard'}.get(label,'bench')
    method={'faiss':'faiss_fp32','native':'hnswlib_rvv','queue':'faiss_fp32','sq8':'faiss_sq8','old':'ime_full_tile_inline'}.get(label,'rvv_row_inline')
    if rerank:method+='@'+str(rerank)
    args=[root/'build/ai_exec',work/driver,'serve',settings[ds][0],graph,inputs/'query.fvecs',path,start,method,seed,'measure',*widths]
    env=dict(os.environ,SLAB=str(budget),LABEL=label,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',FAISS_SIMD_LEVEL='RISCV_RVV')
    tmp=final.with_suffix('.part')
    began=time.time()
    with tmp.open('w') as f,final.with_suffix('.err').open('w') as err:
        subprocess.run(list(map(str,args)),stdout=f,stderr=err,env=env,check=True)
    lines=tmp.read_text().splitlines()
    assert [int(s.split(',')[1]) for s in lines if s.startswith('done,')]==widths
    assert sum(s.startswith('lat,') for s in lines)==1152*len(widths)
    assert sum(s.startswith('trace,') for s in lines)==384*len(widths)*(label not in external)
    results=[]
    for ef in widths:
        times=[int(x.split(',')[3]) for x in lines if x.startswith(f'batch,{ef},')]
        hits=sum(int(x.split(',')[6]) for x in lines if x.startswith(f'lat,{ef},0,'))
        results.append(f'{ef} {hits/38.4:.3f}% {384e9/statistics.median(times):.1f}')
    tmp.replace(final)
    print(time.ctime(),final.name,round(time.time()-began,2),' | '.join(results),flush=True)

if __name__=='__main__':
    with (study/'cpu8-layout.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        plan=list(jobs())
        Path('jobs.json').write_text(json.dumps(plan,indent=2))
        print(time.ctime(),len(plan),flush=True)
        for job in plan:run(*job)
        print('COMPLETE',flush=True)

