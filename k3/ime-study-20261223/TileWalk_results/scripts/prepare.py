from pathlib import Path
import os, sys, csv, hashlib, json, itertools, time, struct, subprocess, fcntl, platform, statistics
work=Path(__file__).resolve().parents[1]
assert platform.machine()=='riscv64' and work.parent.name=='ime-study-20261223'
os.chdir(work)
root=Path('/opt/tilewalk')
old=work.parent/'generalization'
study=root/'hnsw-online-pack-20261211/input-layout-study'
source=study/'supplement-20261216'
replay=root/'replay'
faiss=Path('/opt/faiss')
launcher=root/'build/ai_exec'
env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
sets={'sift':(128,64),'deep':(96,80),'turing':(128,640)}
starts=(3072,4608)

def lock():
    handle=(study/'cpu8-layout.lock').open('a')
    fcntl.flock(handle,fcntl.LOCK_EX)
    return handle

def records(p):
    with Path(p).open() as f:return list(csv.DictReader(f))

def save(p,rows):
    p=Path(p)
    temp=p.with_suffix('.tmp')
    with temp.open('w',newline='') as f:
        out=csv.DictWriter(f,fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)
    temp.replace(p)

def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def execute(args,log,**kwargs):
    cmd=list(map(str,args))
    with open('commands.jsonl','a') as f:print(json.dumps([time.time(),cmd]),file=f)
    with Path(log).open('w') as logf:
        subprocess.run(cmd,stdout=logf,stderr=subprocess.STDOUT,check=True,env=env,**kwargs)

def setup():
    for d in ('assets','logs','raw','trace','tables','figures','plan','checks'):
        Path(d).mkdir(exist_ok=True)
    splits=[]
    for ds,(dim,ef) in sets.items():
        block=(replay/'inputs'/ds/'query.fvecs').read_bytes()
        stride=4*(dim+1)
        assert len(block)==10000*stride
        queries=[block[i:i+stride] for i in range(0,len(block),stride)]
        history=[(0,2048),(5632,6144),(6656,7168),(7680,9728)]
        used=set(q for lo,hi in history for q in queries[lo:hi])
        current={}
        for role,a,b in [('training',0,2048),('width',5632,5760),('calibration',3072,3200),('test_A',3200,3584),('test_B',4736,5120)]:
            subset=set(queries[a:b])
            cross=sum(len(subset&v) for v in current.values())
            assert not cross
            if role.startswith('test') or role=='calibration':assert not subset&used
            current[role]=subset
            splits.append(dict(dataset=ds,role=role,begin=a,end_inclusive=b-1,unique=len(subset),overlap_other_roles=cross,overlap_known_history=len(subset&used),id_list=' '.join(map(str,range(a,b))),vector_sha256=hashlib.sha256(block[a*stride:b*stride]).hexdigest(),status='known blocks excluded; older exposure uncertain'))
    save('splits.csv',splits)
    print('disjoint splits',time.ctime(),flush=True)
    meta=[]
    for ds,(dim,ef) in sets.items():
        src=replay/'inputs'/ds
        for start in starts:
            folder=Path('assets')/f'{ds}-{start}'
            folder.mkdir(exist_ok=True)
            truth=folder/'truth.ids'
            if not truth.exists():
                execute([launcher,work.parent/'unified/truth','prepare-decision',dim,src/'graph.faiss',src/'query.fvecs',folder,start],f'logs/truth-{ds}-{start}.log')
            rows=list(struct.iter_unpack('<10q',truth.read_bytes()))
            assert len(rows)==512 and all(len(set(ids))==10 and min(ids)>=0 and max(ids)<(2000000 if ds=='turing' else 1000000) for ids in rows)
            print('truth',ds,start,sha(truth),time.ctime(),flush=True)
        for m in ([16] if ds=='turing' else [16,8,24,32]):
            base=old/f'{ds}-{m}'
            width=ef if m==16 else int((base/'ef.txt').read_text())
            for start in starts:
                folder=Path('assets')/f'{ds}-{m}-{start}'
                folder.mkdir(exist_ok=True)
                for file in ['graph.faiss','query.fvecs','rows','rerank.fp16','truth.ids']:
                    asset=base/file if file!='truth.ids' else folder.parent/f'{ds}-{start}'/file
                    link=folder/file
                    if not link.exists():link.symlink_to(asset.resolve(strict=True))
                    assert link.samefile(asset)
            for file in ['graph.faiss','query.fvecs','rows','rerank.fp16','train.csv']:
                p=base/file
                meta.append(dict(graph=f'{ds}-{m}',ef=width,source=str(p.resolve()),size_bytes=p.stat().st_size,sha256=sha(p)))
            save('manifest.csv',meta)
    print('frozen assets',time.ctime(),flush=True)
if __name__=='__main__':
    with lock():setup()
