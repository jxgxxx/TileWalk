"""Capture only the missing visits, with the Figure 8 executable and graphs."""
import csv, hashlib, json, os, struct, subprocess, fcntl, platform, time
from pathlib import Path
from collections import Counter

work=Path(__file__).resolve().parent
base=work.parent
prior=base/'layout_order_20261229'
expanded=prior/'expanded'
root=work/'W1'
bench=base/'build/bench'
settings={'sift':(128,64),'deep':(96,80),'turing':(128,640)}
starts=(4608,5632,6656,9216)

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def records(p):
    with p.open() as f:
        return {int(r[1]):r[2:7]+[r[-1]] for r in csv.reader(f) if r[0]=='trace'}

def test_trace(ds,start):
    if start==4608:
        return prior/'trace'/f'{ds}-16-4608-trace-C-4.bin'
    return root/'trace'/f'{ds}-16-{start}-trace-V0-4.bin'

def capture(ds,dim,ef,task,start):
    graph=ds+'-16'
    assets=expanded/'assets'/f'{graph}-{start}'
    query=assets/'query.fvecs'
    env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',SLAB='4')
    env.pop('RANK',None)
    if task=='rank':
        env['RANK']='1'
        stride=4*(dim+1)
        data=query.read_bytes()
        query=root/f'{ds}-2048-4095.fvecs'
        query.write_bytes(data[2048*stride:4096*stride])
        start=0
    command=list(map(str,['/opt/tilewalk/build/ai_exec',bench,'serve',dim,assets/'graph.faiss',query,assets,start,'rvv_row_inline@20',419,'measure',ef,graph,task,'V0']))
    stem=root/'logs'/f'{ds}-{task}-{start}'
    meta=stem.with_suffix('.json')
    dest=root/'trace'/f'{graph}-train.bin' if task=='rank' else test_trace(ds,start)
    if not meta.exists():
        with stem.with_suffix('.csv').open('w') as out,stem.with_suffix('.err').open('w') as err:
            subprocess.run(command,cwd=root,env=env,stdout=out,stderr=err,check=True)
        if task=='rank':
            assert ',200,' in stem.with_suffix('.csv').read_text()
        else:
            ref=records(expanded/'raw'/f'{ds}-{start}-Cd0.csv')
            assert len(ref)==384 and ref==records(stem.with_suffix('.csv')),(ds,start,'mismatched answers, expansions, candidates, or hit counts')
        info=dict(command=command,bench_sha256=digest(bench),query_sha256=digest(query),trace_sha256=digest(dest),query_id_offset=2048 if task=='rank' else 0)
        meta.write_text(json.dumps(info,indent=2))
    assert json.loads(meta.read_text())['trace_sha256']==digest(dest)
    print(time.ctime(),ds,task,start,'verified',flush=True)

def main():
    assert platform.machine()=='riscv64' and 'SpacemiT K3' in Path('/proc/device-tree/model').read_text()
    for sub in ['trace','plan','logs']:(root/sub).mkdir(exist_ok=True,parents=True)
    with (base.parent/'cpu8-layout.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        for ds,(dim,ef) in settings.items():
            origin=expanded/'assets'/f'{ds}-16-4608'
            data=(origin/'query.fvecs').read_bytes(); stride=4*(dim+1)
            assert len(data)==10000*stride
            ids=[q for start in starts for q in range(start+128,start+512)]
            assert len(set(ids))==1536 and min(ids)>4095
            vec=lambda i:data[i*stride:(i+1)*stride]
            assert not {vec(i) for i in range(4096)}.intersection(vec(i) for i in ids)
            capture(ds,dim,ef,'rank',4608)
            for start in starts:
                assets=expanded/'assets'/f'{ds}-16-{start}'
                assert all((origin/f).samefile(assets/f) for f in ['graph.faiss','query.fvecs','rows'])
                if start!=4608:capture(ds,dim,ef,'trace',start)
                ref=records(expanded/'raw'/f'{ds}-{start}-Cd0.csv')
                counts=Counter()
                for q,v,m in struct.iter_unpack('<IIQ',test_trace(ds,start).read_bytes()): counts[q]+=m.bit_count()
                assert set(counts)==set(range(start+128,start+512)) and counts=={q:int(r[4]) for q,r in ref.items()},(ds,start,'eligible')
            print(ds,'train/test disjoint; per-query trace counts pass',flush=True)
    (root/'CAPTURED').write_text(digest(bench)+'\n')
if __name__=='__main__':main()
