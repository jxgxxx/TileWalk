"""Run on K3 under TileWalk_results, with original Table 4 assets read-only."""
import csv, hashlib, json, os, platform, struct, subprocess, sys, time, fcntl
from pathlib import Path
work=Path(__file__).resolve().parent
prev=work.parent/'layout_order_20261229'
sys.path.insert(0,str(prev))
import final_width as width
from equal_cap import require
sys.path.insert(0,str(width.cap.EXTERNAL))
import controls as c
from cap_prefetch import sha
out=work/'W2'
raw=out/'raw'
inputs=c.replay/'inputs'
blocks=[('sift',5760,4096,55,55),('sift',6784,5120,63,63),('deep',5760,4096,59,60),('deep',6784,5120,73,74),('turing',9344,4096,512,544)]
rounds=[(101,'ABCD'),(103,'BCDA'),(107,'CDAB'),(109,'DABC'),(113,'DCBA')]
paths=dict(zip('ABCD',width.BACKENDS))
truth_bin=work.parents[1]/'unified/truth'
launcher=c.root/'build/ai_exec'

def freeze(path,obj):
    width.ladder.freeze(path,(json.dumps(obj,indent=2,sort_keys=True)+'\n').encode())

def splits():
    exclusions=[(0,2048),(3072,3968),(4608,5120),(5632,6144),(6656,7168),(7680,9728)]
    report=[]
    for ds,(dim,_) in c.external.settings.items():
        data=(inputs/ds/'query.fvecs').read_bytes()
        stride=4*(dim+1)
        queries=[data[i:i+stride] for i in range(0,len(data),stride)]
        require(len(queries)==10000 and all(struct.unpack_from('<I',q)[0]==dim for q in queries),ds)
        used={i for a,b in exclusions for i in range(a,b)}
        for name,old,first,fa,tw in blocks:
            if ds!=name:continue
            ids=set(range(first,first+384))
            vectors={queries[i] for i in ids}
            overlap=vectors & {queries[i] for i in used}
            report.append(dict(dataset=ds,source=old,first=first,last=first+383,unique=len(vectors),id_overlap=len(ids&used),vector_overlap=len(overlap),sha256=hashlib.sha256(b''.join(queries[first:first+384])).hexdigest()))
            print('split',report[-1],flush=True)
            require(not ids&used and not overlap and len(vectors)==384,ds,first,'overlap; stop before timing')
            used.update(ids)
    return dict(blocks=blocks,rounds=rounds,excluded_half_open=exclusions,splits=report,paths=paths)

def prepare(ds,old,first):
    start=first-128
    dest=out/'assets'/f'{ds}-{start}'
    dest.mkdir(parents=True,exist_ok=True)
    origin=c.work/f'{ds}-{old-128}'
    src=inputs/ds
    target=dest/'truth.ids'
    command=[launcher,truth_bin,'prepare-decision',c.external.settings[ds][0],src/'graph.faiss',src/'query.fvecs',dest,start]
    if not (dest/'checked.json').exists():
        print(time.ctime(),'exact truth',ds,first,flush=True)
        with (dest/'truth.log').open('w') as log:
            subprocess.run(list(map(str,command)),env=c.configured,check=True,stdout=log,stderr=subprocess.STDOUT)
    truth=list(struct.iter_unpack('<10q',target.read_bytes()))
    n=2000000 if ds=='turing' else 1000000
    require(len(truth)==512 and all(len(set(t))==10 and 0<=min(t) and max(t)<n for t in truth),ds,'invalid gold')
    linked={}
    for source in origin.iterdir():
        if source.name=='truth.ids' or not source.is_file():continue
        link=dest/source.name
        if link.is_file() and not link.is_symlink():
            require(sha(link)==sha(source),link,'generated input differs')
            continue
        if not link.exists():link.symlink_to(source.resolve(strict=True))
        require(link.samefile(source),link)
        linked[source.name]=str(link.resolve())
    freeze(dest/'checked.json',dict(command=list(map(str,command)),sha256=sha(target),assets=linked))
    print(time.ctime(),'truth ready',ds,first,flush=True)

def launch():
    require(platform.machine()=='riscv64' and 'SpacemiT K3' in Path('/proc/device-tree/model').read_text(),'K3 only')
    raw.mkdir(parents=True,exist_ok=True)
    with (c.study/'cpu8-layout.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        design=splits()
        for f in (prev/'final_width/design.json',prev/'equal_cap/design.json',prev/'budget_ladder/design.json'):
            conf=json.loads(f.read_text())
            for k,h in conf['sha256'].items():require(sha(Path(k))==h,'binary or source changed',k)
            for k,info in conf.get('files',{}).items():
                p=Path(k);s=p.stat()
                require([str(p.resolve()),s.st_size,s.st_mtime_ns]==info,'file changed',k)
        selected=prev/'final_width/selected.csv'
        choices={(r['dataset'],int(r['first']),r['backend']):r for r in csv.DictReader(selected.open())}
        for ds,old,first,fa,tw in blocks:
            for b in paths.values():require(int(choices[ds,old,b]['ef'])==(fa if b=='faiss' else tw),ds,old,b)
        design['sha256']={str(p):sha(p) for p in (selected,launcher,truth_bin,width.ladder.PROBE,c.work/'standard',c.work/'timing.inc',Path(__file__))}
        freeze(out/'design.json',design)
        for ds,old,first,fa,tw in blocks:prepare(ds,old,first)
        from w2_time import do_runs
        do_runs(choices)

if __name__=='__main__':launch()

