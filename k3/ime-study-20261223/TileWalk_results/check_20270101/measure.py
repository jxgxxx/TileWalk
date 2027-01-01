import csv, fcntl, json, os, platform, subprocess, sys, time
from pathlib import Path
out=Path(__file__).resolve().parent
base=out.parent/'layout_order_20261229'
sys.path.insert(0,str(base))
import final_width as fw
from final_width import cap
sys.path.insert(0,str(cap.EXTERNAL))
import controls as c
assert platform.machine()=='riscv64' and 'K3' in Path('/proc/device-tree/model').read_text()
raw=out/'raw'
raw.mkdir(exist_ok=True)
fw.RAW=raw
fw.OUT=out
fw.ladder.OUT=base/'budget_ladder'
cap.SEEDS=(17,29,43,61,83,107)

def load(path):
    with path.open() as stream:return list(csv.DictReader(stream))

def record(name,rows):
    file=out/name
    with file.with_suffix('.part').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    file.with_suffix('.part').replace(file)

def probe(ds,start,backend,ef,trial,position):
    seed=cap.SEEDS[trial-1]
    path=raw/f'audit-{ds}-{start+128}-{backend}-{ef}-{seed}.csv'
    inputs=c.replay/'inputs'/ds
    graph=inputs/'graph.faiss'
    method='faiss_sq8' if backend=='sq8' else 'faiss_fp32'
    cmd=list(map(str,[c.root/'build/ai_exec',c.work/'standard','serve',c.external.settings[ds][0],graph,inputs/'query.fvecs',c.work/f'{ds}-{start}',start,method,seed,'measure',ef]))
    env=dict(c.configured,SLAB='0',LABEL=backend,OMP_DYNAMIC='FALSE',OMP_THREAD_LIMIT='1')
    metadata=path.with_suffix('.json')
    if not path.exists():
        observed=set()
        samples=0
        with path.with_suffix('.part').open('w') as stream, path.with_suffix('.err').open('w') as log:
            p=subprocess.Popen(cmd,stdout=stream,stderr=log,env=env)
            while p.poll() is None:
                try:
                    proc=Path('/proc')/str(p.pid)
                    if (proc/'comm').read_text().strip()=='standard':
                        details=dict(line.split(':',1) for line in (proc/'status').read_text().splitlines() if ':' in line)
                        khz=(Path('/sys/devices/system/cpu/cpu8/cpufreq/scaling_cur_freq')).read_text().strip()
                        observed.add((details['Threads'].strip(),details['Cpus_allowed_list'].strip(),khz))
                        samples+=1
                except (OSError,KeyError):pass
                time.sleep(0.05)
            assert p.returncode==0,(cmd,p.returncode)
        assert observed and all(o[:2]==('1','8') for o in observed),observed
        metadata.write_text(json.dumps(dict(cmd=cmd,samples=samples,observed=sorted(observed),env={k:env[k] for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','FAISS_SIMD_LEVEL','OMP_DYNAMIC','OMP_THREAD_LIMIT']}),indent=2))
        path.with_suffix('.part').replace(path)
    with path.open() as f:hits=sum(int(r[6]) for r in csv.reader(f) if r[0]=='lat' and r[2]=='0')
    point=ds,start,backend,0,ef,hits
    row=cap.read_process(path,point,backend,graph.stat().st_size,trial,position)
    row.update(samples=json.loads(metadata.read_text())['samples'],threads=1,cpu=8)
    return row

def audit():
    rows=[]
    old=load(base/'equal_cap/runs.csv')
    for rep in range(3):
        for i,(ds,start,*_) in enumerate(cap.POINTS[:4]):
            ref=cap.REFERENCES[ds,start]
            grid=[('faiss',ref['faiss'][0]),('sq8',ref['faiss'][0]),('sq8',ref['sq8'][0])]
            for j,(backend,ef) in enumerate(grid[rep:]+grid[:rep]):
                row=probe(ds,start,backend,ef,4+rep,j+1)
                if ef==ref[backend][0]:
                    original=next(v for v in old if v['dataset']==ds and int(v['first'])==start+128 and v['backend']==backend)
                    fw.check_fields(row,original,['answer_digest','index_bytes','hits','ef'])
                rows.append(row)
                record('sq8_runs.csv',rows)
                print(time.ctime(),'SQ8',len(rows),ds,start+128,backend,ef,row['hits'],round(row['qps'],2),flush=True)

def extend():
    selected={(r['dataset'],int(r['first']),r['backend']):r for r in load(base/'final_width/selected.csv')}
    rows=load(base/'final_width/runs.csv')
    assert len(rows)==40
    for trial in (4,5,6):
        for i,point in enumerate(cap.POINTS):
            ds,start=point[:2]
            order=fw.BACKENDS if (i+trial)%2==0 else fw.BACKENDS[::-1]
            if trial==6:order=order[2:]+order[:2]
            for j,b in enumerate(order,1):
                choice=selected[ds,start+128,b]
                row=fw.measure(c,point,b,int(choice['ef']),trial,j,choice)
                assert row['meets_target']
                rows.append(row)
                record('table4_runs.csv',rows)
                print(time.ctime(),'Table4',len(rows),ds,start+128,b,row['ef'],round(row['qps'],2),flush=True)
    assert len(rows)==100

if __name__=='__main__':
    with (c.study/'cpu8-layout.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        audit()
        extend()
        print('COMPLETE',flush=True)

