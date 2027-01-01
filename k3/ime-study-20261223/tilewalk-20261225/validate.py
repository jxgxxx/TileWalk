"""K3 fixed-policy experiment. Freeze choices for each block before timing any test block."""
import csv
import fcntl
import hashlib
import os
from pathlib import Path
from statistics import mean, median
import subprocess
import time

here = Path(__file__).resolve().parent
os.chdir(here)
old = here.parent / 'generalization'
root = Path('/opt/tilewalk')
replay = root / 'replay'
study = root / 'hnsw-online-pack-20261211/input-layout-study'
source = study / 'supplement-20261216'
faiss = Path('/opt/faiss')
cases = [(ds, start) for start in (8192, 9216) for ds in ('sift', 'deep')]
methods = ['round', 'same', 'p05', 'p15', 'p35', 'p100']


def build():
    boundary = (old / 'boundary.inc').read_text()
    timed = (old / 'timed.inc').read_text()
    latency = timed[timed.index('            for(int r=0;r<3;'):timed.index('            batch(id,rep,queries')]
    code = boundary[:boundary.index('    for(unsigned rep=0;rep<ids.size();')]
    code += '''    const bool calibration = std::getenv("CALIBRATE_ONLY") != nullptr;
    if (calibration) {
        std::vector<unsigned> controls = {0,1,6};
        for(unsigned rep=0; rep<6; ++rep){
            for(unsigned id:controls){
                activate(id);
                std::mt19937 rng(300+rep);
                std::vector<size_t> cal(kCalibration);
                std::iota(cal.begin(),cal.end(),0);
                batch(id,rep,cal,rng,true);
                require(sched_getcpu()==8,"CPU changed");
            }
            std::rotate(controls.begin(),controls.begin()+1,controls.end());
        }
    } else {
'''
    validation = boundary[boundary.index('    for(unsigned rep=0;rep<ids.size();'):boundary.index('    ids.push_back(6);')]
    code += validation.replace('            batch(id,rep,queries',latency+'            batch(id,rep,queries')+'    }\n'
    trace = boundary[boundary.index('    ids.push_back(6);'):]
    code += trace.replace('size_t q=0;q<kCalibration+kHeldout;', 'size_t q=calibration?0:kCalibration;q<(calibration?kCalibration:kCalibration+kHeldout);')
    assert code.count(',lat,') == 1 and code.count('calibration?') == 2
    Path('policy.inc').write_text(code)
    Path('policy.cpp').write_text((old/'trial.cpp').read_text().replace('"timed.inc"', '"policy.inc"'))
    flags = '-O3 -std=c++20 -DCOMPILE_SIMD_RISCV_RVV -DFINTEGER=int -fopenmp -march=rv64gcv_zvfhmin -mabi=lp64d -ffp-contract=off -fno-tree-vectorize -fno-tree-slp-vectorize'.split()
    objects = [replay/'build2'/f'{name}.o' for name in ('compact_ime','replay_scalar','ime_kernel','MinimaxHeap.novec')]
    subprocess.run(['g++', *flags, *['-I'+str(d) for d in (old,study.parent,faiss,source)], 'policy.cpp', here.parent/'native.o',old/'queue.o',*objects,faiss/'build-rvv/faiss/libfaiss.a','-lopenblas','-o','policy'], check=True)


def measure(ds, start, stage):
    p = Path(f'{ds}-{start}')
    p.mkdir(exist_ok=True)
    original = old / f'{ds}-8'
    for name in ('graph.faiss','train.csv','rows','rerank.fp16','query.fvecs','truth.ids'):
        src = (source/'assets'/p/name) if name=='truth.ids' else original/name
        if not (p/name).exists():
            (p/name).symlink_to(src.resolve(strict=True))
        assert (p/name).samefile(src)
    ef = (original/'ef.txt').read_text().strip()
    dim = 128 if ds=='sift' else 96
    env = dict(os.environ,SLAB='4',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    if stage=='cal':
        env['CALIBRATE_ONLY']='1'
    args = [root/'build/ai_exec',here/'policy','serve',dim,p/'graph.faiss',p/'query.fvecs',p,start,'rvv_row_inline@20',17,'measure',ef]
    print(time.ctime(),p,stage,'ef',ef,flush=True)
    tmp = p / (stage+'.part')
    begin = time.monotonic()
    with tmp.open('w') as out, (p/(stage+'.err')).open('w') as err:
        subprocess.run(list(map(str,args)),env=env,input='G\n',text=True,stdout=out,stderr=err,check=True)
    elapsed = time.monotonic()-begin
    tmp.replace(p/(stage+'.csv'))
    (p/(stage+'.seconds')).write_text(str(elapsed))


def rows(file):
    with file.open() as f:
        return list(csv.DictReader(f))


def save(file, data):
    with Path(file).open('x', newline='') as out:
        writer=csv.DictWriter(out,fieldnames=data[0])
        writer.writeheader()
        writer.writerows(data)


def freeze(ds, start):
    p=Path(f'{ds}-{start}')
    cal=rows(p/'cal.csv')
    traces={}
    costs={}
    answers={}
    for r in cal:
        m=r['method']
        if r['kind']=='cal':
            key=int(r['repeat']),int(r['round'])
            assert answers.setdefault(key,r['answer'])==r['answer']
            costs[(m,)+key]=int(r['time_ns'])/128000
        else:
            q=int(r['qid'])
            assert r['kind']=='trace' and start<=q<start+128
            traces[m,q]=int(r['served'])
    assert len(costs)==54 and len(traces)==7*128 and len(answers)==18
    def timing(m):
        return median(median(costs[m,i,j] for j in range(3)) for i in range(6))
    def served(m):
        return mean(traces[m,q] for q in range(start,start+128))
    c=(timing('base')-timing('same'))/served('same')
    h=timing('same')-timing('round')
    output=[]
    for m in methods[1:]:
        extra=served(m)-served('same')
        prediction=c*extra-h
        output.append(dict(dataset=ds,start=start,method=m,c_us=c,h_us=h,extra_cal=extra,pred_us=prediction,choice=m if prediction>0 else 'round',timed_cal_s=sum(costs.values())*128/1e6,wall_s=(p/'cal.seconds').read_text()))
    return output


if __name__=='__main__':
    with (study/'cpu8-layout.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not Path('policy').exists():
            build()
        frozen=Path('choices.csv')
        if not frozen.exists():
            for ds,start in cases:
                if not Path(f'{ds}-{start}/cal.csv').exists():
                    measure(ds,start,'cal')
            save(frozen,[r for ds,start in cases for r in freeze(ds,start)])
            Path('freeze.sha256').write_text(hashlib.sha256(frozen.read_bytes()).hexdigest())
            print('Frozen before validation',time.ctime(),flush=True)
        assert Path('freeze.sha256').read_text()==hashlib.sha256(frozen.read_bytes()).hexdigest()
        for ds,start in cases:
            if not Path(f'{ds}-{start}/test.csv').exists():
                measure(ds,start,'test')
        print('All cases complete',time.ctime(),flush=True)
