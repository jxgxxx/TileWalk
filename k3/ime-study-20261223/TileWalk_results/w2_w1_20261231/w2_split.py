"""Non-timed, separate hashes for the two sequences already checked jointly in W2."""
import csv, json, os, sys, subprocess, fcntl, platform
from pathlib import Path
from w2 import out,raw,rounds,blocks,c,sha,width,freeze,prev

folder=out/'diagnostic'
build=folder/'build'
original=prev/'budget_ladder/build'

def prepare():
    build.mkdir(parents=True,exist_ok=True)
    hashes=json.loads((original.parent/'design.json').read_text())['sha256']
    for name in ('probe.cpp','probe.inc','probe_measure.inc','link.py'):
        path=original/name
        assert sha(path)==hashes[str(path)]
        text=path.read_text()
        if name=='link.py':
            assert text.count(str(original))==2
            text=text.replace(str(original),str(build))
        if name=='probe_measure.inc':
            a=text.index('    #include "timing.inc"');b=text.index('    if (custom) {',a)
            text=text[:a]+'    Answer check{};\n'+text[b:]
            text=text.replace('            require(digest(check)==digest(outputs[q-kCalibration]),"inconsistent trace answer");','')
            pos=text.index('            auto* exact=truth.data()')
            text=text[:pos]+r'''
            uint64_t expansions_hash=UINT64_C(14695981039346656037);
            uint64_t candidates_hash=UINT64_C(14695981039346656037);
            for (auto v:scorer.expansions) expansions_hash=mix(expansions_hash,v);
            for (auto v:scorer.scored) candidates_hash=mix(candidates_hash,v);
            std::cout << "split," << start+q << ',' << expansions_hash << ',' << candidates_hash
                      << ',' << digest(check) << ',' << h << ',' << scorer.expansions.size()
                      << ',' << scorer.scored.size() << '\n';
        }
        scorer.trace=false;
    }
    require(sched_getcpu()==8,"CPU migration");
}
active_layout=nullptr;
online_pack::active=nullptr;
'''
        width.ladder.freeze(build/name,text.encode())
    if not (build/'probe').exists():
        with (build/'compile.log').open('w') as log:
            subprocess.run([sys.executable,'-B',build/'link.py'],cwd=width.cap.EXTERNAL,env=dict(os.environ,PYTHONPATH=str(width.cap.EXTERNAL)),stdout=log,stderr=subprocess.STDOUT,check=True)
        (build/'probe.new').replace(build/'probe')
    freeze(folder/'hashes.json',{name:sha(build/name) for name in ('probe','probe_measure.inc','probe.cpp','probe.inc','link.py')})

def run(ds,first,letter):
    stem=f'{ds}-{first}'
    info=json.loads((raw/f'{stem}-101-{letter}.json').read_text())
    cmd=info['command'];cmd[1]=str(build/'probe')
    result=folder/f'{stem}-{letter}.csv'
    if not result.exists():
        part=result.with_suffix('.part')
        with part.open('w') as stdout,result.with_suffix('.err').open('w') as stderr:
            subprocess.run(cmd,env=dict(c.configured,**info['environment']),stdout=stdout,stderr=stderr,check=True)
        part.replace(result)
    with result.open() as f:rows=list(csv.reader(f))
    assert len(rows)==385 and rows[0][0]=='meta'
    split={int(r[1]):r[2:] for r in rows if r[0]=='split'}
    assert set(split)==set(range(first,first+384))
    for seed,_ in rounds:
        with (raw/f'{stem}-{seed}-{letter}.csv').open() as f:timed=list(csv.reader(f))
        assert rows[0][:5]==timed[0][:5]
        for r in timed:
            if r[0]=='trace':assert split[int(r[2])][3]==r[3]
            if r[0]=='lat':assert split[int(r[3])][2]==r[5]
    return split

if __name__=='__main__':
    assert platform.machine()=='riscv64' and (out/'COMPLETE').is_file()
    with (c.study/'cpu8-layout.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);prepare()
        for ds,old,first,fa,tw in blocks:
            one,rvv,ime=[run(ds,first,k) for k in 'BCD']
            assert one==rvv==ime
            print(ds,first,len(one),'separate expansions, candidates and answers match, linked to five timed rounds',flush=True)
    print('PASS 1920 independent queries, 5760 path traces',flush=True)
