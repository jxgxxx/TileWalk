"""Six equal-size blocks, identical CAR order and 4B limit, with or without prefetching the scattered fallback."""
import csv
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import time

from layouts import BASE, WORK, BLOCKS, hw, check, get_lock, freeze
from expanded_inputs import DIR, ALL_STARTS
from build_strong import compile_command, BUILD as FIXED_BUILD, replace_once
from cap_prefetch import patch_scorer
from timing import input_plan

BUILD=DIR/'build'
BINARY=BUILD/'bench'
# Each comparison is reversed on the next query block. Wd and Cd always use identical policies.
ORDERS=(('Wd0','Cd0','Cd1','Wd1'), ('Cd0','Wd1','Wd0','Cd1'), ('Wd1','Cd1','Wd0','Cd0'))
TRACE='''
    // Keep the diagnostic pass out of the timing loop and reuse the same in-memory index.
    for(size_t q=first;q<first+count;++q){
        trace_one(q);
        tw::Counts c;
        for(auto e:visits) c.add(e,widths[e.node]);
        require(c.total==eligible && c.served==served && c.rows==kernel_rows,"trace vs execution");
        std::cout<<"trace,"<<q+start<<','<<answer_hash(answer)<<','<<tw::hash_list(scorer.expansions)
                 <<','<<tw::hash_list(scorer.scored)<<','<<answer.stats.ndis<<','<<eligible<<','<<served
                 <<','<<kernel_rows<<','<<c.local<<','<<overlap(truth.data()+q*kTop,answer.ids.data())<<'\\n';
    }
'''


def build():
    BUILD.mkdir(parents=True,exist_ok=True)
    check((DIR/'PREPARED').is_file(),'missing truth files')
    check(json.loads((DIR/'PREPARED').read_text())['queries']==hw.sha256(DIR/'queries.csv'),'query file changed')
    source=BASE/'build'
    stage=(BASE/'scripts/study.inc').read_text()
    stage=replace_once(stage, 'const double ready=ns();', '''
const char* pf=std::getenv("ROW_PREFETCH");
require(pf && (std::string_view(pf)=="1" || std::string_view(pf)=="0") &&
        (tag=="Wd" || tag=="Cd") && task=="time" && graph.nb_neighbors(0)==32 &&
        std::string_view(slab_mode)=="4" && active_layout, "layout prefetch setup");
scorer.prefetch_rows=(pf[0]=='1');
std::cout<<"prefetch,"<<int(scorer.prefetch_rows)<<std::endl;
const double ready=ns();''')
    anchor='require(sched_getcpu()==8,"thread migration");'
    stage=replace_once(stage,anchor,TRACE+anchor)
    code={'trial.inc':patch_scorer((source/'trial.inc').read_text()),'study.inc':stage,
          'options.h':(source/'options.h').read_text(),'bench.cpp':(source/'bench.cpp').read_text()}
    for name,text in code.items():
        freeze(BUILD/name,text.encode())
    cmd=compile_command()
    cmd[cmd.index(str(FIXED_BUILD/'bench.cpp'))]=str(BUILD/'bench.cpp')
    cmd[-1]=str(BUILD/'bench.new')
    files=[*(BUILD/name for name in code),BASE.parent/'generalization/replay_prepare.cpp',BASE/'scripts/support.h',
           Path(__file__).resolve(),WORK/'cap_prefetch.py',WORK/'expanded_inputs.py',DIR/'PREPARED',hw.LAUNCHER]
    files.extend(Path(s) for s in cmd if s.endswith(('.a','.o')))
    design=dict(sha256={str(p):hw.sha256(p) for p in files},command=cmd,starts=ALL_STARTS,cpu=8,
                algorithm='same positive prefix, descending degree for the zero-score suffix',
                variants=['Wd0','Cd0','Wd1','Cd1'],orders=ORDERS,seed=1800,
                repetitions='six different query blocks each with three shuffled batch passes, three latency passes and one validation pass')
    freeze(DIR/'design.json',json.dumps(design,sort_keys=True,indent=2).encode())
    if not BINARY.exists():
        with (BUILD/'compile.log').open('w') as log:
            subprocess.run(cmd,cwd=BASE,stdout=log,stderr=subprocess.STDOUT,check=True)
        (BUILD/'bench.new').replace(BINARY)
    freeze(BUILD/'bench.sha256',hw.sha256(BINARY).encode())


def run(ds,start,idx,pos,flag,plan):
    tag=flag[:2]
    dim,ef=hw.DATASETS[ds]
    asset=DIR/'assets'/f'{ds}-16-{start}'
    path=DIR/'raw'/f'{ds}-{start}-{flag}.csv'
    seed=1800+idx
    cmd=[hw.LAUNCHER,BINARY,'serve',dim,asset/'graph.faiss',asset/'query.fvecs',asset,start,
         'rvv_row_inline@20',seed,'measure',ef,ds+'-16','time',tag]
    if not path.exists():
        check(not (DIR/'COMPLETE').exists(),path,'missing run')
        env=dict(os.environ,SLAB='4',ROW_PREFETCH=flag[-1],OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
        check(not any(name in env for name in ('FUSE','NATIVE32','PAIR_FILE','MASK_FILE','RANK')),'unexpected environment')
        tmp=path.with_suffix('.tmp')
        config=dict(utc=hw.utc_now(),command=list(map(str,cmd)),prefetch=int(flag[-1]),before=hw.readings())
        with tmp.open('wb') as out,path.with_suffix('.err').open('wb') as err:
            subprocess.run(config['command'],cwd=WORK,env=env,stdout=out,stderr=err,check=True)
        config.update(end=hw.utc_now(),after=hw.readings())
        path.with_suffix('.json').write_text(json.dumps(config,indent=2))
        tmp.replace(path)
    by_kind={}
    with path.open() as f:
        for kind,*r in csv.reader(f):
            by_kind.setdefault(kind,[]).append(r)
    check(by_kind['done']==[['time']] and by_kind['prefetch']==[[flag[-1]]],path,'configuration')
    meta=by_kind['meta'][0]
    check(int(meta[1])==8 and int(meta[3])==int(plan[tag]['index_bytes'])<=4*int(meta[2]),path,'budget')
    original=hw.parse_rows(WORK/'raw'/f'{ds}-3456-trace-0-{3 if tag=="Wd" else 5}-{tag}.csv','meta')[0]
    check(meta[9]==original[9],path,'width hash')
    check(int(meta[7])%16384==0 and int(meta[8])-int(meta[7])==4096,path,'queue')
    trace=by_kind['trace']
    ids=range(start+128,start+512)
    check([int(t[0]) for t in trace]==list(ids),path,'query ids')
    if start in BLOCKS:
        ref=list((WORK/'raw').glob(f'{ds}-{start}-trace-*-{tag}.csv'))
        check(len(ref)==1 and trace==hw.parse_rows(ref[0],'trace'),path,'differs from original trace')
    latency={}
    for rep,q,elapsed,ans,hits in by_kind['lat']:
        q=int(q)
        t=trace[q-start-128]
        check(q in ids and (rep,q) not in latency and rep in ('0','1','2') and int(elapsed)>0,path,'timing')
        check(t[1]==ans and t[9]==hits,path,q,'answer')
        latency[rep,q]=int(elapsed)
    batch=by_kind['batch']
    check(len(latency)==1152 and [r[0] for r in batch]==['0','1','2'],path,'repeats')
    latency_us=sorted(median(latency[rep,q] for rep in ('0','1','2')) for q in ids)[364]/1000
    signature=hw.trace_signature(trace)
    elapsed=median(int(r[1]) for r in batch)
    record=dict(dataset=ds,first=start+128,seed=seed,position=pos,variant=flag,layout=tag,prefetch=flag[-1],
                index_bytes=meta[3],width_hash=meta[9],qps=384e9/elapsed,mean_us=elapsed/384000,p95_us=latency_us,
                raw=path.name,raw_sha256=hw.sha256(path),**signature)
    return record,trace,[r[2:] for r in batch]


def main():
    with get_lock():
        build()
        with (DIR/'queries.csv').open() as f:
            splits=list(csv.DictReader(f))
        check(len(splits)==18 and all((r['unique'],r['overlap_training'],r['overlap_previous'])==('384','0','0') for r in splits),'overlap in test sets')
        (DIR/'raw').mkdir(exist_ok=True)
        runs=[]
        pairs=[]
        for ds in hw.DATASETS:
            plan=input_plan(ds)
            for idx,start in enumerate(ALL_STARTS):
                order=ORDERS[idx//2]
                if idx%2:
                    order=order[::-1]
                print(time.ctime(),ds,start+128,'starting',order,flush=True)
                group={v:run(ds,start,idx,i,v,plan) for i,v in enumerate(order)}
                for k,(row,trace,batch) in group.items():
                    check(batch==group['Wd0'][2],ds,start,'batch and query order')
                    check(trace==group[k[:2]+'0'][1],ds,start,'prefetch changed work')
                    check(all(a[:6]==b[:6] and a[9]==b[9] for a,b in zip(trace,group['Wd0'][1])),ds,start,'traversal')
                    runs.append(row)
                for a,b in [('Wd0','Cd0'),('Wd1','Cd1'),('Wd0','Wd1'),('Cd0','Cd1')]:
                    left,right=group[a][0],group[b][0]
                    pairs.append(dict(dataset=ds,first=start+128,baseline=a,variant=b,
                                      qps_gain_pct=100*(right['qps']/left['qps']-1),
                                      p95_drop_pct=100*(1-right['p95_us']/left['p95_us']),
                                      saved_us=left['mean_us']-right['mean_us'],
                                      extra_served=(right['locally_served_neighbors']-left['locally_served_neighbors'])/384,
                                      extra_rows=(right['matrix_rows']-left['matrix_rows'])/384))
                hw.save_csv(DIR/'runs.csv',runs)
                hw.save_csv(DIR/'pairs.csv',pairs)
                print(time.ctime(),len(runs),'of 72',ds,start+128,[round(r['qps_gain_pct'],3) for r in pairs[-4:]],flush=True)
        check(len(runs)==len(pairs)==72,'incomplete run')
        freeze(DIR/'COMPLETE',b'72 processes, 18 block comparisons, each with two prefetch settings\n')
        print('COMPLETE',flush=True)


if __name__=='__main__':
    main()
