from build import study,flags,libs
from measure import c,cap,record,out,load,probe
from pathlib import Path
from statistics import median
import subprocess,fcntl,sys,time,csv,json

def scan():
    code=(study/'external/standard.cpp').read_text()
    code=code.replace('#include "timing.inc"','''int total=0;
        faiss::hnsw_stats.reset();
        for(int q=128;q<512;++q){Answer a{};run(q,a);total+=hits_at(a,q);}
        std::cout<<"point,"<<ef<<","<<total<<","<<faiss::hnsw_stats.ndis<<std::endl;''')
    (out/'scan.cpp').write_text(code)
    subprocess.run([*flags,'-march=rv64gcv',out/'scan.cpp',*libs,'-o',out/'scan'],check=True)
    data=[];choices=[]
    for ds,start,*_ in cap.POINTS[:4]:
        root=c.replay/'inputs'/ds
        refs=cap.REFERENCES[ds,start]; low=refs['faiss'][0];high=refs['sq8'][0]
        grid=list(range(low,high+1))
        args=[c.root/'build/ai_exec',out/'scan','serve',c.external.settings[ds][0],root/'graph.faiss',root/'query.fvecs',c.work/f'{ds}-{start}',start,'faiss_sq8',17,'measure',*grid]
        result=subprocess.check_output(list(map(str,args)),env=c.configured,text=True)
        readings=[]
        for r in csv.reader(result.splitlines()):
            if r[0]=='point':
                row=dict(dataset=ds,first=start+128,ef=int(r[1]),hits=int(r[2]),recall_pct=int(r[2])/38.4,ndis_per_q=int(r[3])/384)
                readings.append(row)
        assert [r['ef'] for r in readings]==grid and readings[-1]['hits']==refs['sq8'][1]
        choice=next(r for r in readings if r['hits']>=3687)
        print(ds,start+128,choice,flush=True)
        choices.append(choice);data+=readings
        record('sq8_scan.csv',data)
    record('sq8_selected.csv',choices)

def confirm():
    results=[]
    choices=load(out/'sq8_selected.csv')
    assert len(choices)==4
    cap.SEEDS=(163,179,193)
    with (c.study/'cpu8-layout.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        for trial,seed in enumerate(cap.SEEDS,1):
            for i,r in enumerate(choices):
                ds=r['dataset'];start=int(r['first'])-128
                points=[('faiss',*cap.REFERENCES[ds,start]['faiss']),('sq8',int(r['ef']),int(r['hits']))]
                if (i+trial)%2==0:points.reverse()
                for position,(b,w,hits) in enumerate(points,1):
                    row=probe(ds,start,b,w,trial,position)
                    assert row['hits']==hits
                    results.append(row);record('sq8_fine_runs.csv',results)
                    print(time.ctime(),seed,ds,start+128,b,w,hits,round(row['qps'],2),flush=True)
    print('COMPLETE',flush=True)
if __name__=='__main__':
    if 'scan' in sys.argv:scan()
    if 'confirm' in sys.argv:confirm()
