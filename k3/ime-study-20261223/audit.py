from pathlib import Path
from collections import defaultdict
import contextlib,csv,io,statistics,hashlib,os
import run as runner
from build import work

def write(path,rows):
    dest=work/path
    with dest.with_suffix('.tmp').open('w',newline='') as out:
        w=csv.DictWriter(out,fieldnames=rows[0]); w.writeheader();w.writerows(rows)
    dest.with_suffix('.tmp').replace(dest)

def audit():
    references={}; batches={}; records=[]; grouped=defaultdict(list)
    for series in ['records','fused','slabs','low','check']:
        runner.folder=work/series
        for p in sorted(runner.folder.glob('*.csv')):
            ds,offset,seed,label=p.stem.split('-');offset=int(offset);seed=int(seed)
            if offset==0: continue
            with contextlib.redirect_stdout(io.StringIO()):
                row,(diag,throughput,hits)=runner.run(ds,offset,seed,label)
            assert references.setdefault((ds,offset),(diag,hits))==(diag,hits),p
            assert batches.setdefault((ds,offset,seed),throughput)==throughput,p
            row['series']=series
            records.append(row)
            grouped[series,ds,offset,label].append(row)
    summary=[]
    for (series,ds,offset,label),reps in grouped.items():
        out=dict(series=series,ds=ds,start=offset+128,method=label,processes=len(reps))
        for key in ['recall','qps','p50','p95','p99','index_bytes','rss_kib']:
            out[key]=statistics.median(r[key] for r in reps)
        summary.append(out)
    write('process.csv',records);write('summary.csv',summary)
    comparisons=[]
    for (series,ds,offset,label),reps in grouped.items():
        candidates={'pairime':['pairrvv','old'],'native':['old'],'fast':['old','vfast'],'vfast':['rvv'],'stream':['old','vstream'],'exactime':['old','priorime','roundime','exactrvv','priorrvv'],'roundime':['priorime','roundrvv'],'exactrvv':['priorrvv'],'priorime':['priorrvv']}.get(label,[])
        for b in ['b2','b4','b6']:
            if label==b+'fast': candidates=[b+'old',b+'vfast',b+'rvv']
            if label==b+'exactime': candidates=[b+'exactrvv',b+'roundime',b+'priorime',b+'priorrvv',b+'old',b+'rvv']
        for base in candidates:
            refs={r['seed']:r for r in grouped.get((series,ds,offset,base),[])}
            common=[(r,refs[r['seed']]) for r in reps if r['seed'] in refs]
            if not common:continue
            stat=dict(series=series,ds=ds,start=offset+128,method=label,baseline=base,pairs=len(common),joint_wins=sum(r['qps']>ref['qps'] and r['p95']<ref['p95'] for r,ref in common))
            for key in ['qps','p95','p99','index_bytes','rss_kib']:
                stat[key+'_change_pct']=round(100*(statistics.median(r[key] for r,_ in common)/statistics.median(ref[key] for _,ref in common)-1),3)
            comparisons.append(stat)
    if comparisons:write('comparisons.csv',comparisons)
    print(len(records),'processes;',len(references)*384,'independent query positions; all traces, answers, paired batch results verified')
if __name__=='__main__':audit()
