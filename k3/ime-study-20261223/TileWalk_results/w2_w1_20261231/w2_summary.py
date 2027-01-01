"""Rebuild W2 tables from the frozen selectors, per-process CSVs and launch logs."""
import csv
import hashlib
import json
from pathlib import Path
from statistics import median

root=Path(__file__).resolve().parent
out=root/'W2'
raw=out/'raw'
names={'A':'Faiss','B':'One','C':'RVV','D':'IME'}

def digest(data):
    return hashlib.sha256(data).hexdigest()

def save(name,rows):
    with (root/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)

def process(ds,old,first,trial,seed,pos,letter,ref):
    path=raw/f'{ds}-{first}-{seed}-{letter}.csv'
    info=json.loads(path.with_suffix('.json').read_text())
    checksum=digest(path.read_bytes())
    assert info['sha256']==checksum and (info['seed'],info['trial'],info['position'],int(info['source_first']))==(seed,trial,pos,old)
    ef=int(ref['ef']); assert int(info['command'][-1])==ef and int(info['command'][7])==first-128
    batches={};times={};answers={};trace={};local={};matrix=0;meta=None;done=False
    with path.open() as f:
        for kind,*fields in csv.reader(f):
            assert not done
            values=list(map(int,fields))
            if kind=='meta':
                assert meta is None
                meta=values
                continue
            assert values[0]==ef
            if kind=='batch':
                _,r,ns,rss=values;assert r not in batches and ns>0 and rss>0
                batches[r]=ns
            elif kind=='lat':
                _,r,q,ns,answer,hits=values
                assert (r,q) not in times and ns>0 and 0<=hits<=10
                times[r,q]=ns
                assert answers.setdefault(q,(answer,hits))==(answer,hits)
            elif kind=='trace':
                _,q,combined,count,served,rows,seen,kept,before,lost,gained,ndis=values
                assert q not in trace and 0<=served<=count and 0<=before<=kept<=seen<=10
                assert before-lost+gained==answers[q][1]<=kept
                trace[q]=(combined,count,ndis);local[q]=served;matrix+=rows
            else:
                assert kind=='done';done=True
    queries=range(first,first+384)
    assert done and sorted(batches)==[0,1,2] and len(times)==1152 and set(answers)==set(queries)
    assert set(trace)==(set() if letter=='A' else set(queries))
    assert (matrix>0)==(letter=='D')
    base,size,packed,membership,_,_=meta
    cap=int(ref['cap_bytes'])
    assert [base,size,packed,membership]==[int(ref[k]) for k in ('base_bytes','index_bytes','packed_nodes','membership')]
    assert 0<size<=cap and (letter!='A' or size==cap)
    hits=sum(h for _,h in answers.values());target=95 if ds=='turing' else 96
    needed=(3840*target+99)//100
    latencies=sorted(median(times[r,q] for r in range(3)) for q in queries)
    assert needed==int(ref['minimum_hits'])
    key=lambda d:digest(repr(sorted(d.items())).encode()) if d else 'NA'
    row=dict(dataset=ds,source_first=old,first=first,last=first+383,trial=trial,seed=seed,position=pos,path=names[letter],ef=ef,
             encoding=ref['encoding'],rerank=ref['rerank'],cap_bytes=cap,index_bytes=size,hits=hits,recall_pct=100*hits/3840,
             target_pct=target,minimum_hits=needed,shortfall_hits=max(needed-hits,0),meets_target=int(hits>=needed),
             batch1_ns=batches[0],batch2_ns=batches[1],batch3_ns=batches[2],qps=384e9/median(batches.values()),p95_us=latencies[364]/1000,
             packed_nodes=packed,membership=membership,eligible=sum(t[1] for t in trace.values()),served=sum(local.values()),matrix_rows=matrix,
             traversal_digest=key(trace),answers_digest=key(answers),local_digest=key(local),raw=path.name,raw_sha256=checksum)
    return row,(answers,trace,local)

def summarize(runs):
    sample=runs[0]['A']
    row={k:sample[k] for k in ('dataset','source_first','first','last','target_pct','minimum_hits','cap_bytes')}
    for letter,name in names.items():
        group=[r[letter] for r in runs]
        for k in ('ef','index_bytes','hits','recall_pct','shortfall_hits','meets_target','traversal_digest','answers_digest','membership','local_digest'):
            assert len({r[k] for r in group})==1,(name,k)
            if k not in ('traversal_digest','answers_digest','membership','local_digest'):row[name+'_'+k]=group[0][k]
        for k in ('qps','p95_us'):row[name+'_'+k]=median(r[k] for r in group)
    row['both_meet_target']=int(row['Faiss_meets_target'] and row['IME_meets_target'])
    row['qps_order']=' > '.join(sorted(names.values(),key=lambda n:-row[n+'_qps']))
    for letter in 'ABC':
        label='IME_vs_'+names[letter]
        matched=bool(row[names[letter]+'_meets_target'] and row['IME_meets_target'])
        row[label+'_scope']='matched_target' if matched else 'fixed_width_only'
        for metric,key,sign in [('qps_gain','qps',1),('p95_drop','p95_us',-1)]:
            values=[sign*100*(rr['D'][key]/rr[letter][key]-1) for rr in runs]
            field=label+'_'+metric
            row[field+'_median_pct']=median(values);row[field+'_min_pct']=min(values);row[field+'_max_pct']=max(values)
            row[field+'_wins']=sum(v>0 for v in values)
            row[field+'_matched_pct']=median(values) if matched else 'NA'
    return row

def main():
    design=json.loads((out/'design.json').read_text())
    assert json.loads((out/'COMPLETE').read_text())['processes']==100
    assert all(r['id_overlap']==r['vector_overlap']==0 and r['unique']==384 for r in design['splits'])
    selected=out/'selected.csv'
    assert digest(selected.read_bytes())==next(h for p,h in design['sha256'].items() if p.endswith('/selected.csv'))
    with selected.open() as f:refs={(r['dataset'],int(r['first']),r['backend']):r for r in csv.DictReader(f)}
    rows=[];summaries=[]
    for ds,old,first,fa,tw in design['blocks']:
        runs=[]
        for trial,(seed,order) in enumerate(design['rounds'],1):
            group={};checks={}
            for pos,letter in enumerate(order,1):
                ref=refs[ds,old,design['paths'][letter]]
                assert int(ref['ef'])==(fa if letter=='A' else tw)
                group[letter],checks[letter]=process(ds,old,first,trial,seed,pos,letter,ref)
            assert checks['B'][:2]==checks['C'][:2]==checks['D'][:2],(ds,first,trial,'trace or answer')
            assert checks['C'][2]==checks['D'][2] and group['C']['membership']==group['D']['membership']
            for letter,r in group.items():
                r['replica_check']='PASS' if letter in 'CD' else 'NA'
                r['traversal_check']='PASS' if letter!='A' else 'NA'
                r['answer_check']='PASS' if letter!='A' else 'truth_only'
                rows.append(r)
            runs.append(group)
        s=summarize(runs);summaries.append(s)
        print(ds,first,'hits',s['Faiss_hits'],s['IME_hits'],'target',s['minimum_hits'],'QPS',*[round(s[n+'_qps'],2) for n in names.values()],s['qps_order'])
        print('IME vs Faiss, One, RVV, paired QPS and p95',[(round(s['IME_vs_'+n+'_qps_gain_median_pct'],3),round(s['IME_vs_'+n+'_p95_drop_median_pct'],3)) for n in ['Faiss','One','RVV']])
    assert len(rows)==100 and len(summaries)==5
    save('W2_runs.csv',rows);save('W2_summary.csv',summaries)
    print('PASS',len(rows),'processes; matched Faiss and IME:',sum(s['both_meet_target'] for s in summaries),'/ 5')
if __name__=='__main__':main()
