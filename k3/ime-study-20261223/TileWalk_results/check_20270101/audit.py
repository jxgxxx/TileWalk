from pathlib import Path
from collections import defaultdict
import csv,hashlib,statistics as st,json
from measure import record,load,out,base

def verify_6912():
    evidence={}; match={}; meta={}
    for name in ['expanded','final_triplet']:
        path=base/name
        for r in load(path/'runs.csv'):
            if r['layout']=='Sd' or r.get('prefetch','1')!='1':continue
            file=path/'raw'/r['raw']
            assert hashlib.sha256(file.read_bytes()).hexdigest()==r['raw_sha256']
            times=defaultdict(list);traces={}
            with file.open() as f:
                for x in csv.reader(f):
                    if x[0]=='lat':times[int(x[2])].append(int(x[3]))
                    if x[0]=='trace':traces[int(x[1])]=x[2:]
            assert len(times)==len(traces)==384 and times.keys()==traces.keys()
            for q,ts in times.items():
                assert len(ts)==3
                key=r['dataset'],int(r['first']),q
                tag=r['layout']
                v=traces[q]
                assert match.setdefault((*key,tag),v)==v
                assert meta.setdefault(key,v[:5]+[v[-1]])==v[:5]+[v[-1]]
                evidence.setdefault(key,defaultdict(list))[name,tag].append(st.median(ts))
    rows=[]
    for key,values in sorted(evidence.items()):
        ds,first,q=key
        w,c=[match[*key,tag] for tag in ('Wd','Cd')]
        more=int(c[6])>int(w[6]);row=dict(dataset=ds,first=first,query_id=q,eligible=w[4],whole_served=w[5],compact_served=c[5],whole_rows=w[6],compact_rows=c[6],more=int(more))
        for name,n in [('expanded',1),('final_triplet',2)]:
            t1,t2=values[name,'Wd'],values[name,'Cd']
            assert len(t1)==len(t2)==n
            row[name+'_whole_us']=st.mean(t1)/1000;row[name+'_compact_us']=st.mean(t2)/1000
            row[name+'_win']=int(more and sum(t2)<sum(t1))
        rows.append(row)
    assert len(rows)==6912
    print('rows,more,old,new,oldonly,newonly',len(rows),sum(r['more'] for r in rows),sum(r['expanded_win'] for r in rows),sum(r['final_triplet_win'] for r in rows),sum(r['expanded_win']>r['final_triplet_win'] for r in rows),sum(r['expanded_win']<r['final_triplet_win'] for r in rows))
    record('queries_check.csv',rows)

def ranking():
    data=out.parent
    pairs=defaultdict(dict);traces={}
    for row in load(data/'runs.csv'):
        if row['config_id']!='turing-16-2' or row['variant'] not in ['C','density']:continue
        tag=row['variant'];pairs[row['seed']][tag]=row
        if tag not in traces:
            with (data/row['trace']).open() as f:traces[tag]={r[1]:r[2:] for r in csv.reader(f) if r[0]=='trace'}
    a,b=traces['C'],traces['density']
    assert len(a)==len(b)==384 and all(a[q][:5]==b[q][:5] and a[q][-1]==b[q][-1] for q in a)
    total=sum(int(r[4]) for r in a.values());rows=[]
    for seed,p in pairs.items():
        x,y=p['C'],p['density'];assert all(x[k]==y[k] for k in ('batch_hash','order_hash','index_bytes','recall_pct'))
        item=dict(first=x['block_id'],seed=seed,eligible=total,recall_pct=x['recall_pct'],index_bytes=x['index_bytes'])
        for name,t,r in [('W',a,x),('density',b,y)]:
            item[name+'_served']=sum(int(v[5]) for v in t.values());item[name+'_pct']=100*item[name+'_served']/total
            for k in ['qps','p95_us']:item[name+'_'+k]=float(r[k])
        item['qps_gain_pct']=100*(float(y['qps'])/float(x['qps'])-1);rows.append(item)
    assert len(rows)==10
    record('density.csv',rows);print('density',rows[0],st.median(r['qps_gain_pct'] for r in rows))

def bfs():
    groups=defaultdict(dict)
    for r in load(base/'physical/runs.csv'):groups[r['dataset'],r['first'],r['seed']][r['variant']]=r
    rows=[]
    for (ds,first,seed),g in groups.items():
        assert len(g)==6 and all(int(r['changed_answers'])==0 for r in g.values())
        t={v:float(r['mean_us']) for v,r in g.items()}
        gap=t['single']-t['fullrvv']
        row=dict(dataset=ds,first=first,seed=seed,**t,changed_traces=g['physical']['changed_traces'])
        for v in ('physical','prefetch','physical_prefetch'):
            row[v+'_share_pct']=100*(t['single']-t[v])/gap
        rows.append(row)
    record('bfs.csv',rows)

verify_6912();ranking();bfs()
