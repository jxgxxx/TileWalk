from pathlib import Path
from collections import defaultdict
import csv,hashlib,statistics as st,json
root=Path(__file__).resolve().parent

def read(name):
    with (root/(name+'.csv')).open() as f:return list(csv.DictReader(f))
def save(name,rows):
    with (root/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
threads=read('thread_check')
program=threads[0]['driver_sha256']
assert hashlib.sha256((root.parent.parent/'external/standard').read_bytes()).hexdigest()==program
checked=[];groups=defaultdict(list);scores=[]
scan=read('sq8_scan');assert len(scan)==94
for r in read('sq8_fine_runs'):
    file=root/'raw'/r['raw']; meta=json.loads(file.with_suffix('.json').read_text())
    assert meta['observed']==[['1','8','1800000']] and meta['samples']>0
    assert hashlib.sha256(file.read_bytes()).hexdigest()==r['raw_sha256']
    checked.append(dict(raw=r['raw'],samples=meta['samples'],observed_threads=1,cpu=8,khz=1800000,driver_sha256=program,**meta['env']))
    groups[r['dataset'],r['first']].append(r)
assert len(groups)==4 and len(checked)==24
save('fine_thread_check',checked)
for (ds,q),g in groups.items():
    assert len(g)==6
    scope=[r for r in scan if (r['dataset'],r['first'])==(ds,q)]
    assert [int(r['ef']) for r in scope]==list(range(int(scope[0]['ef']),int(scope[-1]['ef'])+1))
    choice=next(r for r in scope if int(r['hits'])>=3687)
    data=dict(dataset=ds,first=q,start_ef=scope[0]['ef'],end_ef=scope[-1]['ef'])
    for key in ('faiss','sq8'):
        h=[r for r in g if r['backend']==key];assert len(h)==3 and len(set(r['answer_digest'] for r in h))==1
        assert all(int(r['hits'])>=3687 for r in h)
        if key=='sq8':assert all((r['ef'],r['hits'])==(choice['ef'],choice['hits']) for r in h)
        for field in ['ef','qps','p95_us','recall_pct','hits','index_bytes']:
            data[f'{key}_{field}']=st.median(float(r[field]) for r in h)
    ratios=[]
    for seed in ('163','179','193'):
        qr={r['backend']:float(r['qps']) for r in g if r['seed']==seed}
        ratios.append(qr['faiss']/qr['sq8'])
    data.update(ratio=st.median(ratios),lo=min(ratios),hi=max(ratios))
    scores.append(data)
save('fine_summary',scores)
print('checked samples',sum(int(t['samples']) for t in checked))
for r in scores:print(r['dataset'],r['first'],r['faiss_qps'],r['sq8_ef'],r['sq8_qps'],r['ratio'])
