from pathlib import Path
from collections import defaultdict
import statistics as st,csv,struct,hashlib,json,sys
root=Path(__file__).resolve().parent

def rows(path):
    with path.open() as f:return list(csv.DictReader(f))

def save(path,data):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=data[0].keys());w.writeheader();w.writerows(data)

def analyze(folder,name):
    path=root/folder
    runs=rows(root/(name+'_runs.csv'))
    assert len(runs)==(9 if name=='high' else 21)
    checked=[]; common=None; reports=[]; signatures={}
    for r in runs:
        b={'One':1,'F':1,'2B':2,'4B':4}[r['budget']]
        t={'One':'one','RVV':'rvv','IME':'exact'}[r['backend']]
        raw=path/f"run-{b}-{t}-{r['seed']}.csv"
        with raw.open() as data:records=list(csv.reader(data))
        trace={int(x[1]):x[2:4] for x in records if x[0]=='trace'}
        answer={int(x[3]):x[5:] for x in records if x[0]=='lat' and x[2]=='0'}
        assert set(trace)==set(answer)==set(range(616,1000))
        if common is None:common=(trace,answer)
        assert common==(trace,answer)
        assert int(r['eligible'])==sum(int(x[1]) for x in trace.values())
        assert int(r['served'])==sum(int(x[4]) for x in records if x[0]=='trace')
        assert int(r['index_bytes'])==int(records[0][2])
        sign=hashlib.sha256(repr(sorted(trace.items())+sorted(answer.items())).encode()).hexdigest()
        checked.append(dict(file=raw.name,sha256=hashlib.sha256(raw.read_bytes()).hexdigest(),trace_answer_sha256=sign,replicas=records[0][3],membership=records[0][4],qps=r['qps']))
        assert signatures.setdefault(r['budget'],records[0][1:5])==records[0][1:5]
    save(root/(name+'_checks.csv'),checked)
    truths=[list(r) for r in struct.iter_unpack('<10q',(path/'truth.ids').read_bytes())]
    assert len(truths)==512 and all(len(set(r))==10 for r in truths)
    if folder=='gist1m':
        ref=Path('/opt/tilewalk/data/gist/gist_source_groundtruth_k100.clean.ivecs')
        external=[r[1:11] for r in struct.iter_unpack('<101i',ref.read_bytes())]
        for q in range(616,1000):
            a=truths[q-488]; b=external[q]
            reports.append(dict(q=q,shared=len(set(a)&set(b)),same_order=int(tuple(a)==b),hits=common[1][q][1]))
        save(root/'gist_truth.csv',reports)
        print('top ten overlap',sum(r['shared'] for r in reports),'out of',3840)
    print('validated',name,signatures)

def validate_split():
    assignment=defaultdict(set);counts=defaultdict(int);seen=set()
    for r in rows(root/'shift_splits.csv'):
        key=r['dataset'],r['seed'];q=int(r['q']);assert (key,q) not in seen;seen.add((key,q))
        assignment[key,r['cluster']].add(r['side']);counts[key,r['side'],r['role']]+=1
    assert len(seen)==5632*6 and all(len(v)==1 for v in assignment.values())
    assert len(counts)==36 and all(v==2048 if k[-1]=='train' else v==384 for k,v in counts.items() if k[-1]!='unused')
    data=rows(root/'shift.csv');assert len(data)==288
    print('verified disjoint cluster partitions',len(assignment))

if __name__=='__main__':
    validate_split()
    analyze('gist','gist')
    if 'full' in sys.argv:analyze('gist1m','million')
    if 'high' in sys.argv:analyze('gist640','high')

