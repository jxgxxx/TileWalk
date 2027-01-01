from prepare import *
from collections import Counter
checks=[]
for ds in sets:
    g=ds+'-16'
    path=Path('plan')/(g+'-vertices.bin')
    counts=struct.iter_unpack('<IIII',path.read_bytes())
    rows=records(old/g/'train.csv')
    trained={int(r['node']):(int(r['visits']),int(r['candidates'])) for r in rows}
    zero=positive=empty=different=0
    for i,(d,f,h,s) in enumerate(counts):
        prior=trained.get(i,(0,0))
        assert s==d*(sets[ds][0]+16) and 0<=h<=f*d
        if d and not h:zero+=1
        if h:positive+=1
        different+=int(h!=prior[1])
        empty+=f-prior[0]
    for b in [2,4,6]:
        def layout(t):return Path(f'plan/{g}-{b}-{t}.widths').read_bytes()
        elig=layout('C')
        count=sum(bool(d) for d in elig)
        checks.append(dict(graph=g,budget=b,nonempty_zero_H=zero,positive_H=positive,admitted=count,zero_H_admitted=max(0,count-positive),eligible_equals_density=int(elig==layout('density')),changed_H_vs_history=different,extra_expansions_vs_history=empty))
save('tables/train_support.csv',checks)
for r in checks:print(r,flush=True)
