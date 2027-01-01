from prepare import *
from collections import Counter

def support(g,stage,path):
    counts=Counter()
    for q,v,m in struct.iter_unpack('<IIQ',path.read_bytes()):
        if m:counts[v]+=m.bit_count()
    vertices=(Path('plan')/(g+'-vertices.bin')).read_bytes()
    seen={v for v in counts if struct.unpack_from('<I',vertices,16*v+8)[0]>0}
    result=[]
    for b in ([4] if stage=='test' else [2,4,6]):
        for t in ['C','density','frequency','degree']:
            w=Path(f'plan/{g}-{b}-{t}.widths').read_bytes()
            total=sum(counts.values())
            hot=sum(counts[v] for v in seen if w[v])
            cold=sum(k for v,k in counts.items() if v not in seen and w[v])
            r=dict(graph=g,block=stage,budget=b,variant=t,all_candidates=total,trained_candidates=sum(counts[v] for v in seen),served_trained=hot,served_other=cold,coverage=(hot+cold)/total)
            if stage=='cal':
                saved=next(row for row in records(f'plan/{g}-admission.csv') if row['variant']==t and int(row['budget'])==b)
                assert int(saved['eligible'])==total and int(saved['served'])==hot+cold
            else:
                saved=next(row for row in records(f'checks/{g}-{b}-3072-trace-C.csv') if row['variant']==t)
                assert int(saved['eligible'])==total and int(saved['served'])==hot+cold
            result.append(r)
    return result

rows=[]
for ds in sets:
    g=ds+'-16'
    rows.extend(support(g,'cal',Path(f'trace/{g}-cal.bin')))
    p=Path(f'trace/{g}-3072-trace-C-4.bin')
    if p.exists() and Path(f'checks/{g}-4-3072-trace-C.csv').exists():rows.extend(support(g,'test',p))
save('tables/coverage_split.csv',rows)
for r in rows:
    if r['budget']==4 and r['variant'] in ['C','degree']:print(*r.values())
