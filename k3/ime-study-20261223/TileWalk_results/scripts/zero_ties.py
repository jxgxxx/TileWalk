"""Post hoc calibration only, independent of the preregistered schedules."""
from prepare import *
from array import array
from collections import defaultdict
import sys
assert sys.byteorder=='little'
output=[]
for ds,(dim,ef) in sets.items():
    g=ds+'-16'
    p=Path('plan')
    stats=memoryview((p/f'{g}-vertices.bin').read_bytes()).cast('I')
    order=memoryview((p/f'{g}-eligible.ranking').read_bytes()).cast('I')
    assert len(stats)==len(order)*4
    known=array('I')
    tied=[array('I') for _ in range(33)]
    for node in order:
        degree=stats[node*4]
        if not degree:continue
        if stats[node*4+2]:known.append(node)
        else:tied[degree].append(node)
    cal=list(struct.iter_unpack('<IIQ',Path(f'trace/{g}-cal.bin').read_bytes()))
    for b in (2,4,6):
        baseline=next(r for r in records('admission.csv') if r['graph']==g and int(r['budget'])==b and r['variant']=='C')
        n=len(order);base=int(baseline['base_bytes']);cap=int(baseline['cap_bytes'])
        left=(cap-base-4*(n+1)-256)//(dim+16)
        w=bytearray(n)
        for node in itertools.chain(known,*reversed(tied)):
            d=stats[node*4]
            if d<=left:w[node]=d;left-=d
            if not left:break
        original=(p/f'{g}-{b}-C.widths').read_bytes()
        assert all(original[v]==w[v] for v in known)
        size=base+4*(n+1)+128*(1+(sum(w)*(dim+16)+127)//128)
        assert size<=cap
        served=rows=eligible=0
        for q,v,mask in cal:
            assert 3072<=q<3200
            eligible+=mask.bit_count()
            if w[v]:
                served+=mask.bit_count()
                rows+=8*((mask.bit_length()+7)//8)
        assert eligible==int(baseline['eligible'])
        result=dict(graph=g,budget=b,phase='posthoc_calibration_only',block_id=3072,count=128,original_coverage=float(baseline['coverage']),tie_coverage=served/eligible,change_pp=100*(served/eligible-float(baseline['coverage'])),original_rows=int(baseline['matrix_rows']),tie_rows=rows,original_fetches=int(baseline['fetches']),tie_fetches=eligible-served,eligible=eligible,served=served,index_bytes=size,cap_bytes=cap,sha256=hashlib.sha256(w).hexdigest())
        output.append(result)
        print(g,b,round(result['change_pp'],3),result['original_rows'],rows,flush=True)
save('tables/posthoc_zero_ties.csv',output)
