from pathlib import Path
from array import array
import csv,struct,hashlib
from build import work

def offsets(file,n):
    off=array('I')
    with file.open('rb') as inp:off.fromfile(inp,n+1)
    return off

def summarize():
    for ime in sorted(work.glob('*-b*ime.layout')):
        ds,label=ime.stem.split('-')
        rvv=work/(ds+'-'+label[:-3]+'rvv.layout')
        if label=="b4roundime":rvv=work/(ds+"-b4priorime.layout")
        if not rvv.exists():assert ds=="turing" and label=="b4priorime"
        n=2000000 if ds=='turing' else 1000000
        d=96 if ds=='deep' else 128
        off=offsets(ime,n)
        if rvv.exists(): assert off==offsets(rvv,n) and ime.stat().st_size==rvv.stat().st_size
        total=off[-1]
        assert total*(d+16)+4*(n+1)+128<=ime.stat().st_size<total*(d+16)+4*(n+1)+256
        selected=sum(a<b for a,b in zip(off,off[1:]))
        for start in ([9216] if ds=='turing' else [5632,6656]):
            hits=visits=served=rows=issued=0
            for v,m in struct.iter_unpack('<II',(work/f'{ds}-{start}.masks').read_bytes()):
                visits+=1;rows+=m.bit_count();w=off[v+1]-off[v]
                if w:
                    assert m.bit_length()<=w<=32
                    hits+=1;served+=m.bit_count()
                    issued+=w if 'prior' in label else (m.bit_length()+7)//8*8
            yield dict(dataset=ds,method=label,start=start+128,selected=selected,slots=total,visits=visits,hits=hits,eligible=rows,served=served,coverage_pct=100*served/rows,issued=issued,payload_with_map=ime.stat().st_size,offset_digest=hashlib.sha256(off).hexdigest())
if __name__=='__main__':
    rows=list(summarize())
    with (work/'coverage.csv').open('w',newline='') as out:
        writer=csv.DictWriter(out,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
