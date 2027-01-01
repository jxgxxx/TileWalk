from pathlib import Path
import struct,math,csv
folder=Path(__file__).resolve().parent
source=Path('/opt/tilewalk/data/gist')
truth=[set(r) for r in struct.iter_unpack('<10q',(folder/'gist1m/truth.ids').read_bytes())]
old=[set(r[1:11]) for r in struct.iter_unpack('<101i',(source/'gist_source_groundtruth_k100.clean.ivecs').read_bytes())]
def readrow(f,i):
    f.seek(i*3844);r=struct.unpack('<I960f',f.read(3844));assert r[0]==960;return r[1:]
with (source/'gist_base.clean.fvecs').open('rb') as base,(source/'gist_query.clean.fvecs').open('rb') as queries,(folder/'truth_delta.csv').open('w',newline='') as out:
    w=csv.writer(out);w.writerow(['query','new_only','source_only','d2_new_f64','d2_source_f64','new_minus_source','identical_vectors'])
    for q in range(616,1000):
        a=truth[q-488];b=old[q]
        if a==b:continue
        v=readrow(queries,q)
        for i,j in zip(sorted(a-b),sorted(b-a)):
            x=readrow(base,i);y=readrow(base,j);da=math.fsum((p-r)**2 for p,r in zip(x,v));db=math.fsum((p-r)**2 for p,r in zip(y,v))
            w.writerow([q,i,j,da,db,da-db,x==y]);print(q,i,j,da,db,da-db,x==y)
