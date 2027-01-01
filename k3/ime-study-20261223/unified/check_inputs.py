from pathlib import Path
import hashlib,os,struct
os.chdir('/opt/tilewalk/ime-study-20261223/unified')
for ds,d in [('sift',128),('deep',96)]:
    p=Path(ds+'-7680')
    raw=(p/'query.fvecs').read_bytes()
    items=[raw[i:i+4*(d+1)] for i in range(0,len(raw),4*(d+1))]
    new=set(items[7808:8192])
    prev=items[:2048]+items[5632:6144]+items[6656:7168]+items[8192:9728]
    ids=list(struct.iter_unpack('<10q',(p/'truth.ids').read_bytes()))
    assert len(ids)==512 and all(len(set(row))==10 and min(row)>=0 and max(row)<1000000 for row in ids)
    print(ds,len(items),len(new),len(new.intersection(prev)),len(new.intersection(items[:2048])),hashlib.sha256((p/'truth.ids').read_bytes()).hexdigest())
    for f in ['rows','rerank.fp16','graph.faiss','truth.ids']:
        a=Path('../generalization')/(ds+'-16')/f
        b=Path('/opt/tilewalk/replay/holdouts/assets')/(ds+'-5632')/f
        print(ds,f,a.samefile(b) or (f=='truth.ids' and a.read_bytes()==b.read_bytes()))
