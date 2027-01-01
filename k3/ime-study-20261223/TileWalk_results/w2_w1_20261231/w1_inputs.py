"""Collect replay inputs and preserve global query IDs. Run on K3 after w1_capture.py."""
from w1_capture import base, root, prior, test_trace, starts, settings, digest, expanded, records
from pathlib import Path
import hashlib, json, struct, shutil, csv, platform

assert platform.machine()=='riscv64' and (root/'CAPTURED').is_file()
inputs=root/'inputs';inputs.mkdir(exist_ok=True)
for ds,(dim,ef) in settings.items():
    def plan(name): return base/'plan'/f'{ds}-16-{name}'
    def save(name): return inputs/f'{ds}-{name}'
    stats=memoryview(plan('vertices.bin').read_bytes()).cast('I')
    second=memoryview((root/'plan'/f'{ds}-16-vertices.bin').read_bytes()).cast('I')
    assert stats[::4]==second[::4]
    degree=bytes(stats[::4].tolist())
    save('degree.u8').write_bytes(degree)
    for name in ('eligible.ranking','random42.ranking'):
        shutil.copyfile(plan(name),save(name))
    with (prior/'checks'/f'{ds}-plan.csv').open() as f:
        checks={r['variant']:r for r in csv.DictReader(f)}
    assert int(checks['Wd']['ef'])==ef
    info={'dim':dim,'ef':ef,'M':16,'efConstruction':200,'B':int(checks['Wd']['base_bytes']),
          'widths':{k:checks[k]['width_sha256'] for k in ['Cd','Wd']},'test':{},'source_hashes':{}}
    with save('train.bin').open('wb') as f:
        for source,ref,offset in [(base/'trace'/f'{ds}-16-train.bin',stats,0),(root/'trace'/f'{ds}-16-train.bin',second,2048)]:
            data=bytearray(source.read_bytes());info['source_hashes'][str(source)]=digest(source)
            weights=[0]*len(degree);queries=set()
            for i,(q,v,m) in enumerate(struct.iter_unpack('<IIQ',data)):
                queries.add(q);weights[v]+=m.bit_count()
                assert m.bit_length()<=degree[v]
                if offset:struct.pack_into('<I',data,i*16,q+offset)
            assert queries==set(range(2048)) and weights==ref[2::4].tolist()
            f.write(data)
    for start in starts:
        source=test_trace(ds,start)
        info['source_hashes'][str(source)]=digest(source)
        shutil.copyfile(source,save(f'{start+128}.bin'))
        ref=records(expanded/'raw'/f'{ds}-{start}-Cd0.csv')
        info['test'][start+128]=sum(int(r[4]) for r in ref.values())
    info['input_sha256']={p.name:digest(p) for p in inputs.glob(ds+'-*') if p.suffix!='.json'}
    save('manifest.json').write_text(json.dumps(info,indent=2))
    print(ds,len(degree),'degrees and all 4096 training query weights verified',flush=True)
