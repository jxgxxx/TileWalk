"""Run the unmodified, frozen Table 4 executables on new blocks only."""
from w2 import (out, raw, c, launcher, inputs, paths, blocks, rounds, width, require, freeze, sha)
import csv, time, subprocess, json
from pathlib import Path

def measure(ds,first,original,letter,seed,position,trial):
    backend=paths[letter]
    ef=int(original['ef'])
    start=first-128
    folder=out/'assets'/f'{ds}-{start}'
    graph=inputs/ds/'graph.faiss'
    query=inputs/ds/'query.fvecs'
    if letter=='A':
        driver=c.work/'standard'
        options=dict(LABEL=backend,SLAB='0')
        method='faiss_fp32'
    else:
        driver=width.ladder.PROBE
        options=dict(LABEL=backend,SLAB='1',ENCODING=original['encoding'],FAISS_TENTHS='10')
        method='rvv_row_inline' if ds=='sift' else 'rvv_row_inline@20'
    cmd=list(map(str,[launcher,driver,'serve',c.external.settings[ds][0],graph,query,folder,start,method,seed,'measure',ef]))
    path=raw/f'{ds}-{first}-{seed}-{letter}.csv'
    temp=path.with_suffix('.part')
    if not path.exists():
        with temp.open('w') as result,path.with_suffix('.err').open('w') as log:
            subprocess.run(cmd,env=dict(c.configured,**options),stdout=result,stderr=log,check=True)
    source=path if path.exists() else temp
    with source.open() as stream:
        hits=sum(int(r[6]) for r in csv.reader(stream) if r[0]=='lat' and r[2]=='0')
    point=(ds,start,original['encoding'],int(original['rerank']),ef,hits)
    row=width.cap.read_process(source,point,backend,graph.stat().st_size,trial,position)
    for k in ('membership','index_bytes','base_bytes','packed_nodes','cap_bytes'):
        require(str(row[k])==original[k],path,k,'frozen configuration differs')
    if not path.exists():temp.replace(path)
    freeze(path.with_suffix('.json'),dict(command=cmd,environment=options,trial=trial,position=position,seed=seed,source_first=original['first'],sha256=row['raw_sha256']))
    return row

def do_runs(choices):
    width.cap.SEEDS=tuple(s for s,_ in rounds)
    freeze(out/'timing-code.json',{'sha256':sha(Path(__file__))})
    count=0
    for ds,old,first,fa,tw in blocks:
        previous={}
        for trial,(seed,order) in enumerate(rounds,1):
            rows={}
            for position,letter in enumerate(order,1):
                original=choices[ds,old,paths[letter]]
                row=measure(ds,first,original,letter,seed,position,trial)
                rows[letter]=row
                count+=1
                print(time.ctime(),count,'/ 100',ds,first,seed,letter,row['hits'],round(row['qps'],2),round(row['p95_us'],2),flush=True)
                width.check_fields(previous.setdefault(letter,row),row,width.REPEAT_FIELDS)
            for letter in 'CD':width.check_fields(rows['B'],rows[letter],width.PATH_FIELDS)
            width.check_fields(rows['C'],rows['D'],width.REPLICA_FIELDS)
    require(count==100,count)
    freeze(out/'COMPLETE',{'processes':count})
    print('W2 COMPLETE',flush=True)
