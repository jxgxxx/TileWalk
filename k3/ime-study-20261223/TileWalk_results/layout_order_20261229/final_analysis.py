"""Summarize already-measured K3 records. No performance code runs here."""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import median

BASE = Path(__file__).resolve().parent
DATA = BASE / 'final_triplet'


def read_csv(path):
    with path.open(encoding='utf-8-sig',newline='') as stream:
        return list(csv.DictReader(stream))


def save_csv(path, records):
    with path.open('w',encoding='utf-8-sig',newline='') as stream:
        output = csv.DictWriter(stream,fieldnames=list(records[0]))
        output.writeheader()
        output.writerows(records)


def read_samples(run):
    latencies = defaultdict(list)
    visits = {}
    with (DATA/'raw'/run['raw']).open() as stream:
        for row in csv.reader(stream):
            if row[0]=='lat':
                latencies[int(row[2])].append(int(row[3]))
            elif row[0]=='trace':
                visits[int(row[1])] = tuple(map(int,row[6:9]))
    assert len(latencies)==len(visits)==384 and all(len(v)==3 for v in latencies.values())
    return {q: (*trace,median(latencies[q])) for q,trace in visits.items()}


def quartiles(records, key):
    ordered = sorted(records, key=lambda r: (r[key],r['query']))
    step=len(records)//4
    assert len(records)==4*step
    return [ordered[i:i+step] for i in range(0,len(ordered),step)]


def summarize_triplets():
    runs=read_csv(DATA/'runs.csv')
    pairs=read_csv(DATA/'pairs.csv')
    queries=defaultdict(lambda:defaultdict(list))
    request_info={}
    for run in runs:
        for q, (eligible, served, matrix_rows, nanos) in read_samples(run).items():
            key=(run['dataset'],int(run['first']),q)
            tag=run['layout']
            assert request_info.setdefault((key,tag),(eligible,served,matrix_rows))==(eligible,served,matrix_rows)
            queries[key][tag].append(nanos)
    assert len(queries)==6912
    blocks=defaultdict(list)
    samples=[]
    for key, timings in sorted(queries.items()):
        ds, first, q=key
        assert all(len(timings[tag])==2 for tag in ('Wd','Sd','Cd'))
        whole,same,compact=(median(timings[t])/1000 for t in ('Wd','Sd','Cd'))
        w,s,c=(request_info[key,tag] for tag in ('Wd','Sd','Cd'))
        assert w==s and w[0]==c[0] and w[0]>0
        row=dict(dataset=ds,first=first,query=q,eligible=w[0],whole_local=w[1],compact_local=c[1],
                 whole_rows=w[2],compact_rows=c[2],extra_coverage_pp=100*(c[1]-w[1])/w[0],
                 whole_us=whole,same_us=same,compact_us=compact,drop_pct=100*(1-compact/whole))
        samples.append(row)
        blocks[ds,first].append(row)
    groups=[]
    strata=[]
    for (ds,first), block in blocks.items():
        assert len(block)==384
        for j, group in enumerate(quartiles(block,'extra_coverage_pp'),1):
            groups.append(dict(dataset=ds,first=first,quartile=j,n=len(group),
                               median_extra_pp=median(q['extra_coverage_pp'] for q in group),
                               median_drop_pct=median(q['drop_pct'] for q in group)))
        for j, stratum in enumerate(quartiles(block,'eligible'),1):
            low,_,_,high=quartiles(stratum,'extra_coverage_pp')
            strata.append(dict(dataset=ds,first=first,candidate_group=j,n_per_quartile=len(low),
                               low_drop_pct=median(q['drop_pct'] for q in low),
                               high_drop_pct=median(q['drop_pct'] for q in high)))
    save_csv(DATA/'queries.csv',samples)
    save_csv(DATA/'quartiles.csv',groups)
    save_csv(DATA/'strata.csv',strata)
    aggregate=[]
    for ds in ['sift','deep','turing']:
        subset=[r for r in pairs if r['dataset']==ds]
        assert len(subset)==12
        row={'dataset':ds,'blocks':6,'queries':2304,'paired_rounds':len(subset)}
        for metric in ('gain_pct','drop_pct','whole_us','same_us','compact_us','spacing_us','reallocation_us','saved_us','reallocation_pct'):
            values=[float(r[metric]) for r in subset]
            row[metric]=median(values)
            if metric in ('gain_pct','drop_pct','spacing_us','reallocation_us','reallocation_pct'):
                row[metric+'_min']=min(values)
                row[metric+'_max']=max(values)
                row[metric+'_positive']=sum(x>0 for x in values)
        subgroups=[r for r in groups if r['dataset']==ds]
        for j in range(1,5):
            row[f'quartile_{j}_drop_pct']=median(r['median_drop_pct'] for r in subgroups if r['quartile']==j)
        row['monotone_blocks']=0
        for start in {q['first'] for q in subgroups}:
            drops=[r['median_drop_pct'] for r in subgroups if r['first']==start]
            row['monotone_blocks']+=int(all(a<b for a,b in zip(drops,drops[1:])))
        row['strata_favor_high']=sum(r['high_drop_pct']>r['low_drop_pct'] for r in strata if r['dataset']==ds)
        aggregate.append(row)
        print(ds, 'quartiles:',[round(row[f'quartile_{j}_drop_pct'],3) for j in range(1,5)],'monotone',row['monotone_blocks'],'/ 6','candidate strata',row['strata_favor_high'],'/ 24')
    save_csv(DATA/'summary.csv',aggregate)


if __name__=='__main__':
    summarize_triplets()
