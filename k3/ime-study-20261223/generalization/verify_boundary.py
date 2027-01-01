from audit import *

def check(file):
    path=file.parent
    ds=path.name.split('-')[0]
    ref={int(r['qid']):r for r in read(path/'budget4.csv') if r['kind']=='trace' and r['method']=='base'}
    study=next(r for r in read(Path('model.csv')) if r['dataset']==ds and r['M']=='8' and r['budget']=='4')
    overhead=float(study['overhead_us'])
    saving=float(study['effective_ns_per_candidate'])/1000
    labels=['round','same','p05','p15','p35','p100']
    sizes={}
    for line in file.with_suffix('.err').read_text().splitlines():
        if line.startswith('layout '):
            _,method,size,n=line.split();sizes[method]=(int(size),int(n))
    assert sizes['round'][1]==sizes['same'][1] and sizes['round'][0]>=sizes['p100'][0]
    batches={};batch_times=defaultdict(dict);hits={}
    for r in read(file):
        key=r['method']
        if r['kind']=='batch':
            i,j=int(r['repeat']),int(r['round'])
            assert batches.setdefault((i,j),r['answer'])==r['answer']
            assert j not in batch_times[key,i]
            batch_times[key,i][j]=int(r['time_ns'])/384000
        else:
            q=int(r['qid'])
            assert r['kind']=='trace' and (key,q) not in hits
            assert all(r[x]==ref[q][x] for x in ('hits','answer','trace','hops','ndis','eligible'))
            hits[key,q]=int(r['served'])
    assert len(hits)==7*512 and len(batches)==18 and len(batch_times)==36
    assert all(len(v)==3 for v in batch_times.values())
    for q in ref:
        assert hits['round',q]==hits['same',q] and hits['base',q]==0
    def coverage(key):return sum(hits[key,q] for q in range(5760,6144))/384
    def times(key):return [median(batch_times[key,i].values()) for i in range(6)]
    base=times('round')
    for label in labels:
        extra=coverage(label)-coverage('round')
        series=times(label)
        paired=[100*(x/y-1) for x,y in zip(base,series)]
        expected=0 if label=='round' else extra*saving-overhead
        yield dict(dataset=ds,M=8,budget=4,method=label,index_bytes=sizes[label][0],nodes=sizes[label][1],extra_rows=extra,pred_us_saved=expected,actual_us_saved=median(base)-median(series),qps=median(1e6/t for t in series),gain_pct=100*(median(1e6/t for t in series)/median(1e6/t for t in base)-1),wins=sum(x>0 for x in paired),min_pct=min(paired),max_pct=max(paired))
if __name__=='__main__':
    rows=[r for p in sorted(Path('.').glob('*-8/boundary.csv')) for r in check(p)]
    write('boundary.csv',rows)
    for r in rows:print(r['dataset'],r['method'],*(round(r[key],2) for key in ['extra_rows','pred_us_saved','actual_us_saved','gain_pct','wins']))
