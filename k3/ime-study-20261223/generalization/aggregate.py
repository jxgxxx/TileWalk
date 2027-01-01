from audit import read,write
from pathlib import Path
from statistics import mean,median
from collections import defaultdict

def collect():
    structure=read(Path('structure.csv'))
    rows={(r['graph'],r['block'],int(r['budget']),int(r['g'])):r for r in structure}
    for (graph,block,b,g),r in rows.items():
        if g==1:continue
        a=rows[graph,block,b,1]
        assert int(r['eligible'])==int(a['eligible'])
        yield dict(graph=graph,query_start=int(block.split('.')[0])+128,budget=b,g=g,aligned_bytes=r['index_bytes'],compact_bytes=a['index_bytes'],index_saving_pct=100*(1-int(a['index_bytes'])/int(r['index_bytes'])),padding_pct=r['padding_pct'],nodes_gain_pct=100*(int(a['selected'])/int(r['selected'])-1),coverage_gain_pp=100*(int(a['served'])-int(r['served']))/int(r['eligible']))

def graph_table():
    for p in sorted(Path('.').glob('*-*/degree.csv')):
        hist={int(r['degree']):int(r['nodes']) for r in read(p)}
        n=sum(hist.values());total=sum(d*c for d,c in hist.items())
        assert max(hist)==int(p.parent.name.split('-')[1])*2
        def quantile(f):
            left=f*n
            for d in sorted(hist):
                left-=hist[d]
                if left<=0:return d
        yield dict(graph=p.parent.name,n=n,avg_degree=total/n,p10=quantile(.1),p50=quantile(.5),p90=quantile(.9),full_pct=100*hist[max(hist)]/n,aligned_pct=100*sum(c for d,c in hist.items() if d%8==0)/n)

def compare():
    rows=read(Path('model.csv'))
    calibration={r['dataset']:r for r in rows if r['M']=='16' and r['budget']=='4'}
    for r in rows:
        if r['M']=='16':continue
        fixed=calibration[r['dataset']]
        predict=float(fixed['effective_ns_per_candidate'])/1000*float(r['added_per_query'])-float(fixed['overhead_us'])
        actual=float(r['observed_us_saved'])
        yield dict(dataset=r['dataset'],M=r['M'],budget=r['budget'],M16_estimate_us=predict,local_estimate_us=r['predicted_us_saved'],actual_us=actual,M16_abs_error_us=abs(actual-predict),local_abs_error_us=abs(float(r['error_us'])),M16_sign_ok=int(predict*actual>0))

if __name__=='__main__':
    write('sensitivity.csv',list(collect()))
    write('graphs.csv',list(graph_table()))
    write('transfer.csv',list(compare()))
    for r in read(Path('graphs.csv')):print(r['graph'],round(float(r['avg_degree']),2),r['p10'],r['p90'])
