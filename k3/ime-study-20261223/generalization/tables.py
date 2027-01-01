from audit import read,write
from pathlib import Path
from statistics import mean

def fmt(x,sign=False):
    return format(float(x),'+.2f' if sign else '.2f')

def dataset(x):return dict(deep='Deep1M',sift='SIFT1M',turing='Turing2M')[x]
def table(lines,headers,rows):
    lines.extend(['','| '+' | '.join(headers)+' |','|'+ '---|'*len(headers)])
    for row in rows:
        assert len(row)==len(headers)
        lines.append('| '+' | '.join(map(str,row))+' |')
    lines.append('')

def make():
    lines=[]
    sense=read(Path('sensitivity.csv'))
    rows=[]
    for ds in ['sift','deep','turing']:
        for g in ['2','4','8','16','32']:
            group=[r for r in sense if r['graph']==ds+'-16' and r['g']==g]
            full=next(r for r in group if r['budget']=='0')
            def coverage(b):
                block=[r for r in group if r['budget']==b]
                return fmt(mean(float(r['coverage_gain_pp']) for r in block))
            rows.append([dataset(ds),g,fmt(full['padding_pct']),fmt(full['index_saving_pct']),coverage('2'),coverage('4')])
    table(lines,['数据集','对齐粒度（行）','全量副本填充占比 (%)','全量总索引缩小 (%)','2B 覆盖增加（百分点）','4B 覆盖增加（百分点）'],rows)
    Path('grain.md').write_text('\n'.join(lines))
    lines=[]
    data=read(Path('summary.csv'));comparisons=read(Path('comparisons.csv'))
    graphs={r['graph']:r for r in read(Path('graphs.csv'))}
    def pick(source,ds,m,b,**fields):
        return next(r for r in source if r['dataset']==ds and r['M']==str(m) and r['budget']==str(b) and all(r[k]==v for k,v in fields.items()))
    rows=[]
    for ds in ['sift','deep']:
        for m in [8,16,24,32]:
            name=f'{ds}-{m}'
            if name not in graphs:continue
            g=graphs[name]
            p=next(r for r in sense if r['graph']==name and r['g']=='8' and r['budget']=='0')
            a=next((r for r in data if r['dataset']==ds and r['M']==str(m)),None)
            if not a:continue
            rows.append([dataset(ds),m,fmt(g['avg_degree']),g['p10']+'–'+g['p90'],fmt(p['index_saving_pct']),a['ef'],fmt(a['recall_pct'])])
    table(lines,['数据集','M','平均邻居数','第 10–90 百分位','全量总索引缩小 (%)','搜索宽度','Recall@10 (%)'],rows)
    Path('graph.md').write_text('\n'.join(lines))
    for b in [4,2,0]:
        rows=[];lines=[]
        for ds in ['sift','deep']:
            for m in [8,16,24,32]:
                methods={r['method']:r for r in data if r['dataset']==ds and r['M']==str(m) and r['budget']==str(b)}
                if not methods:continue
                a=methods['round'];e=methods['exact'];v=methods['rvv']
                ar=pick(comparisons,ds,m,b,baseline='round',method='exact')
                av=pick(comparisons,ds,m,b,baseline='rvv',method='exact')
                def comp(r):return fmt(r['qps_gain_pct'],True)+' / '+fmt(r['p95_drop_pct'],True)
                def wins(r):return r['both_wins']+'/'+r['repeats']
                rows.append([dataset(ds),m,' / '.join(fmt(t['qps']) for t in (a,v,e)),fmt(e['p95_us']),comp(ar),comp(av),wins(ar)+' · '+wins(av)])
        table(lines,['数据集','M','QPS 对齐 / RVV / 紧凑','紧凑 p95 (μs)','较对齐吞吐提升 / p95 降低 (%)','较 RVV 吞吐提升 / p95 降低 (%)','双优轮次 对齐 · RVV'],rows)
        Path(f'perf{b}.md').write_text('\n'.join(lines))
    lines=[];rows=[]
    model=read(Path('model.csv'))
    for b in [4,2]:
        for ds in ['sift','deep']:
            for m in [8,16,24,32]:
                a=next((r for r in model if r['dataset']==ds and r['M']==str(m) and r['budget']==str(b)),None)
                if not a:continue
                rows.append([dataset(ds),m,str(b)+'B',fmt(a['added_per_query']),fmt(a['same_set_us_saved'],True),fmt(a['added_coverage_us_saved'],True),fmt(a['predicted_us_saved'],True),fmt(a['observed_us_saved'],True)])
    table(lines,['数据集','M','预算','多覆盖候选 / 查询','同节点省时','扩大覆盖省时','模型预测总省时','实际总省时'],rows)
    Path('cost.md').write_text('\n'.join(lines))
    if Path('boundary.csv').exists():
        lines=[];rows=[]
        for ds in ['sift','deep']:
            for r in read(Path('boundary.csv')):
                if r['dataset']!=ds or r['method']=='round':continue
                fraction='0' if r['method']=='same' else str(int(r['method'][1:]))
                rows.append([dataset(ds),fraction+'%',fmt(r['extra_rows']),fmt(r['pred_us_saved'],True),fmt(r['actual_us_saved'],True),fmt(r['gain_pct'],True),r['wins']+'/6'])
        table(lines,['数据集','省出空间再分配比例','多覆盖候选 / 查询','预测省时 (μs)','实测省时 (μs)','吞吐增幅 (%)','胜出轮次'],rows)
        Path('cross.md').write_text('\n'.join(lines))
if __name__=='__main__':make()
