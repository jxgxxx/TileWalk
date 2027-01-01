from measure import *
from html import escape

def export():
    runs=[]; traces=[]; pairs=[]; counters=[]
    for p in sorted(Path('checks').glob('*.csv')): traces.extend(records(p))
    for p in sorted(Path('tables').glob('runs-*.csv')):runs.extend(records(p))
    for p in sorted(Path('tables').glob('paired-*.csv')):pairs.extend(records(p))
    for p in sorted(Path('tables').glob('counters-*.csv')):counters.extend(records(p))
    if traces:save('checks.csv',traces)
    admission=records('admission.csv')
    summary=[]; decomposition=[]; applied=[]
    index={(r['config_id'],r['block_id'],r['variant']):r for r in traces}
    costs=defaultdict(dict)
    for row in runs:
        costs[row['config_id'],row['block_id'],row['pair_id']][row['variant']]=float(row['mean_us'])
    for (key,block,rep),time_us in costs.items():
        for a,b,c in [('V0','V32','M32'),('W','S','Cplus'),('W','S','C')]:
            if not {a,b,c}<=time_us.keys():continue
            total=time_us[a]-time_us[c]
            part=time_us[a]-time_us[b] if a=='V0' else time_us[b]-time_us[c]
            decomposition.append(dict(config_id=key,block_id=block,pair_id=rep,variants='/'.join([a,b,c]),first_us=time_us[a],second_us=time_us[b],third_us=time_us[c],total_saved_us=total,component_us=part,share_pct=100*part/total if total>0 else 'NA'))
    for r in decomposition:
        group=[x for x in decomposition if x['config_id']==r['config_id'] and x['variants']==r['variants'] and x['block_id']==r['block_id']]
        if min(x['total_saved_us'] for x in group)<=0:r['share_pct']='NA'
    if decomposition:
        for label,token in [('B1','V0'),('B2','W')]:
            rows_out=[r for r in decomposition if r['variants'].startswith(token)]
            if rows_out:save('tables/'+label+'.csv',rows_out)
    for r in admission:
        if r['budget'] not in ['2','4','6'] or not r['graph'].endswith('-16'):continue
        key=r['graph']+'-'+r['budget'];tag=r['variant']
        actual=[v for v in runs if v['config_id']==key and v['block_id']=='3200' and v['variant']==tag]
        trace=index.get((key,'3200',tag))
        def value(field):return median(float(t[field]) for t in actual) if actual else ''
        summary.append(dict(config_id=key,block_id='3200',variant=tag,cal_coverage=float(r['coverage']),test_coverage=float(trace['coverage']) if trace else '',qps=value('qps'),p95_us=value('p95_us'),mean_us=value('mean_us'),recall_pct=value('recall_pct'),rounds=len(actual),status='measured' if len(actual)>=5 else 'pending' if actual else 'replay_only'))
    save('tables/A.csv',summary)
    policy=[r for r in pairs if r['baseline'] in ['C','frequency']]
    if policy:save('tables/A_pairs.csv',policy)
    for r in pairs:
        if r['baseline'] in ['W','V'] and r['variant']=='C':
            trace=index[r['config_id'],r['block_id'],'C']
            applied.append(dict(**r,coverage=trace['coverage'],index_bytes=trace['index_bytes']))
    if applied:save('tables/B3.csv',applied)
    if counters:save('tables/B4_pmu.csv',counters)
    direct=[r for p in Path('tables').glob('direct-*.csv') for r in records(p)]
    if direct:
        save('tables/B4_fields.csv',direct)
        for row in runs:row['recovery_us']=''
        save('runs.csv',runs+direct)
    if Path('validation.csv').exists():
        val=records('validation.csv');stats=[]
        for subset in ['all','same_graph','other_graph','other_dataset','turing']:
            for method in ['target','transfer','whole','compact','paired']:
                items=[v for v in val if v['decision']==method and (subset=='all' or (subset=='same_graph' and v['graph']=='sift-16') or (subset=='other_graph' and v['graph'].startswith('sift') and v['graph']!='sift-16') or (subset=='other_dataset' and not v['graph'].startswith('sift')) or (subset=='turing' and v['graph']=='turing-16'))]
                if not items:continue
                errs=[float(v['absolute_error_us']) for v in items if v['absolute_error_us']]
                stats.append(dict(subset=subset,decision=method,n=len(items),correct=sum(int(v['hit']) for v in items),mae_us=mean(errs) if errs else '',mean_loss_pct=mean(float(v['loss_pct']) for v in items),max_loss_pct=max(float(v['loss_pct']) for v in items),tail_worse=sum(int(v['tail_worse']) for v in items)))
        save('tables/C.csv',stats)
    notes=['# TileWalk 补实验结果', '', '下表列出固定查询区间内的配对中位数。同一批查询重复计时，胜出次数表示进程配对轮次。', '', '| 配置 | 查询起点 | 对照 | 每秒查询数变化 | 第95百分位耗时降低 | 胜出轮次 |','|---|---|---|---:|---:|---:|']
    for r in pairs:
        if (r['baseline'],r['variant']) in [('W','S'),('W','Cplus'),('S','Cplus'),('C','degree'),('frequency','C'),('V','C'),('G','L')]:
            notes.append(f"| {r['config_id']} | {r['block_id']} | {r['baseline']} → {r['variant']} | {float(r['qps_gain_pct']):+.2f}% | {float(r['p95_drop_pct']):+.2f}% | {r['wins']}/{r['rounds']} |")
    notes+=['','校准回放见 tables/A.csv。只对已完成的配对运行解释速度。W 与 S 的差值代表缩短物理间距，S 与 Cplus 的差值代表保留成员后继续增加覆盖。C 与 V 比较相同成员下的执行路径。','', '旧实验中的两个反例与复算路径见 tables/history.csv。模型复核的 20 个配置共用四块查询，见 tables/history_policy.csv。']
    Path('findings.md').write_text('\n'.join(notes)+'\n')
    print('report',now(),len(runs),len(pairs),len(traces))

if __name__=='__main__':
    if Path('p1.done').exists():
        subprocess.run([sys.executable,'scripts/support_audit.py'],check=True)
        from validate import graphs
        for g in graphs:
            run(g,'trace',4,'V0',4608)
    export()
    if Path('scripts/plot.py').is_file():subprocess.run([sys.executable,'scripts/plot.py'],check=True)
