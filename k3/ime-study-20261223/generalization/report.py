from audit import read
from pathlib import Path
from statistics import mean
from tables import make
make()
values={name:Path(name+'.md').read_text().strip() for name in ('graph','grain','cost','perf2','perf4','perf0','cross')}
models=read(Path('model.csv'))
transfer=read(Path('transfer.csv'))
comp=read(Path('comparisons.csv'))
assert len(models)==16 and len(comp)==68 and len(transfer)==12
for budget in ['4','2']:
    for ref in ['round','rvv']:
        subset=[r for r in comp if r['baseline']==ref and r['method']=='exact' and r['budget']==budget]
        assert len(subset)==8
        metrics=[]
        for key in ['qps_gain_pct','p95_drop_pct']:
            vals=[float(r[key]) for r in subset]
            metrics.append(f'{min(vals):+.2f}% 至 {max(vals):+.2f}%')
        print(budget,ref,*metrics,'joint',sum(int(r['both_wins']) for r in subset),'qps',sum(int(r['qps_wins']) for r in subset))
        values[budget+ref]=metrics[0]
        values[budget+ref+'p95']=metrics[1]
        values[budget+ref+'joint']=sum(int(r['both_wins']) for r in subset)
correct=sum(int(r['sign_ok']) for r in models)
mae=mean(abs(float(r['error_us'])) for r in models)
trans_mae=mean(float(r['M16_abs_error_us']) for r in transfer)
fixed_sign=sum(int(r['M16_sign_ok']) for r in transfer)
under=sum(float(r['error_us'])<0 for r in models)
values['model_note']=f'''按每张图各自的校准数据估计，16 个有限预算组合中有 {correct} 个预测方向与实测相同，平均绝对误差为 {mae:.2f} 微秒，{under} 个组合低估了节省时间。额外将每个数据集 M=16、4B 的 c 和 h 固定，用其他 M 的留出覆盖量估算，在 12 个组合中方向一致 {fixed_sign} 次，平均绝对误差为 {trans_mae:.2f} 微秒。这是跨图参数的探索性回算，仍使用目标图的查询轨迹。有限预算主表的增益集中在正值，单看符号命中容易高估模型区分正负的能力。分档验证中，Deep1M 再分配 15% 的一档实际省时 2.29 微秒，模型却估计多花 1.52 微秒。现有模型适合做数量级估计，尚不足以直接决定部署阈值。'''
print(values['model_note'])
values['observations']=Path('observations.md').read_text().format_map(values).strip()
report=Path('template.md').read_text().format_map(values)
assert '�' not in report and '{' not in report and '}' not in report
Path('report.md').write_text(report)
