from pathlib import Path
import os,csv
os.chdir(Path(__file__).resolve().parent)

def read(name):
    with open(name+'.csv',encoding='utf-8') as f:
        for row in csv.DictReader(f):
            yield {k:(float(v) if k not in ['ds','method','baseline','answer_digest','trace_digest'] and v else v) for k,v in row.items()}

stats={(r['ds'],r['first'],r['budget'],r['workers'],r['method']):r for r in read('summary')}
paired={(r['ds'],r['first'],r['budget'],r['workers'],r['baseline']):r for r in read('comparisons')}
names={'sift':'SIFT1M','deep':'Deep1M','turing':'Turing2M'}
labels={'round':'八行对齐 IME','same':'同节点去填充','exact':'紧凑 IME','rvv':'紧凑 RVV','fixedime':'固定 32 行 IME','fixedrvv':'固定 32 行 RVV','oldime':'旧版全量 IME','oldrvv':'旧版全量 RVV'}
main=['sift','deep']
blocks=[('sift',5760),('deep',5760),('sift',7808),('deep',7808),('turing',9344)]

def get(ds,b,m='exact',w=1,start=5760):return stats[ds,start,b,w,m]
def delta(ds,b,m,w=1,start=5760):return paired[ds,start,b,w,m]
def chart(p):return f"{p['qps_gain_pct']:+.2f}% / {p['p95_us_saved_pct']:+.2f}%"
def ratio(x,y,key):return 100*(x[key]/y[key]-1)
text=[]
add=text.append

def table(header,rows):
    add('| '+' | '.join(header)+' |\n|'+'---|'*len(header)+'\n'+'\n'.join('| '+' | '.join(map(str,r))+' |' for r in rows))

add('''# K3 实测｜在同等检索质量下，紧凑存储能为图检索带来多少收益

2026 年 12 月 23 日 · 单机完整查询 · 三张冻结图 · 5 个查询块

## 1. 如何判断新旧结果

分层可导航小世界图（Hierarchical Navigable Small World，HNSW）把相近的向量连接起来。搜索每展开一个节点，就要给它的未访问邻居打分。提前把邻居向量放在一起，可以减少查询时四处分散取数的开销。代价是一个向量可能出现在多个邻居列表中。

旧版为每个节点存 32 行。矩阵扩展（IME）按 8 行成组运算，存储时却可以只保存真实邻居。一个有 17 个邻居的节点，三个版本分别存 32、24、17 行。紧凑版保留原有邻居顺序，运算时根据最后一个有效槽位决定执行多少组，只接收有效结果。预算有限时，用省下的空间容纳更多节点。没有提前打包的节点仍用 RISC-V 向量扩展（RVV）读取单份向量并评分。

每秒查询数（Queries per Second，QPS）衡量吞吐。第 95 百分位延迟（p95）表示约 95% 的查询耗时在该数值以内。表中成对的百分数依次为 **QPS 提升 / p95 降低**，正数表示改善，负数表示退步。前十召回率（Recall@10）为返回的十个结果中属于精确前十的比例，对所有查询取平均。''')
add('''**结论。** 旧版全量矩阵相对旧版全量向量的吞吐优势在这次复测中仍为 17.03% 和 19.89%。新布局在两张百万级图上节省约四分之一的索引空间，保留旧矩阵版 99.66% 和 98.13% 的吞吐。把向量对照也换成紧凑格式后，单线程全量矩阵的吞吐仍领先 13.02% 和 13.87%。

**空间受限时，新增覆盖决定了大部分收益。** 两张百万级图上，紧凑 IME 只用四倍基础空间就超过了同内核固定 32 行 IME 用五倍空间时的吞吐，尾延迟也更低。四线程下，全量优势仍有约 11% 至 12%，但四倍预算下 SIFT1M 的优势消失。数据支持按预算与并发度描述收益。

本轮所有对照使用同一套检索程序。外部系统的算法和搜索路径可以不同，以上百分比仅适用于表中列出的对应实现。''')
add('## 2. 全量预打包时，速度与空间分别改变了多少')
rows=[]
for ds in main:
    for m in ['oldrvv','oldime','fixedime','round','rvv','exact']:
        r=get(ds,0,m)
        rows.append([names[ds],labels[m],f"{r['index_bytes']/1e9:.3f}",f"{r['rss_kib']*1024/1e9:.3f}",f"{r['qps']:.1f}",f"{r['p95_us']:.1f}"])
table(['主查询块','单线程方案','索引 GB','常驻 GB','QPS','p95 微秒'],rows)
add('索引列按十亿字节（GB）计算。进程常驻内存（Resident Set Size，RSS）在查询期间读取，包含工作区、代码和库。每个进程只加载一个方案。旧版全量直接读取已生成的布局，其余方案在进程内构造。原始数据中的峰值只覆盖加载至查询开始前，旧版离线构建的峰值需要另测。')
rows=[]
for ds in main:
    old=get(ds,0,'oldime')
    for m in ['oldime','round','rvv']:
        p=delta(ds,0,m)
        rows.append([names[ds],labels[m],f"{p['index_bytes_saved_pct']:.2f}%",f"{p['rss_kib_saved_pct']+0.0:.2f}%" if abs(p['rss_kib_saved_pct'])>=.005 else '≈0%',chart(p)])
    base=get(ds,0,'oldrvv')
    add(f"{names[ds]} 复测旧版全量 IME 对旧版全量 RVV，QPS 提高 {ratio(old,base,'qps'):.2f}%，p95 降低 {-ratio(old,base,'p95_us'):.2f}%。")
table(['紧凑 IME','比较对象','索引节省','常驻节省','QPS 提升 / p95 降低'],rows)
add('旧版全量保留原始评分和字段恢复方式。固定 32 行对照使用与紧凑版相同的新内核、偏移表和恢复方式。前者检验替代原实现的实际代价，后者控制计算路径后检验存储宽度。两个向量方案分别与对应的矩阵方案配对。不同表中的百分比使用不同分母，不能相加。')
add('''## 3. 固定预算下，节省出来的空间能换回多少查询性能

B 是图文件、单份八位整数量化向量及恢复字段、半精度重评分向量的总字节数。2B 至 6B 表示整个索引的上限。主查询块单线程，固定 32 行列使用新内核。''')
rows=[]
for ds in main:
    for b in [2,3,4,5,6]:
        r=get(ds,b)
        rows.append([names[ds],f'{b}B',f"{r['index_bytes']/1e9:.3f}",f"{r['qps']:.1f}",f"{r['p95_us']:.1f}",*[chart(delta(ds,b,m)) for m in ['fixedime','round','rvv']]])
table(['数据集','上限','实占 GB','紧凑 IME QPS','p95 微秒','对固定 32 行 IME','对八行对齐 IME','对紧凑 RVV'],rows)
add('![主查询块单线程下的索引实际字节数与吞吐量](frontier.png)\n\n图中符号表示实测点，连线仅辅助阅读。每条线的最后一个点是各自全量布局，实际占用不同。叉号和加号标出原始实现。')
rows=[]
for r in read('targets'):
    if r['baseline']=='fixedime' and r['baseline_budget'] in [5,6] or r['baseline']=='oldime' and r['fraction'] in [1,.97]:
        f=lambda k: f"{r[k]:.2f}%" if r[k]!='' else '未达到'
        rows.append([names[r['ds']],labels[r['baseline']]+(f" {r['baseline_budget']:.0f}B" if r['baseline_budget'] else ''),f"{100*r['fraction']:.0f}%",f"{r['target_qps']:.1f}",f('observed_saving_pct'),f('estimated_saving_pct')])
table(['数据集','参考方案','吞吐要求','目标 QPS','实测点节省','线性估算节省'],rows)
add('对每个目标，选择实测吞吐达到门槛的最小已测紧凑索引。线性估算使用门槛两侧相邻的实测点，禁止外推。97% 是允许吞吐降低 3% 的敏感性分析，100% 才表示达到原吞吐。这张表只约束吞吐和召回率，延迟单独报告。')
add('在 SIFT1M 上，4B 紧凑版与 5B 固定版实测分别为 2051.9 与 2019.2 QPS，p95 为 580.6 与 585.6 微秒。Deep1M 对应为 1777.6 与 1762.3 QPS，p95 为 670.6 与 675.3 微秒。两个点的速度差较小，实测的 20% 空间差更值得关注。')
add('## 4. 换查询和换数据集后是否成立')
rows=[]
for ds,start in blocks:
    for b in [4,0]:
        r=get(ds,b,start=start)
        rows.append([names[ds],f'{start}–{start+383}',int(r['ef']),f"{r['recall_pct']:.2f}%",'4B' if b else '全量',f"{r['qps']:.1f}",chart(delta(ds,b,'round',start=start)),chart(delta(ds,b,'rvv',start=start))])
table(['数据集','查询编号','搜索宽度','前十召回率','上限','紧凑 IME QPS','对八行对齐 IME','对紧凑 RVV'],rows)
add('每张图按训练查询 0–2047 的累计候选数排序，等分节点使用固定随机顺序。新增查询 7808–8191 沿用原参数，前面的 128 条中取前 32 条预热。逐向量检查，两个数据集各有 384 个不同的查询，与训练及已核查的既有块均无重复。新增标准答案由 K3 上的 Faiss 对原始单精度向量穷举生成。两个块来自相同的查询文件，独立性限于留出样本。Turing2M 验证第三张图的高搜索宽度配置。')
add('Turing2M 的全量紧凑 IME 对同内核固定 32 行 IME，实际索引从 10.313 GB 降至 8.865 GB，节省 14.04%。不同图的邻居列表填充程度不同，不能把两张百万级图的节省比例直接套用到第三张图上。')
add('## 5. 多线程能否同时改善吞吐与尾延迟')
rows=[]
for ds in main:
    for b in [4,0]:
        for w in [1,2,4]:
            r=get(ds,b,w=w)
            p=delta(ds,b,'rvv',w)
            rows.append([names[ds],f'{b}B' if b else '全量',w,f"{r['qps']:.1f}",f"{r['p50_us']:.1f} / {r['p95_us']:.1f} / {r['p99_us']:.1f}",chart(p),f"{p['both_improved']:.0f}/{p['paired_processes']:.0f}"])
table(['主查询块','上限','线程','紧凑 IME QPS','第 50 / 95 / 99 百分位，微秒','对紧凑 RVV','两项均改善的配对'],rows)
add('线程分别绑定第 8 至 11 号处理器核心，共享一个只读索引。各线程有独立的访问标记、队列、查询向量和评分缓冲区。批次耗时从最早开始到最晚结束，包含线程负载不均衡。单请求延迟记录工作线程内部的完整搜索，未模拟外部服务排队。')
add('SIFT1M 在 4B、四线程时，两轮紧凑 IME 与紧凑 RVV 的吞吐分别为 7030 对 6954、6939 对 6962，排序翻转。两轮 p95 均由向量方案领先。全量下两张图两轮都由矩阵方案同时赢得吞吐和尾延迟。并发时的共享资源竞争仍是待验证解释，本轮的硬件计数只覆盖单线程。')
add('## 6. 矩阵执行行数增加时，查询为什么还能更快')
rows=[]
for ds,start in blocks:
    a,s,x=[get(ds,4,m,start=start) for m in ['round','same','exact']]
    assert a['covered_pct']==s['covered_pct'] and a['ime_rows_per_q']==s['ime_rows_per_q']
    rows.append([names[ds],start,f"{a['covered_pct']:.2f}% → {x['covered_pct']:.2f}%",f"{a['fallback_per_q']:.0f} → {x['fallback_per_q']:.0f}",f"{ratio(x,a,'ime_rows_per_q'):+.2f}%",f"{ratio(s,a,'qps'):+.2f}%",f"{ratio(x,s,'qps'):+.2f}%"])
table(['4B 单线程','查询起点','候选覆盖率','每次查询回退候选','执行行数变化','同节点去填充 QPS','扩大覆盖 QPS'],rows)
add('覆盖和回退按底层需要评分的候选计数，执行行数由最后一个有效槽位及每组 8 行推算。去填充只改变存储宽度，节点集合与八行对齐方案一致。最后一列固定紧凑格式，增加节点到预算上限。两步分别使用前一步作为基准。')
rows=[]
for ds,start in blocks:
    a,x=[get(ds,4,m,start=start) for m in ['round','exact']]
    rows.append([names[ds],start,*[f'{ratio(x,a,k):+.2f}%' for k in ['cycles','instructions','l1_reads','l1_misses','backend','branches','dot_us']]])
table(['紧凑对八行对齐','查询起点','总周期','指令数','一级数据缓存读取','读取未命中','后端停顿周期','分支数','点积阶段耗时'],rows)
add('硬件事件按每次完整查询归一化，正值表示计数增加。一级数据缓存（L1D）的读取未命中为绝对次数。点积列来自单独的插桩运行，覆盖已打包评分及回退评分，包含相应调用和结果处理开销。阶段耗时不宜相加还原未插桩时间。二级缓存缺少已验证的硬件事件，本轮仅报告已测事件。')
add('五个查询块仅取消填充后，吞吐变化为 +0.07% 至 +0.46%。把省出的字节用于额外节点后，每次查询少回退约 67 至 466 个候选。虽然按八行分组的矩阵执行行数增加 8.20% 至 12.91%，点积阶段耗时仍减少 5.89% 至 8.87%。一级数据缓存读取未命中次数上升 3.33% 至 4.33%，同时后端停顿周期下降 2.75% 至 4.40%。这组结果支持扩大覆盖、减少回退的解释。前一轮以其他变长实现为基线的行数增幅与这里的同内核八行对照应分别引用。')
add('''## 7. 测量与复核

- 117 个独立进程形成 213 组含线程数的运行记录，5 个查询块的结果与轨迹摘要核对通过，84 个硬件事件窗口均完整调度。所有性能数据来自 SpacemiT K3 实机。三张图的底层每节点最多 32 个邻居。查询在图上找出 20 个候选，用半精度向量重评分后返回前十。计时从设置查询和初始化结果结构开始，包含图遍历、查表、候选筛选、回退、评分、距离恢复、队列更新及重评分。索引准备和精确答案生成单列在查询计时之外。
- 各配置预热 32 条查询，每个进程独立打乱 3 轮。吞吐由 384 除以批耗时中位数得到。延迟另测 3 次，逐查询取中位数，再取排序后的第 192、365、381 个值。主块 4B 和全量各用两次独立进程，第二次反向排列方法、换种子，报告进程指标的中位数。其余点各一次进程，适合判断趋势。小幅变化未做显著性推断。
- 每个线程数下逐条检查答案摘要、命中数、跳数和距离计算次数。单线程另跑轨迹，核对展开顺序和候选评分摘要。4B 的矩阵与向量紧凑对照还核对选中节点摘要及索引字节。旧版直接使用对应的原始布局文件。
- 硬件计数窗口独立于批吞吐、逐查询延迟和分阶段测量。每个窗口采集 8 个用户态事件，逐窗校验启用与实际运行时间相同。候选回退和硬件指标共同支持机制解释，不能单独识别每一种硬件效应的贡献。

## 8. 数据与复核入口

[完整汇总](summary.csv) · [进程记录](runs.csv) · [配对差异](comparisons.csv) · [吞吐目标与空间](targets.csv) · [硬件计数原值](hardware_windows.csv) · [原始记录与实验代码](records.tar.gz)

数据文件中 `budget=0` 表示全量。`exact`、`rvv`、`round`、`same` 依次指紧凑 IME、紧凑 RVV、八行对齐 IME 和同节点去填充 IME。`fixedime`、`fixedrvv` 是新内核固定宽度对照。`oldime`、`oldrvv` 是旧版全量。压缩包保留本轮代码、运行日志与原始测量，重跑性能实验依赖 K3 上原有的数据、库和编译对象。将原始记录解压到本目录，执行 `python audit.py` 复核，再执行 `python frontier.py` 生成图和目标表。''')
Path('K3统一预算与并发实验.md').write_text('\n\n'.join(text)+'\n',encoding='utf-8')
