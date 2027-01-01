import csv,os,sys
from pathlib import Path
from collections import defaultdict
root=Path(__file__).resolve().parent
os.chdir(root)
if (root.parents[4]/'tmp/vldbfiglib').exists():sys.path.insert(0,str(root.parents[4]/'tmp/vldbfiglib'))
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator

def read(file):
    with open(file,encoding='utf-8') as f:
        for row in csv.DictReader(f):
            yield {k:(v if k in ['ds','method','baseline'] or not v else float(v)) for k,v in row.items()}

def output(name,rows):
    with open(name+'.csv','w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

series=defaultdict(dict)
for row in read('summary.csv'):
    if row['first']==5760 and row['workers']==1:series[row['ds'],row['method']][row['budget']]=row

def target_cost(method,target):
    points=sorted((r['index_bytes'],r['qps']) for r in method.values())
    for i,(size,qps) in enumerate(points):
        if qps<target:continue
        if not i:return size,qps,None
        left,prev=points[i-1]
        estimate=left+(size-left)*(target-prev)/(qps-prev)
        return size,qps,estimate
    return None,None,None

matches=[]
for ds in ['sift','deep']:
    compact=series[ds,'exact']
    for ref in ['fixedime','round','oldime','oldrvv','rvv']:
        for b,base in series[ds,ref].items():
            for fraction in ([1,.99,.97,.95] if not b else [1]):
                target=base['qps']*fraction
                size,qps,interp=target_cost(compact,target)
                saving=lambda x:100*(1-x/base['index_bytes']) if x else ''
                matches.append(dict(ds=ds,baseline=ref,baseline_budget=b,baseline_bytes=base['index_bytes'],baseline_qps=base['qps'],fraction=fraction,target_qps=target,
                    measured_bytes=size,measured_qps=qps,observed_saving_pct=saving(size),interpolated_bytes=interp,estimated_saving_pct=saving(interp)))
output('targets',matches)

colors=['#b34027','#15588b','#008471','#7650a1','#667482']
methods=['exact','rvv','round','fixedime','fixedrvv']
names=['Compact IME','Compact RVV','8-row IME','32-row IME','32-row RVV']
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#b7c4ce','axes.titleweight':'bold','axes.titlelocation':'left','axes.labelcolor':'#2b4257','xtick.color':'#46596a','ytick.color':'#46596a','axes.axisbelow':True})
fig,axes=plt.subplots(1,2,figsize=(10,3.9))
for ax,ds,title in zip(axes,['sift','deep'],['SIFT1M','Deep1M']):
    for i,m in enumerate(methods):
        pts=sorted(series[ds,m].values(),key=lambda r:r['index_bytes'])
        ax.plot([r['index_bytes']/1e9 for r in pts],[r['qps'] for r in pts],color=colors[i],label=names[i],marker='o^sDv'[i],ms=4.6,lw=1.95 if i==0 else 1.25,ls=['-','--','-.','-',':'][i],zorder=10-i)
    for m in ['oldime','oldrvv']:
        r=series[ds,m][0]
        ax.scatter(r['index_bytes']/1e9,r['qps'],marker='x' if m=='oldime' else '+',color='#222f3b',s=48,zorder=12,label='Original '+m[3:].upper())
    ax.set_xlabel('Index size (GB)')
    ax.set_title(title+'   ·   Recall@10 '+format(r['recall_pct'],'.2f')+'%',fontsize=10.5,pad=8)
    ax.grid(axis='y',color='#dce4ec',linewidth=.65)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
    ax.margins(x=.06,y=.1)
axes[0].set_ylabel('Queries per second')
fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=4,frameon=False,fontsize=8.8,columnspacing=2)
fig.subplots_adjust(left=.08,bottom=.275,right=.98,top=.9,wspace=.21)
fig.savefig('frontier.png',dpi=220)
plt.close(fig)
