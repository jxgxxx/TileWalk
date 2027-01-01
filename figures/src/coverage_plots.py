from statistics import median
from matplotlib.patches import Patch
from inputs import read_rows, PREFETCH, DATASET_NAMES
import style as paper
from style import plt, OUTPUT, ROOT
import coverage_gains as old


def save_plot(fig, name):
    fig.savefig(OUTPUT / f'{name}.pdf', metadata={'CreationDate': None})
    plt.close(fig)

paper.configure('D')
width=paper.COLUMN*.79
fig,ax=plt.subplots(figsize=(width/72,112/72))
fig.subplots_adjust(left=.126,right=.983,bottom=.205,top=.852)
ax.set(xlabel='Coverage gain',ylabel='Query latency reduction (%)',xticks=[1,2,3,4],yticks=range(7),xlim=(.72,4.28),ylim=(0,6.05))
ax.set_xticklabels(['Q1','Q2','Q3','Q4'])
ax.grid(axis='y')
for tick in ax.get_yticklabels():tick.set_fontfamily(['cmr6',paper.SANS])
records=read_rows(PREFETCH/'final_triplet/quartiles.csv')
styles=[(paper.blue,'o','-',-.078),(paper.orange,'s','--',.078),(paper.muted,'^',':',0)]
for (ds,name),(color,marker,ls,dx) in zip(DATASET_NAMES.items(),styles):
    series=[]
    group=[r for r in records if r['dataset']==ds]
    for first in sorted({r['first'] for r in group}):
        block=sorted([r for r in group if r['first']==first],key=lambda r:int(r['quartile']))
        assert len(block)==4 and all(int(r['n'])==96 for r in block)
        series.append([float(r['median_drop_pct']) for r in block])
    assert len(series)==6
    y=[median(a) for a in zip(*series)]
    print(ds,[round(x,2) for x in y])
    ax.plot([q+dx for q in range(1,5)],y,color=color,marker=marker,ls=ls,label=name,mfc=color if ds=='sift' else 'white',mew=0 if ds=='sift' else paper.MARK_EDGE)
fig.legend(loc='center',bbox_to_anchor=(.539,.95),ncol=3)
save_plot(fig,'fig06')
threshold = [r for r in read_rows(ROOT/'training/W1_thresholds.csv') if r['dataset']=='turing']
gains = old.compute_gains()
paper.configure('D')
height = 207
fig = plt.figure(figsize=(paper.COLUMN/72,height/72))
axes=[]
for i,(ds,name) in enumerate(old.DATASET_NAMES.items()):
    ax=fig.add_axes([(21+i*74)/paper.COLUMN, 136/height, 69/paper.COLUMN, 56/height])
    axes.append(ax)
    ax.set(xlim=(1.45,6.55),ylim=(0,8),yticks=range(0,9,2))
    ax.set_xticks(list(old.BUDGETS), [f'{b}B' for b in old.BUDGETS])
    ax.tick_params(axis='x', pad=2)
    ax.get_xticklabels()[2].set_fontweight('bold')
    if i == 0:
        ax.set_ylabel('Coverage gain (pp)')
        for tick in ax.get_yticklabels(): tick.set_fontfamily(['cmr6', paper.SANS])
    else:
        ax.tick_params(axis='y',length=0,labelleft=False)
        ax.spines['left'].set_visible(False)
    ax.grid(axis='y')
    for b in old.BUDGETS:
        level=0
        for j,gain in enumerate(gains[ds,b]):
            if gain:
                color=old.ACCENTS[j] if b==4 else old.PALE[j]
                paper.bars(ax,b,gain,bottom=level,facecolor=color,edgecolor=old.EDGES[j])
                level+=gain
        if b==4:
            stroke=old.EDGES[gains[ds,b].index(max(gains[ds,b]))]
            ax.annotate(f'+{level:.2f}',(b,level),xytext=(0,1.2),textcoords='offset points',ha='center',va='bottom',color=stroke,weight='bold',fontsize=paper.VALUE_SIZE,bbox=dict(fc='white',ec='none',pad=.05),zorder=5)
    ax.set_xlabel(name, labelpad=1.7)
keys=[Patch(fc=fc,ec=ec,lw=paper.BAR_EDGE,label=label) for fc,ec,label in zip(old.PALE,old.EDGES,['Positive weight (W > 0)','Zero weight (W = 0)'])]
fig.legend(handles=keys,loc='center',bbox_to_anchor=(129/paper.COLUMN,201/height),ncol=2)
right=fig.add_axes([27/paper.COLUMN,31/height,202/paper.COLUMN,60/height])
right.set(ylim=(1,6.55),yticks=range(1,7),xlim=(-.15,4.17))
right.set_xticks(range(5), [f"{int(r['N']):,}" for r in threshold])
right.tick_params(axis='x',pad=2)
right.get_xticklabels()[3].set_fontweight('bold')
right.set_ylabel('Admission threshold (×B)')
right.set_xlabel('Training queries',labelpad=1.7)
right.grid(axis='y')
for tick in right.get_yticklabels(): tick.set_fontfamily(['cmr6',paper.SANS])
for field,label,marker,color,dy in [('Lc_over_B','Compact','o',paper.blue,-8.5),('Lw_over_B','Whole','s',paper.orange,8.5)]:
    values=[float(r[field]) for r in threshold]
    right.plot(range(5),values,label=label,marker=marker,color=color,mfc='white',zorder=3)
    right.annotate(f'{values[3]:.3f}B',(3,values[3]),xytext=(-5 if dy>0 else 5,dy),textcoords='offset points',color=color,ha='center',va='center',weight='bold',fontsize=paper.VALUE_SIZE,bbox=dict(fc='white',ec='none',pad=.25))
right.axhline(4,color=paper.ink,linestyle='--',lw=.8,label='4B budget')
right.legend(loc='center',bbox_to_anchor=(.5,69/60),ncol=3)
for x,title in [(127,'(a) Coverage gain by index budget'),(127,'(b) Admission thresholds on Turing2M')]:
    fig.text(x/paper.COLUMN,(114 if title.startswith('(a)') else 4.5)/height,title,ha='center',va='center',weight='bold',fontsize=paper.PANEL_SIZE)

save_plot(fig,'fig08')
