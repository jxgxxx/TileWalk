from statistics import median
import csv
import style as paper
from style import plt, ink, blue, orange, LIGHT_BLUE, LIGHT_ORANGE, LIGHT_GRAY, muted, bars

paper.configure('D')

paper.WIDTHS_PT.update({13:paper.COLUMN*.94,14:paper.COLUMN*.94})

def read_csv(name):
    with (paper.ROOT/'final'/f'{name}.csv').open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))

def panel(ax,label):
    center = ax.get_position().x0 + ax.get_position().width/2
    ax.figure.text(center,.023,label,fontsize=paper.PANEL_SIZE,ha='center',va='bottom',weight='bold')
    ax.grid(axis='y')


def gist():
    paired = {}
    for row in read_csv('high_runs'):
        assert row['first']=='616' and row['ef']=='640' and float(row['recall_pct'])>96.74
        paired.setdefault(row['seed'],{})[row['backend']]=float(row['qps'])
    assert len(paired)==3 and all(len(r)==3 for r in paired.values())
    names=['One','RVV','IME']
    qps=[median(r[name] for r in paired.values()) for name in names]
    times=[[1e6/r[name] for name in names] for r in paired.values()]
    delta=[median(t[i]-t[i+1] for t in times) for i in (0,1)]
    shares=[(v-m)/(s-m) for s,v,m in times]
    print('GIST throughput, paired batch time savings, share',qps,delta,shares)
    assert round(100*median(shares),1)==67.5
    fig,axes=plt.subplots(1,2,figsize=(paper.WIDTHS_PT[13]/72,88/72))
    fig.subplots_adjust(left=.127,right=.978,bottom=.335,top=.96,wspace=.49)
    a,b=axes
    a.set(xlim=(-.54,2.54),ylim=(0,152),yticks=[0,50,100,150],xlabel='Search path',ylabel='Throughput (QPS)')
    b.set(xlim=(-.84,1.84),ylim=(0,940),yticks=[0,300,600,900],xlabel='Change in path',ylabel='Time saved (µs)')
    a.set_xticks(range(3),names)
    b.set_xticks([0,1],['Replicate','Use IME'])
    for ax,values,colors,edges in ((a,qps,[LIGHT_GRAY,LIGHT_BLUE,LIGHT_ORANGE],[muted,blue,orange]),(b,delta,[LIGHT_BLUE,LIGHT_ORANGE],[blue,orange])):
        bars(ax,range(len(values)),values,color=colors,edgecolor=edges)
        for i,val in enumerate(values):
            ax.annotate(f'{val:.2f}' if ax==a else f'{val:.1f}',(i,val),xytext=(0,1.7),textcoords='offset points',ha='center',va='bottom',weight='bold',fontsize=paper.VALUE_SIZE,color=edges[i])
    panel(a,'(a) GIST1M search')
    panel(b,'(b) Per-query savings')
    paper.export(fig,13,'D')


def concurrent():
    data={(r['dataset'],r['budget'],int(r['workers'])):r for r in read_csv('workers_summary')}
    fig,axes=plt.subplots(1,2,figsize=(paper.WIDTHS_PT[14]/72,103/72))
    fig.subplots_adjust(left=.115,right=.982,top=.832,bottom=.295,wspace=.375)
    handles=[]
    workers=[1,2,4]
    for i,(ax,base) in enumerate(zip(axes,['One','RVV'])):
        ax.set(xlim=(.81,4.19),ylim=(0,70 if i==0 else 15),xticks=workers,yticks=[0,15,30,45,60] if i==0 else [0,3,6,9,12,15],xlabel='Worker count',ylabel='IME QPS gain (%)')
        for ds,name,color,marker in [('sift','S1',blue,'o'),('deep','D1',orange,'s')]:
            for budget in ['4B','Full']:
                gains=[float(data[ds,budget,w][base+'_qps_pct']) for w in workers]
                full=budget=='Full'
                line,=ax.plot(workers,gains,label=f'{name} {budget}',linestyle='--' if full else '-',marker=marker,color=color,mfc='white' if full else color,mew=paper.MARK_EDGE if full else 0)
                if i==0:handles.append(line)
        panel(ax,['(a) vs. single-copy RVV','(b) vs. replicated RVV'][i])
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,.987),ncol=4,columnspacing=1.35,borderaxespad=0)
    paper.export(fig,14,'D')

if __name__=='__main__':
    gist()
    concurrent()
