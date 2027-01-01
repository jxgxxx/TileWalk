"""Selected TileWalk charts. Run python src/draw.py in the extracted project."""
from statistics import median
from style import (
    bars, x_units, configure, export, ink, muted, grid, blue, orange, LIGHT_BLUE, LIGHT_ORANGE,
    LIGHT_GRAY, LABEL_SIZE, VALUE_SIZE, PANEL_SIZE, AXIS_WIDTH, GRID_WIDTH,
    BAR_EDGE, MARK_EDGE, COLUMN, WIDTHS_PT, TICK_SIZE, LEGEND_SIZE, LINE_WIDTH, MARK_SIZE,
)
from inputs import (fixed_stride, tie_effects, DATASET_NAMES, graph_sweep,
                    GRAPHS, WIDTHS, FRACTIONS, LIMITS, LABELS, reinvestment,
                    measurements, METRICS, COMPARISONS, NAMES, WORKERS)
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

STROKES = (blue, orange, muted)
FILLS = (LIGHT_BLUE, LIGHT_ORANGE, LIGHT_GRAY)


def legend(fig, handles, columns=None, spacing=1.7, line=False):
    fig.legend(handles=handles, ncol=columns or len(handles), loc='upper center',
               bbox_to_anchor=(.5,.99),borderaxespad=0,columnspacing=spacing,
               fontsize=LEGEND_SIZE,handlelength=2.146 if line else 1.35)


def column_style(i):
    return dict(facecolor=FILLS[i], edgecolor=STROKES[i], linewidth=BAR_EDGE)


def curves(ax, x, ys):
    for i in reversed(range(len(ys))):
        ax.plot(x, ys[i], **curve_style(i, STROKES))


def caption(ax, title, y=5):
    box=ax.get_position()
    ax.figure.text((box.x0+box.x1)/2, y / (ax.figure.get_figheight()*72), title,
                   ha='center', va='center', weight='bold', fontsize=PANEL_SIZE)


def curve_style(i, colors):
    return dict(color=colors[i], linestyle=['-', '--', ':'][i], marker=['o', 's', '^'][i],
                ms=MARK_SIZE, mew=MARK_EDGE if i else 0, lw=LINE_WIDTH,
                mfc='white' if i else colors[i])


def line_key(colors, names):
    return [Line2D([], [], label=name, **curve_style(i, colors)) for i, name in enumerate(names)]


def fixed_stride_figure():
    """Each pair is a query block. A dataset may contain one or two pairs."""
    number = 5
    data = fixed_stride()
    configure('D')
    width=WIDTHS_PT[number]
    height=100
    blocks=[(name,[r for r in data if r.graph==key]) for key,name in DATASET_NAMES.items()
            if any(r.graph==key for r in data)]
    # Fix widths and spacing in physical points to keep sparse columns close together.
    names=['Prefetched RVV → local RVV','Local RVV → IME']
    ylim, ticks, ylabel=(0,240), [0,50,100,150,200], 'Time saved (µs)'
    widths, left, separation=[1,1], 29, 39
    fig,axs=plt.subplots(1,len(blocks),figsize=(width/72,height/72),sharey=True,
                          gridspec_kw={'width_ratios':widths})
    fig.subplots_adjust(left=left/width,right=1-3/width,bottom=31.5/height,
                        top=1-15/height,wspace=.075)
    legend(fig,[Patch(label=name,**column_style(i)) for i,name in enumerate(names)],spacing=1.65)
    for k,(ax,(dataset,rows)) in enumerate(zip(axs,blocks)):
        extent=ax.get_position().width*width
        centers=[0] if len(rows)==1 else [-separation/2,separation/2]
        ax.set(xlim=(-extent/2,extent/2),ylim=ylim,yticks=ticks,
               xlabel='Query ID range',ylabel=ylabel)
        if k:
            ax.yaxis.label.set_visible(False)
            ax.tick_params(axis='y',length=0)
            ax.spines['left'].set_visible(False)
            gap=(axs[k-1].get_position().x1+ax.get_position().x0)/2
            fig.add_artist(Line2D([gap,gap],[.013,1-15/height],color=grid,lw=GRID_WIDTH,
                                  transform=fig.transFigure))
        ranges = [f'{row.offset}–{row.offset + 383}' for row in rows]
        ax.set_xticks(centers, ranges)
        ax.tick_params(axis='x',length=0,pad=2.25)
        ax.xaxis.labelpad=2.2
        ax.grid(axis='y')
        for x,row in zip(centers,rows):
            for i,v in enumerate((row.first,row.second)):
                loc=x+(2*i-1)*5.1
                bars(ax, loc, v, facecolor=FILLS[i], edgecolor=STROKES[i])
                txt=f'{v:.1f}'
                shift=(2*i-1)*2.25 if v<max(row.first,row.second) else 0
                ax.annotate(txt,(loc,v),xytext=(shift,1.8),textcoords='offset points',
                            va='bottom',ha='center',fontsize=VALUE_SIZE,weight='bold',
                            color=STROKES[i],zorder=4,bbox=dict(fc='white',ec='none',pad=.08))
        caption(ax,f'({chr(97+k)}) {dataset}')
    export(fig,number,'D')


def admission():
    """Show the median within each layout. The text reports cross-run variation."""
    configure('D')
    values = tie_effects()
    assert values.shape == (3, 2, 6)
    width = WIDTHS_PT[7]
    height = 96
    fig, axis = plt.subplots(figsize=(width / 72, height / 72))
    fig.subplots_adjust(left=22 / width, right=1 - 3 / width,
                        bottom=22 / height, top=1 - 15 / height)
    axis.set(xlim=(-.55, 2.55), ylim=(-1.9, 8.55), yticks=[0, 2, 4, 6, 8],
             xlabel='Dataset', ylabel='QPS change (%)')
    axis.set_xticks(range(3), list(DATASET_NAMES.values()))
    axis.grid(axis='y')
    axis.spines['bottom'].set_visible(False)
    axis.axhline(0, color=ink, lw=AXIS_WIDTH, zorder=1.8)
    for dataset, changes in enumerate(values):
        for i, group in enumerate(changes):
            sign = 2 * i - 1
            center = dataset + sign * x_units(axis, 7.1)
            value = median(group)
            bars(axis, center, value, facecolor=FILLS[i], edgecolor=STROKES[i])
            label = f'{value:+.2f}'.replace('-', '−')
            axis.annotate(label, (center, value), xytext=(sign * 1.9, 1.4 if value >= 0 else -1.4),
                          textcoords='offset points', va='bottom' if value >= 0 else 'top',
                          ha='center', color=STROKES[i], fontsize=VALUE_SIZE, weight='bold',
                          bbox=dict(fc='white', ec='none', pad=.06))
    legend(fig, [Patch(label=name, **column_style(i))
                 for i, name in enumerate(['Whole', 'Compact'])])
    export(fig, 7, 'D')


def widths():
    model,measured=graph_sweep()
    configure('D')
    fig,(a,b)=plt.subplots(1,2,figsize=(WIDTHS_PT[9]/72,108/72))
    fig.subplots_adjust(left=.112,right=.985,top=.845,bottom=.289,wspace=.465)
    legend(fig,line_key(STROKES,LABELS),line=True)
    for axis,panel in [(a,'(a) Projected size'),(b,'(b) K3 at 4B, g = 8')]:
        axis.grid(axis='y')
        caption(axis,panel)
    a.set(xlim=(-.27,4.29),ylim=(0,30),yticks=[0,10,20,30],
          ylabel='Index reduction (%)',xlabel='Rows per group, g')
    a.set_xticks(range(5), WIDTHS)
    curves(a,np.arange(5),model)
    b.set(xlim=(5.2,34.5),ylim=(2,4.55),yticks=[2,2.5,3,3.5,4,4.5],
          ylabel='QPS vs. Whole (%)',xlabel='HNSW parameter M')
    b.set_xticks(GRAPHS)
    b.set_yticklabels(['2','2.5','3','3.5','4','4.5'])
    curves(b,GRAPHS,measured[:,0])
    export(fig,9,'D')


def crossover():
    summary=reinvestment()
    configure('D')
    fig,(a,b)=plt.subplots(1,2,figsize=(WIDTHS_PT[10]/72,108/72))
    fig.subplots_adjust(left=.14,bottom=.29,right=.978,top=.855,wspace=.365)
    legend(fig,line_key(STROKES,LABELS[:2]),line=True)
    a.set(xlim=(-1.05,16.05),ylim=(-.58,.34),yticks=[-.4,-.2,0,.2], xticks=[0,5,15])
    a.set_yticklabels(['−0.4','−0.2','0','0.2'])
    b.set(xlim=(-5.2,106),ylim=(-.73,4.65),yticks=[0,1,2,3,4],xticks=[0,15,35,100])
    for ax,idx,panel in [(a,slice(0,3),'(a) Near break-even'),(b,slice(0,5),'(b) Full range')]:
        ax.set_xlabel('Recovered space used (%)')
        ax.set_ylabel('QPS vs. Whole (%)')
        ax.axhline(0,color=ink,lw=AXIS_WIDTH,zorder=1.5)
        ax.grid(axis='y')
        x=FRACTIONS[idx]
        for i in [1,0]:
            median_gain = summary[i, 0, idx]
            ax.plot(x, median_gain, **curve_style(i, STROKES), zorder=3)
        caption(ax,panel)
    export(fig,10,'D')


def components(effects):
    """Separate the change in spacing from the change in replica membership."""
    configure('D')
    height = 101
    fig, axes = plt.subplots(1, 4, figsize=(WIDTHS_PT[11]/72, height/72))
    fig.subplots_adjust(left=.059, right=.993, top=.84, bottom=.301, wspace=.335)
    keys = [Patch(fc=FILLS[i], ec=STROKES[i], lw=BAR_EDGE, label=words)
            for i, (_, _, words) in enumerate(COMPARISONS[:2])]
    legend(fig, keys, spacing=2.6)
    scales = [((-13,.75), [-12,-8,-4,0]), ((-.8,14), [0,4,8,12]),
              ((-1.1,5.4), [0,2,4]), ((-4.9,.55), [-4,-2,0])]
    for k, axis in enumerate(axes):
        ybound, yticks = scales[k]
        axis.set(xlim=(-.5,4.5), ylim=ybound, yticks=yticks, xlabel='Query set', ylabel='Change (%)')
        axis.set_xticks(range(5), NAMES)
        axis.xaxis.labelpad = 1.4
        axis.yaxis.labelpad = 1.9
        axis.tick_params(axis='x', length=0, pad=2)
        axis.spines['bottom'].set_visible(False)
        axis.axhline(0, color=ink, lw=AXIS_WIDTH, zorder=1.8)
        axis.grid(axis='y')
        for i in range(2):
            centers = np.arange(5) + (i - .5) * x_units(axis, 7.25)
            bars(axis, centers, effects[i, k], facecolor=FILLS[i], edgecolor=STROKES[i])
        caption(axis, f'({chr(97+k)}) {METRICS[k][1]}', y=5)
    export(fig, 11, 'D')


def motivation():
    from inputs import ROOT, read
    from style import OUTPUT
    configure('D')
    rows = read(ROOT / 'fixed/online-packing.csv')
    comparisons = read(ROOT / 'unified/comparisons.csv')
    fig, axes = plt.subplots(1, 3, figsize=(6.95, 1.85), layout='constrained')
    for i, key in enumerate(['prepare_us', 'score_us']):
        axes[0].bar(np.arange(2) + (i - 0.5) * .26, [float(r[key]) for r in rows], .24,
                    label=['Prepare', 'Dot product'][i], **column_style(i))
    axes[0].set(xticks=[0, 1], xticklabels=[f"{name}\n{float(r['qps']):.0f} QPS" for name, r in zip(['RVV','IME'], rows)],
                ylabel='Time per query (µs)', title='SIFT1M, online assembly')
    axes[0].legend(loc='upper left')
    for ax, ds in zip(axes[1:], ['sift','deep']):
        for index, before in enumerate(['round','rvv']):
            series = {int(r['budget']): float(r['qps_gain_pct']) for r in comparisons
                      if r['ds']==ds and r['workers']=='1' and r['first']=='5760' and r['baseline']==before}
            ax.plot(range(6), [series[b] for b in [2,3,4,5,6,0]], label=['Compact vs. Whole', 'IME vs. RVV'][index],
                    color=[blue, orange][index], marker=['o','s'][index])
        ax.set(xticks=range(6), xticklabels=['2B','3B','4B','5B','6B','Full'], title=DATASET_NAMES[ds],
               xlabel='Total index budget', ylabel='QPS gain (%)')
        ax.legend(loc='upper left')
    fig.savefig(OUTPUT / 'fig02.pdf')
    plt.close(fig)


if __name__=='__main__':
    from sweep import recall_sweep
    from additional import gist, concurrent
    import coverage_plots  # Figures 6 and 8 share the coverage decomposition.
    motivation()
    fixed_stride_figure()
    components(measurements()[0])
    admission()
    widths()
    crossover()
    recall_sweep()
    gist()
    concurrent()
