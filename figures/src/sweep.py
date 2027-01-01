"""Figures from the two final K3 runs and the candidate-count replay."""
from statistics import median

from inputs import DATASET_NAMES, PREFETCH, read_rows
from style import (bars, MARK_SIZE, configure, export, blue, orange, muted, ink, LIGHT_BLUE,
                   LIGHT_ORANGE, COLUMN, TEXT_WIDTH, BAR_EDGE, LEGEND_SIZE, PANEL_SIZE, MARK_EDGE)
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.legend_handler import HandlerTuple


def panel_label(axis, index, name):
    box = axis.get_position()
    axis.figure.text((box.x0+box.x1)/2, .05, f'({chr(97+index)}) {name}',
                     ha='center', va='center', weight='bold', fontsize=PANEL_SIZE)


def plot_key(fig, handles, labels=None):
    if labels is None:
        labels = [handle.get_label() for handle in handles]
    fig.legend(handles=handles, labels=labels, handler_map={tuple: HandlerTuple(ndivide=None)}, loc='upper center', ncol=len(handles),
               bbox_to_anchor=(.5,.992), borderaxespad=0, handlelength=2.146,
               columnspacing=1.7, fontsize=LEGEND_SIZE)


def three_panels(ylabel, yticks, limits):
    configure('D')
    fig, axes = plt.subplots(1, 3, figsize=(COLUMN/72, 108/72), sharey=True)
    fig.subplots_adjust(left=.096, right=.992, bottom=.292, top=.845, wspace=.126)
    for i, (axis, name) in enumerate(zip(axes, DATASET_NAMES.values())):
        axis.set(ylabel=ylabel, yticks=yticks, ylim=limits)
        axis.grid(axis='y')
        if i:
            axis.yaxis.label.set_visible(False)
            axis.tick_params(axis='y',length=0)
            axis.spines['left'].set_visible(False)
        panel_label(axis, i, name)
    return fig, axes


def recall_sweep():
    configure('D')
    scan = read_rows(PREFETCH/'final_width/scan.csv')
    selected = {r['raw'] for r in read_rows(PREFETCH/'final_width/selected.csv')}
    assert len(scan)==92 and len(selected)==20
    groups = [('sift',5760),('sift',6784),('deep',5760),('deep',6784),('turing',9344)]
    fig, axes = plt.subplots(1,5, figsize=(TEXT_WIDTH/72,114/72))
    fig.subplots_adjust(left=.060,right=.991,bottom=.277,top=.85,wspace=.426)
    settings = {'sift':((95.90,96.34),[96.0,96.1,96.2,96.3], (1300,2440),[1400,1700,2000,2300]),
                'deep':((95.76,96.404),[95.8,96,96.2,96.4], (1210,2020),[1300,1500,1700,1900]),
                'turing':((94.65,95.68),[94.8,95,95.3,95.6],(94,215),[100,130,160,190])}
    methods = [('faiss','Faiss FP32',blue,'o'),('ime','TileWalk (IME)',orange,'s')]
    for i,(axis,(ds,start)) in enumerate(zip(axes,groups)):
        members = [r for r in scan if r['dataset']==ds and int(r['first'])==start]
        xlim, xticks, ylim, yticks = settings[ds]
        # At 5760 the two closest Deep1M points differ by one returned neighbor.
        if ds == 'deep' and start == 5760:
            xlim, xticks = (95.78, 96.22), [95.8, 96.0, 96.2]
        axis.set(xlim=xlim, xticks=xticks, ylim=ylim, yticks=yticks,
                 xlabel='Recall@10 (%)', ylabel='Throughput (QPS)')
        axis.set_xticklabels([f'{q:.1f}' for q in xticks])
        if i:
            axis.yaxis.label.set_visible(False)
        axis.grid(axis='y')
        target = int(members[0]['target_pct'])
        axis.axvline(target, color=muted,ls='--',lw=.74)
        for key, name, color, marker in methods:
            rows = sorted((r for r in members if r['backend']==key), key=lambda r: int(r['ef']))
            x = [float(r['recall_pct']) for r in rows]
            y = [float(r['qps']) for r in rows]
            assert x == sorted(x) and xlim[0] < x[0] <= x[-1] < xlim[1]
            assert all(ylim[0] < q < ylim[1] for q in y)
            axis.plot(x, y, marker=marker, mfc='white', color=color, ms=MARK_SIZE, ls='-' if key=='faiss' else '--', zorder=3)
            index, = [j for j,r in enumerate(rows) if r['raw'] in selected]
            axis.plot(x[index], y[index], marker=marker, color=color, mfc=color,
                      mec='white', ms=MARK_SIZE + MARK_EDGE, mew=.38, zorder=4)
        panel_label(axis, i, f'{DATASET_NAMES[ds]}, {start}')
    keys = [Line2D([], [], label=name, marker=marker, mfc='white',color=color, ls='-' if marker=='o' else '--') for _,name,color,marker in methods]
    keys.append(Line2D([], [], label='Recall target', color=muted, ls='--', lw=.74))
    filled = tuple(Line2D([], [], color=color, marker=marker, ls='none', mec='white', ms=MARK_SIZE + MARK_EDGE, mew=.38)
                   for _, _, color, marker in methods)
    plot_key(fig, [*keys, filled], [key.get_label() for key in keys] + ['Selected widths'])
    export(fig, 16, 'D')


