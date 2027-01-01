"""Paper-size drawing rules measured from Figures 2 and 3 in the compiled manuscript."""
from pathlib import Path
import os
import sys
from tempfile import NamedTemporaryFile

PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT.parent / 'measurements'
OUTPUT = PROJECT.parent / 'recomputed' / 'figures'
OUTPUT.mkdir(exist_ok=True, parents=True)

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from fontTools.fontBuilder import FontBuilder
from fontTools.pens.cu2quPen import Cu2QuPen
from fontTools.pens.ttGlyphPen import TTGlyphPen
from fontTools.ttLib import TTFont

FONTS = PROJECT / 'fonts'
SANS = 'TeX Gyre Heros'
COLUMN = 240.26
TEXT_WIDTH = 504.42
WIDTHS_PT = {3: TEXT_WIDTH, 4: TEXT_WIDTH, 5: .90 * COLUMN, 6: .94 * COLUMN, 7: .72 * COLUMN,
             9: .96 * COLUMN, 10: .9 * COLUMN, 11: .94 * TEXT_WIDTH,
             12: .94 * COLUMN, 13: TEXT_WIDTH, 14: COLUMN, 15: COLUMN, 16: TEXT_WIDTH}

FIGURE = {5: 5, 7: 9, 9: 10, 10: 11, 11: 7, 16: 12, 13: 13, 14: 14}

ink, muted, grid = '#162C42', '#526679', '#C7D2DB'
blue, orange = '#1F5E9B', '#AC470E'
LIGHT_BLUE, LIGHT_ORANGE, LIGHT_GRAY = '#C4DCEA', '#EEBF9D', '#EDF2F6'
TICK_SIZE, LEGEND_SIZE, VALUE_SIZE = 5.866, 5.964, 6.06
LABEL_SIZE, PANEL_SIZE = 6.16, 6.453
AXIS_WIDTH, GRID_WIDTH, BAR_EDGE = .538, .342, .489
LINE_WIDTH, MARK_SIZE, MARK_EDGE = 1.027, 3.324, .782
BAR_WIDTH_PT = 6.0


def x_units(axis, points):
    """Map a length in the final paper to the x units of a linear plot."""
    if axis.get_xscale() != 'linear':
        raise ValueError('Physical bar widths require a linear horizontal axis')
    left, right = axis.get_xlim()
    width_pt = axis.get_position().width * axis.figure.get_figwidth() * 72
    return points * abs(right - left) / width_pt


def bars(axis, x, y, **kwargs):
    """Call after limits and subplot geometry are fixed, including shared axes."""
    return axis.bar(x, y, width=x_units(axis, BAR_WIDTH_PT), linewidth=BAR_EDGE,
                    zorder=2, **kwargs)


def heros_ttf(source):
    """Make a local TrueType cache for the PDF backend, keeping the OTF metrics."""
    cached = OUTPUT / 'font-cache' / source.with_suffix('.ttf').name
    if cached.exists() and cached.stat().st_mtime >= source.stat().st_mtime:
        return cached
    cached.parent.mkdir(exist_ok=True, parents=True)
    font = TTFont(source, recalcTimestamp=False)
    glyphs = {}
    source_set = font.getGlyphSet()
    for name in font.getGlyphOrder():
        pen = TTGlyphPen(None)
        source_set[name].draw(Cu2QuPen(pen, max_err=.4, reverse_direction=True))
        glyphs[name] = pen.glyph()
    del font['CFF ']
    font.sfntVersion = '\x00\x01\x00\x00'
    builder = FontBuilder(font=font)
    builder.isTTF = True
    builder.setupGlyf(glyphs)
    builder.setupMaxp()
    builder.setupPost()
    with NamedTemporaryFile(dir=cached.parent, suffix='.ttf', delete=False) as tmp:
        font.save(tmp)
    os.replace(tmp.name, cached)
    return cached


for weight in ('regular', 'bold'):
    font_manager.fontManager.addfont(heros_ttf(FONTS / f'texgyreheros-{weight}.otf'))
font_manager.fontManager.addfont(FONTS / 'cmr6.ttf')


def configure(variant):
    """Variants change the presentation of the evidence, never the paper's palette."""
    mpl.rcdefaults()
    mpl.rcParams.update({
        'pdf.fonttype': 42, 'ps.fonttype': 42, 'pdf.use14corefonts': False,
        'font.family': 'sans-serif', 'font.sans-serif': [SANS],
        'mathtext.fontset': 'cm', 'font.size': VALUE_SIZE, 'axes.titlesize': PANEL_SIZE,
        'text.color': ink, 'axes.labelcolor': ink, 'axes.labelsize': LABEL_SIZE,
        'axes.labelweight': 'bold', 'axes.edgecolor': ink, 'axes.linewidth': AXIS_WIDTH,
        'axes.axisbelow': True, 'axes.spines.top': False, 'axes.spines.right': False,
        'axes.labelpad': 2.5, 'axes.unicode_minus': True,
        'xtick.color': ink, 'ytick.color': ink, 'xtick.labelsize': TICK_SIZE,
        'ytick.labelsize': TICK_SIZE, 'xtick.major.size': 0, 'ytick.major.size': 1.955,
        'xtick.major.width': .44, 'ytick.major.width': .44,
        'xtick.major.pad': 3, 'ytick.major.pad': 2.4,
        'grid.color': grid, 'grid.linewidth': GRID_WIDTH, 'grid.linestyle': '-',
        'lines.linewidth': LINE_WIDTH, 'lines.markersize': MARK_SIZE,
        'lines.markeredgewidth': MARK_EDGE, 'lines.scale_dashes': False,
        'lines.dashed_pattern': [2.93, 2.93], 'lines.dotted_pattern': [1.25, 1.7],
        'lines.solid_capstyle': 'butt', 'lines.dash_capstyle': 'butt',
        'patch.linewidth': BAR_EDGE, 'hatch.linewidth': .38,
        'legend.frameon': False, 'legend.fontsize': LEGEND_SIZE, 'legend.borderpad': 0,
        'legend.handlelength': 2.146, 'legend.columnspacing': 1.7, 'legend.handletextpad': .54,
        'figure.facecolor': 'white', 'savefig.facecolor': 'white', 'savefig.dpi': 360,
    })
    return blue, orange, muted



def export(fig, fig_number, variant):
    width = WIDTHS_PT.get(fig_number, COLUMN)
    fig.set_size_inches(fig.get_size_inches() * (width / 72 / fig.get_figwidth()))
    for ax in fig.axes:
        if not ax.axison:
            continue
        # Match the visible roles in Figure 2 at the final printed width.
        for line in ax.spines.values():
            line.set_linewidth(AXIS_WIDTH)
        for label in (ax.xaxis.label, ax.yaxis.label):
            label.set(fontfamily=SANS, fontsize=LABEL_SIZE, fontweight='bold')
        for label in ax.get_xticklabels():
            label.set(fontfamily=SANS, fontsize=TICK_SIZE, fontweight='normal')
        for rect in ax.patches:
            if isinstance(rect, mpl.patches.Rectangle):
                actual = rect.get_width() / x_units(ax, 1)
                if abs(actual - BAR_WIDTH_PT) > .005:
                    raise ValueError(f'{fig_number}: printed bar width {actual:.3f} pt')
        for label in ax.get_yticklabels():
            label.set_fontfamily(['cmr6', SANS])
            label.set_fontsize(TICK_SIZE)
            label.set_fontweight('normal')
        assert ax.get_xlabel() and ax.get_ylabel(), (fig_number, 'missing axis name')
    fig.set_dpi(216)
    fig.canvas.draw()
    render = fig.canvas.get_renderer()
    texts = [*fig.texts]
    for ax in fig.axes:
        if ax.axison:
            texts.extend([*ax.texts, *ax.get_yticklabels(), *ax.get_xticklabels(),
                          ax.xaxis.label, ax.yaxis.label])
    for legend in fig.legends:
        for label in legend.get_texts():
            label.set(fontfamily=SANS, fontsize=LEGEND_SIZE, fontweight='normal')
        texts.extend(legend.get_texts())
    boxes=[]
    for label in texts:
        if not label.get_visible() or not label.get_text():
            continue
        box = label.get_window_extent(render)
        if not fig.bbox.contains(*box.min) or not fig.bbox.contains(*box.max):
            print('edge',fig_number, label.get_text(), tuple(round(v/3,2) for v in box.extents))
        for name,other in boxes:
            x=min(box.x1,other.x1)-max(box.x0,other.x0)
            y=min(box.y1,other.y1)-max(box.y0,other.y0)
            if min(x,y) > .9:
                print('overlap',fig_number,name,label.get_text(),round(x/3,2),round(y/3,2))
        boxes.append((label.get_text(),box))
    fig.savefig(OUTPUT / f'fig{FIGURE[fig_number]:02d}.pdf', metadata={'CreationDate': None})
    plt.close(fig)
