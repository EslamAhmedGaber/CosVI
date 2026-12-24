"""Plain matplotlib stand-in for the plotting library used by the authors: same data, sizes and colours, simpler layout."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.colors import to_rgb, to_hex

HUE = dict(blue="#0072B2", orange="#BD8200", green="#009E73", purple="#C474A0", sky="#4897C4", vermillion="#D55E00", neutral="#57606A", ink="#1F2328")
TEXT = dict(blue="#005282", orange="#9A5500", green="#006B4E", purple="#8A3A69", sky="#0B5E8A", vermillion="#A63E00", neutral="#3B434B", ink="#1F2328")
plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .6, "pdf.fonttype": 42})


class TOKENS:
    stroke = staticmethod(lambda c, on=None: HUE[c])
    text_colour = staticmethod(lambda c: TEXT[c])
    tint = staticmethod(lambda c, p: to_hex([1 - p / 100 * (1 - v) for v in to_rgb(HUE[c])]))
    line = staticmethod(lambda name: .72)
    fs = staticmethod(lambda name: 7.)


class annotate:
    @staticmethod
    def add_reference(ax, x=None, y=None, **kw):
        st = dict(color=HUE["neutral"], ls=(0, (2.2, 1.5)), lw=.72, zorder=2)
        if x is not None:
            ax.axvline(x, **st)
        if y is not None:
            ax.axhline(y, **st)

    @staticmethod
    def place_2d_labels(ax, items, **kw):
        for q in items:
            ax.annotate(q["label"], (q["x"], q["y"]), xytext=(4, 2), textcoords="offset points", fontsize=7, color=TEXT[q.get("colour", "ink")])


class StudioFigure:
    def __init__(self, preset=None, height_mm=60, **kw):
        self.fig = plt.figure(figsize=(164.5 / 25.4, height_mm / 25.4), layout="constrained")
        self.axes = []

    def grid(self, r, c, width_ratios=None, height_ratios=None, **kw):
        return GridSpec(r, c, figure=self.fig, width_ratios=width_ratios, height_ratios=height_ratios)

    def add_ax(self, cell, **kw):
        self.axes.append(self.fig.add_subplot(cell))
        return self.axes[-1]

    def letters(self, *a, **k):
        for ax, s in zip(self.axes, "abcdefgh"):
            ax.set_title(s, loc="left", fontweight="bold", fontsize=9)

    def add_key(self, handles, labels, ncol=None, **kw):
        self.fig.legend(handles, labels, loc="outside lower center", ncols=ncol or min(len(labels), 5), frameon=False, fontsize=7)

    def save_and_verify(self, out, name, **kw):
        os.makedirs(out, exist_ok=True)
        for e in ("pdf", "png"):
            self.fig.savefig(os.path.join(out, name + "." + e), dpi=300)
        plt.close(self.fig)
        return dict(errors=[], warnings=[], pdf=os.path.join(out, name + ".pdf"))
