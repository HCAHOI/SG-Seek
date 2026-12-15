"""Draw Fig. 2 (homology.pdf), Fig. 3 (geometry.pdf) and Fig. S1 (nc-sweep.pdf) from figure_data.py's output.

    python scripts/figures/make_figures.py [DIR] [FIGURE ...]     (DIR default results/figures; the PDFs are written
                                                                  there too; FIGURE: homology, geometry, nc_sweep)

Okabe-Ito colours, search time on a log axis, one row per level, hollow markers at each sweep's two ends and filled
markers at each method's standard setting; OOT points are absent. Fig. S1 marks every measured search.
"""
import csv
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import patheffects
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import FixedLocator, FuncFormatter, LogFormatterMathtext, LogLocator, NullFormatter

ARGS = sys.argv[1:]
HERE = Path(ARGS.pop(0)) if ARGS and Path(ARGS[0]).is_dir() else Path(__file__).resolve().parents[2] / "results/figures"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5,
    "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 7, "axes.linewidth": 0.6,
    "pdf.fonttype": 42,
})

BLUE, ORANGE, PINK, VERMILLION, GREY = "#0072B2", "#E69F00", "#CC79A7", "#D55E00", "#555555"
SKY, GREEN, BLACK, GOLD = "#56B4E9", "#009E73", "#000000", "#A6761D"
STYLE = {  # series key in the report -> label, colour, marker (one colour per method)
    "sg": ("SG-Seek (ours)", BLUE, "o"),
    "fs": ("Foldseek", ORANGE, "s"),
    "fsdeep": ("Foldseek deep", VERMILLION, "^"),
    "fsclu": ("Foldseek cluster", GREEN, "<"),
    "fsclu-deep": ("Foldseek cluster deep", "#882255", ">"),
    "reseek": ("Reseek", "#6A3D9A", "v"),
    "ssalign": ("SSAlign", PINK, "D"),
    "plmsearch": ("PLMSearch", VERMILLION, "h"),
    "tmvec": ("TM-Vec", SKY, "d"),
    "gtalign": ("GTalign", GREY, "*"),
    "tmalign": ("TM-align", BLACK, "P"),
    "dali": ("Dali", GOLD, "X"),
    "dali-hier": ("Dali hierarchical", "#44AA99", "p"),
}
XLIM = (1, 3e4)  # one time axis in both panels of the geometry figure


def axes_style(ax, xlim, ylim):
    ax.set_xscale("log")
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.xaxis.set_major_locator(LogLocator(base=10, numticks=12))  # every decade labelled
    ax.xaxis.set_major_formatter(LogFormatterMathtext(base=10))
    ax.xaxis.set_minor_locator(LogLocator(base=10, subs=range(2, 10), numticks=12))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.grid(alpha=0.3, which="both", lw=0.4)
    ax.tick_params(length=2, pad=1.5)


def sweep(ax, pts, colour, marker, z, main=False, lift=0, under=False, ls="-"):
    """pts: (order, time, quality, standard) along one sweep; hollow markers, the standard setting filled.
    SG-Seek is drawn heavier than the baselines; lift raises a sweep above the single-point markers."""
    _, x, y, std = zip(*sorted(pts))  # joined in sweep order, so timing noise shows as a kink, not a reordering
    lw, ms = (1.3, 2.4) if main else (0.7, 1.7)
    ms = ms * 1.7 if marker == "*" else ms
    if len(x) == 1:  # a method with one setting has no line to lead the eye: a larger marker with a white halo, so
        # that it stands out and two coinciding single points (Dali and its hierarchical search) both stay visible;
        # earlier methods in STYLE are drawn on top
        # `under`: a point drawn larger and beneath the others, so that it shows as a rim around a coinciding marker
        halo = [patheffects.withStroke(linewidth=2.2, foreground="white")]
        ax.plot(x, y, color=colour, marker=marker, ls="none", ms=(7.6 if under else 5.6 if marker == "*" else 4.6),
                mew=0.9, mfc=colour if std[0] else "white", zorder=(40 if under else 60 - z),
                path_effects=None if under else halo)
        return
    ax.plot(x, y, color=colour, lw=lw, ls=ls, zorder=3 + z + 10 * main + lift)
    # markers only at the sweep's two ends (hollow) and its standard setting (filled); the line still runs through
    # every setting
    ends = [0, len(x) - 1]
    ax.plot([x[i] for i in ends], [y[i] for i in ends], color=colour, marker=marker, ls="none", ms=ms, mew=0.6,
            mfc="white", zorder=3 + z + 10 * main + lift)
    sx = [a for a, f in zip(x, std) if f]
    sy = [b for b, f in zip(y, std) if f]
    ax.plot(sx, sy, color=colour, marker=marker, ls="none", ms=ms + 0.6, mew=0.7, zorder=30 + lift)


DASHED = set()  # series drawn with dashed lines (none; Foldseek cluster is told from Foldseek by colour)
# TM-Vec's sweep lies under PLMSearch's single point at CATH S35: drawn above it; Foldseek cluster's shorter sweep is
# drawn over Foldseek's, which it overlaps
FRONT = {"tmvec": 60, "fsclu": 5}


def series_points(data, series, keys):
    """One sweep, without settings past saturation: a point whose quality equals the previous setting's at every
    plotted level (to three decimals) is dropped, so saturated budgets do not stack on one spot."""
    rows = sorted((r for r in data if r["series"] == series), key=lambda r: float(r["order"]))
    pts, last = [], None
    for r in rows:
        q = tuple(round(float(r[k]), 3) for k in keys if r[k] != "")
        if q == last and r["standard"] != "1":
            continue
        last = q
        pts.append(r)
    return pts


def draw(ax, data, key, keys):
    present = {r["series"] for r in data}
    for z, (series, (_, colour, marker)) in enumerate((k, v) for k, v in STYLE.items() if k in present):
        rows = series_points(data, series, keys)
        if rows:
            sweep(ax, [(float(r["order"]), float(r["e2e_s"]), float(r[key]), r["standard"] == "1") for r in rows],
                  colour, marker, z, main=series == "sg", lift=FRONT.get(series, 0), under=series == "dali-hier",
                  ls="--" if series in DASHED else "-")


def legend_handles(present):
    return [Line2D([], [], color=c, marker=m, lw=1.3 if k == "sg" else 0.7, ls="--" if k in DASHED else "-",
                   ms=4 if m == "*" else 2.8, mew=0.7, mfc="white") for k, (_, c, m) in STYLE.items() if k in present]


FOUND = {"Foldseek": ORANGE, "Foldseek deep": PINK, "SG-Seek": BLUE}  # the found share wears the method's colour


INSET_X0 = 0.2  # the inset starts here, leaving the strip left of it for its own y labels


def zoom(ax, data, key, keys, xlim):
    """The 10-29 meeting figures' inset: the crowded band at the top of a family / S35 panel, magnified in the panel's
    empty lower part on the panel's own x positions (only y is magnified), the band shaded and an arrow to the inset."""
    low = ("ssalign",)  # sits well below the band and stays readable in the panel itself
    keep = [float(r[key]) for r in data if r["series"] not in low and (r["series"] == "sg" or r["standard"] == "1")]
    lo = max(0.0, (min(keep) - 0.015) // 0.01 * 0.01)
    x0, x1 = INSET_X0, 0.97
    inset = ax.inset_axes([x0, 0.1, x1 - x0, 0.4])
    draw(inset, [r for r in data if r["series"] not in low], key, keys)
    span = math.log10(xlim[1] / xlim[0])
    axes_style(inset, (xlim[0] * 10 ** (span * x0), xlim[0] * 10 ** (span * x1)), (lo, 1.0))
    inset.tick_params(axis="x", which="both", labelbottom=False)
    inset.tick_params(axis="y", length=2, pad=1, labelsize=5.5)
    inset.set_facecolor("#F2F2F2")
    ax.axhspan(lo, 1.0, xmin=x0, xmax=x1, color="0.5", alpha=0.12, lw=0)
    ax.annotate("", xy=(0.93, 0.51), xycoords="axes fraction", xytext=(0.93, lo - 0.01),
                textcoords=("axes fraction", "data"), arrowprops=dict(arrowstyle="-|>", color="0.35", lw=0.8))


FOLDSEEK_VARIANTS = ("fsdeep", "fsclu-deep")  # dropped: deep settings are ours, not the Foldseek authors'; figures show Foldseek and Foldseek cluster
SG_SHOWN = {"250", "500", "1000", "2000", "4000"}  # five budgets around the standard B=1000, as many as the other sweeps


NOT_PLOTTED = {"dali-hier"}  # Dali's hierarchical search coincides with Dali on SCOP140; Table S3 lists it


def homology(name="homology", drop=set(FOLDSEEK_VARIANTS) | NOT_PLOTTED):
    rows = [r for r in csv.DictReader((HERE / "homology.csv").open())
            if r["series"] not in drop and (r["series"] != "sg" or r["setting"] in SG_SHOWN)]
    cols = [("scop140", "SCOP140", ("fold", "superfamily", "family")),
            ("cath34k", "CATH", ("topology", "superfamily", "S35")),
            ("ted-g3d", "TED-G3D 1M", ("topology", "superfamily", None)),
            ("ted-g3d-5m", "TED-G3D 5M", ("topology", "superfamily", None))]
    row_name = ["fold / topology", "superfamily", "family / S35"]
    fig = plt.figure(figsize=(7.1, 5.6))
    grid = fig.add_gridspec(3, 4, left=0.08, right=0.99, bottom=0.07, top=0.96, wspace=0.1, hspace=0.38)
    # one time axis for every panel: the range of all points, widened so that the leftmost point sits right of the
    # insets' start (INSET_X0) and the end labels stay off the decades
    times = [float(r["e2e_s"]) for r in rows]
    xlim = (min(times) / 1.8, max(times) * 1.8)
    f = INSET_X0 + 0.03
    xlim = (min(xlim[0], 10 ** ((math.log10(min(times)) - f * math.log10(xlim[1])) / (1 - f))), xlim[1])
    for j, (ds, title, levels) in enumerate(cols):
        data = [r for r in rows if r["dataset"] == ds]
        keys = [f"level{i + 1}" for i in range(3) if levels[i]]
        for i, key in enumerate(keys):
            ax = fig.add_subplot(grid[i, j])
            draw(ax, data, key, keys)
            axes_style(ax, xlim, (0, 1))
            if i == 0:
                ax.set_title(title)
            if j == 0:
                ax.set_ylabel(f"$F_{{\\max}}$, {row_name[i]}")
            else:
                ax.tick_params(labelleft=False)
            if i == len(keys) - 1:
                ax.set_xlabel("End-to-end time (s)")
            if i == 2:
                zoom(ax, data, key, keys, xlim)
    present = {r["series"] for r in rows}
    fig.legend(legend_handles(present), [v[0] for k, v in STYLE.items() if k in present], loc="center", ncol=2,
               frameon=False, bbox_to_anchor=(0.765, 0.17), handletextpad=0.5, columnspacing=1.4, handlelength=2.2)
    # the TED-G3D columns have no third level: the legend fills that space
    fig.savefig(HERE / f"{name}.pdf")
    plt.close(fig)


def geometry(name="geometry", drop=FOLDSEEK_VARIANTS + ("ssalign",)):
    # SSAlign reports no residue correspondences, and geometric retrieval scores the correspondences a method reports
    rows = [r for r in csv.DictReader((HERE / "geometry.csv").open())
            if r["series"] not in drop and (r["series"] != "sg" or r["setting"] in SG_SHOWN)]
    panels = [("pdb20", "PDB20", "$\\Sigma\\,\\mathrm{TM}_q$ (first 30,000)"),
              ("afdb590k-top1000", "AFDB590k", "P@10 ($\\mathrm{TM}_q \\geq$ 0.5)")]
    # one column: the two panels stacked on one shared time axis
    fig, axes = plt.subplots(2, 1, figsize=(3.4, 3.1), sharex=True)
    for ax, (ds, title, ylabel) in zip(axes, panels):
        data = [r for r in rows if r["dataset"] == ds]
        draw(ax, data, "quality", ("quality",))
        axes_style(ax, XLIM, (0, max(float(r["quality"]) for r in data) * 1.06))
        ax.set_title(title, pad=3)
        ax.set_ylabel(ylabel)
    axes[-1].set_xlabel("End-to-end time (s)")
    present = {r["series"] for r in rows}
    labels = [v[0] for k, v in STYLE.items() if k in present]
    fig.legend(legend_handles(present), labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.0),
               handletextpad=0.4, columnspacing=1.0, handlelength=2.4)
    fig.tight_layout(rect=(0, 0, 1, 0.84), h_pad=0.6)
    fig.savefig(HERE / f"{name}.pdf")
    plt.close(fig)

def nc_sweep(name="nc-sweep"):
    """Fig. S1: TED-G3D 1M F_max of the standard index (B = 250..4000) and of the indexes built with N_c = 10..100
    (N_k = 1000; B = 500, 1000, 2000), against B (left) and end-to-end search time (right), with Fig. 2's axes (log x,
    F_max from 0 to 1); every measured search is marked."""
    rows = list(csv.DictReader((HERE / "nc-sweep.csv").open()))
    series = [("standard", "Standard ($N_{\\mathrm{c}}=10$, $N_{\\mathrm{k}}=100$)", BLUE),
              ("nc10", "$N_{\\mathrm{c}}=10$", SKY), ("nc20", "$N_{\\mathrm{c}}=20$", GREEN),
              ("nc50", "$N_{\\mathrm{c}}=50$", ORANGE), ("nc100", "$N_{\\mathrm{c}}=100$", VERMILLION)]
    levels = [("topology", "$F_{\\max}$, topology"), ("superfamily", "$F_{\\max}$, superfamily")]
    # log x axes as in Fig. 2; the values inside the range are labelled (the times span less than a decade)
    xs = [("B", "$B$", (180, 5500), (250, 500, 1000, 2000, 4000)),
          ("e2e_s", "End-to-end time (s)", (80, 400), (100, 150, 200, 300))]
    fig, axes = plt.subplots(2, 2, figsize=(6.0, 4.4))
    for i, (lv, ylabel) in enumerate(levels):
        for j, (xk, xlabel, xlim, xticks) in enumerate(xs):
            ax = axes[i][j]
            for z, (key, label, colour) in enumerate(series):
                x, y = zip(*sorted((float(r[xk]), float(r[lv])) for r in rows if r["index"] == key))
                main = key == "standard"
                ax.plot(x, y, color=colour, lw=1.3 if main else 0.8, marker="o", ms=2.6 if main else 2.2, mew=0.6,
                        mfc="white", zorder=5 + main)
            axes_style(ax, xlim, (0, 1))
            ax.xaxis.set_major_locator(FixedLocator(xticks))
            ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
            if j == 0:
                ax.set_ylabel(ylabel)
            else:
                ax.tick_params(labelleft=False)
            if i == 1:
                ax.set_xlabel(xlabel)
    handles = [Line2D([], [], color=c, lw=1.3 if k == "standard" else 0.8, marker="o", ms=2.4, mfc="white", mew=0.6)
               for k, _, c in series]
    fig.legend(handles, [lab for _, lab, _ in series], loc="upper center", ncol=5, frameon=False,
               bbox_to_anchor=(0.5, 1.0), handlelength=2.2, columnspacing=1.2)
    fig.tight_layout(rect=(0, 0, 1, 0.94), w_pad=0.8, h_pad=0.6)
    fig.savefig(HERE / f"{name}.pdf")
    plt.close(fig)


FIGURES = {"homology": homology, "geometry": geometry, "nc_sweep": nc_sweep}
for _name in ARGS or FIGURES:   # all by default; or the named ones
    FIGURES[_name]()

