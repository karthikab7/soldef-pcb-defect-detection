"""Shared figure style.

One place so every phase produces figures that sit together in a manuscript.
No seaborn themes, no colour cycling by aesthetics -- the palette is fixed and
assigned to classes explicitly so a class keeps its colour across all figures.
"""
import matplotlib as mpl
import matplotlib.pyplot as plt

# Stable per-class colours. Okabe-Ito, chosen for colour-vision safety.
CLASS_COLORS = {
    "good":        "#0072B2",
    "no_good":     "#D55E00",
    "exc_solder":  "#009E73",
    "poor_solder": "#CC79A7",
    "spike":       "#E69F00",
}
VIEW_COLORS = {"V1": "#0072B2", "V2": "#009E73", "V2.1": "#E69F00", "V3": "#999999"}

NEUTRAL = "#444444"


def apply():
    mpl.rcParams.update({
        "figure.dpi": 120,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linewidth": 0.5,
        "legend.frameon": False,
        "figure.autolayout": False,
    })


def caption(fig, text):
    """Figure-level provenance line: experiment id, split, metric definition.

    Every figure in this repository carries one so a reader six months out can
    tell what produced it without opening the script. Drawn in a strip reserved
    below the axes so it never collides with the x-label.
    """
    fig.text(0.01, 0.012, text, fontsize=6, color=NEUTRAL, va="bottom")


def save(fig, path, cap=None):
    """Write PNG preview and PDF vector side by side."""
    from pathlib import Path
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # tight_layout first, then carve out the caption strip, so the caption is
    # never overlapped by axis labels that tight_layout would push down.
    fig.tight_layout()
    if cap:
        h = fig.get_size_inches()[1]
        fig.subplots_adjust(bottom=fig.subplotpars.bottom + 0.30 / h)
        caption(fig, cap)
    fig.savefig(path.with_suffix(".png"))
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)
    return path
