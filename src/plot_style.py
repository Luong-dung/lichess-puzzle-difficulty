"""Shared matplotlib style: recessive axes, fixed series order, one-hue and diverging maps.

Supports both headless CLI script execution (Agg backend, closes figures) and
interactive Jupyter/IPython notebook execution (renders figures inline).
"""
import matplotlib


def _in_notebook():
    try:
        from IPython import get_ipython
        shell = get_ipython()
        return shell is not None and shell.__class__.__name__ == "ZMQInteractiveShell"
    except Exception:
        return False


if not _in_notebook():
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

TEXT, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]  # train, validation, third series
SEQUENTIAL = LinearSegmentedColormap.from_list(
    "blue", ["#cde2fb", "#86b6ef", "#3987e5", "#256abf", "#184f95", "#0d366b"])
DIVERGING = LinearSegmentedColormap.from_list(
    "blue_red", ["#184f95", "#6da7ec", "#f0efec", "#ec8a89", "#a32b2b"])

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "axes.titlecolor": TEXT,
    "axes.titlesize": 11, "axes.labelsize": 9, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "xtick.color": MUTED, "ytick.color": MUTED,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.frameon": False,
    "legend.fontsize": 8, "lines.linewidth": 2, "font.family": "DejaVu Sans"})


def save(figure, path, show=None, tight=True):
    """Save figure to path and display inline when running inside a Jupyter notebook."""
    if tight:
        figure.tight_layout()
    figure.savefig(path, dpi=150)
    should_show = _in_notebook() if show is None else show
    if should_show:
        try:
            from IPython.display import display
            display(figure)
        except Exception:
            plt.show()
    plt.close(figure)
