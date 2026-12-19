"""Shared matplotlib style for every figure (light background, fixed categorical order)."""
import matplotlib.pyplot as plt

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
GREY, TEXT, TEXT2 = "#9c9c9c", "#191919", "#666666"
SERIES = [BLUE, ORANGE, AQUA]


def apply_style():
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight", "font.size": 10,
        "axes.edgecolor": "#bbbbbb", "axes.labelcolor": TEXT, "axes.titlesize": 11.5,
        "axes.titleweight": "bold", "axes.titlelocation": "left", "text.color": TEXT,
        "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.grid": True, "grid.color": "#e6e6e6",
        "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    })
