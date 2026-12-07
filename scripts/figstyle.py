"""Shared figure style (reference palette, validated for CVD separation; labels are direct, never color-only)."""
import matplotlib as mpl

INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
REAL, PSEUDO, MIX, TEACHER = "#257de0", "#f47230", "#00b894", "#6a4ce2"  # fixed roles, never cycled
GOOD, BAD = "#0aac23", "#dc3c3d"


def apply():
    mpl.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
        "axes.edgecolor": AXIS, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
        "font.size": 11, "axes.titlesize": 13, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "legend.frameon": False, "figure.dpi": 100, "savefig.dpi": 160, "savefig.bbox": "tight",
    })
