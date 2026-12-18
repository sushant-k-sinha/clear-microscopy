"""House style for every figure: Times text with STIX mathematics, boxed axes with inward ticks, panel letters instead
of titles, perceptually uniform colour maps, and a small fixed palette."""

from __future__ import annotations

import matplotlib.patheffects as pe
import matplotlib.pyplot as plt

BLACK = "#000000"
GREY = "#7f7f7f"
BLUE = "#1f4e9c"
RED = "#b2182b"
NEUTRAL = "#9a9a9a"
BAND_LIGHT = "#ebebeb"
BAND = "#c9c9c9"

FULL_WIDTH_IN = 7.2  # 183 mm, a double journal column
COLUMN_WIDTH_IN = 3.5  # 89 mm, a single journal column


def use_style() -> None:
    """Apply the house style to matplotlib's global settings."""
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "STIXGeneral"],
            "mathtext.fontset": "stix",
            "font.size": 10,
            "axes.labelsize": 10,
            "axes.titlesize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
            "legend.frameon": False,
            "axes.linewidth": 0.8,
            "axes.edgecolor": BLACK,
            "axes.labelcolor": BLACK,
            "text.color": BLACK,
            "xtick.color": BLACK,
            "ytick.color": BLACK,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,
            "xtick.major.size": 3.5,
            "ytick.major.size": 3.5,
            "xtick.minor.size": 2.0,
            "ytick.minor.size": 2.0,
            "xtick.major.width": 0.8,
            "ytick.major.width": 0.8,
            "savefig.dpi": 300,
            "figure.dpi": 110,
        }
    )


def panel_label(ax, letter: str, x: float = -0.02, y: float = 1.02) -> None:
    """Bold "(a)"-style label just outside the top-left corner of an axes."""
    ax.text(x, y, f"({letter})", transform=ax.transAxes, fontsize=11, fontweight="bold", ha="right", va="bottom")


def image_axes(ax) -> None:
    """Axes for a micrograph: no ticks, a thin frame."""
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_linewidth(0.8)


def scale_bar(ax, pixel_um: float, length_um: float, color: str = "white", x0: float = 0.06, y0: float = 0.06) -> None:
    """Scale bar of ``length_um`` with its label, placed at fraction (x0, y0) from the top-left of an image axes."""
    (xmin, xmax), (ymax, ymin) = ax.get_xlim(), ax.get_ylim()  # image axes: y increases downwards
    width = length_um / pixel_um
    x = xmin + x0 * (xmax - xmin)
    y = ymin + y0 * (ymax - ymin)
    outline = [pe.withStroke(linewidth=1.6, foreground="black")] if color == "white" else None
    ax.plot([x, x + width], [y, y], color=color, lw=2.5, solid_capstyle="butt", path_effects=outline)
    ax.text(
        x + width / 2,
        y + 0.02 * (ymax - ymin),
        f"{length_um:g} µm",
        color=color,
        ha="center",
        va="top",
        fontsize=9,
        path_effects=outline,
    )


def save(fig, path) -> None:
    """Save a figure as PNG (300 dpi) and vector PDF next to it."""
    path = str(path)
    fig.savefig(path, bbox_inches="tight")
    fig.savefig(path.rsplit(".", 1)[0] + ".pdf", bbox_inches="tight", metadata={"CreationDate": None})  # reproducible
