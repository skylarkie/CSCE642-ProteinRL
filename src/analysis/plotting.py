"""Shared figure style.

Colours are the reference categorical palette from the data-visualisation
guidance, used unchanged and in its documented slot order (that ordering is
what makes adjacent pairs colour-vision-safe).  Every series is also direct
labelled and given its own marker, so identity never rests on colour alone --
which is also the relief rule for the three slots that sit below 3:1 contrast
on a light surface.  Figures are print targets inside a LaTeX paper, so there
is no dark mode or hover layer.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Reference categorical palette, slot order 1-8.
SLOTS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100",
         "#e87ba4", "#008300", "#6250d6", "#e34948"]

INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#8a8984"
GRID = "#dddcd7"

# One colour per method, assigned once and never re-assigned when a figure
# shows a subset (colour follows the entity, not its rank).
METHOD_STYLE = {
    "ppo":            dict(color=SLOTS[0], marker="*", label="PPO (policy only)", ms=13, zorder=6),
    "ppo_probe":      dict(color=SLOTS[0], marker="D", label="PPO + screening", ms=4,
                           ls="--", zorder=5),
    "adalead":        dict(color=SLOTS[1], marker="o", label="AdaLead-style", ms=4),
    "anneal":         dict(color=SLOTS[2], marker="s", label="Sim. annealing", ms=4),
    "greedy":         dict(color=SLOTS[3], marker="^", label="Greedy hill climb", ms=4.5),
    "greedy_restart": dict(color=SLOTS[4], marker="v", label="Greedy + restarts", ms=4.5),
    "random_screen":  dict(color=SLOTS[5], marker="P", label="Random screening", ms=4.5),
    "random":         dict(color=SLOTS[6], marker="X", label="Random walk", ms=4.5),
}

RC = {
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "font.family": "serif",
    "font.serif": ["DejaVu Serif"],
    "font.size": 8,
    "axes.titlesize": 8.5,
    "axes.labelsize": 8,
    "axes.labelcolor": INK,
    "axes.edgecolor": MUTED,
    "axes.linewidth": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.5,
    "grid.alpha": 1.0,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "legend.frameon": False,
    "legend.fontsize": 7,
    "lines.linewidth": 1.6,
    "text.color": INK,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
}


def use_style():
    plt.rcParams.update(RC)


def style_for(method: str) -> dict:
    if method.startswith("ppo_probe"):
        return dict(METHOD_STYLE["ppo_probe"])
    return dict(METHOD_STYLE.get(method, dict(color=MUTED, marker="o", label=method, ms=4)))


def finish(ax, xlabel=None, ylabel=None, title=None):
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title, loc="left", color=INK)
    ax.set_axisbelow(True)
    return ax
