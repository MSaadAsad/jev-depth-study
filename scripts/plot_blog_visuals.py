"""Create concrete-and-blue figures styled for Saad's website."""
import csv
import json
import os
from pathlib import Path

os.environ["MPLCONFIGDIR"] = "/private/tmp/jev-matplotlib"
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "blog-draft-v2" / "assets"
PAPER = "#E2E1DD"
BLOCK = "#B4B3B4"
INK = "#2E2E2C"
MUTED = "#5F5E5B"
GRID = "#7E7D7A"
BLUE = "#0000EE"
STEEL = "#3E4F66"


def base_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans Mono",
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 10,
        "axes.titleweight": "bold",
        "axes.labelcolor": MUTED,
        "text.color": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.edgecolor": INK,
        "axes.linewidth": 1.0,
        "axes.spines.top": True,
        "axes.spines.right": True,
        "axes.spines.left": True,
        "axes.spines.bottom": True,
        "savefig.facecolor": PAPER,
    })


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=220, bbox_inches="tight", pad_inches=.18)
    plt.close(fig)


def depth_figure():
    paths = {
        "JevK5 v0.3": (ROOT / "runs/e1-jevk5-v03/behavior.csv", BLUE, "o", "-"),
        "Base Qwen3.5-4B": (ROOT / "runs/e1-qwen35-4b/behavior.csv", STEEL, "s", "--"),
    }
    fig = plt.figure(figsize=(8.2, 4.65), facecolor=PAPER)
    fig.add_artist(Rectangle((.045, .045), .93, .88, transform=fig.transFigure,
                             facecolor=INK, edgecolor=INK, zorder=0))
    fig.add_artist(Rectangle((.025, .065), .93, .88, transform=fig.transFigure,
                             facecolor=BLOCK, edgecolor=INK, linewidth=1.3, zorder=.1))
    ax = fig.add_axes([.105, .22, .80, .51], facecolor=BLOCK, zorder=.2)
    for label, (path, color, marker, line) in paths.items():
        with path.open(newline="") as f:
            rows = list(csv.DictReader(f))
        x = np.array([int(r["d"]) for r in rows], dtype=float)
        y = np.array([float(r["acc"]) * 100 for r in rows])
        lo = np.array([float(r["acc_lo"]) * 100 for r in rows])
        hi = np.array([float(r["acc_hi"]) * 100 for r in rows])
        ax.errorbar(x, y, yerr=[y - lo, hi - y], color=color, ecolor=color,
                    lw=2.1, ls=line, marker=marker, markersize=5.5, capsize=3.2,
                    elinewidth=1.0, markerfacecolor=color, markeredgecolor=INK,
                    markeredgewidth=.65, label=label)
    ax.axhline(50, color=INK, lw=1.0, ls=(0, (3, 3)))
    ax.text(1.05, 51.1, "CHANCE", color=INK, fontsize=7, ha="left", fontweight="bold")
    ax.set(xlim=(.8, 6.2), ylim=(40, 82), xticks=range(1, 7),
           xlabel="HOPS BETWEEN QUERIED ENTITIES", ylabel="ACCURACY (%)")
    ax.grid(axis="y", color=GRID, lw=.55, alpha=.35)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=5)
    ax.legend(frameon=False, ncol=2, loc="upper right", bbox_to_anchor=(1.01, 1.36),
              handlelength=2.0, columnspacing=1.8, prop={"family": "DejaVu Sans Mono", "size": 7.5})
    fig.text(.105, .84, "01 / BEHAVIOURAL DEPTH", color=BLUE, fontsize=8, fontweight="bold")
    fig.text(.105, .79, "Accuracy falls toward chance after two hops", color=INK, fontsize=12, fontweight="bold")
    fig.text(.105, .115, "300 BALANCED ITEMS PER DEPTH · WHISKERS = 95% BOOTSTRAP INTERVAL",
             fontsize=6.7, color=INK)
    save(fig, "depth-performance.png")


def patch_figure():
    data = json.loads((ROOT / "runs/composition-patching/summary.json").read_text())
    groups = [(16, "query_names", "LAYER 16 / QUESTION-NAME STATES", BLUE, "o", "-"),
              (20, "decision", "LAYER 20 / ANSWER POSITION", STEEL, "s", "--")]
    fig = plt.figure(figsize=(8.3, 4.15), facecolor=PAPER)
    fig.add_artist(Rectangle((.045, .045), .93, .86, transform=fig.transFigure,
                             facecolor=INK, edgecolor=INK, zorder=0))
    fig.add_artist(Rectangle((.025, .065), .93, .86, transform=fig.transFigure,
                             facecolor=BLOCK, edgecolor=INK, linewidth=1.3, zorder=.1))
    axes = [fig.add_axes([.105, .24, .36, .40], facecolor=BLOCK, zorder=.2),
            fig.add_axes([.535, .24, .36, .40], facecolor=BLOCK, zorder=.2)]
    for ax, (layer, group, title, color, marker, line) in zip(axes, groups):
        rows = sorted((r for r in data["effects"] if r["layer"] == layer and r["group"] == group),
                      key=lambda r: r["d"])
        x = np.array([r["d"] for r in rows])
        y = np.array([r["mean_signed_logit_change"] for r in rows])
        ci = np.array([r["mean_signed_change_ci95"] for r in rows]).T
        ax.fill_between(x, ci[0], ci[1], color=color, alpha=.14, linewidth=0)
        ax.plot(x, y, color=color, lw=2.1, ls=line, marker=marker, markersize=5.2,
                markerfacecolor=color, markeredgecolor=INK, markeredgewidth=.65)
        ax.axhline(0, color=INK, lw=1.0, ls=(0, (3, 3)))
        ax.set(xlim=(.8, 6.2), xticks=range(1, 7), xlabel="SOURCE DEPTH (HOPS)")
        ax.grid(axis="y", color=GRID, lw=.55, alpha=.35)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, pad=4)
        ax.set_title(title, loc="left", fontsize=7.5, pad=10, color=INK, fontweight="bold")
    axes[0].set_ylabel("ANSWER SHIFT (LOGITS)")
    fig.text(.105, .84, "02 / ACTIVATION PATCHING", color=BLUE, fontsize=8, fontweight="bold")
    fig.text(.105, .78, "Selected states move the answer toward the donor", color=INK, fontsize=11, fontweight="bold")
    fig.text(.105, .115, "200 PAIRS PER DEPTH · POSITIVE = TOWARD SOURCE · SHADED = POINTWISE 95% INTERVAL",
             fontsize=6.4, color=INK)
    save(fig, "patch-effects.png")


if __name__ == "__main__":
    base_style()
    depth_figure()
    patch_figure()
    print(OUT)
