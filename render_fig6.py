import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(_HERE, "outputs", "agreement_testset.json")
OUT = os.path.join(_HERE, "outputs", "fig6_iou_ecdf.png")

RED = "#C0392B"
NAVY = "#2C3E50"
GRID = "#EBEBEB"
SPINE = "#333333"


def ecdf(v):
    v = np.sort(np.asarray(v, float))
    x = np.concatenate([[0.0], v])
    y = np.concatenate([[0.0], np.arange(1, len(v) + 1) / len(v)])
    return x, y


def main():
    rows = json.load(open(SRC))["rows"]
    iou = np.array([r["iou"] for r in rows])
    null = np.array([r["null_iou"] for r in rows])

    plt.rcParams["font.size"] = 14
    fig, ax = plt.subplots(figsize=(9.9, 6.3), dpi=200)
    fig.subplots_adjust(left=0.095, right=0.975, top=0.945, bottom=0.115)

    ax.grid(True, color=GRID, lw=0.5)
    ax.set_axisbelow(True)

    ax.step(*ecdf(iou), where="post", color=RED, lw=2.4,
            label="observed LRP vs Grad-CAM")
    ax.step(*ecdf(null), where="post", color=NAVY, lw=2.2, ls="--",
            label="chance baseline (one map shifted)")

    m_iou, m_null = float(iou.mean()), float(null.mean())
    ax.axvline(m_iou, color=RED, ls=":", lw=1.2)
    ax.axvline(m_null, color=NAVY, ls=":", lw=1.2)
    ax.text(m_null - 0.0015, 0.213, "mean %.3f" % m_null, color=NAVY, fontsize=13.5,
            ha="right", va="center",
            bbox=dict(fc="white", ec="none", pad=2))
    ax.text(m_iou + 0.0015, 0.080, "mean %.3f" % m_iou, color=RED, fontsize=13.5,
            ha="left", va="center",
            bbox=dict(fc="white", ec="none", pad=2))

    ax.set_xlim(0, 0.235)
    ax.set_ylim(0, 1.02)
    ax.set_xticks(np.arange(0, 0.25, 0.05))
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.set_xticklabels(["%.2f" % v for v in np.arange(0, 0.25, 0.05)])
    ax.set_yticklabels(["%.1f" % v for v in np.arange(0, 1.01, 0.2)])

    ax.set_xlabel("Jaccard overlap of top 10 percent attribution masks", fontsize=14.0)
    ax.set_ylabel("cumulative fraction of test images", fontsize=14.0)
    ax.tick_params(colors=SPINE, length=4, labelcolor="black", labelsize=13)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(SPINE)
        ax.spines[side].set_linewidth(1.2)

    ax.legend(loc="lower right", fontsize=13, frameon=True,
              facecolor="white", edgecolor="#CCCCCC", framealpha=1.0,
              borderpad=0.6, labelspacing=0.4, handlelength=2.2)

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    fig.savefig(OUT, dpi=200, facecolor="white")
    print("saved", OUT)


if __name__ == "__main__":
    main()
