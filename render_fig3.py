import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(_HERE, "outputs", "metrics.json")
OUT = os.path.join(_HERE, "outputs", "fig3_confusion.png")

SHORT = {
    "glioma_tumor": "glioma",
    "meningioma_tumor": "meningioma",
    "no_tumor": "no_tumor",
    "pituitary_tumor": "pituitary",
}


def main():
    d = json.load(open(SRC))
    cm = np.array(d["confusion_matrix"], dtype=float)
    names = [SHORT[c] for c in d["class_names"]]
    prop = cm / cm.sum(1, keepdims=True)

    plt.rcParams["font.size"] = 12
    fig = plt.figure(figsize=(7.44, 6.24), dpi=150)
    ax = fig.add_axes([0.208, 0.182, 0.632, 0.753])
    cax = fig.add_axes([0.862, 0.182, 0.032, 0.753])

    im = ax.imshow(prop, cmap="Blues", vmin=0, vmax=1)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, "%d\n(%.0f%%)" % (cm[i, j], prop[i, j] * 100),
                    ha="center", va="center", fontsize=11,
                    color="white" if prop[i, j] > 0.5 else "black")

    ax.set_xticks(range(4))
    ax.set_xticklabels(names, rotation=25, ha="right")
    ax.set_yticks(range(4))
    ax.set_yticklabels(names)
    ax.set_xlabel("Predicted class", labelpad=7)
    ax.set_ylabel("True class (dataset label)", labelpad=7)
    ax.set_title("Confusion matrix, n = %d test images (row-normalised %%)"
                 % int(d["n_test"]), pad=10)
    ax.tick_params(length=4, color="black")

    cb = fig.colorbar(im, cax=cax, ticks=np.arange(0, 1.01, 0.2))
    cb.ax.set_yticklabels(["%.1f" % v for v in np.arange(0, 1.01, 0.2)])
    cb.set_label("row proportion", labelpad=6)
    cb.outline.set_linewidth(0.8)

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    fig.savefig(OUT, dpi=150, facecolor="white")
    print("saved", OUT)


if __name__ == "__main__":
    main()
