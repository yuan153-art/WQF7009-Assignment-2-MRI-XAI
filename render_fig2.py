import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BG = "#1e1e1e"
GREEN = "#4ec9a0"
GREY = "#d4d4d4"
DIM = "#9a9a9a"

lines = [
    (DIM,   "Terminal: dataset loading and class mapping"),
    (GREEN, "$ cd ~/xai-work/xai-series"),
    (GREEN, "$ python check_loader.py"),
    (GREY,  "TRAIN_ROOT /Users/yuan/xai-work/xai-series/data/brain_mri/training"),
    (GREY,  "TEST_ROOT  /Users/yuan/xai-work/xai-series/data/brain_mri/testing"),
    (GREY,  "train 2870    test 394"),
    (GREY,  "glioma_tumor        826 /  100"),
    (GREY,  "meningioma_tumor    822 /  115"),
    (GREY,  "no_tumor            395 /  105"),
    (GREY,  "pituitary_tumor     827 /   74"),
    (GREY,  "class_to_idx  {'glioma_tumor': 0, 'meningioma_tumor': 1,"),
    (GREY,  "               'no_tumor': 2, 'pituitary_tumor': 3}"),
    (GREY,  "identical: True"),
    (GREY,  "first sample Image RGB (512, 512) label 0 glioma_tumor"),
]

fig = plt.figure(figsize=(11.4, 5.9), dpi=150, facecolor=BG)
ax = fig.add_axes([0, 0, 1, 1])
ax.set_facecolor(BG)
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.axis("off")

top, dy = 0.955, 0.0685
for i, (color, text) in enumerate(lines):
    ax.text(0.022, top - i * dy, text, color=color, fontsize=10.5,
            family="Menlo", va="top", ha="left")

out = "outputs/fig2_structure.png"
fig.savefig(out, facecolor=BG)
print("saved", out)
