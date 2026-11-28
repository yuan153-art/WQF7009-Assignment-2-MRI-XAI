import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BG = "#1e1e1e"
GREEN = "#4ec9a0"
GREY = "#d4d4d4"
DIM = "#9a9a9a"

lines = [
    (DIM,   "Terminal: dataset download and local storage"),
    (GREEN, "$ cd ~/xai-work"),
    ("", ""),
    (GREEN, "$ git clone --depth 1 https://github.com/SartajBhuvaji/"
             "Brain-Tumor-Classification-DataSet.git"),
    (GREY,  "Cloning into 'Brain-Tumor-Classification-DataSet'..."),
    ("", ""),
    (GREEN, '$ cd Brain-Tumor-Classification-DataSet && git log -1 '
             '--format="%H %ci"'),
    (GREY,  "3ea9f4eae54c67e5bddbf6f7a73582967a5f5f79 2020-05-24 21:47:52 +0530"),
    ("", ""),
    (GREEN, "$ du -sh ."),
    (GREY,  "177M  ."),
    ("", ""),
    (GREEN, "$ ls"),
    (GREY,  "Testing  Training"),
    ("", ""),
    (GREEN, "$ ls -d ~/xai-work/Brain-Tumor-Classification-DataSet"),
    (GREY,  "/Users/yuan/xai-work/Brain-Tumor-Classification-DataSet"),
    ("", ""),
    (GREEN, "$ ls ~/xai-work/xai-series/data/brain_mri"),
    (GREY,  "testing  training"),
    ("", ""),
    (GREEN, "$ ls ~/xai-work/xai-series/data/brain_mri/training"),
    (GREY,  "glioma_tumor  meningioma_tumor  no_tumor  pituitary_tumor"),
    ("", ""),
    (GREEN, "$ ls ~/xai-work/xai-series/data/brain_mri/testing"),
    (GREY,  "glioma_tumor  meningioma_tumor  no_tumor  pituitary_tumor"),
]

fig = plt.figure(figsize=(11.4, 7.1), dpi=150, facecolor=BG)
ax = fig.add_axes([0, 0, 1, 1])
ax.set_facecolor(BG)
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.axis("off")

top, dy = 0.975, 0.0355
for i, (color, text) in enumerate(lines):
    if not text:
        continue
    ax.text(0.022, top - i * dy, text, color=color, fontsize=10.5,
            family="Menlo", va="top", ha="left")

out = "outputs/fig1_download.png"
fig.savefig(out, facecolor=BG)
print("saved", out)
