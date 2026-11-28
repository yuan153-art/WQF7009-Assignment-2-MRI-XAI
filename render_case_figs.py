import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

_HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(_HERE, "outputs")
DATA = os.path.join(_HERE, "data", "brain_mri", "testing", "glioma_tumor")

IMG_SIZE = 224
CLIP_PCT = 99
DISPLAY_SIGMA = 3.0

FIG_W, FIG_H = 7.0, 2.32
PANEL = 1.85         
CBAR_W = 0.08        

CASES = {
    "A": {"npz": "attr_case_A.npz", "jpg": "image(69).jpg"},
    "B": {"npz": "attr_case_B.npz", "jpg": "image(44).jpg"},
}


def load_display(path):
    """Load the raw image for overlay, no normalization."""
    im = Image.open(path).convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
    return np.asarray(im, dtype=np.float32) / 255.0


def rect(x_in, y_in, w_in, h_in):
    """Convert inch coordinates to figure fractions."""
    return [x_in / FIG_W, y_in / FIG_H, w_in / FIG_W, h_in / FIG_H]


def main():
    plt.rcParams.update({"font.size": 7, "axes.titlesize": 8,
                         "axes.labelsize": 6, "xtick.labelsize": 5.5,
                         "ytick.labelsize": 5.5})

    y0 = 0.07
    xs = [0.02, 2.02, 3.92, 4.40, 6.30]

    for tag, spec in CASES.items():
        d = np.load(os.path.join(OUT, spec["npz"]))
        lrp_signed = d["lrp"].sum(0)
        cam_map = d["gradcam"].squeeze()
        img = load_display(os.path.join(DATA, spec["jpg"]))

        pos = gaussian_filter(np.clip(lrp_signed, 0, None), sigma=DISPLAY_SIGMA)
        v_lrp = max(np.percentile(pos, CLIP_PCT), 1e-9)
        v_cam = max(np.percentile(cam_map, 99.5), 1e-9)

        fig = plt.figure(figsize=(FIG_W, FIG_H))
        ax0 = fig.add_axes(rect(xs[0], y0, PANEL, PANEL))
        ax1 = fig.add_axes(rect(xs[1], y0, PANEL, PANEL))
        cax1 = fig.add_axes(rect(xs[2], y0, CBAR_W, PANEL))
        ax2 = fig.add_axes(rect(xs[3], y0, PANEL, PANEL))
        cax2 = fig.add_axes(rect(xs[4], y0, CBAR_W, PANEL))

        ax0.imshow(img)
        ax0.set_title("A  Original MRI", pad=4)
        ax0.axis("off")

        ax1.imshow(img, cmap="gray")
        im1 = ax1.imshow(np.clip(pos, 0, v_lrp), cmap="inferno",
                         vmin=0, vmax=v_lrp, alpha=0.6)
        ax1.set_title("B  LRP relevance (positive)", pad=4)
        ax1.axis("off")
        cb1 = fig.colorbar(im1, cax=cax1)
        cb1.set_label(f"relevance, clipped at p{CLIP_PCT}", fontsize=6, labelpad=1)
        cb1.ax.tick_params(labelsize=5.5, pad=1.5)

        ax2.imshow(img, cmap="gray")
        im2 = ax2.imshow(np.clip(cam_map, 0, v_cam), cmap="jet",
                         vmin=0, vmax=v_cam, alpha=0.55)
        ax2.set_title("C  Grad-CAM", pad=4)
        ax2.axis("off")
        cb2 = fig.colorbar(im2, cax=cax2)
        cb2.set_label("positive attribution", fontsize=6, labelpad=1)
        cb2.ax.tick_params(labelsize=5.5, pad=1.5)

        path = os.path.join(OUT, f"case_{tag}.png")
        fig.savefig(path, dpi=300)
        plt.close(fig)
        print(path, "v_lrp=%.6f v_cam=%.6f" % (v_lrp, v_cam))


if __name__ == "__main__":
    main()
