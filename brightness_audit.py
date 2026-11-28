import json
import os
from collections import Counter

import numpy as np
from PIL import Image

TRAIN_ROOT = "data/brain_mri/training"
TEST_ROOT = "data/brain_mri/testing"
OUT = "outputs/brightness_audit.json"


def scan(root):
    means, sizes, per_class = [], Counter(), {}
    for cls in sorted(os.listdir(root)):
        cdir = os.path.join(root, cls)
        if not os.path.isdir(cdir):
            continue
        cls_means = []
        for name in sorted(os.listdir(cdir)):
            if not name.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            with Image.open(os.path.join(cdir, name)) as im:
                g = np.asarray(im.convert("L"), dtype=np.float32)
            m = float(g.mean())
            means.append(m)
            cls_means.append(m)
            sizes[g.shape] += 1
        per_class[cls] = {
            "n": len(cls_means),
            "mean": round(float(np.mean(cls_means)), 2),
        }
    return {
        "n": len(means),
        "mean_brightness": round(float(np.mean(means)), 2),
        "median_brightness": round(float(np.median(means)), 2),
        "min_brightness": round(float(np.min(means)), 2),
        "max_brightness": round(float(np.max(means)), 2),
        "per_class": per_class,
        "resolution_top": {f"{h}x{w}": c for (h, w), c in sizes.most_common(8)},
        "n_distinct_resolutions": len(sizes),
        "share_512": round(
            sum(c for (h, w), c in sizes.items() if h == 512 and w == 512)
            / max(1, len(means)),
            4,
        ),
    }


def main():
    res = {"training": scan(TRAIN_ROOT), "testing": scan(TEST_ROOT)}
    os.makedirs("outputs", exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
