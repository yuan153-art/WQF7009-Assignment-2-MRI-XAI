import copy
import json
import os

import numpy as np
import torch
from captum.attr import LayerGradCam
from captum.attr._utils.attribution import LayerAttribution
from PIL import Image

import train_brainmri as tm

_HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(_HERE, "outputs", "cam_target_check.json")
CAM_LAYER = 29
IMG_SIZE = 224


def topk_mask(m, k=0.1):
    return m >= np.quantile(m, 1 - k)


def iou(a, b):
    return float(np.logical_and(a, b).sum() / np.logical_or(a, b).sum())


def pearson(a, b):
    a = a.ravel() - a.mean()
    b = b.ravel() - b.mean()
    return float((a * b).sum() / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def main():
    ck = torch.load(tm.CKPT, map_location="cpu")
    model = tm.CNNModel(num_classes=len(ck["class_to_idx"]))
    model.load_state_dict(ck["state_dict"])
    model.eval()

    from torchvision import datasets

    ds = datasets.ImageFolder(root=tm.TEST_ROOT, transform=tm.make_tf(train=False))
    names = ds.classes

    # Case A: testing/glioma_tumor/image(69).jpg
    idx = [i for i, (p, y) in enumerate(ds.samples) if p.endswith("glioma_tumor/image(69).jpg")][0]
    x, y = ds[idx]
    x_in = x.unsqueeze(0)

    with torch.no_grad():
        logit = model(x_in)
    pred = int(logit.argmax(1))
    prob = float(torch.softmax(logit, 1)[0, pred])

    m = copy.deepcopy(model)
    gc = LayerGradCam(m, m.vgg16.features[CAM_LAYER])

    maps = {}
    for c in range(len(names)):
        a = gc.attribute(x_in, target=c, relu_attributions=True)
        a = LayerAttribution.interpolate(a, (IMG_SIZE, IMG_SIZE), interpolate_mode="bilinear")
        maps[names[c]] = a.detach().cpu().numpy()[0, 0]

    ref = maps[names[pred]]
    rows = {}
    for c, name in enumerate(names):
        if c == pred:
            continue
        rows[name] = {
            "pearson_with_pred_map": round(pearson(ref, maps[name]), 4),
            "top10pct_iou_with_pred_map": round(iou(topk_mask(ref), topk_mask(maps[name])), 4),
        }

    report = {
        "case": "Case A",
        "file": "glioma_tumor/image(69).jpg",
        "label": names[y],
        "pred": names[pred],
        "prob": round(prob, 6),
        "target_layer": f"features[{CAM_LAYER}]",
        "map_shape": list(ref.shape),
        "pred_map_peak_xy": [int(np.unravel_index(ref.argmax(), ref.shape)[1]),
                             int(np.unravel_index(ref.argmax(), ref.shape)[0])],
        "other_targets_vs_pred_map": rows,
        "note": "Same image, different target class. If the map barely changes, "
                "the attribution does not depend on the target.",
    }
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
