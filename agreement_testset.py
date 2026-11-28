import os
import json
import time
import argparse
import numpy as np
import torch
import torch.nn as nn
from torchvision import datasets
from captum.attr import LRP, LayerGradCam, LayerAttribution
from captum.attr._utils.lrp_rules import GammaRule, Alpha1_Beta0_Rule

import importlib.util

_HERE = os.path.dirname(os.path.abspath(__file__))


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_tm = _load("trainmod", os.path.join(_HERE, "train_brainmri.py"))

IMG_SIZE = _tm.IMG_SIZE
OUT_DIR = _tm.OUT_DIR
CKPT = _tm.CKPT
TEST_ROOT = _tm.TEST_ROOT
CLASS_NAMES = ["glioma_tumor", "meningioma_tumor", "no_tumor", "pituitary_tumor"]
CAM_LAYER = 29


def load_model(device="cpu"):
    ck = torch.load(CKPT, map_location=device)
    model = _tm.CNNModel(num_classes=len(ck["class_to_idx"]))
    model.load_state_dict(ck["state_dict"])
    model.to(device).eval()
    return model, ck


def topk_mask(m, k=0.1):
    thr = np.quantile(m, 1 - k)
    return m >= thr


def agreement(lrp_map, cam_map, k=0.1):
    a = topk_mask(np.abs(lrp_map), k).ravel()
    b = topk_mask(cam_map, k).ravel()
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    l = lrp_map.ravel() - lrp_map.mean()
    c = cam_map.ravel() - cam_map.mean()
    corr = float((l * c).sum() / (np.linalg.norm(l) * np.linalg.norm(c) + 1e-12))
    return float(inter / union), corr


def null_agreement(lrp_map, cam_map, k=0.1, shifts=5):
    """Circularly shift the Grad-CAM map to build a chance baseline."""
    h, w = cam_map.shape
    ious, rs = [], []
    for s in range(1, shifts + 1):
        sh = np.roll(cam_map, shift=(s * 37) % h, axis=0)
        sh = np.roll(sh, shift=(s * 53) % w, axis=1)
        iou, r = agreement(lrp_map, sh, k)
        ious.append(iou)
        rs.append(r)
    return float(np.mean(ious)), float(np.mean(rs))


def apply_lrp_rules(model):
    """Attach LRP-gamma rules. attribute() strips them, so re-attach each time."""
    for x in model.modules():
        if isinstance(x, nn.Conv2d):
            x.rule = GammaRule(0.25, set_bias_to_zero=True)
        elif isinstance(x, nn.Linear):
            x.rule = Alpha1_Beta0_Rule(set_bias_to_zero=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="only run the first N images, for timing")
    ap.add_argument("--out", default="agreement_testset.json")
    ap.add_argument("--null", action="store_true", help="also compute the shifted null baseline")
    args = ap.parse_args()

    dev = torch.device("cpu")
    model, ck = load_model(dev)
    print(f"[ckpt] epoch={ck['epoch']} val_acc={ck['val_acc']:.4f}")

    ds = datasets.ImageFolder(root=TEST_ROOT, transform=_tm.make_tf(train=False))
    n = len(ds) if args.limit <= 0 else min(args.limit, len(ds))
    print(f"[data] {len(ds)} images, processing {n}")

    lrp = LRP(model)
    gc = LayerGradCam(model, model.vgg16.features[CAM_LAYER])

    rows = []
    t0 = time.time()
    for i in range(n):
        x, y = ds[i]
        x_in = x.unsqueeze(0)
        with torch.no_grad():
            logit = model(x_in)
            prob = torch.softmax(logit, dim=1)[0]
        pred = int(logit.argmax(1))
        target = pred

        apply_lrp_rules(model)
        lrp_attr = lrp.attribute(x_in, target=target).detach().numpy()[0]
        lrp_map = lrp_attr.sum(0)

        cam = gc.attribute(x_in, target=target, relu_attributions=True)
        cam = LayerAttribution.interpolate(cam, (IMG_SIZE, IMG_SIZE),
                                           interpolate_mode="bilinear")
        cam_map = cam.detach().numpy()[0, 0]

        iou, r = agreement(lrp_map, cam_map)
        lrp_sum = float(lrp_attr.sum())
        logit_t = float(logit[0, target])
        n_iou, n_r = (None, None)
        if args.null:
            n_iou, n_r = null_agreement(lrp_map, cam_map)
        rows.append(dict(
            idx=i,
            file=os.path.basename(ds.samples[i][0]),
            label=CLASS_NAMES[int(y)],
            pred=CLASS_NAMES[pred],
            prob=float(prob[pred]),
            correct=bool(pred == int(y)),
            iou=iou,
            pearson=r,
            null_iou=n_iou,
            null_pearson=n_r,
            conservation_ratio=(lrp_sum / logit_t) if logit_t != 0 else None,
        ))

        if (i + 1) % 20 == 0 or i == 0:
            el = time.time() - t0
            per = el / (i + 1)
            print(f"  {i+1}/{n}  {per:.2f}s/img  eta {per*(n-i-1)/60:.1f} min", flush=True)

    def agg(sub):
        if not sub:
            return None
        iou = np.array([r["iou"] for r in sub])
        pr = np.array([r["pearson"] for r in sub])
        out = dict(
            n=len(sub),
            iou_mean=float(iou.mean()), iou_median=float(np.median(iou)),
            iou_q1=float(np.percentile(iou, 25)), iou_q3=float(np.percentile(iou, 75)),
            pearson_mean=float(pr.mean()), pearson_median=float(np.median(pr)),
            pearson_q1=float(np.percentile(pr, 25)), pearson_q3=float(np.percentile(pr, 75)),
        )
        if args.null:
            ni = np.array([r["null_iou"] for r in sub])
            nr = np.array([r["null_pearson"] for r in sub])
            out.update(
                null_iou_mean=float(ni.mean()),
                null_pearson_mean=float(nr.mean()),
                iou_above_null_frac=float((iou > ni).mean()),
            )
        return out

    corr_rows = [r for r in rows if r["correct"]]
    wrong_rows = [r for r in rows if not r["correct"]]
    summary = dict(
        n_total=len(rows),
        accuracy=float(len(corr_rows) / len(rows)) if rows else None,
        overall=agg(rows),
        correct=agg(corr_rows),
        incorrect=agg(wrong_rows),
        per_class={c: agg([r for r in rows if r["label"] == c]) for c in CLASS_NAMES},
    )

    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, args.out), "w") as f:
        json.dump(dict(summary=summary, rows=rows), f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 62)
    print(f"n_total {summary['n_total']}   accuracy {summary['accuracy']:.4f}")
    for k in ("overall", "correct", "incorrect"):
        a = summary[k]
        if a is None:
            print(f"  {k:10s} no samples")
            continue
        line = (f"  {k:10s} n={a['n']:3d}  "
                f"IoU mean={a['iou_mean']:.3f} median={a['iou_median']:.3f}  "
                f"r mean={a['pearson_mean']:.3f} median={a['pearson_median']:.3f}")
        if args.null:
            line += (f"  |  null IoU={a['null_iou_mean']:.3f} "
                     f"null r={a['null_pearson_mean']:.3f} "
                     f"above null={a['iou_above_null_frac']:.2f}")
        print(line)
    print("=" * 62)
    print(f"[done] {os.path.join(OUT_DIR, args.out)}")


if __name__ == "__main__":
    main()
