import os
import json
import copy
import argparse
import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from scipy.ndimage import gaussian_filter
from torchvision import datasets
from captum.attr import LayerGradCam, LayerAttribution

import importlib.util

_HERE = os.path.dirname(os.path.abspath(__file__))


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_tm = _load("trainmod", os.path.join(_HERE, "train_brainmri.py"))
_lrp = _load("lrpmod", os.path.join(_HERE, "lrp_custom.py"))

IMG_SIZE = _tm.IMG_SIZE
OUT_DIR = _tm.OUT_DIR
CKPT = _tm.CKPT
TEST_ROOT = _tm.TEST_ROOT
CLASS_NAMES = ["glioma_tumor", "meningioma_tumor", "no_tumor", "pituitary_tumor"]

LRP_RULE = "eps"        # eps | eps0 | starter
CAM_LAYER = 29          # ReLU output of the last conv layer (post-ReLU)
DISPLAY_SIGMA = 3.0     # smoothing for display only
CLIP_PCT = 99           # clipping percentile for display only


def load_model(device="cpu"):
    ck = torch.load(CKPT, map_location=device)
    model = _tm.CNNModel(num_classes=len(ck["class_to_idx"]))
    model.load_state_dict(ck["state_dict"])
    model.to(device).eval()
    return model, ck


def apply_lrp_rules(model):
    """Attach LRP-gamma rules to the layers."""
    from captum.attr._utils.lrp_rules import GammaRule, Alpha1_Beta0_Rule
    for x in model.modules():
        if isinstance(x, nn.Conv2d):
            x.rule = GammaRule(0.25, set_bias_to_zero=True)
        elif isinstance(x, nn.Linear):
            x.rule = Alpha1_Beta0_Rule(set_bias_to_zero=True)


def run_lrp(model, x, target):
    """Return signed relevance, shape [3, 224, 224]."""
    from captum.attr import LRP
    m = copy.deepcopy(model).cpu().eval()
    apply_lrp_rules(m)
    attr = LRP(m).attribute(x.cpu(), target=target)
    return attr.detach().cpu().numpy()[0]


def run_gradcam(model, x, target):
    m = copy.deepcopy(model).cpu().eval()
    gc = LayerGradCam(m, m.vgg16.features[CAM_LAYER])
    attr = gc.attribute(x.cpu(), target=target, relu_attributions=True)
    attr = LayerAttribution.interpolate(attr, (IMG_SIZE, IMG_SIZE), interpolate_mode="bilinear")
    return attr.detach().cpu().numpy()[0, 0]


def load_display(path):
    """Load the raw image for overlay, no normalization."""
    im = Image.open(path).convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
    return np.asarray(im, dtype=np.float32) / 255.0


def plot_case(img, lrp_signed, cam_map, meta, path):
    """Three panels: original | LRP | Grad-CAM."""
    pos = np.clip(lrp_signed, 0, None)
    pos = gaussian_filter(pos, sigma=DISPLAY_SIGMA)
    v_lrp = max(np.percentile(pos, CLIP_PCT), 1e-9)
    v_cam = max(np.percentile(cam_map, 99.5), 1e-9)

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.9))

    axes[0].imshow(img)
    axes[0].set_title("A  Original MRI", fontsize=11)
    axes[0].axis("off")

    axes[1].imshow(img, cmap="gray")
    im1 = axes[1].imshow(np.clip(pos, 0, v_lrp), cmap="inferno",
                         vmin=0, vmax=v_lrp, alpha=0.6)
    axes[1].set_title("B  LRP relevance (positive)", fontsize=11)
    axes[1].axis("off")
    cb1 = fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.02)
    cb1.set_label(f"relevance, clipped at p{CLIP_PCT}", fontsize=8)
    cb1.ax.tick_params(labelsize=8)

    axes[2].imshow(img, cmap="gray")
    im2 = axes[2].imshow(np.clip(cam_map, 0, v_cam), cmap="jet",
                         vmin=0, vmax=v_cam, alpha=0.55)
    axes[2].set_title("C  Grad-CAM", fontsize=11)
    axes[2].axis("off")
    cb2 = fig.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.02)
    cb2.set_label("positive attribution", fontsize=8)
    cb2.ax.tick_params(labelsize=8)

    fig.suptitle(
        f"{meta['case_id']}   |   {meta['file']}\n"
        f"label: {meta['label']}    prediction: {meta['pred']}    "
        f"p(pred) = {meta['prob']:.3f}    target: {meta['target']} (idx {meta['target_idx']})",
        fontsize=10,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    fig.savefig(path, dpi=170)
    plt.close(fig)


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
    return dict(top10pct_iou=float(inter / union), pearson=corr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu", help="LRP is more stable on cpu")
    args = ap.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    model, ck = load_model(args.device)
    print(f"[ckpt] epoch={ck['epoch']} val_acc={ck['val_acc']:.4f}")

    tf = _tm.make_tf(train=False)
    ds = datasets.ImageFolder(root=TEST_ROOT, transform=tf)
    loader = torch.utils.data.DataLoader(ds, batch_size=32, shuffle=False)

    preds, probs = [], []
    with torch.no_grad():
        for xb, _ in loader:
            logit = model(xb.to(args.device))
            p = torch.softmax(logit, dim=1)
            preds += logit.argmax(1).cpu().tolist()
            probs += p.cpu().tolist()
    labels = [y for _, y in ds.samples]
    preds = np.array(preds)
    conf = np.array([probs[i][preds[i]] for i in range(len(preds))])
    correct = preds == np.array(labels)

    idx_a = int(np.where(correct)[0][np.argmax(conf[correct])])
    if (~correct).any():
        idx_b = int(np.where(~correct)[0][np.argmin(conf[~correct])])
        b_reason = "misclassified case"
    else:
        idx_b = int(np.where(correct)[0][np.argmin(conf[correct])])
        b_reason = "lowest-confidence correct case"

    results = []
    for tag, idx, reason in (("A", idx_a, "correct, high confidence"), ("B", idx_b, b_reason)):
        x, y = ds[idx]
        x_in = x.unsqueeze(0).to(args.device)
        with torch.no_grad():
            logit = model(x_in)
            p = torch.softmax(logit, dim=1)[0]
        pred = int(logit.argmax(1))
        target = pred

        print(f"\n[Case {tag}] idx={idx} file={ds.samples[idx][0]}")
        print(f"  label={CLASS_NAMES[y]}  pred={CLASS_NAMES[pred]}  p={p[pred].item():.4f}")

        lrp_attr = run_lrp(model, x_in, target)
        cam_attr = run_gradcam(model, x_in, target)
        lrp_map = lrp_attr.sum(0)

        lrp_sum = float(lrp_attr.sum())
        logit_t = float(logit[0, target])
        cons = lrp_sum / logit_t if logit_t != 0 else float("nan")
        agr = agreement(lrp_map, cam_attr)

        meta = dict(
            case_id=f"Case {tag}", file=os.path.basename(ds.samples[idx][0]),
            label=CLASS_NAMES[y], pred=CLASS_NAMES[pred],
            prob=float(p[pred]), target=CLASS_NAMES[target], target_idx=target,
            logit=logit_t, lrp_sum=lrp_sum, conservation_ratio=cons,
            reason=reason, **agr,
        )
        plot_case(load_display(ds.samples[idx][0]), lrp_map, cam_attr, meta,
                  os.path.join(OUT_DIR, f"case_{tag}.png"))
        np.savez(os.path.join(OUT_DIR, f"attr_case_{tag}.npz"),
                 lrp=lrp_attr, gradcam=cam_attr, image=x.numpy())
        print(f"  LRP sum={lrp_sum:.4f}  logit={logit_t:.4f}  conservation={cons:.3f}")
        print(f"  top10% IoU={agr['top10pct_iou']:.3f}  Pearson r={agr['pearson']:.3f}")
        results.append(meta)

    with open(os.path.join(OUT_DIR, "explain_metrics.json"), "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\n[done] figures and metrics written to {OUT_DIR}/")


if __name__ == "__main__":
    main()
