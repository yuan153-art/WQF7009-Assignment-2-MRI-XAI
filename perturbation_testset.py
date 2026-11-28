import os
import json
import time
import argparse
import importlib.util

import numpy as np
import torch
import torch.nn as nn
from scipy.ndimage import gaussian_filter
from torchvision import datasets
from captum.attr import LRP, LayerGradCam, LayerAttribution
from captum.attr._utils.lrp_rules import GammaRule, Alpha1_Beta0_Rule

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
K_FRAC = 0.1
N_RANDOM = 5
BLUR_SIGMA = 8.0


def load_model(device="cpu"):
    ck = torch.load(CKPT, map_location=device)
    model = _tm.CNNModel(num_classes=len(ck["class_to_idx"]))
    model.load_state_dict(ck["state_dict"])
    model.to(device).eval()
    return model, ck


def topk_mask(m, k=K_FRAC):
    thr = np.quantile(m, 1 - k)
    return m >= thr


def apply_lrp_rules(model):
    for x in model.modules():
        if isinstance(x, nn.Conv2d):
            x.rule = GammaRule(0.25, set_bias_to_zero=True)
        elif isinstance(x, nn.Linear):
            x.rule = Alpha1_Beta0_Rule(set_bias_to_zero=True)


def masked_batch(x, masks, fill):
    """Expand x (1,3,H,W) into len(masks) copies and fill each mask with fill."""
    out = x.repeat(len(masks), 1, 1, 1).clone()
    for j, m in enumerate(masks):
        mt = torch.from_numpy(m).to(out.device)
        if fill == "zero":
            out[j][:, mt] = 0.0
        else:
            out[j][:, mt] = fill[:, mt]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="only run the first N images, for timing")
    ap.add_argument("--out", default="perturbation_testset.json")
    args = ap.parse_args()

    dev = torch.device("cpu")
    model, ck = load_model(dev)
    print(f"[ckpt] epoch={ck['epoch']} val_acc={ck['val_acc']:.4f}")

    ds = datasets.ImageFolder(root=TEST_ROOT, transform=_tm.make_tf(train=False))
    n = len(ds) if args.limit <= 0 else min(args.limit, len(ds))
    print(f"[data] {len(ds)} images, processing {n}")

    lrp = LRP(model)
    gc = LayerGradCam(model, model.vgg16.features[CAM_LAYER])

    H = W = IMG_SIZE
    k_pix = int(round(K_FRAC * H * W))
    rng = np.random.default_rng(20261126)

    rows = []
    t0 = time.time()
    for i in range(n):
        x, y = ds[i]
        x_in = x.unsqueeze(0)
        with torch.no_grad():
            logit = model(x_in)
            prob = torch.softmax(logit, dim=1)[0]
        pred = int(logit.argmax(1))
        p_clean = float(prob[pred])

        apply_lrp_rules(model)
        lrp_attr = lrp.attribute(x_in, target=pred).detach().numpy()[0]
        lrp_map = lrp_attr.sum(0)

        cam = gc.attribute(x_in, target=pred, relu_attributions=True)
        cam = LayerAttribution.interpolate(cam, (IMG_SIZE, IMG_SIZE),
                                           interpolate_mode="bilinear")
        cam_map = cam.detach().numpy()[0, 0]

        m_lrp = topk_mask(np.abs(lrp_map), K_FRAC)
        m_cam = topk_mask(cam_map, K_FRAC)
        m_rnd = [rng.random((H, W)) < (k_pix / (H * W)) for _ in range(N_RANDOM)]

        xb = x.numpy()
        blur = np.stack([gaussian_filter(xb[c], sigma=BLUR_SIGMA) for c in range(3)])
        blur_t = torch.from_numpy(blur)

        res = {}
        for fill in ("zero", "blur"):
            masks = [m_lrp, m_cam] + m_rnd
            batch = masked_batch(x_in, masks, "zero" if fill == "zero" else blur_t)
            with torch.no_grad():
                p_masked = torch.softmax(model(batch), dim=1)[:, pred].numpy()
            res[f"p_lrp_{fill}"] = float(p_masked[0])
            res[f"p_cam_{fill}"] = float(p_masked[1])
            res[f"p_rand_{fill}"] = float(np.mean(p_masked[2:]))

        rows.append(dict(
            idx=i,
            file=os.path.basename(ds.samples[i][0]),
            label=CLASS_NAMES[int(y)],
            pred=CLASS_NAMES[pred],
            correct=bool(pred == int(y)),
            p_clean=p_clean,
            n_lrp=int(m_lrp.sum()),
            n_cam=int(m_cam.sum()),
            n_rand=k_pix,
            delta_lrp_zero=p_clean - res["p_lrp_zero"],
            delta_cam_zero=p_clean - res["p_cam_zero"],
            delta_rand_zero=p_clean - res["p_rand_zero"],
            delta_lrp_blur=p_clean - res["p_lrp_blur"],
            delta_cam_blur=p_clean - res["p_cam_blur"],
            delta_rand_blur=p_clean - res["p_rand_blur"],
        ))

        if (i + 1) % 10 == 0 or i == 0:
            el = time.time() - t0
            per = el / (i + 1)
            print(f"  {i+1}/{n}  {per:.2f}s/img  eta {per*(n-i-1)/60:.1f} min", flush=True)

    def agg(sub):
        if not sub:
            return None
        out = dict(n=len(sub))
        for m in ("lrp", "cam", "rand"):
            for f in ("zero", "blur"):
                v = np.array([r[f"delta_{m}_{f}"] for r in sub])
                out[f"delta_{m}_{f}_mean"] = float(v.mean())
                out[f"delta_{m}_{f}_median"] = float(np.median(v))
        for f in ("zero", "blur"):
            dl = np.array([r[f"delta_lrp_{f}"] for r in sub])
            dc = np.array([r[f"delta_cam_{f}"] for r in sub])
            dr = np.array([r[f"delta_rand_{f}"] for r in sub])
            out[f"lrp_beats_rand_frac_{f}"] = float((dl > dr).mean())
            out[f"cam_beats_rand_frac_{f}"] = float((dc > dr).mean())
            out[f"lrp_minus_cam_mean_{f}"] = float((dl - dc).mean())
        return out

    corr_rows = [r for r in rows if r["correct"]]
    wrong_rows = [r for r in rows if not r["correct"]]
    summary = dict(
        n_total=len(rows),
        accuracy=float(len(corr_rows) / len(rows)) if rows else None,
        k_frac=K_FRAC,
        k_pixels=k_pix,
        n_random=N_RANDOM,
        blur_sigma=BLUR_SIGMA,
        overall=agg(rows),
        correct=agg(corr_rows),
        incorrect=agg(wrong_rows),
        per_class={c: agg([r for r in rows if r["label"] == c]) for c in CLASS_NAMES},
    )

    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, args.out), "w") as f:
        json.dump(dict(summary=summary, rows=rows), f, indent=2, ensure_ascii=False)

    a = summary["overall"]
    print("\n" + "=" * 70)
    print(f"n={a['n']}   k={k_pix} px/image   random arm averaged over {N_RANDOM}")
    for f in ("zero", "blur"):
        print(f"  [{f}] dLRP={a[f'delta_lrp_{f}_mean']:.4f}  "
              f"dCAM={a[f'delta_cam_{f}_mean']:.4f}  "
              f"delta_rand={a[f'delta_rand_{f}_mean']:.4f}  |  "
              f"LRP>rand {a[f'lrp_beats_rand_frac_{f}']:.3f}  "
              f"CAM>rand {a[f'cam_beats_rand_frac_{f}']:.3f}")
    print("=" * 70)
    print(f"[done] {os.path.join(OUT_DIR, args.out)}")


if __name__ == "__main__":
    main()
