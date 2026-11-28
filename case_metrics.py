import json
import os

import numpy as np
from scipy.ndimage import gaussian_filter

_HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(_HERE, "outputs", "case_metrics.json")
AGR = os.path.join(_HERE, "outputs", "agreement_testset.json")

CASES = {
    "Case A": {"npz": "attr_case_A.npz", "file": "image(69).jpg",
               "label": "glioma_tumor", "pred": "glioma_tumor"},
    "Case B": {"npz": "attr_case_B.npz", "file": "image(44).jpg",
               "label": "glioma_tumor", "pred": "pituitary_tumor"},
}


def topk_mask(m, k=0.1):
    return m >= np.quantile(m, 1 - k)


def centroid(mask):
    y, x = np.where(mask)
    return [round(float(y.mean()), 1), round(float(x.mean()), 1)]


def weighted_centroid(w):
    w = np.clip(w, 0, None)
    y, x = np.indices(w.shape)
    s = w.sum()
    return [round(float((y * w).sum() / s), 1),
            round(float((x * w).sum() / s), 1)]


def quarters(a, mask):
    """Share of mass in four horizontal bands and in the two halves."""
    H, W = a.shape
    v = a.astype(np.float64) if mask else np.clip(a, 0, None).astype(np.float64)
    tot = float(v.sum())
    q = [round(float(v[int(H * i / 4):int(H * (i + 1) / 4)].sum() / tot), 4)
         for i in range(4)]
    lr = [round(float(v[:, :W // 2].sum() / tot), 4),
          round(float(v[:, W // 2:].sum() / tot), 4)]
    return q, lr


def main():
    rows = json.load(open(AGR, encoding="utf-8"))["rows"]

    iou_all = np.array([r["iou"] for r in rows], dtype=float)
    null_all = np.array([r["null_iou"] for r in rows], dtype=float)
    exc_all = iou_all - null_all
    pear_all = np.array([r["pearson"] for r in rows], dtype=float)

    dist = {
        "n": int(len(iou_all)),
        "iou_percentiles": {f"p{q}": round(float(np.percentile(iou_all, q)), 4)
                            for q in (5, 25, 50, 75, 90, 95, 99)},
        "iou_min": round(float(iou_all.min()), 4),
        "iou_max": round(float(iou_all.max()), 4),
        "iou_mean": round(float(iou_all.mean()), 4),
        "null_percentiles": {f"p{q}": round(float(np.percentile(null_all, q)), 4)
                             for q in (5, 50, 95)},
        "excess_mean": round(float(exc_all.mean()), 4),
        "excess_share_positive": round(float((exc_all > 0).mean()), 4),
        "n_iou_ge_0110": int((iou_all >= 0.11).sum()),
    }

    out = {"testset_distribution": dist}

    for name, spec in CASES.items():
        d = np.load(os.path.join(_HERE, "outputs", spec["npz"]))
        lrp = d["lrp"].sum(0)
        cam = d["gradcam"].squeeze()

        a = topk_mask(np.abs(lrp))
        b = topk_mask(cam)
        inter = int(np.logical_and(a, b).sum())
        union = int(np.logical_or(a, b).sum())
        iou = inter / union

        # match the per-image record in the JSON
        row = [r for r in rows if r["file"] == spec["file"]
               and r["label"] == spec["label"] and r["pred"] == spec["pred"]][0]

        # bbox of the top 0.5%, and the hot core cam >= 0.8 * max
        hot = cam >= np.quantile(cam, 0.995)
        hy, hx = np.where(hot)
        core = cam >= 0.8 * cam.max()
        cy, cx = np.where(core)
        ay, ax = np.unravel_index(cam.argmax(), cam.shape)
        ly, lx = np.unravel_index(np.abs(lrp).argmax(), lrp.shape)

        lrp_q, lrp_lr = quarters(lrp, mask=False)
        cam_q, cam_lr = quarters(cam, mask=False)
        lrp_mq, lrp_mlr = quarters(a, mask=True)
        cam_mq, cam_mlr = quarters(b, mask=True)

        ca = centroid(a)
        cb = centroid(b)

        out[name] = {
            "file": spec["file"],
            "label": spec["label"],
            "pred": spec["pred"],
            "mask_size_lrp": int(a.sum()),
            "mask_size_cam": int(b.sum()),
            "intersection": inter,
            "union": union,
            "iou": round(float(iou), 5),
            "iou_in_agreement_json": row["iou"],
            "iou_matches_json": bool(abs(iou - row["iou"]) < 5e-5),
            "overlap_coefficient": round(inter / min(a.sum(), b.sum()), 4),
            "null_iou": row["null_iou"],
            "pearson": row["pearson"],
            "centroid_lrp_row_col": ca,
            "centroid_cam_row_col": cb,
            "centroid_distance_px": round(float(np.hypot(ca[0] - cb[0], ca[1] - cb[1])), 1),
            "centroid_lrp_weighted_row_col": weighted_centroid(lrp),
            "centroid_cam_weighted_row_col": weighted_centroid(cam),
            "argmax_lrp_row_col": [int(ly), int(lx)],
            "argmax_lrp_value": round(float(lrp[ly, lx]), 4),
            "argmax_cam_row_col": [int(ay), int(ax)],
            "argmax_cam_value": round(float(cam[ay, ax]), 5),
            # colorbar ceiling, same rule as plot_case
            "display_ceiling_lrp_p99_smoothed": round(float(np.percentile(
                gaussian_filter(np.clip(lrp, 0, None), sigma=3.0), 99)), 6),
            "display_ceiling_cam_p995": round(float(np.percentile(cam, 99.5)), 6),
            "cam_core_080": {
                "n_pixels": int(core.sum()),
                "rows": [int(cy.min()), int(cy.max())],
                "cols": [int(cx.min()), int(cx.max())],
                "centroid_row_col": [round(float(cy.mean()), 1),
                                     round(float(cx.mean()), 1)],
            },
            # bbox of the top 0.5%
            "cam_hot_p995_bbox": {
                "n_pixels": int(hot.sum()),
                "rows": [int(hy.min()), int(hy.max())],
                "cols": [int(hx.min()), int(hx.max())],
            },
            # max value in each half
            "cam_half_max": {
                "left": {"value": round(float(cam[:, :cam.shape[1] // 2].max()), 5),
                         "row_col": [int(np.unravel_index(
                             cam[:, :cam.shape[1] // 2].argmax(),
                             cam[:, :cam.shape[1] // 2].shape)[0]),
                             int(np.unravel_index(
                                 cam[:, :cam.shape[1] // 2].argmax(),
                                 cam[:, :cam.shape[1] // 2].shape)[1])]},
                "right": {"value": round(float(cam[:, cam.shape[1] // 2:].max()), 5),
                          "row_col": [int(np.unravel_index(
                              cam[:, cam.shape[1] // 2:].argmax(),
                              cam[:, cam.shape[1] // 2:].shape)[0]),
                              int(np.unravel_index(
                                  cam[:, cam.shape[1] // 2:].argmax(),
                                  cam[:, cam.shape[1] // 2:].shape)[1])
                              + cam.shape[1] // 2]},
            },
            "lrp_positive_mass_by_quarter": lrp_q,
            "lrp_positive_mass_left_right": lrp_lr,
            "cam_mass_by_quarter": cam_q,
            "cam_mass_left_right": cam_lr,
            "lrp_mask_by_quarter": lrp_mq,
            "lrp_mask_left_right": lrp_mlr,
            "cam_mask_by_quarter": cam_mq,
            "cam_mask_left_right": cam_mlr,
            # where this image sits in the test-set distribution
            "iou_percentile_rank": round(float(100 * (iou_all < iou).mean()), 1),
            "null_percentile_rank": round(float(100 * (null_all < row["null_iou"]).mean()), 1),
            "excess_over_null": round(float(iou - row["null_iou"]), 4),
            "excess_percentile_rank": round(
                float(100 * (exc_all < (iou - row["null_iou"])).mean()), 1),
            "pearson_percentile_rank": round(float(100 * (pear_all < row["pearson"]).mean()), 1),
        }

    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
