import json
import os
import sys
import unicodedata

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "outputs")

if not os.path.isdir(OUT) and os.path.isfile(os.path.join(HERE, "metrics.json")):
    OUT = HERE

LINES = []
NFAIL = 0


def sec(title):
    LINES.append(("h", title))


def load(name):
    p = os.path.join(OUT, name)
    if not os.path.isfile(p):
        return None
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def fmt(v, tol):
    if v is None:
        return "-"
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, str):
        return v
    if isinstance(v, int):
        return str(v)
    if tol and tol < 1e-4:
        return f"{v:.8f}"
    if v != 0 and abs(v) < 1e-3:
        return f"{v:.2e}"
    return f"{v:.4f}"


def check(label, actual, expected, tol=0.0):
    global NFAIL
    if actual is None:
        NFAIL += 1
        LINES.append(("r", (False, label, "missing", fmt(expected, tol))))
        return
    try:
        ok = abs(float(actual) - float(expected)) <= tol
    except (TypeError, ValueError):
        ok = str(actual) == str(expected)
    if not ok:
        NFAIL += 1
    LINES.append(("r", (ok, label, fmt(actual, tol), fmt(expected, tol))))


def check_text(label, actual, needle):
    """Substring test, for rule names and other non-numeric fields."""
    global NFAIL
    ok = actual is not None and needle in str(actual)
    if not ok:
        NFAIL += 1
    LINES.append(("r", (ok, label, "ok" if ok else str(actual)[:20], "ok")))


def check_file(label, path, min_kb=5):
    """Only require the file to exist and not be almost empty."""
    global NFAIL
    if not os.path.isfile(path):
        NFAIL += 1
        LINES.append(("r", (False, label, "missing", "present")))
        return
    kb = os.path.getsize(path) / 1024
    ok = kb >= min_kb
    if not ok:
        NFAIL += 1
    LINES.append(("r", (ok, label, f"{kb:.0f} KB", "present")))


def wpad(s, width, right=False):
    """Pad by display width, wide characters count as two."""
    w = sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in s)
    pad = " " * max(0, width - w)
    return pad + s if right else s + pad


def main():
    if not os.path.isdir(OUT):
        print(f"No {OUT}. Run the pipeline first.")
        return 1

    
    d = load("duplicate_audit.json")
    b = load("brightness_audit.json")
    sec("Data and splits")
    if d:
        check("train images", d["n_train"], 2870)
        check("test images", d["n_test"], 394)
        check("train + test", d["n_train"] + d["n_test"], 3264)
        check("duplicated test images", d["n_test_duplicated"], 88)
        check("no_tumor duplicated share", d["duplicated_share_by_class"]["no_tumor"], 0.8381, 5e-5)
    else:
        check("duplicate_audit.json", None, 0)
    if b:
        check("train share at 512x512", b["training"]["share_512"], 0.8045, 5e-5)
        check("test share at 512x512", b["testing"]["share_512"], 0.0812, 5e-5)
        check("train mean brightness", b["training"]["mean_brightness"], 45.74, 0.005)
        check("test mean brightness", b["testing"]["mean_brightness"], 63.65, 0.005)
    else:
        check("brightness_audit.json", None, 0)

    
    m = load("metrics.json")
    sec("Classifier")
    if m:
        check("test accuracy", m["accuracy"], 0.7716, 5e-5)
        check("test n", m["n_test"], 394)
        check("best val accuracy", m["best_val_acc"], 0.9268, 5e-5)
        diag = [m["confusion_matrix"][i][i] for i in range(4)]
        for name, got, exp in zip(["glioma", "meningioma", "no_tumor", "pituitary"],
                                  diag, [32, 107, 105, 60]):
            check(f"confusion diag {name}", got, exp)
    else:
        check("metrics.json", None, 0)

    
    lk = load("leakage_analysis.json")
    sec("Accuracy after removing duplicates")
    if lk:
        check("all test images", lk["all"]["accuracy"], 0.7716, 5e-5)
        check("after dedup", lk["dedup"]["accuracy"], 0.7059, 5e-5)
        check("dedup n", lk["dedup"]["n"], 306)
        check("duplicates removed", lk["leaked_count"], 88)
        check("leakage gap", lk["accuracy_gap"], 0.0657, 5e-5)
    else:
        check("leakage_analysis.json", None, 0)

   
    r = load("lrp_rules.json")
    sec("LRP rules")
    if r:
        ar = r["applied_in_report"]
        check_text("Conv2d uses GammaRule 0.25", ar["Conv2d"], "GammaRule(gamma=0.25")
        check_text("Conv2d bias zeroed", ar["Conv2d"], "set_bias_to_zero=True")
        check_text("Linear uses Alpha1_Beta0", ar["Linear"], "Alpha1_Beta0_Rule")
        check_text("MaxPool2d left default", ar["MaxPool2d"], "default")
    else:
        check("lrp_rules.json", None, 0)

    
    ex = load("explain_metrics.json")
    cm = load("case_metrics.json")
    sec("Case A / B")
    if ex:
        by = {x["case_id"]: x for x in ex}
        a, bb = by.get("Case A"), by.get("Case B")
        if a:
            check("A prob", a["prob"], 0.999999, 5e-7)
            check("A logit", a["logit"], 14.0446, 5e-5)
            check("A conservation", a["conservation_ratio"], 1.0, 1e-6)
            check("A top10% IoU", a["top10pct_iou"], 0.0544, 5e-5)
        if bb:
            check("B prob", bb["prob"], 0.3759, 5e-5)
            check("B logit", bb["logit"], 0.9387, 5e-5)
            check("B conservation", bb["conservation_ratio"], 1.0, 1e-6)
            check("B top10% IoU", bb["top10pct_iou"], 0.1096, 5e-5)
    else:
        check("explain_metrics.json", None, 0)
    if cm:
        check("A IoU (case_metrics)", cm["Case A"]["iou"], 0.0544, 5e-5)
        check("B IoU (case_metrics)", cm["Case B"]["iou"], 0.1096, 5e-5)
        check("A matches per-image row", cm["Case A"]["iou_matches_json"], True)
        check("B matches per-image row", cm["Case B"]["iou_matches_json"], True)

    
    ag = load("agreement_testset.json")
    sec("Agreement over the test set (394)")
    if ag:
        s = ag["summary"]
        o = s["overall"]
        check("n", s["n_total"], 394)
        check("accuracy", s["accuracy"], 0.7716, 5e-5)
        check("IoU mean", o["iou_mean"], 0.0592, 5e-5)
        check("IoU median", o["iou_median"], 0.0551, 5e-5)
        check("shifted null IoU", o["null_iou_mean"], 0.0535, 5e-5)
        check("share above null", o["iou_above_null_frac"], 0.5482, 5e-5)
        check("Pearson mean", o["pearson_mean"], 0.0000937, 1e-6)
        check("correct n", s["correct"]["n"], 304)
        check("incorrect n", s["incorrect"]["n"], 90)
        check("correct IoU mean", s["correct"]["iou_mean"], 0.0594, 5e-5)
        check("incorrect IoU mean", s["incorrect"]["iou_mean"], 0.0587, 5e-5)

        rows = ag["rows"]
        cr = np.array([x["conservation_ratio"] for x in rows], dtype=float)
        pr = np.array([x["pearson"] for x in rows], dtype=float)
        check("conservation median", float(np.median(cr)), 1.0, 1e-7)
        check("conservation min", float(cr.min()), 0.9999796, 1e-6)
        check("conservation max", float(cr.max()), 1.0000034, 1e-6)
        check("max |Pearson|", float(np.abs(pr).max()), 0.0061, 5e-5)
    else:
        check("agreement_testset.json", None, 0)

    
    pt = load("perturbation_testset.json")
    sec("Perturbation (reference)")
    if pt:
        o = pt["summary"]["overall"]
        check("n", o["n"], 394)
        check("grey fill dLRP mean", o["delta_lrp_zero_mean"], 0.4525, 5e-5)
        check("random arm dLRP mean", o["delta_rand_zero_mean"], 0.4284, 5e-5)
        check("LRP beats random", o["lrp_beats_rand_frac_zero"], 0.5076, 5e-5)
    else:
        check("perturbation_testset.json", None, 0)

   
    sec("Figure outputs")
    figs = ["fig1_download.png", "fig2_structure.png", "fig3_confusion.png",
            "fig6_iou_ecdf.png", "case_A.png", "case_B.png"]
    for f in figs:
        check_file(f, os.path.join(OUT, f))

    
    print()
    print(f"  {'':4} {wpad('item', 26)}{wpad('actual', 16, True)}{wpad('expected', 16, True)}")
    for kind, item in LINES:
        if kind == "h":
            print(f"\n{item}")
            print("-" * 62)
            continue
        ok, label, got, exp = item
        mark = "OK  " if ok else "DIFF"
        print(f"  {mark} {wpad(label, 26)}{wpad(got, 16, True)}{wpad(exp, 16, True)}")

    total = sum(1 for k, _ in LINES if k == "r")
    print("\n" + "=" * 62)
    if NFAIL == 0:
        print(f"All passed: {total} checks.")
        return 0
    print(f"{total - NFAIL} / {total} passed, {NFAIL} mismatched (rows marked DIFF).")
    return 1


if __name__ == "__main__":
    sys.exit(main())
