import os
import json
import hashlib
import numpy as np
import torch
import torchvision.transforms as transforms
from torchvision import datasets
from sklearn.metrics import classification_report
import importlib.util

_spec = importlib.util.spec_from_file_location(
    "trainmod", os.path.join(os.path.dirname(os.path.abspath(__file__)), "train_brainmri.py")
)
_tm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_tm)

TRAIN_ROOT, TEST_ROOT, OUT_DIR, IMG_SIZE = _tm.TRAIN_ROOT, _tm.TEST_ROOT, _tm.OUT_DIR, _tm.IMG_SIZE


def md5_of(p):
    return hashlib.md5(open(p, "rb").read()).hexdigest()


def build_hashes(root):
    out = {}
    for cls in sorted(os.listdir(root)):
        d = os.path.join(root, cls)
        if not os.path.isdir(d):
            continue
        for f in os.listdir(d):
            p = os.path.join(d, f)
            if os.path.isfile(p):
                out.setdefault(md5_of(p), []).append(p)
    return out


def main():
    device = _tm.get_device()
    ck = torch.load(_tm.CKPT, map_location=device)
    model = _tm.CNNModel(num_classes=len(ck["class_to_idx"]))
    model.load_state_dict(ck["state_dict"])
    model.to(device).eval()

    train_h = build_hashes(TRAIN_ROOT)
    test_h = build_hashes(TEST_ROOT)
    leaked = {h for h in test_h if h in train_h}
    print(f"[hash] unique train {len(train_h)}  unique test {len(test_h)}")
    print(f"[hash] test images also in train: {sum(len(test_h[h]) for h in leaked)}")

    tf = _tm.make_tf(train=False)
    ds = datasets.ImageFolder(root=TEST_ROOT, transform=tf)
    names = [k for k, _ in sorted(ds.class_to_idx.items(), key=lambda kv: kv[1])]

    loader = torch.utils.data.DataLoader(ds, batch_size=32, shuffle=False)
    preds = []
    with torch.no_grad():
        for xb, _ in loader:
            preds += model(xb.to(device)).argmax(1).cpu().tolist()
    preds = np.array(preds)
    labels = np.array([y for _, y in ds.samples])

    clean_mask = np.array([md5_of(p) not in leaked for p, _ in ds.samples])
    res = {}
    for tag, mask in (("all", np.ones(len(labels), bool)), ("dedup", clean_mask)):
        acc = float((preds[mask] == labels[mask]).mean())
        res[tag] = dict(n=int(mask.sum()), accuracy=acc,
                        report=classification_report(labels[mask], preds[mask],
                                                     target_names=names, digits=4,
                                                     output_dict=True, zero_division=0))
        print(f"[{tag}] n={mask.sum()}  acc={acc:.4f}")

    res["leaked_count"] = int(sum(len(test_h[h]) for h in leaked))
    res["accuracy_gap"] = res["all"]["accuracy"] - res["dedup"]["accuracy"]
    print(f"[gap] accuracy overestimated by leakage: {res['accuracy_gap']*100:.2f} pp")
    with open(os.path.join(OUT_DIR, "leakage_analysis.json"), "w") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    print(f"[done] wrote {OUT_DIR}/leakage_analysis.json")


if __name__ == "__main__":
    main()
