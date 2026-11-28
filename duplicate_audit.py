import hashlib
import json
import os
import re
from collections import Counter, defaultdict

TRAIN_ROOT = "data/brain_mri/training"
TEST_ROOT = "data/brain_mri/testing"
OUT = "outputs/duplicate_audit.json"


def md5_of(path, chunk=1 << 20):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def collect(root):
    """Return {md5: [relative paths, ...]} and the file count."""
    table = defaultdict(list)
    n = 0
    for cls in sorted(os.listdir(root)):
        cdir = os.path.join(root, cls)
        if not os.path.isdir(cdir):
            continue
        for name in sorted(os.listdir(cdir)):
            if not name.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            p = os.path.join(cdir, name)
            table[md5_of(p)].append(f"{cls}/{name}")
            n += 1
    return table, n


def main():
    train_h, n_train = collect(TRAIN_ROOT)
    test_h, n_test = collect(TEST_ROOT)

    shared = set(train_h) & set(test_h)
    all_h = set(train_h) | set(test_h)
    grouped = {h for h in all_h if len(train_h.get(h, [])) + len(test_h.get(h, [])) > 1}
    files_in_groups = sum(len(train_h.get(h, [])) + len(test_h.get(h, [])) for h in grouped)

    dup_test = [(h, p) for h in shared for p in test_h[h]]
    per_class = Counter(p.split("/")[0] for _, p in dup_test)
    class_total = Counter(p.split("/")[0] for h in test_h for p in test_h[h])

    # any patient-id clue in the file names
    prefixes = Counter()
    for root in (TRAIN_ROOT, TEST_ROOT):
        for cls in sorted(os.listdir(root)):
            cdir = os.path.join(root, cls)
            if not os.path.isdir(cdir):
                continue
            for name in os.listdir(cdir):
                stem = re.sub(r"\s*\(\d+\)\s*$", "", os.path.splitext(name)[0])
                prefixes[stem] += 1

    res = {
        "n_train": n_train,
        "n_test": n_test,
        "n_groups": len(grouped),
        "n_files_in_groups": files_in_groups,
        "n_groups_in_both_splits": len(shared),
        "n_test_duplicated": len(dup_test),
        "duplicated_test_by_class": dict(per_class),
        "test_total_by_class": dict(class_total),
        "duplicated_share_by_class": {
            c: round(per_class[c] / class_total[c], 4) for c in class_total
        },
        "filename_prefixes": dict(prefixes),
        "prefix_count_total": sum(prefixes.values()),
        "n_distinct_prefixes": len(prefixes),
        "example_duplicated_test_files": sorted(p for _, p in dup_test)[:5],
    }
    os.makedirs("outputs", exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
