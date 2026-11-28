import os
import torchvision
from torchvision import datasets

TRAIN_ROOT = "data/brain_mri/training"
TEST_ROOT = "data/brain_mri/testing"

print("TRAIN_ROOT", os.path.abspath(TRAIN_ROOT))
print("TEST_ROOT ", os.path.abspath(TEST_ROOT))

train_ds = datasets.ImageFolder(root=TRAIN_ROOT)
test_ds = datasets.ImageFolder(root=TEST_ROOT)

print(f"train {len(train_ds)}    test {len(test_ds)}")

tr = {c: 0 for c in train_ds.classes}
te = {c: 0 for c in test_ds.classes}
for _, y in train_ds.samples:
    tr[train_ds.classes[y]] += 1
for _, y in test_ds.samples:
    te[test_ds.classes[y]] += 1

for c in train_ds.classes:
    print(f"{c:<18}{tr[c]:>5} / {te[c]:>4}")

print("class_to_idx ", train_ds.class_to_idx)
print("identical:", train_ds.class_to_idx == test_ds.class_to_idx)

x, y = train_ds[0]
print("first sample", type(x).__name__, x.mode, x.size, "label", y, train_ds.classes[y])
