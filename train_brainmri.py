import os
import json
import random
import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.models as models
import torchvision.transforms as transforms
from torchvision import datasets
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

SEED = 42
TRAIN_ROOT = "data/brain_mri/training"
TEST_ROOT = "data/brain_mri/testing"
OUT_DIR = "outputs"
CKPT = os.path.join(OUT_DIR, "vgg16_brainmri_best.pth")
IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 6
LR = 1e-4
VAL_RATIO = 0.10

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def set_seed(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda:0")
    return torch.device("cpu")


class PerImageStandardize:
    """Per-image standardization."""

    def __call__(self, t):
        return (t - t.mean()) / (t.std() + 1e-6)


# True: per-image standardization (74.6%, not used)
# False: ImageNet normalization (final choice)
PER_IMAGE_STD = False


def make_tf(train: bool):
    ops = [transforms.Resize((IMG_SIZE, IMG_SIZE))]
    if train:
        ops += [transforms.RandomHorizontalFlip(),
                transforms.ColorJitter(brightness=0.35, contrast=0.35)]
    ops += [transforms.ToTensor()]
    ops += [PerImageStandardize()] if PER_IMAGE_STD else [transforms.Normalize(MEAN, STD)]
    return transforms.Compose(ops)


class CNNModel(nn.Module):
    """Same structure as the starter LRP script; dense_to_conv relies on the vgg16 submodule names."""

    def __init__(self, num_classes=4):
        super().__init__()
        self.vgg16 = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1)
        in_feats = self.vgg16.classifier[6].in_features
        self.vgg16.classifier[6] = nn.Linear(in_feats, num_classes)

    def forward(self, x):
        return self.vgg16(x)


def main():
    set_seed(SEED)
    os.makedirs(OUT_DIR, exist_ok=True)
    device = get_device()
    print(f"[device] {device}")

    # train and test differ in brightness, so jitter brightness and contrast
    tf_train = make_tf(train=True)
    tf_eval = make_tf(train=False)

    full_train = datasets.ImageFolder(root=TRAIN_ROOT, transform=tf_train)
    test_ds = datasets.ImageFolder(root=TEST_ROOT, transform=tf_eval)
    class_to_idx = full_train.class_to_idx
    print(f"[data] train={len(full_train)} test={len(test_ds)}")
    print(f"[data] class_to_idx={class_to_idx}")
    assert class_to_idx == test_ds.class_to_idx, "class mapping differs between splits"

    targets = [y for _, y in full_train.samples]
    idx_all = np.arange(len(targets))
    idx_tr, idx_va = train_test_split(
        idx_all, test_size=VAL_RATIO, stratify=targets, random_state=SEED
    )
    train_ds = torch.utils.data.Subset(full_train, idx_tr)
    val_ds = torch.utils.data.Subset(
        datasets.ImageFolder(root=TRAIN_ROOT, transform=tf_eval), idx_va
    )
    print(f"[split] train={len(train_ds)} val={len(val_ds)} test={len(test_ds)}")

    train_loader = torch.utils.data.DataLoader(
        train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=2
    )
    val_loader = torch.utils.data.DataLoader(val_ds, batch_size=BATCH_SIZE, num_workers=2)
    test_loader = torch.utils.data.DataLoader(test_ds, batch_size=BATCH_SIZE, num_workers=2)

    model = CNNModel(num_classes=len(class_to_idx)).to(device)
    for p in model.vgg16.features.parameters():
        p.requires_grad = False
    trainable = [p for p in model.parameters() if p.requires_grad]
    print(f"[model] trainable params {sum(p.numel() for p in trainable)/1e6:.1f}M")

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(trainable, lr=LR)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    def run_epoch(loader, train_mode):
        model.train(train_mode)
        total_loss = correct = n = 0
        ctx = torch.enable_grad() if train_mode else torch.no_grad()
        with ctx:
            for inputs, labels in loader:
                inputs, labels = inputs.to(device), labels.to(device)
                if train_mode:
                    optimizer.zero_grad()
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                if train_mode:
                    loss.backward()
                    optimizer.step()
                total_loss += loss.item() * labels.size(0)
                correct += (outputs.argmax(1) == labels).sum().item()
                n += labels.size(0)
        return total_loss / n, correct / n

    history = []
    best_val = 0.0
    t0 = time.time()
    for epoch in range(1, EPOCHS + 1):
        tr_loss, tr_acc = run_epoch(train_loader, True)
        va_loss, va_acc = run_epoch(val_loader, False)
        scheduler.step()
        history.append(dict(epoch=epoch, train_loss=tr_loss, train_acc=tr_acc,
                            val_loss=va_loss, val_acc=va_acc))
        print(f"[ep {epoch}/{EPOCHS}] train loss={tr_loss:.4f} acc={tr_acc:.4f} | "
              f"val loss={va_loss:.4f} acc={va_acc:.4f} | {time.time()-t0:.0f}s")
        if va_acc > best_val:
            best_val = va_acc
            torch.save({"state_dict": model.state_dict(),
                        "class_to_idx": class_to_idx,
                        "val_acc": va_acc,
                        "epoch": epoch,
                        "arch": "vgg16"}, CKPT)
            print(f"    -> saved best weights (val acc={va_acc:.4f})")

    model.load_state_dict(torch.load(CKPT, map_location=device)["state_dict"])
    model.eval()
    all_pred, all_true, all_prob = [], [], []
    with torch.no_grad():
        for inputs, labels in test_loader:
            logits = model(inputs.to(device))
            prob = torch.softmax(logits, dim=1)
            all_pred += logits.argmax(1).cpu().tolist()
            all_true += labels.tolist()
            all_prob += prob.cpu().tolist()

    names = [k for k, _ in sorted(class_to_idx.items(), key=lambda kv: kv[1])]
    acc = float(np.mean(np.array(all_pred) == np.array(all_true)))
    cm = confusion_matrix(all_true, all_pred)
    report = classification_report(all_true, all_pred, target_names=names,
                                   digits=4, output_dict=True)
    print(f"\n[test] n={len(all_true)} accuracy={acc:.4f}")
    print(classification_report(all_true, all_pred, target_names=names, digits=4))
    print("confusion matrix (rows=true, cols=pred):")
    print(cm)

    meta = dict(
        accuracy=acc, n_test=len(all_true), class_names=names,
        class_to_idx=class_to_idx, confusion_matrix=cm.tolist(),
        classification_report=report, history=history,
        best_val_acc=best_val, seed=SEED, img_size=IMG_SIZE,
        batch_size=BATCH_SIZE, epochs=EPOCHS, lr=LR, val_ratio=VAL_RATIO,
        train_counts={str(k): int(v) for k, v in
                      zip(*np.unique([targets[i] for i in idx_tr], return_counts=True))},
        torch=torch.__version__, device=str(device),
    )
    with open(os.path.join(OUT_DIR, "metrics.json"), "w") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    print(f"\n[done] metrics written to {OUT_DIR}/metrics.json")


if __name__ == "__main__":
    main()
