import argparse
import os
import random
import shutil
import time
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, f1_score
from torch.utils.data import DataLoader

from clip_data import (
    CLIP_LEN, FRAME_STRIDE, IMG_SIZE, ENH_CLIP_LIMIT,
    ClipDataset, load_split, predict_loader,
)
from models.custom_activity_net import LowLightActivityNet


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def train_model(splits_path="splits.json", epochs=20, batch_size=4, lr=1e-3,
                train_clips_per_video=4, val_clips_per_video=3, seed=42,
                best_path="models/checkpoints/custom_activity_best.pt"):
    if not os.path.exists(splits_path):
        print(f"'{splits_path}' not found. Run:  python split_data.py")
        return
    set_seed(seed)

    class_names, train_entries = load_split(splits_path, "train")
    _, val_entries = load_split(splits_path, "val")

    train_ds = ClipDataset(train_entries, class_names, train=True, clips_per_video=train_clips_per_video)
    val_ds = ClipDataset(val_entries, class_names, train=False, clips_per_video=val_clips_per_video)
    if len(train_ds) == 0 or len(val_ds) == 0:
        print("Train or validation split is empty - add videos and re-run split_data.py.")
        return

    # Class weights from ORIGINAL TRAIN VIDEO counts (inverse sqrt frequency so a 1-video class
    # does not dominate the loss).
    counts = Counter(v["label"] for v in train_ds.videos)
    num_classes = len(class_names)
    total = sum(counts.values())
    weights = [(total / (num_classes * counts[i])) ** 0.5 if counts[i] > 0 else 1.0
               for i in range(num_classes)]
    print("Train videos per class / val videos per class:")
    val_counts = Counter(v["label"] for v in val_ds.videos)
    for i, c in enumerate(class_names):
        print(f"  - {c:<15} train {counts[i]:>3} | val {val_counts[i]:>3} | loss weight {weights[i]:.2f}")
        if counts[i] < 10:
            print(f"    ^ only {counts[i]} training video(s): expect weak results for this class")

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = LowLightActivityNet(num_classes=num_classes, class_names=class_names).to(device)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    os.makedirs(os.path.dirname(best_path), exist_ok=True)
    prev_path = best_path.replace(".pt", "_prev.pt")
    if os.path.exists(best_path) and not os.path.exists(prev_path):
        shutil.copy2(best_path, prev_path)
        print(f"Backed up old checkpoint to {prev_path}")

    best_f1, best_acc = -1.0, 0.0
    present = sorted(set(v["label"] for v in val_ds.videos))
    print(f"\nTraining from scratch on {device.upper()} for {epochs} epochs "
          f"({len(train_ds)} train clips/epoch, {len(val_ds)} fixed val clips)...")

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        loss_sum, correct, seen = 0.0, 0, 0
        for clips, labels, _ in train_loader:
            clips, labels = clips.to(device), labels.to(device)
            optimizer.zero_grad()
            out = model(clips)
            loss = criterion(out, labels)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * labels.size(0)
            correct += (out.argmax(1) == labels).sum().item()
            seen += labels.size(0)
        scheduler.step()

        probs, y, _ = predict_loader(model, val_loader, device)
        pred = probs.argmax(1)
        val_acc = 100.0 * float((pred == y).mean())
        val_f1 = float(f1_score(y, pred, labels=present, average="macro", zero_division=0))

        print(f"Epoch [{epoch:02d}/{epochs:02d}] ({time.time() - t0:.0f}s) | "
              f"Loss {loss_sum / max(1, seen):.4f} | Train Acc {100.0 * correct / max(1, seen):.1f}% | "
              f"Val Acc {val_acc:.1f}% | Val macro-F1 {val_f1:.3f}")

        if val_f1 > best_f1 or (val_f1 == best_f1 and val_acc > best_acc):
            best_f1, best_acc = val_f1, val_acc
            torch.save({
                "model_state_dict": model.state_dict(),
                "class_names": class_names,
                "val_acc": val_acc,
                "val_macro_f1": val_f1,
                "epoch": epoch,
                "config": {"clip_len": CLIP_LEN, "frame_stride": FRAME_STRIDE,
                           "img_size": list(IMG_SIZE), "enh_clip_limit": ENH_CLIP_LIMIT},
                "splits": splits_path,
            }, best_path)

    print(f"\nDone. Best val macro-F1 {best_f1:.3f} (val acc {best_acc:.1f}%) saved to {best_path}")
    ckpt = torch.load(best_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    probs, y, _ = predict_loader(model, val_loader, device)
    print("\nPer-class results on the VALIDATION split (best epoch):")
    print(classification_report(y, probs.argmax(1), labels=list(range(num_classes)),
                                target_names=class_names, digits=3, zero_division=0))
    print("The TEST split is untouched. Run  python evaluate.py  once, at the end.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default="splits.json")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--clips-per-video", type=int, default=4, help="random windows per video per epoch")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="models/checkpoints/custom_activity_best.pt")
    a = ap.parse_args()
    train_model(a.splits, a.epochs, a.batch_size, a.lr, a.clips_per_video, seed=a.seed, best_path=a.out)