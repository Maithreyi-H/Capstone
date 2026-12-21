import argparse
import json
import os

import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader

from clip_data import ClipDataset, load_split, predict_loader
from models.custom_activity_net import LowLightActivityNet

# (name, gamma used to darken the footage, apply Denoise+LAB-CLAHE?)
MODES = [
    ("A. DARK footage, NO enhancement", 2.2, False),
    ("B. DARK footage + Denoise/LAB-CLAHE", 2.2, True),
    ("C. ORIGINAL footage + Denoise/LAB-CLAHE", None, True),
]


def to_video_level(probs, labels, vids):
    ids = np.unique(vids)
    vp = np.stack([probs[vids == v].mean(axis=0) for v in ids])
    vl = np.array([labels[vids == v][0] for v in ids])
    return vp, vl


def report(title, y_true, y_pred, class_names, verbose=True):
    labels = list(range(len(class_names)))
    present = sorted(set(y_true.tolist()))
    res = {
        "n": int(len(y_true)),
        "accuracy": float((y_true == y_pred).mean()),
        "macro_f1": float(f1_score(y_true, y_pred, labels=present, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, labels=present, average="weighted", zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }
    if verbose:
        print(f"\n--- {title} (n={res['n']}) ---")
        print(classification_report(y_true, y_pred, labels=labels, target_names=class_names,
                                    digits=3, zero_division=0))
        print("Confusion matrix (rows = true, cols = predicted):")
        print(np.array(res["confusion_matrix"]))
    return res


def run_evaluation(splits_path="splits.json", checkpoint_path="models/checkpoints/custom_activity_best.pt",
                   split="test", windows=5):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(checkpoint_path, map_location=device)
    class_names = ckpt["class_names"]
    cfg = ckpt.get("config", {})
    model = LowLightActivityNet(num_classes=len(class_names), class_names=class_names).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    split_classes, entries = load_split(splits_path, split)
    if split_classes != class_names:
        print(f"[warn] class order in splits.json {split_classes} != checkpoint {class_names}; "
              f"labels are mapped by NAME using the checkpoint order.")

    print(f"Evaluating '{split}' split: {len(entries)} videos, {windows} fixed windows each.")
    per_class = {c: sum(1 for e in entries if e["class"] == c) for c in class_names}
    print("Videos per class:", per_class)
    if any(n < 5 for n in per_class.values()):
        print("[caution] some classes have < 5 videos in this split: treat their numbers as indicative only.")

    summary = {}
    for name, gamma, enhance in MODES:
        ds = ClipDataset(entries, class_names, train=False, clips_per_video=windows,
                         clip_len=cfg.get("clip_len", 16), stride=cfg.get("frame_stride", 2),
                         gamma=gamma, enhance=enhance)
        loader = DataLoader(ds, batch_size=4, shuffle=False, num_workers=0)
        probs, labels, vids = predict_loader(model, loader, device)

        print("\n" + "=" * 70)
        print(f"MODE {name}")
        print("=" * 70)
        clip_res = report("clip level", labels, probs.argmax(1), class_names, verbose=False)
        vp, vl = to_video_level(probs, labels, vids)
        vid_res = report("VIDEO level (mean of windows)", vl, vp.argmax(1), class_names, verbose=True)
        summary[name] = {"clip": clip_res, "video": vid_res}

    print("\n" + "=" * 70)
    print(f"SUMMARY ({split} split, {len(entries)} videos)")
    print("=" * 70)
    print(f"{'Mode':<44}{'video acc':>10}{'video F1m':>10}{'clip acc':>10}{'clip F1m':>10}")
    for name, r in summary.items():
        print(f"{name:<44}{r['video']['accuracy']*100:>9.1f}%{r['video']['macro_f1']:>10.3f}"
              f"{r['clip']['accuracy']*100:>9.1f}%{r['clip']['macro_f1']:>10.3f}")

    os.makedirs("outputs", exist_ok=True)
    out = f"outputs/eval_{split}.json"
    with open(out, "w") as f:
        json.dump({"checkpoint": checkpoint_path, "split": split, "class_names": class_names,
                   "videos_per_class": per_class, "results": summary}, f, indent=2)
    print(f"\nSaved {out} (use these numbers in the report).")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default="splits.json")
    ap.add_argument("--checkpoint", default="models/checkpoints/custom_activity_best.pt")
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--windows", type=int, default=5, help="fixed windows per video")
    a = ap.parse_args()
    run_evaluation(a.splits, a.checkpoint, a.split, a.windows)