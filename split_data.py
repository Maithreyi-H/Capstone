"""
Video-level train/val/test split.

Splits ORIGINAL videos (not clips) per class, so no video ever appears in two splits.

Files that come from the same source recording must stay together. Name them with a
double underscore:   src12__a.mp4, src12__b.mp4  -> one group "src12".
RWF-2000 style names (<11-char YouTube id>_<n>.avi) are grouped by YouTube id automatically.
Everything else is treated as its own independent video.

Usage:
    python split_data.py                      # reads data/, writes splits.json
    python split_data.py --seed 7 --val 0.15 --test 0.15
"""
import argparse
import json
import os
import random
import re
from collections import defaultdict

VIDEO_EXTS = (".mp4", ".avi", ".mov", ".mkv")
YOUTUBE_STYLE = re.compile(r"^(.{11})_\d+$")


def group_id(cls_name, stem):
    if "__" in stem:
        return f"{cls_name}/{stem.split('__')[0]}"
    m = YOUTUBE_STYLE.match(stem)
    if m:
        return f"{cls_name}/{m.group(1)}"
    return f"{cls_name}/{stem}"


def split_counts(n, val_frac, test_frac):
    """Returns (n_val, n_test) groups for a class with n groups."""
    if n <= 1:
        return 0, 0
    if n == 2:
        return 0, 1
    if n <= 4:
        return 1, 1
    return max(1, round(n * val_frac)), max(1, round(n * test_frac))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--out", default="splits.json")
    ap.add_argument("--val", type=float, default=0.15)
    ap.add_argument("--test", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if not os.path.isdir(args.data_dir):
        raise SystemExit(f"'{args.data_dir}' not found.")

    classes = sorted(
        d for d in os.listdir(args.data_dir) if os.path.isdir(os.path.join(args.data_dir, d))
    )
    rng = random.Random(args.seed)
    splits = {"train": [], "val": [], "test": []}
    table = {}

    for cls in classes:
        folder = os.path.join(args.data_dir, cls)
        groups = defaultdict(list)
        for fname in sorted(os.listdir(folder)):
            if fname.lower().endswith(VIDEO_EXTS):
                stem = os.path.splitext(fname)[0]
                groups[group_id(cls, stem)].append(fname)

        gids = sorted(groups)
        rng.shuffle(gids)
        n_val, n_test = split_counts(len(gids), args.val, args.test)
        assign = {}
        for i, g in enumerate(gids):
            assign[g] = "test" if i < n_test else ("val" if i < n_test + n_val else "train")

        counts = {"train": 0, "val": 0, "test": 0}
        for g in gids:
            for fname in groups[g]:
                splits[assign[g]].append(
                    {"path": f"{cls}/{fname}", "class": cls, "group": g}
                )
                counts[assign[g]] += 1
        multi = sum(1 for g in gids if len(groups[g]) > 1)
        table[cls] = (len(gids), counts, multi)

    with open(args.out, "w") as f:
        json.dump(
            {"seed": args.seed, "data_dir": args.data_dir, "classes": classes, "splits": splits},
            f,
            indent=2,
        )

    print(f"{'Class':<16}{'groups':>7}{'train':>7}{'val':>6}{'test':>6}   notes")
    for cls, (n_groups, c, multi) in table.items():
        notes = []
        if n_groups < 10:
            notes.append("FEW VIDEOS - results for this class are unreliable")
        if c["val"] == 0 or c["test"] == 0:
            notes.append("no val/test video")
        if multi:
            notes.append(f"{multi} group(s) with several files")
        print(f"{cls:<16}{n_groups:>7}{c['train']:>7}{c['val']:>6}{c['test']:>6}   {'; '.join(notes)}")
    print(f"\nSaved {args.out}. Re-run only when you add videos (same seed keeps old assignments stable "
          f"only if the file set is unchanged).")


if __name__ == "__main__":
    main()