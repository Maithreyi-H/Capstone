"""
Shared preprocessing + dataset used by training, evaluation AND live inference,
so the model always sees the same kind of input.

Clip = CLIP_LEN frames taken every FRAME_STRIDE-th frame (consecutive-ish, like a live buffer),
each frame: resize 224 -> (optional darken/noise) -> Denoise + LAB-CLAHE -> (optional flip) -> 112x112 RGB.
"""
import json
import os
import random

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from enhancement.enhance_and_upscale import enhance_low_light_frame

CLIP_LEN = 16
FRAME_STRIDE = 2
IMG_SIZE = (112, 112)
PRE_SIZE = (224, 224)
ENH_CLIP_LIMIT = 2.0
VIDEO_EXTS = (".mp4", ".avi", ".mov", ".mkv")


# ---------------------------------------------------------
# Frame-level helpers
# ---------------------------------------------------------
def darken(frame_bgr, gamma):
    table = np.array([((i / 255.0) ** gamma) * 255 for i in range(256)], dtype=np.float32)
    return cv2.LUT(frame_bgr, table.astype(np.uint8))


def add_noise(frame_bgr, sigma):
    noise = np.random.normal(0, sigma, frame_bgr.shape).astype(np.float32)
    return np.clip(frame_bgr.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def preprocess_frame(frame_bgr, gamma=None, noise_sigma=0.0, enhance=True, flip=False):
    """BGR frame of any size -> 112x112 RGB uint8, identical for train / eval / live."""
    frame = cv2.resize(frame_bgr, PRE_SIZE, interpolation=cv2.INTER_AREA)
    if gamma is not None:
        frame = darken(frame, gamma)
    if noise_sigma > 0:
        frame = add_noise(frame, noise_sigma)
    if enhance:
        frame = enhance_low_light_frame(frame, clip_limit=ENH_CLIP_LIMIT)
    if flip:
        frame = cv2.flip(frame, 1)
    frame = cv2.resize(frame, IMG_SIZE, interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


def frames_to_tensor(frames_rgb):
    """list of HxWx3 uint8 RGB -> float tensor (3, T, H, W) in [0, 1]."""
    clip_np = np.stack(frames_rgb, axis=0).astype(np.float32) / 255.0
    return torch.from_numpy(clip_np).permute(3, 0, 1, 2)


# ---------------------------------------------------------
# Clip reading
# ---------------------------------------------------------
def window_geometry(total_frames, clip_len, stride):
    """Shrinks the stride for very short videos; returns (stride, max_start_frame)."""
    if total_frames < (clip_len - 1) * stride + 1:
        stride = max(1, (total_frames - 1) // max(1, clip_len - 1))
    span = (clip_len - 1) * stride + 1
    return stride, max(0, total_frames - span)


def read_clip_frames(path, start, clip_len, stride, **prep):
    cap = cv2.VideoCapture(path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(start))
    span = (clip_len - 1) * stride + 1
    frames = []
    for i in range(span):
        ok, frame = cap.read()
        if not ok:
            break
        if i % stride == 0:
            frames.append(preprocess_frame(frame, **prep))
    cap.release()
    if not frames:
        frames = [np.zeros((IMG_SIZE[1], IMG_SIZE[0], 3), dtype=np.uint8)]
    while len(frames) < clip_len:
        frames.append(frames[-1])
    return frames[:clip_len]


# ---------------------------------------------------------
# Split file + dataset
# ---------------------------------------------------------
def load_split(splits_path, split):
    with open(splits_path) as f:
        meta = json.load(f)
    base = meta["data_dir"]
    entries = []
    for e in meta["splits"][split]:
        entries.append({**e, "abs_path": os.path.join(base, *e["path"].split("/"))})
    return meta["classes"], entries


class ClipDataset(Dataset):
    """
    train=True : every item is a RANDOM window of a video + random night/noise/flip (per clip, not per frame).
    train=False: `clips_per_video` FIXED, evenly spaced windows, no randomness (deterministic).
    Returns (clip, label, video_index) so predictions can be aggregated per video.
    """

    def __init__(self, entries, class_names, train, clips_per_video,
                 clip_len=CLIP_LEN, stride=FRAME_STRIDE, gamma=None, enhance=True):
        self.train = train
        self.clips_per_video = clips_per_video
        self.clip_len = clip_len
        self.stride = stride
        self.gamma = gamma
        self.enhance = enhance
        class_to_idx = {c: i for i, c in enumerate(class_names)}

        self.videos = []
        for e in entries:
            cap = cv2.VideoCapture(e["abs_path"])
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.release()
            if total <= 0:
                print(f"[warn] cannot read {e['abs_path']} - skipped")
                continue
            self.videos.append({"path": e["abs_path"], "label": class_to_idx[e["class"]], "total": total})

        self.index = [(v, w) for v in range(len(self.videos)) for w in range(clips_per_video)]

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        v, w = self.index[i]
        vid = self.videos[v]
        stride, max_start = window_geometry(vid["total"], self.clip_len, self.stride)

        if self.train:
            start = random.randint(0, max_start)
            night = random.random() < 0.5
            prep = {
                "gamma": random.uniform(1.6, 2.8) if night else None,
                "noise_sigma": random.uniform(3, 10) if night else 0.0,
                "flip": random.random() < 0.5,
                "enhance": True,
            }
        else:
            k = self.clips_per_video
            start = int(round(np.linspace(0, max_start, k)[w])) if k > 1 else max_start // 2
            prep = {"gamma": self.gamma, "noise_sigma": 0.0, "flip": False, "enhance": self.enhance}

        frames = read_clip_frames(vid["path"], start, self.clip_len, stride, **prep)
        return frames_to_tensor(frames), torch.tensor(vid["label"], dtype=torch.long), v


@torch.no_grad()
def predict_loader(model, loader, device):
    """Returns (probs [N,C], labels [N], video_idx [N]) as numpy arrays."""
    model.eval()
    probs, labels, vids = [], [], []
    for clips, y, v in loader:
        p = torch.softmax(model(clips.to(device)), dim=1).cpu().numpy()
        probs.append(p)
        labels.append(y.numpy())
        vids.append(v.numpy())
    return np.concatenate(probs), np.concatenate(labels), np.concatenate(vids)