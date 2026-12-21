import os
import random
import time
import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from enhancement.enhance_and_upscale import build_upscaler, enhance_low_light_frame


# ---------------------------------------------------------
# 1. Self-Supervised Dataset (No Labels Needed!)
# ---------------------------------------------------------
class SelfSupervisedSRDataset(Dataset):
    """
    Takes frames from your existing data/ videos:
      - High-Res Target (hr): 160x160 enhanced frame
      - Low-Res Input  (lr): 80x80 downscaled version of that same frame
    ESPCN learns to upscale 80x80 -> 160x160 (2x super-resolution).
    """
    def __init__(self, data_dir="data", max_frames=300, hr_size=(160, 160), scale=2):
        self.pairs = []
        valid_exts = (".mp4", ".avi", ".mov", ".mkv")
        video_paths = []

        for root, _, files in os.walk(data_dir):
            for f in files:
                if f.lower().endswith(valid_exts):
                    video_paths.append(os.path.join(root, f))

        if not video_paths:
            print(f"No videos found inside '{data_dir}'.")
            return

        random.shuffle(video_paths)
        frames_per_video = max(2, max_frames // len(video_paths))
        lr_size = (hr_size[0] // scale, hr_size[1] // scale)

        print(f"Extracting up to {max_frames} training frames from {len(video_paths)} videos...")
        for vp in video_paths:
            cap = cv2.VideoCapture(vp)
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if total <= 0:
                cap.release()
                continue

            indices = np.linspace(0, total - 1, min(frames_per_video, total)).astype(int)
            for idx in indices:
                if len(self.pairs) >= max_frames:
                    break
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
                ret, frame = cap.read()
                if not ret:
                    continue

                # Enhance slightly so ESPCN learns clean, bright CCTV textures
                hr = cv2.resize(frame, hr_size, interpolation=cv2.INTER_AREA)
                hr = enhance_low_light_frame(hr, clip_limit=1.8)
                lr = cv2.resize(hr, lr_size, interpolation=cv2.INTER_AREA)

                hr_rgb = cv2.cvtColor(hr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
                lr_rgb = cv2.cvtColor(lr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
                self.pairs.append((lr_rgb, hr_rgb))

            cap.release()
            if len(self.pairs) >= max_frames:
                break

        print(f"Ready! Collected {len(self.pairs)} (LR -> HR) image pairs.")

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        lr_rgb, hr_rgb = self.pairs[idx]
        lr_t = torch.from_numpy(lr_rgb).permute(2, 0, 1)
        hr_t = torch.from_numpy(hr_rgb).permute(2, 0, 1)
        return lr_t, hr_t


# ---------------------------------------------------------
# 2. PSNR Metric Helper
# ---------------------------------------------------------
def compute_psnr(mse_value):
    if mse_value <= 1e-10:
        return 100.0
    return 10.0 * np.log10(1.0 / mse_value)


# ---------------------------------------------------------
# 3. Training Loop
# ---------------------------------------------------------
def train_espcn(data_dir="data", epochs=15, batch_size=8, lr=1e-3, max_frames=300):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dataset = SelfSupervisedSRDataset(data_dir=data_dir, max_frames=max_frames)
    if len(dataset) == 0:
        return

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    model = build_upscaler(device=device)
    model.train()

    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    os.makedirs("models/checkpoints", exist_ok=True)
    save_path = "models/checkpoints/espcn_2x.pt"

    print(f"\nTraining ESPCN 2x Super-Resolution on {device.upper()} for {epochs} epochs...")
    for epoch in range(1, epochs + 1):
        start_t = time.time()
        total_mse = 0.0
        total_samples = 0

        for lr_imgs, hr_imgs in loader:
            lr_imgs, hr_imgs = lr_imgs.to(device), hr_imgs.to(device)

            optimizer.zero_grad()
            # Residual learning: predict fine detail added on top of bicubic upscale
            bicubic = nn.functional.interpolate(
                lr_imgs, scale_factor=2, mode="bicubic", align_corners=False
            )
            preds = torch.clamp(0.75 * bicubic + 0.25 * model(lr_imgs), 0.0, 1.0)
            loss = criterion(preds, hr_imgs)
            loss.backward()
            optimizer.step()

            total_mse += loss.item() * lr_imgs.size(0)
            total_samples += lr_imgs.size(0)

        avg_mse = total_mse / max(1, total_samples)
        psnr = compute_psnr(avg_mse)
        elapsed = time.time() - start_t
        print(f"Epoch [{epoch:02d}/{epochs:02d}] ({elapsed:.1f}s) | MSE Loss: {avg_mse:.6f} | PSNR: {psnr:.2f} dB")

    torch.save(model.state_dict(), save_path)
    print(f"\nESPCN training complete! Saved weights to: {save_path}")


if __name__ == "__main__":
    train_espcn(data_dir="data", epochs=15, batch_size=8, lr=1e-3, max_frames=300)  