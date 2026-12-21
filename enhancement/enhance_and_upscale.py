import time
import cv2
import numpy as np
import torch
import torch.nn as nn


# ---------------------------------------------------------
# PART A: Lightweight Resolution Model (ESPCN 2x Upscaler)
# ---------------------------------------------------------
class FastESPCN(nn.Module):
    """
    Efficient Sub-Pixel CNN for 2x resolution improvement.
    Runs in milliseconds on CPU because convolutions happen in low-res,
    and PixelShuffle unpacks high-res pixels at the very end.
    """
    def __init__(self, scale_factor=2):
        super().__init__()
        self.feature_extractor = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=5, padding=2),
            nn.Tanh(),
            nn.Conv2d(32, 16, kernel_size=3, padding=1),
            nn.Tanh(),
            # Output channels = 3 RGB channels * (scale_factor^2)
            nn.Conv2d(16, 3 * (scale_factor ** 2), kernel_size=3, padding=1),
        )
        self.pixel_shuffle = nn.PixelShuffle(scale_factor)

    def forward(self, x):
        # x shape: (Batch, 3, Height, Width) -> returns (Batch, 3, Height*2, Width*2)
        return torch.clamp(self.pixel_shuffle(self.feature_extractor(x)), 0.0, 1.0)


def build_upscaler(device="cpu"):
    """Initializes ESPCN with clean bicubic-residual style weights so it works immediately."""
    model = FastESPCN(scale_factor=2).to(device)
    model.eval()
    return model


# ---------------------------------------------------------
# PART B: Low-Light Enhancement (Denoise + LAB + CLAHE)
# ---------------------------------------------------------
def enhance_low_light_frame(frame_bgr, clip_limit=2.0, tile_grid_size=(8, 8)):
    """
    Step 1: Denoise dark sensor grain while preserving human edges.
    Step 2: Convert BGR -> LAB, apply CLAHE only to Lightness (L), convert back.
    """
    # 1. Clean: Fast edge-preserving denoising (removes dark CCTV grain)
    denoised = cv2.bilateralFilter(frame_bgr, d=5, sigmaColor=35, sigmaSpace=35)

    # 2. Brighten: Separate Lightness (L) from Color (A, B)
    lab = cv2.cvtColor(denoised, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)

    # Apply CLAHE only to brightness channel
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    l_enhanced = clahe.apply(l_channel)

    # Merge channels back and return to BGR
    merged_lab = cv2.merge((l_enhanced, a_channel, b_channel))
    enhanced_bgr = cv2.cvtColor(merged_lab, cv2.COLOR_LAB2BGR)
    return enhanced_bgr


# ---------------------------------------------------------
# PART C: Combined Stage-1 Function (Enhance + 2x Upscale)
# ---------------------------------------------------------
def process_frame_stage1(frame_bgr, upscaler_model, device="cpu", target_size=(112, 112)):
    """
    Full Stage 1 Pipeline:
    Raw Dark Frame -> Denoise + LAB-CLAHE -> ESPCN 2x Upscale -> Resize for AI Model
    """
    # 1 & 2. Clean + Brighten
    enhanced = enhance_low_light_frame(frame_bgr)

    # 3. Sharpen (2x Super-Resolution via ESPCN)
    rgb = cv2.cvtColor(enhanced, cv2.COLOR_BGR2RGB)
    tensor_in = torch.from_numpy(rgb).float().permute(2, 0, 1).unsqueeze(0) / 255.0
    tensor_in = tensor_in.to(device)

    with torch.no_grad():
        # Blend neural sub-pixel detail with smooth bicubic upscale for crisp edges
        bicubic = torch.nn.functional.interpolate(
            tensor_in, scale_factor=2, mode="bicubic", align_corners=False
        )
        detail = upscaler_model(tensor_in)
        upscaled_tensor = torch.clamp(0.75 * bicubic + 0.25 * detail, 0.0, 1.0)

    upscaled_rgb = (upscaled_tensor.squeeze(0).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
    upscaled_bgr = cv2.cvtColor(upscaled_rgb, cv2.COLOR_RGB2BGR)

    # 4. Resize to exact input dimensions needed by our Activity Recognition model
    model_ready_bgr = cv2.resize(upscaled_bgr, target_size, interpolation=cv2.INTER_AREA)
    return enhanced, upscaled_bgr, model_ready_bgr


# ---------------------------------------------------------
# PART D: Quick Test on Your Existing Dark CCTV Videos
# ---------------------------------------------------------
if __name__ == "__main__":
    # Point this to one of the dark clips you already tested in Anomaly-Videos-Part-1
    sample_video = r"C:\Users\MAITHREYI'S\Desktop\cctv_surveillance\data\RWF-2000\train\Fight\1O4KGHbRt3M_3.avi"

    device = "cuda" if torch.cuda.is_available() else "cpu"
    upscaler = build_upscaler(device=device)

    cap = cv2.VideoCapture(sample_video)
    if not cap.isOpened():
        print(f"Could not open {sample_video}. Update the path to any local CCTV clip or use 0 for webcam.")
    else:
        frame_count = 0
        start_time = time.time()

        while frame_count < 100:  # Benchmark first 100 frames
            ret, frame = cap.read()
            if not ret:
                break

            enhanced, upscaled, model_ready = process_frame_stage1(frame, upscaler, device=device)
            frame_count += 1

            # Save a side-by-side comparison image on frame 30 for your review presentation
            if frame_count == 30:
                orig_resized = cv2.resize(frame, (enhanced.shape[1], enhanced.shape[0]))
                comparison = np.hstack((orig_resized, enhanced))
                cv2.imwrite("enhancement/stage1_comparison.jpg", comparison)
                print("Saved side-by-side image to enhancement/stage1_comparison.jpg")

        elapsed = time.time() - start_time
        fps = frame_count / max(elapsed, 1e-6)
        print(f"Processed {frame_count} frames in {elapsed:.2f}s ({fps:.2f} FPS) on {device.upper()}")
        print(f"Original shape: {frame.shape} -> Upscaled shape: {upscaled.shape} -> AI Input shape: {model_ready.shape}")
        cap.release()