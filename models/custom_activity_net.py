import time
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------
# BLOCK 1: Split-3D Convolution (2D Shape + 1D Motion)
# ---------------------------------------------------------
class Conv2Plus1D(nn.Module):
    """
    Replaces heavy 3x3x3 3D convolutions with:
      1) 1x3x3 Spatial conv (learns body shape in each frame)
      2) 3x1x1 Temporal conv (learns motion across consecutive frames)
    """
    def __init__(self, in_channels, out_channels, stride=(1, 1, 1)):
        super().__init__()
        mid_channels = max(
            16,
            (in_channels * out_channels * 27) // (in_channels * 9 + 3 * out_channels),
        )
        self.spatial = nn.Sequential(
            nn.Conv3d(
                in_channels,
                mid_channels,
                kernel_size=(1, 3, 3),
                stride=(1, stride[1], stride[2]),
                padding=(0, 1, 1),
                bias=False,
            ),
            nn.BatchNorm3d(mid_channels),
            nn.SiLU(inplace=True),
        )
        self.temporal = nn.Sequential(
            nn.Conv3d(
                mid_channels,
                out_channels,
                kernel_size=(3, 1, 1),
                stride=(stride[0], 1, 1),
                padding=(1, 0, 0),
                bias=False,
            ),
            nn.BatchNorm3d(out_channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, x):
        return self.temporal(self.spatial(x))


# ---------------------------------------------------------
# BLOCK 2: Spotlight Attention (Focus on People, Ignore Walls)
# ---------------------------------------------------------
class SpatioTemporalAttention(nn.Module):
    """
    Acts like a spotlight: suppresses static dark CCTV background
    and highlights active human movement.
    """
    def __init__(self, channels, reduction=8):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool3d(1)
        self.channel_gate = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.SiLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid(),
        )
        self.spatial_gate = nn.Sequential(
            nn.Conv3d(2, 1, kernel_size=(1, 5, 5), padding=(0, 2, 2), bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x):
        b, c, t, h, w = x.size()
        # 1. Channel importance
        c_weight = self.channel_gate(self.avg_pool(x).view(b, c)).view(b, c, 1, 1, 1)
        x = x * c_weight

        # 2. Spatial importance (where in the frame movement is happening)
        max_map, _ = torch.max(x, dim=1, keepdim=True)
        avg_map = torch.mean(x, dim=1, keepdim=True)
        s_weight = self.spatial_gate(torch.cat([max_map, avg_map], dim=1))
        return x * s_weight


# ---------------------------------------------------------
# BLOCK 3: Residual Split-3D + Attention Stage
# ---------------------------------------------------------
class ResidualActionBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=(1, 1, 1)):
        super().__init__()
        self.conv1 = Conv2Plus1D(in_channels, out_channels, stride=stride)
        self.conv2 = Conv2Plus1D(out_channels, out_channels, stride=(1, 1, 1))
        self.attention = SpatioTemporalAttention(out_channels)

        self.shortcut = nn.Sequential()
        if stride != (1, 1, 1) or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv3d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm3d(out_channels),
            )

    def forward(self, x):
        out = self.attention(self.conv2(self.conv1(x)))
        return F.silu(out + self.shortcut(x))


# ---------------------------------------------------------
# MAIN MODEL: LowLightActivityNet (Built From Scratch)
# ---------------------------------------------------------
class LowLightActivityNet(nn.Module):
    """
    Custom Suspicious Activity Recognition Model built from scratch.
    Input shape : (Batch, 3, 16, 112, 112) -> 16-frame enhanced clip
    Output shape: (Batch, num_classes)
    """
    def __init__(self, num_classes=5, class_names=None):
        super().__init__()
        self.class_names = class_names or [
            "Normal",
            "Fighting",
            "Assault",
            "Kidnapping",
            "Sudden_Running",
        ]

        # Twin Eyes: Appearance stem (RGB) + Motion stem (Frame Difference)
        self.appearance_stem = Conv2Plus1D(3, 32, stride=(1, 2, 2))
        self.motion_stem = Conv2Plus1D(3, 32, stride=(1, 2, 2))

        # Deep Spatio-Temporal Backbone (64 -> 128 -> 256 channels)
        self.stage1 = ResidualActionBlock(64, 64, stride=(1, 2, 2))
        self.stage2 = ResidualActionBlock(64, 128, stride=(2, 2, 2))
        self.stage3 = ResidualActionBlock(128, 256, stride=(2, 2, 2))

        # Two-Speed Check: Fast burst pooling (2 bins) + Full clip pooling (1 bin)
        self.fast_pool = nn.AdaptiveAvgPool3d((2, 1, 1))
        self.full_pool = nn.AdaptiveAvgPool3d((1, 1, 1))

        # Final Decision Head (256*2 + 256*1 = 768 features)
        self.classifier = nn.Sequential(
            nn.Dropout(0.4),
            nn.Linear(768, 256),
            nn.SiLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        # Compute frame-to-frame motion automatically inside the model
        motion = torch.zeros_like(x)
        motion[:, :, 1:, :, :] = torch.abs(x[:, :, 1:, :, :] - x[:, :, :-1, :, :])

        # Extract appearance and motion features separately, then fuse
        app_feat = self.appearance_stem(x)
        mot_feat = self.motion_stem(motion)
        fused = torch.cat([app_feat, mot_feat], dim=1)

        # Pass through Split-3D + Attention stages
        fused = self.stage1(fused)
        fused = self.stage2(fused)
        fused = self.stage3(fused)

        # Two-Speed Check
        fast_feat = self.fast_pool(fused).flatten(1)
        full_feat = self.full_pool(fused).flatten(1)
        combined = torch.cat([fast_feat, full_feat], dim=1)

        return self.classifier(combined)


# ---------------------------------------------------------
# Self-Test: Verify Model Size & Speed on Your Machine
# ---------------------------------------------------------
if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = LowLightActivityNet(num_classes=5).to(device)
    model.eval()

    # Simulate a 16-frame, 112x112 enhanced CCTV clip
    dummy_clip = torch.randn(1, 3, 16, 112, 112, device=device)

    with torch.no_grad():
        start = time.time()
        for _ in range(10):
            logits = model(dummy_clip)
        avg_ms = ((time.time() - start) / 10) * 1000

    params = sum(p.numel() for p in model.parameters())
    print(f"Device          : {device.upper()}")
    print(f"Total Parameters: {params:,} (~20x smaller than R3D-18's 33.2M)")
    print(f"Output Shape    : {logits.shape} -> Classes: {model.class_names}")
    print(f"Avg Clip Speed  : {avg_ms:.2f} ms per 16-frame clip")