"""
3D U-Net for BraTS Brain Tumour Segmentation
=============================================
Architecture: 3D U-Net with double convolution blocks, residual skip connections,
              and instance normalisation (preferred over batch norm for small 3D batches).

Input  : (B, 4, H, W, D)  — four MRI modalities: T1, T1ce, T2, FLAIR
Output : (B, 3, H, W, D)  — three tumour sub-regions (sigmoid-activated):
            channel 0 → Whole Tumour  (WT) : labels 1 + 2 + 4
            channel 1 → Tumour Core   (TC) : labels 1 + 4
            channel 2 → Enhancing Tumour (ET): label 4

BraTS label map  (raw seg values):
    0 = background
    1 = NCR/NET (necrotic & non-enhancing tumour core)
    2 = peritumoral oedema
    4 = GD-enhancing tumour
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ─────────────────────────────────────────────
#  Building blocks
# ─────────────────────────────────────────────

class DoubleConv(nn.Module):
    """Two consecutive Conv3d → InstanceNorm → LeakyReLU blocks."""

    def __init__(self, in_ch: int, out_ch: int, mid_ch: int = None):
        super().__init__()
        mid_ch = mid_ch or out_ch
        self.block = nn.Sequential(
            nn.Conv3d(in_ch, mid_ch, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm3d(mid_ch, affine=True),
            nn.LeakyReLU(0.01, inplace=True),
            nn.Conv3d(mid_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm3d(out_ch, affine=True),
            nn.LeakyReLU(0.01, inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class ResDoubleConv(nn.Module):
    """DoubleConv with a residual 1×1 projection shortcut."""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv = DoubleConv(in_ch, out_ch)
        self.skip = (
            nn.Conv3d(in_ch, out_ch, kernel_size=1, bias=False)
            if in_ch != out_ch else nn.Identity()
        )
        self.act = nn.LeakyReLU(0.01, inplace=True)

    def forward(self, x):
        return self.act(self.conv(x) + self.skip(x))


class Down(nn.Module):
    """MaxPool3d → ResDoubleConv."""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.MaxPool3d(2),
            ResDoubleConv(in_ch, out_ch),
        )

    def forward(self, x):
        return self.block(x)


class Up(nn.Module):
    """Trilinear upsample → concat skip → ResDoubleConv."""

    def __init__(self, in_ch: int, skip_ch: int, out_ch: int):
        super().__init__()
        self.up = nn.ConvTranspose3d(in_ch, in_ch // 2, kernel_size=2, stride=2)
        self.conv = ResDoubleConv(in_ch // 2 + skip_ch, out_ch)

    def forward(self, x, skip):
        x = self.up(x)
        # Pad in case of odd spatial dims
        diff = [s - x.shape[i + 2] for i, s in enumerate(skip.shape[2:])]
        x = F.pad(x, [0, diff[2], 0, diff[1], 0, diff[0]])
        return self.conv(torch.cat([skip, x], dim=1))


# ─────────────────────────────────────────────
#  U-Net
# ─────────────────────────────────────────────

class UNet3D(nn.Module):
    """
    3D U-Net for BraTS multi-label segmentation.

    Args:
        in_channels  : number of MRI modalities (default 4)
        out_channels : number of tumour sub-regions (default 3)
        base_features: feature count at the first encoder level (default 32)
        depth        : number of encoder/decoder levels (default 4)
    """

    def __init__(
        self,
        in_channels: int = 4,
        out_channels: int = 3,
        base_features: int = 32,
        depth: int = 4,
    ):
        super().__init__()
        self.depth = depth
        f = base_features

        # Stem
        self.stem = ResDoubleConv(in_channels, f)

        # Encoder
        self.encoders = nn.ModuleList()
        for i in range(depth - 1):
            self.encoders.append(Down(f * (2 ** i), f * (2 ** (i + 1))))

        # Bottleneck
        self.bottleneck = Down(f * (2 ** (depth - 1)), f * (2 ** depth))

        # Decoder
        self.decoders = nn.ModuleList()
        for i in range(depth - 1, -1, -1):
            in_f   = f * (2 ** (i + 1))
            skip_f = f * (2 ** i)
            out_f  = f * (2 ** i)
            self.decoders.append(Up(in_f, skip_f, out_f))

        # Head — no sigmoid here; use BCEWithLogitsLoss during training
        self.head = nn.Conv3d(f, out_channels, kernel_size=1)

    def forward(self, x):
        skips = []

        # Stem + encoder
        x = self.stem(x)
        skips.append(x)
        for enc in self.encoders:
            x = enc(x)
            skips.append(x)

        # Bottleneck
        x = self.bottleneck(x)

        # Decoder
        for dec, skip in zip(self.decoders, reversed(skips)):
            x = dec(x, skip)

        return self.head(x)


# ─────────────────────────────────────────────
#  Quick sanity check
# ─────────────────────────────────────────────

if __name__ == "__main__":
    model = UNet3D(in_channels=4, out_channels=3, base_features=32, depth=4)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Parameters: {n_params:,}")           # ~19 M with base=32, depth=4

    x = torch.randn(1, 4, 128, 128, 128)
    out = model(x)
    print(f"Input : {tuple(x.shape)}")
    print(f"Output: {tuple(out.shape)}")          # (1, 3, 128, 128, 128)
