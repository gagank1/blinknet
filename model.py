from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn


class SEBlock(nn.Module):
    """
    Optional ablation only.
    Default recommendation is attention='none'.
    """

    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()
        hidden = max(4, channels // reduction)
        self.fc = nn.Sequential(
            nn.Linear(channels, hidden, bias=True),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, channels, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, _ = x.shape
        y = x.mean(dim=(2, 3))
        y = self.fc(y).view(b, c, 1, 1)
        return x * y


class SpatialGate(nn.Module):
    """
    Optional lightweight spatial attention ablation,
    roughly inspired by CBAM's spatial branch.
    """

    def __init__(self, kernel_size: int = 5):
        super().__init__()
        if kernel_size not in (3, 5, 7):
            raise ValueError("kernel_size must be one of 3, 5, or 7")
        pad = kernel_size // 2
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=pad, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg = x.mean(dim=1, keepdim=True)
        mx = x.amax(dim=1, keepdim=True)
        a = self.sigmoid(self.conv(torch.cat([avg, mx], dim=1)))
        return x * a


class IRBlock(nn.Module):
    """
    MobileNetV2-lite inverted residual block:

      1x1 expand
      3x3 depthwise
      1x1 linear projection
      residual if stride=1 and channels match

    Expansion=2 is intentionally modest for a tiny blink classifier.
    """

    def __init__(self, in_c: int, out_c: int, stride: int, expand: int = 2):
        super().__init__()
        if stride not in (1, 2):
            raise ValueError("stride must be 1 or 2")

        mid_c = in_c * expand
        self.use_res = stride == 1 and in_c == out_c

        self.block = nn.Sequential(
            nn.Conv2d(in_c, mid_c, 1, bias=False),
            nn.BatchNorm2d(mid_c),
            nn.ReLU6(inplace=True),
            nn.Conv2d(
                mid_c,
                mid_c,
                3,
                stride=stride,
                padding=1,
                groups=mid_c,
                bias=False,
            ),
            nn.BatchNorm2d(mid_c),
            nn.ReLU6(inplace=True),
            nn.Conv2d(mid_c, out_c, 1, bias=False),
            nn.BatchNorm2d(out_c),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.block(x)
        return x + y if self.use_res else y


class BlinkNetIR(nn.Module):
    """
    Recommended baseline.

    Input:
      N x 1 x 64 x 64

    Output:
      N raw logits.
      Apply sigmoid outside the model at inference time.
    """

    def __init__(
        self,
        attention: str = "none",
        expand: int = 2,
        channels: Sequence[int] = (16, 24, 32, 48, 48, 64),
    ):
        super().__init__()
        c0, c1, c2, c3, c4, c5 = channels

        self.stem = nn.Sequential(
            nn.Conv2d(1, c0, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(c0),
            nn.ReLU6(inplace=True),
        )

        self.blocks = nn.Sequential(
            IRBlock(c0, c1, stride=2, expand=expand),
            IRBlock(c1, c2, stride=2, expand=expand),
            IRBlock(c2, c3, stride=2, expand=expand),
            IRBlock(c3, c4, stride=1, expand=expand),
            IRBlock(c4, c5, stride=1, expand=expand),
        )

        if attention == "none":
            self.attn = nn.Identity()
        elif attention == "se":
            self.attn = SEBlock(c5)
        elif attention == "spatial":
            self.attn = SpatialGate(kernel_size=5)
        else:
            raise ValueError(f"Unknown attention: {attention}")

        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(c5, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.blocks(x)
        x = self.attn(x)
        x = self.pool(x).view(x.size(0), -1)
        return self.fc(x).squeeze(1)
