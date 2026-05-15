# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""Project-local modules: SPD-Conv and windmill partial conv + channel attention."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ultralytics.nn.modules.conv import Conv


class SPDConv(nn.Module):
    """Space-to-depth conv: replaces stride-2 stem conv to retain fine-grained spatial detail."""

    def __init__(self, c1: int, c2: int, k: int = 3):
        """Initialize SPDConv.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            k (int): Kernel size for the pointwise-ish conv after space-to-depth.
        """
        super().__init__()
        self.stride = 2
        mid = c1 * 4
        self.conv = nn.Conv2d(mid, c2, k, 1, k // 2, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply space-to-depth then conv/bn/act."""
        x = torch.cat(
            [x[..., 0::2, 0::2], x[..., 1::2, 0::2], x[..., 0::2, 1::2], x[..., 1::2, 1::2]],
            dim=1,
        )
        return self.act(self.bn(self.conv(x)))


class WindmillConv(nn.Module):
    """Windmill-shaped kernels: horizontal, vertical, and two diagonals (masked depthwise convs)."""

    def __init__(self, c: int, k: int = 3):
        super().__init__()
        p = k // 2
        self.pad = p
        self.conv_h = nn.Conv2d(c, c, (1, k), padding=(0, p), groups=c, bias=False)
        self.conv_v = nn.Conv2d(c, c, (k, 1), padding=(p, 0), groups=c, bias=False)
        self.conv_d1 = nn.Conv2d(c, c, k, padding=p, groups=c, bias=False)
        self.conv_d2 = nn.Conv2d(c, c, k, padding=p, groups=c, bias=False)
        mask1 = torch.zeros(c, 1, k, k)
        for i in range(k):
            mask1[:, :, i, i] = 1.0
        mask2 = torch.zeros(c, 1, k, k)
        for i in range(k):
            mask2[:, :, i, k - 1 - i] = 1.0
        self.register_buffer("mask1", mask1)
        self.register_buffer("mask2", mask2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv_h(x)
        v = self.conv_v(x)
        d1_w = self.conv_d1.weight * self.mask1
        d1 = F.conv2d(x, d1_w, self.conv_d1.bias, padding=self.pad, groups=x.size(1))
        d2_w = self.conv_d2.weight * self.mask2
        d2 = F.conv2d(x, d2_w, self.conv_d2.bias, padding=self.pad, groups=x.size(1))
        return h + v + d1 + d2


class PConv_Att(nn.Module):
    """Bottleneck-style block with windmill depthwise conv and squeeze-excitation."""

    def __init__(self, c1: int, c2: int, shortcut: bool = True, e: float = 0.5):
        super().__init__()
        c_ = int(c2 * e)
        self.cv1 = nn.Conv2d(c1, c_, 1, 1, bias=False)
        self.cv2 = WindmillConv(c_)
        self.cv3 = nn.Conv2d(c_, c2, 1, 1, bias=False)
        se_c = max(c2 // 4, 1)
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(c2, se_c, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(se_c, c2, 1),
            nn.Sigmoid(),
        )
        self.add = shortcut and c1 == c2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.cv3(self.cv2(self.cv1(x)))
        out = out * self.se(out)
        return x + out if self.add else out


class DEGConv(nn.Module):
    """Direction-guided edge-gated conv: depthwise directional filters + learnable per-direction gates + residual."""

    def __init__(self, c1: int, c2: int, k: int = 3):
        """Args follow parse_model: ``c1`` must equal ``c2`` (same-channel residual block).

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels (must match ``c1``).
            k (int): Kernel size.
        """
        super().__init__()
        if c1 != c2:
            raise ValueError(f"DEGConv expects c1==c2 for residual, got {c1} and {c2}")
        c = c1
        p = k // 2
        self.conv_h = nn.Conv2d(c, c, (1, k), padding=(0, p), groups=c, bias=False)
        self.conv_v = nn.Conv2d(c, c, (k, 1), padding=(p, 0), groups=c, bias=False)
        self.conv_d1 = nn.Conv2d(c, c, k, padding=p, groups=c, bias=False)
        self.conv_d2 = nn.Conv2d(c, c, k, padding=p, groups=c, bias=False)
        self.gate = nn.Parameter(torch.ones(4, c, 1, 1))
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv_h(x)
        v = self.conv_v(x)
        d1 = self.conv_d1(x)
        d2 = self.conv_d2(x)
        stack = torch.stack([h, v, d1, d2], dim=0)  # [4, B, C, H, W]
        g = self.gate.unsqueeze(1)  # [4, 1, C, 1, 1]
        out = (stack * g).sum(dim=0)
        return self.act(out) + x


class FAAFusion(nn.Module):
    """Frequency-aligned fusion: align phase of the second feature to the first, concat, then 1x1 mix.

    Drop-in replacement for two-branch ``Concat`` in the neck: output channels stay ``c_a + c_b`` (same as concat).
    """

    def __init__(self, c_a: int, c_b: int, dimension: int = 1):
        """Initialize FAAFusion.

        Args:
            c_a (int): Channels of the first branch (reference phase).
            c_b (int): Channels of the second branch (magnitude source).
            dimension (int): Concatenation dimension (default 1 for NCHW).
        """
        super().__init__()
        self.d = dimension
        self.proj = Conv(c_a + c_b, c_a + c_b, 1, 1)

    def forward(self, x: list[torch.Tensor]) -> torch.Tensor:
        """Fuse two feature maps with FFT phase alignment."""
        a, b = x[0], x[1]
        if a.shape[-2:] != b.shape[-2:]:
            b = F.interpolate(b, size=a.shape[-2:], mode="nearest")
        b_aligned = self._phase_align(a, b)
        return self.proj(torch.cat([a, b_aligned], dim=self.d))

    def _phase_align(self, ref: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Shared spatial phase from ref (channel-mean) × per-channel magnitudes of target (handles c_a != c_b)."""
        dtype = ref.dtype
        ref32 = ref.float()
        tgt32 = target.float()
        ref_pc = ref32.mean(dim=1, keepdim=True)
        ref_fft = torch.fft.rfft2(ref_pc, norm="ortho")
        tgt_fft = torch.fft.rfft2(tgt32, norm="ortho")
        ref_phase = torch.angle(ref_fft).expand(-1, tgt_fft.shape[1], -1, -1)
        tgt_mag = torch.abs(tgt_fft)
        aligned = torch.polar(tgt_mag, ref_phase)
        out = torch.fft.irfft2(aligned, s=target.shape[-2:], norm="ortho")
        return out.to(dtype)
