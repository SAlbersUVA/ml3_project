"""Soft-rank SWAHE pooling: a differentiable Sliding Window Adaptive Histogram
Equalization operator that downsamples by `stride`.

For each output location an *anchor* value is chosen and its soft percentile rank
within a k x k window is computed:

    rank = mean over i in window of sigmoid((anchor - x_i) / (tau * std_window))

Anchor modes:
    "center" : the window's middle pixel, x[s*i + c, s*j + c] with c = (s-1)//2.
               Odd window centered on that pixel. This is classical AHE evaluated
               on a stride-s grid: identical to running full-resolution soft AHE
               and keeping every s-th pixel.
    "max"    : max of the s x s pooling cell ("max pool, then express as a
               percentile"). Even window centered on the cell.
    "mean"   : mean of the s x s cell, i.e. the bilinear value at the cell's exact
               geometric center. Even window centered on the cell.

tau -> 0 gives hard local histogram equalization (ties count 1/2, as with a
mid-rank CDF); large tau gives approximately 0.5 + (anchor - mean) / (4*tau*std),
a local z-score.

Usage:
    pool = SoftSWAHEPool2d(channels=64, anchor="center", window=7, mode="concat")
    y = pool(x)                     # (B, 64, H, W) -> (B, 128, H//2, W//2)
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _checkpoint

__all__ = ["SoftSWAHEPool2d", "soft_swahe_rank"]

_MODES = ("rank", "concat", "gate")
_ANCHORS = ("center", "max", "mean")
_DEFAULT_WINDOW = {"center": 7, "max": 8, "mean": 8}


def _check_window(anchor: str, k: int, s: int) -> None:
    if anchor == "center":
        if k < 3 or k % 2 == 0:
            raise ValueError(f"anchor='center' needs an odd window >= 3, got {k}")
    elif k < s:
        raise ValueError(f"window ({k}) must be >= stride ({s})")


def _pad(x: torch.Tensor, lo: int, hi: int, mode: str) -> torch.Tensor:
    if lo == 0 and hi == 0:
        return x
    H, W = x.shape[-2:]
    if mode == "reflect" and max(lo, hi) >= min(H, W):
        mode = "replicate"  # reflect needs pad < size; tiny deep feature maps
    return F.pad(x, (lo, hi, lo, hi), mode=mode)


def soft_swahe_rank(
    x: torch.Tensor,
    tau: torch.Tensor | float,
    window: int | None = None,
    stride: int = 2,
    eps: float = 1e-4,
    pad_mode: str = "reflect",
    anchor: str = "center",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Functional core. Returns (anchor_values, rank), both (B, C, H//stride, W//stride),
    so the output grid always matches F.max_pool2d(x, stride)."""
    if x.dim() != 4:
        raise ValueError(f"expected (B, C, H, W), got shape {tuple(x.shape)}")
    if anchor not in _ANCHORS:
        raise ValueError(f"anchor must be one of {_ANCHORS}, got {anchor!r}")
    s = int(stride)
    k = _DEFAULT_WINDOW[anchor] if window is None else int(window)
    _check_window(anchor, k, s)
    H, W = x.shape[-2:]
    if H < s or W < s:
        raise ValueError(f"spatial size {H}x{W} is smaller than stride {s}")
    Ho, Wo = H // s, W // s

    if anchor == "center":
        # Window for output (i, j) spans rows s*i + c - r ... s*i + c + r.
        r, c = (k - 1) // 2, (s - 1) // 2
        a = x[:, :, c : c + s * (Ho - 1) + 1 : s, c : c + s * (Wo - 1) + 1 : s]
        base = _pad(x, r, r, pad_mode)[:, :, c:, c:]
    else:
        # Window for output (i, j) spans rows s*i - (k-s)//2 ... (centered on the cell).
        a = F.max_pool2d(x, s, s) if anchor == "max" else F.avg_pool2d(x, s, s)
        p = k - s
        base = _pad(x, p // 2, p - p // 2, pad_mode)

    # Window statistics in at least float32 (E[x^2] - E[x]^2 is cancellation-prone
    # in fp16/bf16); float64 inputs stay float64.
    b32 = base.float() if base.dtype in (torch.float16, torch.bfloat16) else base
    mean = F.avg_pool2d(b32, k, s)[..., :Ho, :Wo]
    var = (F.avg_pool2d(b32 * b32, k, s)[..., :Ho, :Wo] - mean * mean).clamp_min(0.0)
    denom = (tau * torch.sqrt(var + eps)).to(x.dtype)

    # Accumulate over the k*k window offsets instead of materializing an unfold
    # tensor: forward memory stays O(output). (Autograd still keeps one tensor per
    # offset; pass checkpoint=True on the module to drop those too.)
    acc = torch.zeros_like(a)
    h_span, w_span = s * (Ho - 1) + 1, s * (Wo - 1) + 1
    for dy in range(k):
        for dx in range(k):
            nb = base[:, :, dy : dy + h_span : s, dx : dx + w_span : s]
            acc = acc + torch.sigmoid((a - nb) / denom)
    return a, acc / (k * k)


class SoftSWAHEPool2d(nn.Module):
    """Drop-in replacement for nn.MaxPool2d(stride) in a U-Net encoder.

    Args:
        channels: required when tau_per_channel=True (and handy for out_channels()).
        anchor: "center" (true strided AHE), "max" or "mean"; see module docstring.
        window: neighborhood size k. Default 7 for "center" (must be odd),
            8 for "max"/"mean" (window - stride even keeps it symmetric).
        stride: downsampling factor (2 for a standard U-Net).
        tau: initial temperature, in units of the local std.
        learn_tau: make tau a trainable parameter.
        tau_per_channel: one tau per channel instead of a shared scalar.
        tau_min: hard floor on tau, keeps the sigmoid from saturating into a step
            function with vanishing gradients.
        mode: "rank"   -> rank only              (C channels; discards magnitude)
              "concat" -> [anchor, rank]         (2C channels; recommended default)
              "gate"   -> anchor * rank          (C channels)
        eps: added to the window variance; also sets the noise floor in flat regions.
        pad_mode: "reflect" (falls back to "replicate" on tiny maps), "replicate", ...
        checkpoint: recompute the rank in backward to save activation memory.
    """

    def __init__(
        self,
        channels: int | None = None,
        anchor: str = "center",
        window: int | None = None,
        stride: int = 2,
        tau: float = 0.5,
        learn_tau: bool = True,
        tau_per_channel: bool = False,
        tau_min: float = 0.05,
        mode: str = "concat",
        eps: float = 1e-4,
        pad_mode: str = "reflect",
        checkpoint: bool = False,
    ):
        super().__init__()
        if mode not in _MODES:
            raise ValueError(f"mode must be one of {_MODES}, got {mode!r}")
        if anchor not in _ANCHORS:
            raise ValueError(f"anchor must be one of {_ANCHORS}, got {anchor!r}")
        if tau <= tau_min:
            raise ValueError(f"tau ({tau}) must be > tau_min ({tau_min})")
        if tau_per_channel and channels is None:
            raise ValueError("tau_per_channel=True requires channels")
        window = _DEFAULT_WINDOW[anchor] if window is None else int(window)
        _check_window(anchor, window, stride)

        self.channels, self.anchor, self.window, self.stride = channels, anchor, window, stride
        self.mode, self.eps, self.pad_mode = mode, eps, pad_mode
        self.tau_min, self.use_checkpoint = tau_min, checkpoint

        # tau = tau_min + exp(raw), initialized so tau == `tau` at start.
        shape = (1, channels, 1, 1) if tau_per_channel else ()
        self.raw_tau = nn.Parameter(torch.full(shape, math.log(tau - tau_min)),
                                    requires_grad=learn_tau)

    @property
    def tau(self) -> torch.Tensor:
        return self.tau_min + self.raw_tau.exp()

    def out_channels(self, in_channels: int | None = None) -> int:
        c = self.channels if in_channels is None else in_channels
        if c is None:
            raise ValueError("pass in_channels or construct with channels=")
        return 2 * c if self.mode == "concat" else c

    def _rank(self, x: torch.Tensor, raw_tau: torch.Tensor):
        tau = self.tau_min + raw_tau.exp()
        return soft_swahe_rank(x, tau, self.window, self.stride, self.eps,
                               self.pad_mode, self.anchor)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.channels is not None and x.shape[1] != self.channels:
            raise ValueError(f"expected {self.channels} channels, got {x.shape[1]}")
        if self.use_checkpoint and self.training and torch.is_grad_enabled():
            a, rank = _checkpoint(self._rank, x, self.raw_tau, use_reentrant=False)
        else:
            a, rank = self._rank(x, self.raw_tau)

        if self.mode == "rank":
            return rank
        if self.mode == "gate":
            return a * rank
        return torch.cat([a, rank], dim=1)

    def extra_repr(self) -> str:
        tau = self.tau.detach()
        tau_s = f"{tau.item():.3f}" if tau.numel() == 1 else f"per-channel(mean={tau.mean().item():.3f})"
        return (
            f"channels={self.channels}, anchor={self.anchor!r}, window={self.window}, "
            f"stride={self.stride}, tau={tau_s}, mode={self.mode!r}, "
            f"checkpoint={self.use_checkpoint}"
        )