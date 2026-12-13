"""A vision transformer (ViT) for segmentation, sized to train on a CPU.

The image is cut into p x p patches (default 8 x 8). Each patch becomes one token,
a learned position embedding is added, and a stack of transformer blocks lets every
token attend to every other token, so each patch sees the whole crop from the first
layer on. The tokens are then put back on their grid and a small convolutional
decoder upsamples them 2x at a time back to full resolution (the SETR "progressive
upsampling" design, Zheng et al. 2021).

    model = ViTSeg(patch=8, dim=128, depth=6, heads=4)
    logits = model(x)            # x: (B, 1, H, W), H and W multiples of the patch size

With skip=True a light full-resolution conv branch is added next to the decoder, to
put back fine detail (thin walls, small gaps) that 8 x 8 patches blur.

The position embedding is learned for a reference grid (training crops, 128 / 8 = 16
x 16) and resized smoothly when a different input size is used, such as a whole
300 x 300 plane at validation time.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class Block(nn.Module):
    """Pre-norm transformer block: self-attention, then an MLP, each with a residual."""

    def __init__(self, dim, heads, mlp_ratio=4.0, dropout=0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, dim), nn.Dropout(dropout))

    def forward(self, x):
        h = self.norm1(x)
        x = x + self.attn(h, h, h, need_weights=False)[0]
        return x + self.mlp(self.norm2(x))


def up_block(c_in, c_out):
    """Upsample 2x, then conv + batch norm + ReLU."""
    return nn.Sequential(
        nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
        nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
    )


class ViTSeg(nn.Module):
    def __init__(self, patch=8, dim=128, depth=6, heads=4, mlp_ratio=4.0, dropout=0.0,
                 ref_size=128, skip=False, in_ch=1):
        super().__init__()
        if patch & (patch - 1) or patch < 2:
            raise ValueError("patch must be a power of 2 (2, 4, 8, 16, ...)")
        if dim % heads:
            raise ValueError("dim must be divisible by heads")
        self.patch = patch
        self.size_multiple = patch          # inputs must be a multiple of this
        self.skip = skip

        self.embed = nn.Conv2d(in_ch, dim, patch, stride=patch)
        g = ref_size // patch
        self.pos = nn.Parameter(torch.zeros(1, dim, g, g))
        nn.init.trunc_normal_(self.pos, std=0.02)
        self.blocks = nn.ModuleList(Block(dim, heads, mlp_ratio, dropout) for _ in range(depth))
        self.norm = nn.LayerNorm(dim)

        # Progressive upsampling: halve the channels each 2x step, never below 16.
        n_up = int(math.log2(patch))
        chans = [dim] + [max(16, dim // 2 ** (i + 1)) for i in range(n_up)]
        self.decoder = nn.Sequential(*[up_block(chans[i], chans[i + 1]) for i in range(n_up)])
        head_in = chans[-1]
        if skip:
            self.detail = nn.Sequential(
                nn.Conv2d(in_ch, 16, 3, padding=1, bias=False), nn.BatchNorm2d(16), nn.ReLU(inplace=True),
                nn.Conv2d(16, 16, 3, padding=1, bias=False), nn.BatchNorm2d(16), nn.ReLU(inplace=True),
            )
            self.fuse = nn.Sequential(
                nn.Conv2d(head_in + 16, head_in, 3, padding=1, bias=False),
                nn.BatchNorm2d(head_in), nn.ReLU(inplace=True),
            )
        self.head = nn.Conv2d(head_in, 1, 1)
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, x):
        B, _, H, W = x.shape
        if H % self.patch or W % self.patch:
            raise ValueError(f"input {H}x{W} must be a multiple of the patch size {self.patch}")
        t = self.embed(x)                                         # (B, dim, H/p, W/p)
        gh, gw = t.shape[-2:]
        pos = self.pos
        if pos.shape[-2:] != (gh, gw):
            pos = F.interpolate(pos, size=(gh, gw), mode="bicubic", align_corners=False)
        t = (t + pos).flatten(2).transpose(1, 2)                  # (B, tokens, dim)
        for blk in self.blocks:
            t = blk(t)
        t = self.norm(t).transpose(1, 2).reshape(B, -1, gh, gw)  # back onto the grid
        y = self.decoder(t)                                       # (B, c, H, W)
        if self.skip:
            y = self.fuse(torch.cat([y, self.detail(x)], 1))
        return self.head(y)

    def swahe_taus(self):
        return {}                                                  # no SWAHE layers here
