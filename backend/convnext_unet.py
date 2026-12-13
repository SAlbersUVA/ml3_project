"""A ConvNeXt-UNet for segmentation, sized to train on a CPU.

Same U shape, resolutions and channel widths as your U-Net (16, 32, 64, 128 channels
at 1, 1/2, 1/4, 1/8 resolution), but built from ConvNeXt blocks (Liu et al. 2022,
"A ConvNet for the 2020s") instead of plain 3x3 conv blocks:

    ConvNeXt block:  x -> 7x7 depthwise conv -> LayerNorm -> 1x1 conv (C -> 4C) -> GELU
                       -> 1x1 conv (4C -> C) -> x layer scale -> + x

Downsampling between levels is ConvNeXt-style (LayerNorm, then a 2x2 conv with
stride 2) instead of max pooling. With pool="swahe" it is SWAHE pooling instead:
the soft-rank SWAHE layer halves the size (as it replaced max pooling in the U-Net),
then LayerNorm and a 1x1 conv widen the channels, which the strided conv did before. The decoder upsamples with a 2x2 transposed conv,
concatenates the skip connection, mixes it with a 1x1 conv, and applies ConvNeXt
blocks. This is close to MedNeXt (Roy et al. 2023), which uses ConvNeXt blocks in a
U-Net for medical images.

    model = ConvNeXtUNet(base=16, depth=2)
    model = ConvNeXtUNet(base=16, depth=2, pool="swahe", swahe_mode="gate")
    logits = model(x)            # x: (B, 1, H, W), H and W multiples of 8
"""
import torch
import torch.nn as nn

from swahe_pool import SoftSWAHEPool2d


class LayerNorm2d(nn.LayerNorm):
    """LayerNorm over the channels of a (B, C, H, W) map, as ConvNeXt uses it."""

    def forward(self, x):
        return super().forward(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class ConvNeXtBlock(nn.Module):
    def __init__(self, dim, kernel=7, layer_scale=0.1):
        super().__init__()
        self.dw = nn.Conv2d(dim, dim, kernel, padding=kernel // 2, groups=dim)   # spatial mixing
        self.norm = nn.LayerNorm(dim)
        self.pw1 = nn.Linear(dim, 4 * dim)                                         # channel mixing
        self.act = nn.GELU()
        self.pw2 = nn.Linear(4 * dim, dim)
        self.gamma = nn.Parameter(torch.full((dim,), float(layer_scale)))

    def forward(self, x):
        h = self.dw(x).permute(0, 2, 3, 1)                   # channels last for LayerNorm / Linear
        h = self.pw2(self.act(self.pw1(self.norm(h))))
        return x + (self.gamma * h).permute(0, 3, 1, 2)


def stage(dim, depth, kernel, layer_scale):
    return nn.Sequential(*[ConvNeXtBlock(dim, kernel, layer_scale) for _ in range(depth)])


class Down(nn.Module):
    """ConvNeXt downsampling: LayerNorm + 2x2 conv, stride 2 (half size, more channels)."""

    def __init__(self, c_in, c_out):
        super().__init__()
        self.net = nn.Sequential(LayerNorm2d(c_in), nn.Conv2d(c_in, c_out, 2, stride=2))

    def forward(self, x):
        return self.net(x)


class SWAHEDown(nn.Module):
    """SWAHE downsampling: soft-rank SWAHE pooling (7x7 window, center anchor, stride 2)
    halves the size, then LayerNorm + 1x1 conv change C_in -> C_out channels."""

    def __init__(self, c_in, c_out, mode="rank", window=7, tau=0.5):
        super().__init__()
        self.pool = SoftSWAHEPool2d(c_in, anchor="center", window=window, stride=2, tau=tau, mode=mode)
        self.norm = LayerNorm2d(c_in)
        self.proj = nn.Conv2d(c_in, c_out, 1)

    def forward(self, x):
        return self.proj(self.norm(self.pool(x)))


class Up(nn.Module):
    """2x2 transposed conv up, concatenate the skip, 1x1 conv to mix, then ConvNeXt blocks."""

    def __init__(self, c_in, c_out, depth, kernel, layer_scale):
        super().__init__()
        self.up = nn.ConvTranspose2d(c_in, c_out, 2, stride=2)
        self.mix = nn.Sequential(nn.Conv2d(2 * c_out, c_out, 1), LayerNorm2d(c_out))
        self.blocks = stage(c_out, depth, kernel, layer_scale)

    def forward(self, x, skip):
        return self.blocks(self.mix(torch.cat([self.up(x), skip], 1)))


class ConvNeXtUNet(nn.Module):
    def __init__(self, base=16, depth=2, kernel=7, layer_scale=0.1, in_ch=1,
                 pool="conv", swahe_mode="rank", swahe_window=7, swahe_tau=0.5):
        super().__init__()
        c1, c2, c3, c4 = base, base * 2, base * 4, base * 8
        if pool == "swahe":
            Down_ = lambda a, b: SWAHEDown(a, b, swahe_mode, swahe_window, swahe_tau)
        else:
            Down_ = Down                                     # ConvNeXt's own strided conv
        self.size_multiple = 8                               # three 2x downsamplings
        self.stem = nn.Sequential(nn.Conv2d(in_ch, c1, 3, padding=1), LayerNorm2d(c1))
        self.enc1 = stage(c1, depth, kernel, layer_scale)    # full resolution
        self.down1, self.enc2 = Down_(c1, c2), stage(c2, depth, kernel, layer_scale)   # 1/2
        self.down2, self.enc3 = Down_(c2, c3), stage(c3, depth, kernel, layer_scale)   # 1/4
        self.down3, self.bottom = Down_(c3, c4), stage(c4, depth, kernel, layer_scale)  # 1/8
        self.up3 = Up(c4, c3, depth, kernel, layer_scale)
        self.up2 = Up(c3, c2, depth, kernel, layer_scale)
        self.up1 = Up(c2, c1, depth, kernel, layer_scale)
        self.out = nn.Sequential(LayerNorm2d(c1), nn.Conv2d(c1, 1, 1))
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d, nn.Linear)):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self, x):
        H, W = x.shape[-2:]
        if H % 8 or W % 8:
            raise ValueError(f"input {H}x{W} must be a multiple of 8")
        c1 = self.enc1(self.stem(x))
        c2 = self.enc2(self.down1(c1))
        c3 = self.enc3(self.down2(c2))
        b = self.bottom(self.down3(c3))
        x = self.up3(b, c3)
        x = self.up2(x, c2)
        x = self.up1(x, c1)
        return self.out(x)

    def swahe_taus(self):
        """The learned temperature of each SWAHE layer (empty with the strided-conv downsampling)."""
        return {n: float(d.pool.tau.detach()) for n, d in
                (("down1", self.down1), ("down2", self.down2), ("down3", self.down3))
                if isinstance(d, SWAHEDown)}