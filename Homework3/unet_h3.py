"""Your U-Net, unchanged except for one switch: pool="max" (the original) or
pool="swahe" (each 2x2 max pool replaced by SoftSWAHEPool2d).

With pool="max" this is exactly the model you gave me: same layers, same names,
same parameters (MaxPool2d has none, so state_dicts are interchangeable).
SWAHE runs in a channel-preserving mode ("rank" or "gate"), so every conv block
keeps its original channel counts.

Input height and width must be divisible by 8 (three 2x pools, no decoder padding).
"""
import torch
import torch.nn as nn

from swahe_pool import SoftSWAHEPool2d


class doubleconv(nn.Module):
    def __init__(self, c_in, c_out):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(c_in, c_out, 3, padding=1),
            nn.BatchNorm2d(c_out),
            nn.ReLU(inplace=True),
            nn.Conv2d(c_out, c_out, 3, padding=1),
            nn.BatchNorm2d(c_out),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class UNet(nn.Module):
    def __init__(self, base=16, pool="max", swahe_mode="rank", swahe_window=7,
                 swahe_tau=0.5, swahe_checkpoint=False):
        super().__init__()
        if pool not in ("max", "swahe"):
            raise ValueError(f"pool must be 'max' or 'swahe', got {pool!r}")
        if swahe_mode not in ("rank", "gate"):
            raise ValueError("swahe_mode must be 'rank' or 'gate' (channel-preserving)")
        self.pool_type = pool

        self.d1 = doubleconv(1, base)
        self.d2 = doubleconv(base, base * 2)
        self.d3 = doubleconv(base * 2, base * 4)
        self.bottom = doubleconv(base * 4, base * 8)
        self.up3 = nn.ConvTranspose2d(base * 8, base * 4, 2, stride=2)
        self.u3 = doubleconv(base * 8, base * 4)
        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, 2, stride=2)
        self.u2 = doubleconv(base * 4, base * 2)
        self.up1 = nn.ConvTranspose2d(base * 2, base, 2, stride=2)
        self.u1 = doubleconv(base * 2, base)
        self.out = nn.Conv2d(base, 1, 1)

        def make_pool(ch):
            if pool == "max":
                return nn.MaxPool2d(2)
            return SoftSWAHEPool2d(ch, anchor="center", window=swahe_window, stride=2,
                                   tau=swahe_tau, mode=swahe_mode,
                                   checkpoint=swahe_checkpoint)

        self.p1, self.p2, self.p3 = make_pool(base), make_pool(base * 2), make_pool(base * 4)

    def forward(self, x):
        c1 = self.d1(x)
        c2 = self.d2(self.p1(c1))
        c3 = self.d3(self.p2(c2))
        b = self.bottom(self.p3(c3))
        x = self.u3(torch.cat([self.up3(b), c3], 1))
        x = self.u2(torch.cat([self.up2(x), c2], 1))
        x = self.u1(torch.cat([self.up1(x), c1], 1))
        return self.out(x)

    def swahe_taus(self):
        """{'p1': tau, ...} for logging; empty for the max-pool model."""
        return {name: float(p.tau.detach().mean())
                for name, p in (("p1", self.p1), ("p2", self.p2), ("p3", self.p3))
                if isinstance(p, SoftSWAHEPool2d)}