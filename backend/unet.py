import torch
import torch.nn as nn

from swahe_pool import SoftSWAHEPool2d


class doubleconv(nn.Module):
    def __init__(self, c_in, c_out):
        super().__init__()
        self.net=nn.Sequential(
            nn.Conv2d(c_in, c_out, 3, padding=1),
            nn.BatchNorm2d(c_out),
            nn.ReLU(inplace=True),
            nn.Conv2d(c_out, c_out, 3, padding=1),
            nn.BatchNorm2d(c_out),
            nn.ReLU(inplace=True),
        )
    def forward(self,x):
        return self.net(x)


class UNet(nn.Module):
    """The U-Net. pool="max" is the original model (2x2 max pooling, and its saved
    weights load unchanged); pool="swahe" swaps each max pool for SWAHE pooling."""

    def __init__(self, base=16, pool="max", swahe_mode="rank", swahe_window=7, swahe_tau=0.5):
        super().__init__()
        self.size_multiple = 8      # three 2x poolings
        self.d1=doubleconv(1, base)
        self.d2=doubleconv(base,base*2)
        self.d3=doubleconv(base*2,base*4)
        self.bottom=doubleconv(base*4, base*8)
        self.up3=nn.ConvTranspose2d(base*8, base*4, 2, stride=2)
        self.u3=doubleconv(base*8, base*4)
        self.up2=nn.ConvTranspose2d(base*4, base*2, 2, stride=2)
        self.u2 = doubleconv(base * 4, base * 2)
        self.up1 = nn.ConvTranspose2d(base * 2, base, 2, stride=2)
        self.u1 = doubleconv(base * 2, base)
        self.out = nn.Conv2d(base, 1, 1)

        def make_pool(ch):
            if pool == "max":
                return nn.MaxPool2d(2)
            return SoftSWAHEPool2d(ch, anchor="center", window=swahe_window, stride=2,
                                   tau=swahe_tau, mode=swahe_mode)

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

def dice_loss(logits, target):
    """0 when the predicted mask matches the painted mask perfectly, up to 1 when it doesn't overlap."""
    p = torch.sigmoid(logits)
    inter = (p * target).sum((1, 2, 3))
    denom = p.sum((1, 2, 3)) + target.sum((1, 2, 3))
    return 1 - ((2 * inter + 1) / (denom + 1)).mean()