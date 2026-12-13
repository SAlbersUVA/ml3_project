"""A small Swin-UNet for segmentation, sized to train on a CPU.

Swin Transformer (Liu et al. 2021) computes attention inside small windows of tokens
instead of across the whole image, and shifts the windows by half a window in every
second block so information can cross window borders. Patch merging between stages
builds a multi-scale pyramid like a CNN encoder. Swin-Unet (Cao et al. 2021) mirrors
that pyramid in a decoder with skip connections, like a U-Net.

Layout for a 128 x 128 crop (C = dim, default 48):

    input 1 x 128 x 128
    patch embed 4x4        ->  C  x 32 x 32   encoder stage 1 (2 Swin blocks)  -- skip 1
    patch merge            -> 2C  x 16 x 16   encoder stage 2 (2 Swin blocks)  -- skip 2
    patch merge            -> 4C  x  8 x  8   bottleneck      (2 Swin blocks)
    patch expand + skip 2  -> 2C  x 16 x 16   decoder stage   (2 Swin blocks)
    patch expand + skip 1  ->  C  x 32 x 32   decoder stage   (2 Swin blocks)
    final expand 4x        ->  C  x 128 x 128 -> 1x1 conv -> 1 x 128 x 128 logits

    model = SwinUNet(dim=48, window=8)
    logits = model(x)            # x: (B, 1, H, W), H and W multiples of 16

Inputs that don't fill a whole number of windows (a full 300 x 300 plane, padded to
304) are padded inside each block and cropped back.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


# ----------------------------------------------------------------------------- windows
def window_partition(x, ws):
    """(B, H, W, C) -> (B * windows, ws*ws, C)."""
    B, H, W, C = x.shape
    x = x.view(B, H // ws, ws, W // ws, ws, C).permute(0, 1, 3, 2, 4, 5)
    return x.reshape(-1, ws * ws, C)


def window_reverse(w, ws, B, H, W):
    """(B * windows, ws*ws, C) -> (B, H, W, C)."""
    C = w.shape[-1]
    x = w.view(B, H // ws, W // ws, ws, ws, C).permute(0, 1, 3, 2, 4, 5)
    return x.reshape(B, H, W, C)


class WindowAttention(nn.Module):
    """Multi-head self-attention within one window, with a learned bias for each
    relative offset between two tokens (instead of absolute position embeddings)."""

    def __init__(self, dim, heads, ws):
        super().__init__()
        self.heads, self.ws = heads, ws
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.bias_table = nn.Parameter(torch.zeros((2 * ws - 1) ** 2, heads))
        nn.init.trunc_normal_(self.bias_table, std=0.02)
        coords = torch.stack(torch.meshgrid(torch.arange(ws), torch.arange(ws), indexing="ij")).flatten(1)
        rel = (coords[:, :, None] - coords[:, None, :]).permute(1, 2, 0) + (ws - 1)
        self.register_buffer("bias_index", rel[..., 0] * (2 * ws - 1) + rel[..., 1], persistent=False)

    def forward(self, x, mask=None):
        Bw, N, C = x.shape                                    # N = ws * ws tokens per window
        q, k, v = self.qkv(x).view(Bw, N, 3, self.heads, C // self.heads).permute(2, 0, 3, 1, 4)
        bias = self.bias_table[self.bias_index.view(-1)].view(N, N, -1).permute(2, 0, 1)
        bias = bias.unsqueeze(0)                              # (1, heads, N, N)
        if mask is not None:                                  # (windows, N, N), shifted blocks only
            nw = mask.shape[0]
            bias = (bias + mask.unsqueeze(1)).repeat(Bw // nw, 1, 1, 1)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        return self.proj(out.transpose(1, 2).reshape(Bw, N, C))


class SwinBlock(nn.Module):
    """Window attention + MLP, each with a residual. shift=True moves the window grid by
    half a window first, so tokens near a window edge meet their other neighbours."""

    def __init__(self, dim, heads, ws, shift):
        super().__init__()
        self.ws, self.shift = ws, ws // 2 if shift else 0
        self.norm1 = nn.LayerNorm(dim)
        self.attn = WindowAttention(dim, heads, ws)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))
        self._masks = {}

    def _shift_mask(self, Hp, Wp, device):
        """Tokens rolled in from the opposite edge must not attend to each other."""
        key = (Hp, Wp, device)
        if key not in self._masks:
            ws, s = self.ws, self.shift
            region = torch.zeros(1, Hp, Wp, 1, device=device)
            n = 0
            for hs in (slice(0, -ws), slice(-ws, -s), slice(-s, None)):
                for wsl in (slice(0, -ws), slice(-ws, -s), slice(-s, None)):
                    region[:, hs, wsl] = n
                    n += 1
            r = window_partition(region, ws).squeeze(-1)      # (windows, N)
            m = r[:, None, :] != r[:, :, None]
            self._masks[key] = torch.zeros(m.shape, device=device).masked_fill(m, float("-inf"))
        return self._masks[key]

    def forward(self, x, H, W):
        B, L, C = x.shape
        ws = self.ws
        h = self.norm1(x).view(B, H, W, C)
        ph, pw = (-H) % ws, (-W) % ws                          # pad to whole windows
        if ph or pw:
            h = F.pad(h, (0, 0, 0, pw, 0, ph))
        Hp, Wp = H + ph, W + pw
        shift = self.shift if (Hp > ws or Wp > ws) else 0      # one window: nothing to shift
        mask = None
        if shift:
            h = torch.roll(h, (-shift, -shift), dims=(1, 2))
            mask = self._shift_mask(Hp, Wp, x.device)
        h = window_reverse(self.attn(window_partition(h, ws), mask), ws, B, Hp, Wp)
        if shift:
            h = torch.roll(h, (shift, shift), dims=(1, 2))
        x = x + h[:, :H, :W].reshape(B, L, C)
        return x + self.mlp(self.norm2(x))


class Stage(nn.Module):
    """`depth` Swin blocks, alternating regular and shifted windows."""

    def __init__(self, dim, heads, ws, depth):
        super().__init__()
        self.blocks = nn.ModuleList(SwinBlock(dim, heads, ws, shift=i % 2 == 1) for i in range(depth))

    def forward(self, x, H, W):
        for b in self.blocks:
            x = b(x, H, W)
        return x


# ----------------------------------------------------------------------------- resolution changes
class PatchMerge(nn.Module):
    """2x2 neighbouring tokens -> 1 token: half the resolution, twice the channels."""

    def __init__(self, dim):
        super().__init__()
        self.norm = nn.LayerNorm(4 * dim)
        self.reduce = nn.Linear(4 * dim, 2 * dim, bias=False)

    def forward(self, x, H, W):
        B, _, C = x.shape
        x = x.view(B, H, W, C)
        x = torch.cat([x[:, 0::2, 0::2], x[:, 1::2, 0::2], x[:, 0::2, 1::2], x[:, 1::2, 1::2]], -1)
        return self.reduce(self.norm(x.view(B, -1, 4 * C))), H // 2, W // 2


class PatchExpand(nn.Module):
    """1 token -> f x f tokens: f times the resolution, channels divided by `out_div`."""

    def __init__(self, dim, f=2, out_div=2):
        super().__init__()
        self.f, self.out = f, dim // out_div
        self.expand = nn.Linear(dim, f * f * self.out, bias=False)
        self.norm = nn.LayerNorm(self.out)

    def forward(self, x, H, W):
        B, f, c = x.shape[0], self.f, self.out
        x = self.expand(x).view(B, H, W, f, f, c).permute(0, 1, 3, 2, 4, 5)
        return self.norm(x.reshape(B, H * f * W * f, c)), H * f, W * f


# ----------------------------------------------------------------------------- the network
class SwinUNet(nn.Module):
    def __init__(self, dim=48, window=8, depth=2, heads=(3, 6, 12), patch=4, in_ch=1):
        super().__init__()
        if patch != 4:
            raise ValueError("this Swin-UNet uses 4 x 4 patches")
        self.size_multiple = patch * 4                          # two merges after the 4x4 patches
        C = dim
        self.embed = nn.Conv2d(in_ch, C, patch, stride=patch)
        self.embed_norm = nn.LayerNorm(C)

        self.enc1 = Stage(C, heads[0], window, depth)
        self.merge1 = PatchMerge(C)
        self.enc2 = Stage(2 * C, heads[1], window, depth)
        self.merge2 = PatchMerge(2 * C)
        self.bottleneck = Stage(4 * C, heads[2], window, depth)

        self.up2 = PatchExpand(4 * C)                           # 4C -> 2C, 2x
        self.cat2 = nn.Linear(4 * C, 2 * C)                     # [up, skip2] -> 2C
        self.dec2 = Stage(2 * C, heads[1], window, depth)
        self.up1 = PatchExpand(2 * C)                           # 2C -> C, 2x
        self.cat1 = nn.Linear(2 * C, C)                         # [up, skip1] -> C
        self.dec1 = Stage(C, heads[0], window, depth)
        self.final = PatchExpand(C, f=patch, out_div=1)         # C -> C, 4x, back to pixels
        self.head = nn.Conv2d(C, 1, 1)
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
        if H % self.size_multiple or W % self.size_multiple:
            raise ValueError(f"input {H}x{W} must be a multiple of {self.size_multiple}")
        t = self.embed(x)
        h, w = t.shape[-2:]
        t = self.embed_norm(t.flatten(2).transpose(1, 2))       # (B, tokens, C)

        s1 = self.enc1(t, h, w)
        t, h2, w2 = self.merge1(s1, h, w)
        s2 = self.enc2(t, h2, w2)
        t, h3, w3 = self.merge2(s2, h2, w2)
        t = self.bottleneck(t, h3, w3)

        t, _, _ = self.up2(t, h3, w3)
        t = self.dec2(self.cat2(torch.cat([t, s2], -1)), h2, w2)
        t, _, _ = self.up1(t, h2, w2)
        t = self.dec1(self.cat1(torch.cat([t, s1], -1)), h, w)
        t, H2, W2 = self.final(t, h, w)
        return self.head(t.transpose(1, 2).reshape(B, -1, H2, W2))

    def swahe_taus(self):
        return {}                                                # no SWAHE layers here
