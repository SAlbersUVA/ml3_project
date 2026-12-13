"""Every whole-plane segmentation model the app can train, in one place.

Each model takes a (B, 1, H, W) image and returns (B, 1, H, W) logits, so they all
share the same training loop (unet_train.py), predictions, Dice score and saving.
"""
import torch

MODELS = {                      # name used by the app -> label shown in the app
    "unet": "U-Net",
    "swahe": "U-Net + SWAHE pooling",
    "convnext": "ConvNeXt-UNet",
    "convnext_swahe": "ConvNeXt-UNet + SWAHE pooling",
    "swin": "Swin-UNet",
    "vit": "Vision transformer",
}
TRANSFORMERS = ("swin", "vit")


def build(name, config):
    """A fresh model from the app's settings (also used to rebuild saved models).
    Settings a model doesn't use are ignored, and missing ones get defaults."""
    base = int(config.get("base", 16))
    if name in ("unet", "swahe"):
        from unet import UNet
        return UNet(base=base, pool="swahe" if name == "swahe" else "max",
                    swahe_mode=config.get("swahe_mode", "rank"))
    if name in ("convnext", "convnext_swahe"):
        from convnext_unet import ConvNeXtUNet
        if name == "convnext_swahe":
            return ConvNeXtUNet(base=base, pool="swahe", swahe_mode=config.get("swahe_mode", "rank"))
        return ConvNeXtUNet(base=base)
    if name == "swin":
        from swin_unet import SwinUNet
        return SwinUNet()
    if name == "vit":
        from vit_seg import ViTSeg
        return ViTSeg()
    raise ValueError(f"unknown model {name!r}")


def optimizer(name, net, lr, steps):
    """(optimizer, warm-up steps, gradient clipping limit or None) for each model.
    U-Nets use Adam as before. ConvNeXt and the transformers use AdamW with weight
    decay on the weight matrices only; the transformers also ramp the learning rate
    up over the first steps and clip large gradients, which keeps them stable."""
    if name in ("unet", "swahe"):
        return torch.optim.Adam(net.parameters(), lr=lr), 0, None
    decay = [p for n, p in net.named_parameters() if p.ndim >= 2 and n != "pos"]
    no_decay = [p for n, p in net.named_parameters() if p.ndim < 2 or n == "pos"]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.05},
                             {"params": no_decay, "weight_decay": 0.0}], lr=lr)
    if name in TRANSFORMERS:
        return opt, min(50, max(1, steps // 10)), 1.0
    return opt, 0, None