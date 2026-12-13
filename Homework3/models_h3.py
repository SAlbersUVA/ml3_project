"""One place that builds every model type from its settings, so training, the teacher
and the prediction script all rebuild a model the same way.

Model names (the folder names in a run):
    max, swahe      your U-Net with max pooling / SWAHE pooling
    convnext        ConvNeXt-UNet
    vit             vision transformer
    swin            Swin-UNet
    vit_kd, swin_kd the same transformers trained with a teacher (distillation)
"""
from convnext_h3 import ConvNeXtUNet
from swin_h3 import SwinUNet
from unet_h3 import UNet
from vit_h3 import ViTSeg

ARCHS = ("max", "swahe", "convnext", "vit", "swin")
STUDENTS = ("vit", "swin")                       # can be trained with a teacher
VARIANTS = ARCHS + tuple(f"{s}_kd" for s in STUDENTS)
TRANSFORMERS = ("vit", "swin")

LABELS = {
    "max": "U-Net, max pool", "swahe": "U-Net, SWAHE pool", "convnext": "ConvNeXt-UNet",
    "vit": "Vision transformer", "swin": "Swin-UNet",
    "vit_kd": "Vision transformer + teacher", "swin_kd": "Swin-UNet + teacher",
}


def arch_of(variant):
    """'swin_kd' -> 'swin'."""
    return variant[:-3] if variant.endswith("_kd") else variant


def swin_heads(dim):
    """Attention heads at the three Swin levels: 16 channels per head."""
    h = max(1, dim // 16)
    return (h, 2 * h, 4 * h)


def make_model(variant, cfg):
    """Build a model from a settings dict (train_h3.py's arguments, as saved in checkpoints).
    Older checkpoints may lack newer settings, so every lookup has a default."""
    arch = arch_of(variant)
    g = cfg.get
    if arch == "convnext":
        return ConvNeXtUNet(base=g("base", 16), depth=g("convnext_depth", 2),
                            kernel=g("convnext_kernel", 7), layer_scale=g("convnext_layer_scale", 0.1))
    if arch == "vit":
        return ViTSeg(patch=g("vit_patch", 8), dim=g("vit_dim", 128), depth=g("vit_depth", 6),
                      heads=g("vit_heads", 4), ref_size=g("crop", 128), skip=g("vit_skip", False))
    if arch == "swin":
        dim = g("swin_dim", 48)
        return SwinUNet(dim=dim, window=g("swin_window", 8), depth=g("swin_depth", 2), heads=swin_heads(dim))
    if arch in ("max", "swahe"):
        return UNet(base=g("base", 16), pool=arch, swahe_mode=g("swahe_mode", "rank"),
                    swahe_window=g("swahe_window", 7), swahe_tau=g("swahe_tau", 0.5))
    raise ValueError(f"unknown model {variant!r}")
