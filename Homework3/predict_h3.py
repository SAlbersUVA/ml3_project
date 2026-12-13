"""Show predictions from the trained models on chosen planes of a .sldy file.

    python predict_h3.py runs/20261109-214028                  # top 4 planes (0-3)
    python predict_h3.py runs/20261109-214028 --first 6
    python predict_h3.py runs/20261109-214028 --planes 0 10 20 30 --show

Uses best.pt of every model in the run (max, swahe, convnext, vit, swin and the *_kd students) and the same file,
capture, channel, mask and shrink factor as training (from args.json). Each row
is one plane: the image, the SlideBook mask, then each model's prediction with
its Dice score. Titles say whether the plane was used for training, for testing,
or never seen. Saves predictions.png in the run folder.
"""
from __future__ import annotations

import argparse
import json
import os

import matplotlib
import numpy as np
import torch

from data_h3 import _resolve, normalize, open_sldy, shrink
from models_h3 import LABELS, VARIANTS, make_model

COLORS = {"max": (0.33, 0.29, 0.72), "swahe": (0.85, 0.35, 0.19), "convnext": (0.83, 0.33, 0.49),
          "vit": (0.11, 0.62, 0.46), "vit_kd": (0.06, 0.43, 0.34),
          "swin": (0.22, 0.54, 0.87), "swin_kd": (0.05, 0.27, 0.49)}


def load_models(run_dir):
    models = {}
    for variant in VARIANTS:
        path = os.path.join(run_dir, variant, "best.pt")
        if not os.path.isfile(path):
            continue
        ck = torch.load(path, map_location="cpu", weights_only=False)
        net = make_model(variant, ck["config"])
        net.load_state_dict(ck["weights"])
        net.eval()
        models[variant] = (net, ck.get("step"))
    if not models:
        raise SystemExit(f"no <model>/best.pt under {run_dir}")
    return models


@torch.no_grad()
def predict(net, img):
    h, w = img.shape
    m = getattr(net, "size_multiple", 8)
    padded = np.pad(img.astype(np.float32), ((0, (-h) % m), (0, (-w) % m)), mode="reflect")
    return torch.sigmoid(net(torch.from_numpy(padded)[None, None]))[0, 0, :h, :w].numpy()


def dice(guess, truth):
    total = guess.sum() + truth.sum()
    return 1.0 if total == 0 else 2 * (guess & truth).sum() / total


def overlay(ax, img, mask, color, title):
    ax.imshow(img, cmap="gray", vmin=0, vmax=1)
    rgba = np.zeros(mask.shape + (4,))
    rgba[mask] = (*color, 0.5)
    ax.imshow(rgba)
    ax.set_title(title, fontsize=9)
    ax.axis("off")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", help="a runs/<timestamp> folder from train_h3.py")
    ap.add_argument("--data", help=".sldy file (default: the one used for training)")
    ap.add_argument("--first", type=int, default=4, help="use planes 0..N-1 (default 4)")
    ap.add_argument("--planes", type=int, nargs="+", help="explicit plane numbers instead of --first")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--no-mask", action="store_true", help="skip reading the SlideBook mask")
    ap.add_argument("--show", action="store_true", help="also open the figure in a window")
    ap.add_argument("--out", help="output image (default: <run_dir>/predictions.png)")
    a = ap.parse_args()

    with open(os.path.join(a.run_dir, "args.json")) as f:
        targs = json.load(f)
    split = {}
    sp = os.path.join(a.run_dir, "split.json")
    if os.path.isfile(sp):
        with open(sp) as f:
            s = json.load(f)
        split = {**{z: "train" for z in s["train_planes"]}, **{z: "test" for z in s["test_planes"]}}

    models = load_models(a.run_dir)
    data = a.data or targs["data"]
    factor = targs.get("downscale", 4)
    r = open_sldy(data, targs.get("sbreadfile_dir"))
    caps = [r.GetImageName(c) for c in range(r.GetNumCaptures())]
    c = _resolve(targs.get("capture", "0"), caps, "capture")
    chs = [r.GetChannelName(c, i) for i in range(r.GetNumChannels(c))]
    ch = _resolve(targs.get("image_channel", "0"), chs, "image channel")
    Z = r.GetNumZPlanes(c)
    planes = [z for z in (a.planes if a.planes else range(a.first)) if 0 <= z < Z]
    if not planes:
        raise SystemExit(f"no valid planes (the stack has Z={Z})")

    masks = {}
    names = r.GetMaskNames(c)
    if names and not a.no_mask:
        sel = _resolve(targs.get("mask"), names, "mask")
        ids = range(len(names)) if sel == "all" else [0 if sel is None else sel]
        print("reading mask (SlideBook returns the whole stack, this takes a moment)...", flush=True)
        for mi in ids:
            full = r.ReadMaskBuf(c, mi, 0, True)
            for z in planes:
                small = shrink(full[z] > 0, factor) >= 0.5
                masks[z] = small if z not in masks else masks[z] | small
            del full

    if not a.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ncol = 1 + bool(masks) + len(models)
    fig, axes = plt.subplots(len(planes), ncol, figsize=(3.1 * ncol, 3.2 * len(planes)), squeeze=False)
    for row, z in enumerate(planes):
        img = normalize(shrink(np.asarray(r.ReadImagePlaneBuf(c, 0, 0, z, ch, True)), factor))
        role = split.get(z, "never seen in training")
        ax = axes[row, 0]
        ax.imshow(img, cmap="gray", vmin=0, vmax=1)
        ax.set_title(f"plane {z} ({role})", fontsize=9)
        ax.axis("off")
        col = 1
        truth = masks.get(z)
        if masks:
            overlay(axes[row, col], img, truth if truth is not None else np.zeros_like(img, bool),
                    (0.1, 0.75, 0.4), f"SlideBook mask ({100 * truth.mean():.0f}% painted)"
                    if truth is not None else "no mask")
            col += 1
        for variant, (net, step) in models.items():
            guess = predict(net, img) >= a.threshold
            t = f"{LABELS[variant]} (best @ step {step})"
            if truth is not None:
                t += f"\nDice {dice(guess, truth):.3f}"
            overlay(axes[row, col], img, guess, COLORS[variant], t)
            col += 1
        print(f"plane {z}: done", flush=True)

    fig.tight_layout()
    out = a.out or os.path.join(a.run_dir, "predictions.png")
    fig.savefig(out, dpi=130)
    print(f"saved {out}")
    if a.show:
        plt.show()


if __name__ == "__main__":
    main()
