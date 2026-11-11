"""Train the U-Net (max pool vs SWAHE pool) on a .sldy file and its SlideBook mask,
on a CPU, the same low-memory way as ml3_project's unet_train.py:

* every painted plane is shrunk 4x (1200 x 1200 -> 300 x 300) and stored as float16
* training uses random 128 x 128 crops, batch 8, flips and 90-degree rotations
* a fixed number of steps; every --eval-every steps the training loss (average
  since the last check) and the validation loss + Dice on the held-out planes
  are logged and the loss graph is redrawn

    python train_h3.py "C:/path/file.sldy" --inspect
    python train_h3.py "C:/path/file.sldy" --z-range 40 221

Outputs in runs/<timestamp>/: split.json, max/ and swahe/ (history.csv, best.pt,
last.pt) and loss_curves.png.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from data_h3 import DOWNSCALE, inspect, load_samples, save_split, split_samples
from plot_losses import plot_run
from unet_h3 import UNet


# ----------------------------------------------------------------------------- loss (as in ml3_project/backend/losses.py)
def dice_loss(logits, target, smooth=1.0):
    p = torch.sigmoid(logits)
    tp = (p * target).sum((1, 2, 3))
    fp = (p * (1 - target)).sum((1, 2, 3))
    fn = ((1 - p) * target).sum((1, 2, 3))
    return (1 - (tp + smooth) / (tp + 0.5 * fp + 0.5 * fn + smooth)).mean()


def bce_dice(logits, target):
    return F.binary_cross_entropy_with_logits(logits, target) + dice_loss(logits, target)


# ----------------------------------------------------------------------------- batches and evaluation (as in unet_train.py)
def make_batch(train, crop, batch, rng):
    """Pick `batch` random planes, cut a random square crop from each, flip and rotate it."""
    imgs, masks = [], []
    for _ in range(batch):
        s = train[rng.integers(len(train))]
        img, mask = s["img"].astype(np.float32), s["mask"].astype(np.float32)
        h, w = img.shape
        c = min(crop, h // 8 * 8, w // 8 * 8)          # the U-Net needs sizes divisible by 8
        y, x = rng.integers(0, h - c + 1), rng.integers(0, w - c + 1)
        img, mask = img[y:y + c, x:x + c], mask[y:y + c, x:x + c]
        k = int(rng.integers(4))
        img, mask = np.rot90(img, k), np.rot90(mask, k)
        if rng.random() < 0.5:
            img, mask = img[:, ::-1], mask[:, ::-1]
        imgs.append(img.copy())
        masks.append(mask.copy())
    return torch.from_numpy(np.stack(imgs)[:, None]), torch.from_numpy(np.stack(masks)[:, None])


def plane_logits(model, img):
    """Run the U-Net on one whole (shrunk) plane: pad to a multiple of 8, crop back."""
    img = img.astype(np.float32)
    h, w = img.shape
    padded = np.pad(img, ((0, (-h) % 8), (0, (-w) % 8)), mode="reflect")
    return model(torch.from_numpy(padded)[None, None])[..., :h, :w]


@torch.no_grad()
def evaluate(model, samples):
    """Validation loss and Dice, averaged over whole held-out planes."""
    model.eval()
    losses, dices = [], []
    for s in samples:
        logits = plane_logits(model, s["img"])
        target = torch.from_numpy(s["mask"].astype(np.float32))[None, None]
        losses.append(bce_dice(logits, target).item())
        guess, truth = (logits > 0).numpy(), s["mask"] > 0
        total = guess.sum() + truth.sum()
        dices.append(1.0 if total == 0 else 2 * (guess[0, 0] & truth).sum() / total)
    return float(np.mean(losses)), float(np.mean(dices))


# ----------------------------------------------------------------------------- training
def train_variant(variant, train, test, args, run_dir):
    out = os.path.join(run_dir, variant)
    os.makedirs(out, exist_ok=True)
    torch.manual_seed(args.seed)                    # same starting weights for both variants
    rng = np.random.default_rng(args.seed)          # same crops for both variants
    model = UNet(base=args.base, pool=variant, swahe_mode=args.swahe_mode,
                 swahe_window=args.swahe_window, swahe_tau=args.swahe_tau)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    hist = os.path.join(out, "history.csv")
    with open(hist, "w", newline="") as f:
        csv.writer(f).writerow(["step", "train_loss", "val_loss", "val_dice", "seconds",
                                "tau_p1", "tau_p2", "tau_p3"])

    print(f"\n=== {variant} pooling: {sum(p.numel() for p in model.parameters()):,} parameters")
    best, running, t0 = float("inf"), [], time.time()
    for step in range(1, args.steps + 1):
        model.train()
        x, y = make_batch(train, args.crop, args.batch, rng)
        loss = bce_dice(model(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        running.append(loss.item())

        if step == 1 or step % args.eval_every == 0 or step == args.steps:
            val_loss, dice = evaluate(model, test)
            train_loss = float(np.mean(running))
            running = []
            taus = model.swahe_taus()
            with open(hist, "a", newline="") as f:
                csv.writer(f).writerow([step, train_loss, val_loss, dice, round(time.time() - t0, 1)]
                                       + [taus.get(k, "") for k in ("p1", "p2", "p3")])
            flag = ""
            if val_loss < best:
                best, flag = val_loss, "  *best"
                torch.save({"weights": model.state_dict(), "step": step, "val_loss": val_loss,
                            "config": vars(args) | {"variant": variant}}, os.path.join(out, "best.pt"))
            tau_s = ("   tau " + " ".join(f"{v:.2f}" for v in taus.values())) if taus else ""
            el = time.time() - t0
            print(f"step {step:5d}/{args.steps}   train loss {train_loss:.4f}   val loss {val_loss:.4f}"
                  f"   val Dice {dice:.3f}   {el:.0f}s (~{el / step * (args.steps - step):.0f}s left)"
                  f"{tau_s}{flag}", flush=True)
            plot_run(run_dir)
    torch.save({"weights": model.state_dict(), "step": args.steps,
                "config": vars(args) | {"variant": variant}}, os.path.join(out, "last.pt"))
    return best


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data", help="path to the .sldy file")
    ap.add_argument("--inspect", action="store_true", help="list captures, channels and masks, then exit")
    g = ap.add_argument_group("data")
    g.add_argument("--capture", default="0", help="capture index or name (default 0)")
    g.add_argument("--mask", help="mask index or name, or 'all' (default: the only mask)")
    g.add_argument("--image-channel", default="0", help="channel index or name (default 0)")
    g.add_argument("--z-range", type=int, nargs=2, metavar=("FIRST", "END"),
                   help="only planes FIRST..END-1")
    g.add_argument("--downscale", type=int, default=DOWNSCALE, help="shrink factor (default 4)")
    g.add_argument("--split", default="block", choices=["block", "random"])
    g.add_argument("--test-frac", type=float, default=0.2)
    g.add_argument("--sbreadfile-dir")
    g = ap.add_argument_group("training")
    g.add_argument("--variants", nargs="+", default=["max", "swahe"], choices=["max", "swahe"])
    g.add_argument("--steps", type=int, default=1000)
    g.add_argument("--eval-every", type=int, default=25)
    g.add_argument("--crop", type=int, default=128)
    g.add_argument("--batch", type=int, default=8)
    g.add_argument("--lr", type=float, default=1e-3)
    g.add_argument("--base", type=int, default=16)
    g.add_argument("--max-val-planes", type=int, default=0, help="cap held-out planes per check (0 = all)")
    g.add_argument("--threads", type=int, default=0, help="CPU threads for torch (0 = torch default)")
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--out", default="runs")
    g = ap.add_argument_group("SWAHE")
    g.add_argument("--swahe-mode", default="rank", choices=["rank", "gate"])
    g.add_argument("--swahe-window", type=int, default=7)
    g.add_argument("--swahe-tau", type=float, default=0.5)
    args = ap.parse_args()

    if args.inspect:
        inspect(args.data, args.sbreadfile_dir)
        return
    if args.threads:
        torch.set_num_threads(args.threads)

    print(f"Loading {args.data}")
    samples = load_samples(args.data, capture=args.capture, mask=args.mask,
                           image_channel=args.image_channel, z_range=args.z_range,
                           factor=args.downscale, sb_dir=args.sbreadfile_dir)
    train, test = split_samples(samples, args.test_frac, args.split, args.seed)
    if args.max_val_planes and len(test) > args.max_val_planes:
        keep = np.random.default_rng(args.seed).choice(len(test), args.max_val_planes, replace=False)
        test = [test[i] for i in sorted(keep)]
    fg = lambda ss: np.mean([s["mask"].mean() for s in ss])
    info = {"split": args.split, "train_planes": len(train), "test_planes": len(test),
            "train_fg": float(fg(train)), "test_fg": float(fg(test))}
    print(f"Split ({args.split}): {len(train)} train planes, {len(test)} test planes; "
          f"painted {info['train_fg']:.1%} train / {info['test_fg']:.1%} test")

    run_dir = os.path.join(args.out, time.strftime("%Y%m%d-%H%M%S"))
    os.makedirs(run_dir, exist_ok=True)
    save_split(os.path.join(run_dir, "split.json"), train, test, info)
    with open(os.path.join(run_dir, "args.json"), "w") as f:
        json.dump(vars(args), f, indent=1)

    best = {v: train_variant(v, train, test, args, run_dir) for v in args.variants}
    print("\nBest validation loss: " + ", ".join(f"{k} {v:.4f}" for k, v in best.items()))
    print(f"Loss graph: {plot_run(run_dir)}")


if __name__ == "__main__":
    main()