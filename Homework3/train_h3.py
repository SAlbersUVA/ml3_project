"""Train segmentation models on a .sldy file and its SlideBook mask (your U-Net with
max or SWAHE pooling, a ConvNeXt-UNet, a vision transformer, a Swin-UNet), optionally
with a trained model as teacher,
on a CPU, the same low-memory way as ml3_project's unet_train.py:

* every painted plane is shrunk 4x (1200 x 1200 -> 300 x 300) and stored as float16
* training uses random 128 x 128 crops, batch 8, flips and 90-degree rotations
* a fixed number of steps; every --eval-every steps the training loss (average
  since the last check) and the validation loss + Dice on the held-out planes
  are logged and the loss graph is redrawn

    python train_h3.py "C:/path/file.sldy" --inspect
    python train_h3.py "C:/path/file.sldy" --z-range 40 221
    python train_h3.py "C:/path/file.sldy" --z-range 40 221 --variants max vit
    python train_h3.py "C:/path/file.sldy" --z-range 40 221 --variants max convnext
    python train_h3.py "C:/path/file.sldy" --z-range 40 221 --variants swin swin_kd \
        --teacher runs/<earlier run>/max/best.pt

Teacher-student training (--teacher): a model trained earlier (e.g. the U-Net's best.pt)
predicts every training crop, and the *_kd students learn from those soft per-pixel
probabilities as well as from the masks:
    loss = kd_alpha * mask loss + (1 - kd_alpha) * T^2 * BCE(student / T, sigmoid(teacher / T))

Outputs in runs/<timestamp>/: split.json, one folder per model (max/, swin/, swin_kd/,
..., each with history.csv, best.pt, last.pt) and loss_curves.png.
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
from models_h3 import LABELS, STUDENTS, TRANSFORMERS, VARIANTS, arch_of, make_model


# ----------------------------------------------------------------------------- loss (as in ml3_project/backend/losses.py)
LOSSES = ("bce_dice", "tversky", "dice", "bce")


def tversky_loss(logits, target, beta=0.7, smooth=1.0):
    """Tversky loss. beta weights missed painted pixels (false negatives), alpha = 1 - beta
    weights extra pixels (false positives). beta > 0.5 pushes the network to find more of
    the painted area; beta = 0.5 is exactly Dice."""
    alpha = 1 - beta
    p = torch.sigmoid(logits)
    tp = (p * target).sum((1, 2, 3))
    fp = (p * (1 - target)).sum((1, 2, 3))
    fn = ((1 - p) * target).sum((1, 2, 3))
    return (1 - (tp + smooth) / (tp + alpha * fp + beta * fn + smooth)).mean()


def dice_loss(logits, target):
    return tversky_loss(logits, target, beta=0.5)


def bce_dice(logits, target):
    return F.binary_cross_entropy_with_logits(logits, target) + dice_loss(logits, target)


def get_loss(name, beta=0.7):
    if name == "tversky":
        return lambda logits, target: tversky_loss(logits, target, beta)
    if name == "dice":
        return dice_loss
    if name == "bce":
        return F.binary_cross_entropy_with_logits
    return bce_dice


# ----------------------------------------------------------------------------- batches and evaluation (as in unet_train.py)
def make_batch(train, crop, batch, rng):
    """Pick `batch` random planes, cut a random square crop from each, flip and rotate it."""
    imgs, masks = [], []
    for _ in range(batch):
        s = train[rng.integers(len(train))]
        img, mask = s["img"].astype(np.float32), s["mask"].astype(np.float32)
        h, w = img.shape
        c = min(crop, h // 16 * 16, w // 16 * 16)      # divisible by 8 (U-Net) and the ViT patch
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
    """Run a model on one whole (shrunk) plane: pad to the size it needs, crop back."""
    img = img.astype(np.float32)
    h, w = img.shape
    m = getattr(model, "size_multiple", 8)
    padded = np.pad(img, ((0, (-h) % m), (0, (-w) % m)), mode="reflect")
    return model(torch.from_numpy(padded)[None, None])[..., :h, :w]


@torch.no_grad()
def evaluate(model, samples, loss_fn):
    """Validation loss (same loss as training) and Dice, averaged over whole held-out planes."""
    model.eval()
    losses, dices = [], []
    for s in samples:
        logits = plane_logits(model, s["img"])
        target = torch.from_numpy(s["mask"].astype(np.float32))[None, None]
        losses.append(loss_fn(logits, target).item())
        guess, truth = (logits > 0).numpy(), s["mask"] > 0
        total = guess.sum() + truth.sum()
        dices.append(1.0 if total == 0 else 2 * (guess[0, 0] & truth).sum() / total)
    return float(np.mean(losses)), float(np.mean(dices))


# ----------------------------------------------------------------------------- training
def build_model(variant, args):
    """The model, its optimizer, and the number of learning-rate warm-up steps (0 = none)."""
    arch = arch_of(variant)
    model = make_model(variant, vars(args))
    if arch in TRANSFORMERS:
        # Transformers train better with AdamW, weight decay on the weight matrices only,
        # a lower learning rate and a short warm-up.
        decay = [p for n, p in model.named_parameters() if p.ndim >= 2 and n != "pos"]
        no_decay = [p for n, p in model.named_parameters() if p.ndim < 2 or n == "pos"]
        opt = torch.optim.AdamW([{"params": decay, "weight_decay": args.tf_weight_decay},
                                 {"params": no_decay, "weight_decay": 0.0}], lr=args.tf_lr)
        return model, opt, args.tf_warmup
    if arch == "convnext":
        # ConvNeXt is trained with AdamW and weight decay on the conv and linear weights.
        decay = [p for p in model.parameters() if p.ndim >= 2]
        no_decay = [p for p in model.parameters() if p.ndim < 2]
        opt = torch.optim.AdamW([{"params": decay, "weight_decay": args.convnext_weight_decay},
                                 {"params": no_decay, "weight_decay": 0.0}], lr=args.lr)
        return model, opt, 0
    return model, torch.optim.Adam(model.parameters(), lr=args.lr), 0


# ----------------------------------------------------------------------------- teacher
def load_teacher(path, args, test):
    """Load a trained model as a frozen teacher. Refuses a teacher that was trained on
    other data or on any plane that is a test plane here (its predictions would leak
    the test answers into training), unless --allow-teacher-overlap is given."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    variant = cfg.get("variant", "max")
    teacher = make_model(variant, cfg)
    teacher.load_state_dict(ck["weights"])
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    problems = []
    for key in ("capture", "mask", "image_channel", "downscale"):
        if str(cfg.get(key)) != str(getattr(args, key)):
            problems.append(f"{key} differs (teacher {cfg.get(key)!r}, now {getattr(args, key)!r})")
    if os.path.basename(str(cfg.get("data"))) != os.path.basename(args.data):
        problems.append(f"data file differs (teacher {os.path.basename(str(cfg.get('data')))!r})")
    split_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(path))), "split.json")
    if os.path.isfile(split_path):
        with open(split_path) as f:
            taught = set(json.load(f)["train_planes"])
        leaked = sorted(taught & {s["plane"] for s in test})
        if leaked:
            problems.append(f"the teacher was trained on {len(leaked)} of this run's test planes "
                            f"(e.g. {leaked[:5]}); use the same --split, --test-frac, --seed and --z-range")
    else:
        problems.append(f"no split.json next to the teacher ({split_path}), so overlap can't be checked")
    if problems and not args.allow_teacher_overlap:
        raise SystemExit("Teacher check failed:\n  " + "\n  ".join(problems)
                         + "\n(--allow-teacher-overlap to use it anyway)")
    for p in problems:
        print(f"  WARNING (teacher): {p}")
    print(f"Teacher: {LABELS.get(variant, variant)} from {path} (step {ck.get('step')}, "
          f"val loss {ck.get('val_loss', float('nan')):.4f})")
    return teacher


def distill_loss(student_logits, teacher_logits, T):
    """BCE between the student's and the teacher's per-pixel probabilities, both softened
    by temperature T; times T^2 so its gradients keep their size as T changes."""
    soft = torch.sigmoid(teacher_logits / T)
    return F.binary_cross_entropy_with_logits(student_logits / T, soft) * T * T


def train_variant(variant, train, test, args, run_dir, teacher=None):
    out = os.path.join(run_dir, variant)
    os.makedirs(out, exist_ok=True)
    torch.manual_seed(args.seed)                    # same starting weights for both U-Nets
    rng = np.random.default_rng(args.seed)          # same crops for every model
    model, opt, warmup = build_model(variant, args)
    loss_fn = get_loss(args.loss, args.beta)

    hist = os.path.join(out, "history.csv")
    with open(hist, "w", newline="") as f:
        csv.writer(f).writerow(["step", "train_loss", "val_loss", "val_dice", "seconds",
                                "tau_p1", "tau_p2", "tau_p3", "kd_loss"])
    use_teacher = variant.endswith("_kd")

    print(f"\n=== {LABELS.get(variant, variant)}: {sum(p.numel() for p in model.parameters()):,} parameters")
    best, running, running_kd, t0 = float("inf"), [], [], time.time()
    for step in range(1, args.steps + 1):
        model.train()
        if warmup:                                  # transformers: ramp the learning rate up
            for grp in opt.param_groups:
                grp["lr"] = args.tf_lr * min(1.0, step / warmup)
        x, y = make_batch(train, args.crop, args.batch, rng)
        logits = model(x)
        task = loss_fn(logits, y)
        loss = task
        if use_teacher:
            with torch.no_grad():
                t_logits = teacher(x)
            kd = distill_loss(logits, t_logits, args.kd_temp)
            loss = args.kd_alpha * task + (1 - args.kd_alpha) * kd
            running_kd.append(kd.item())
        opt.zero_grad()
        loss.backward()
        if arch_of(variant) in TRANSFORMERS:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        running.append(task.item())                 # logged: the mask loss, comparable across models

        if step == 1 or step % args.eval_every == 0 or step == args.steps:
            val_loss, dice = evaluate(model, test, loss_fn)
            train_loss = float(np.mean(running))
            kd_mean = float(np.mean(running_kd)) if running_kd else ""
            running, running_kd = [], []
            taus = model.swahe_taus()
            with open(hist, "a", newline="") as f:
                csv.writer(f).writerow([step, train_loss, val_loss, dice, round(time.time() - t0, 1)]
                                       + [taus.get(k, "") for k in ("p1", "p2", "p3")] + [kd_mean])
            flag = ""
            if val_loss < best:
                best, flag = val_loss, "  *best"
                torch.save({"weights": model.state_dict(), "step": step, "val_loss": val_loss,
                            "config": vars(args) | {"variant": variant}}, os.path.join(out, "best.pt"))
            tau_s = ("   tau " + " ".join(f"{v:.2f}" for v in taus.values())) if taus else ""
            if kd_mean != "":
                tau_s += f"   distill loss {kd_mean:.4f}"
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
    g.add_argument("--variants", nargs="+", default=["max", "swahe"], choices=VARIANTS,
                   help="models to train: max, swahe (U-Net), convnext, vit, swin; "
                        "vit_kd / swin_kd = trained with --teacher")
    g.add_argument("--steps", type=int, default=1000)
    g.add_argument("--eval-every", type=int, default=25)
    g.add_argument("--crop", type=int, default=128)
    g.add_argument("--batch", type=int, default=8)
    g.add_argument("--lr", type=float, default=1e-3)
    g.add_argument("--loss", default="bce_dice", choices=LOSSES,
                   help="training and validation loss (default bce_dice)")
    g.add_argument("--beta", type=float, default=0.7,
                   help="Tversky weight on missed painted pixels; 0.5 = Dice (default 0.7)")
    g.add_argument("--base", type=int, default=16)
    g.add_argument("--max-val-planes", type=int, default=0, help="cap held-out planes per check (0 = all)")
    g.add_argument("--threads", type=int, default=0, help="CPU threads for torch (0 = torch default)")
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--out", default="runs")
    g = ap.add_argument_group("ConvNeXt-UNet (--variants convnext)")
    g.add_argument("--convnext-depth", type=int, default=2, help="ConvNeXt blocks per level (default 2)")
    g.add_argument("--convnext-kernel", type=int, default=7, help="depthwise kernel size, odd (default 7)")
    g.add_argument("--convnext-layer-scale", type=float, default=0.1,
                   help="starting value of each block's layer scale (default 0.1)")
    g.add_argument("--convnext-weight-decay", type=float, default=0.05)
    g = ap.add_argument_group("vision transformer (--variants vit)")
    g.add_argument("--vit-patch", type=int, default=8, help="patch size in pixels, a power of 2 (default 8)")
    g.add_argument("--vit-dim", type=int, default=128, help="token width (default 128)")
    g.add_argument("--vit-depth", type=int, default=6, help="transformer blocks (default 6)")
    g.add_argument("--vit-heads", type=int, default=4, help="attention heads (default 4)")
    g.add_argument("--vit-skip", action="store_true", help="add a full-resolution conv branch for fine detail")
    g = ap.add_argument_group("Swin-UNet (--variants swin)")
    g.add_argument("--swin-dim", type=int, default=48, help="channels at the first level, multiple of 16 (default 48)")
    g.add_argument("--swin-window", type=int, default=8, help="attention window in tokens (default 8)")
    g.add_argument("--swin-depth", type=int, default=2, help="Swin blocks per stage, even (default 2)")
    g = ap.add_argument_group("transformer training (vit and swin)")
    g.add_argument("--tf-lr", type=float, default=3e-4, help="learning rate, AdamW (default 3e-4)")
    g.add_argument("--tf-weight-decay", type=float, default=0.05)
    g.add_argument("--tf-warmup", type=int, default=50, help="learning-rate warm-up steps (default 50)")
    g = ap.add_argument_group("teacher-student training (--variants vit_kd / swin_kd)")
    g.add_argument("--teacher", help="best.pt or last.pt of a trained model, e.g. runs/<run>/max/best.pt")
    g.add_argument("--kd-alpha", type=float, default=0.5,
                   help="weight of the mask loss; 1 - kd_alpha goes to matching the teacher (default 0.5)")
    g.add_argument("--kd-temp", type=float, default=2.0, help="distillation temperature T (default 2)")
    g.add_argument("--allow-teacher-overlap", action="store_true",
                   help="use the teacher even if it was trained on this run's test planes or other data")
    g = ap.add_argument_group("SWAHE")
    g.add_argument("--swahe-mode", default="rank", choices=["rank", "gate"])
    g.add_argument("--swahe-window", type=int, default=7)
    g.add_argument("--swahe-tau", type=float, default=0.5)
    args = ap.parse_args()

    if args.inspect:
        inspect(args.data, args.sbreadfile_dir)
        return
    kd = [v for v in args.variants if v.endswith("_kd")]
    if kd and not args.teacher:
        ap.error(f"{', '.join(kd)} need --teacher")
    if args.teacher and not kd:
        ap.error(f"--teacher is only used by {', '.join(s + '_kd' for s in STUDENTS)}")
    if not 0 <= args.kd_alpha <= 1 or args.kd_temp <= 0:
        ap.error("--kd-alpha must be between 0 and 1 and --kd-temp above 0")
    if any(arch_of(v) == "swin" for v in args.variants):
        if args.swin_dim % 16:
            ap.error("--swin-dim must be a multiple of 16")
        if args.swin_depth % 2:
            ap.error("--swin-depth must be even (regular and shifted windows alternate)")
        if args.crop % 16:
            ap.error("--crop must be a multiple of 16 for the Swin-UNet")
    if "convnext" in args.variants and args.convnext_kernel % 2 == 0:
        ap.error("--convnext-kernel must be odd")
    if any(arch_of(v) == "vit" for v in args.variants) and args.crop % args.vit_patch:
        ap.error(f"--crop ({args.crop}) must be a multiple of --vit-patch ({args.vit_patch})")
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

    teacher = load_teacher(args.teacher, args, test) if args.teacher else None
    best = {v: train_variant(v, train, test, args, run_dir, teacher) for v in args.variants}
    print("\nBest validation loss: " + ", ".join(f"{k} {v:.4f}" for k, v in best.items()))
    print(f"Loss graph: {plot_run(run_dir)}")


if __name__ == "__main__":
    main()
