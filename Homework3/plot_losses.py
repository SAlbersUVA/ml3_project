"""Training and validation loss graph for a run folder.

    python plot_losses.py runs/20261109-203000            # writes loss_curves.png there
    python plot_losses.py runs/20261109-203000 --show     # also opens a window

Works while training is still running (it reads whatever epochs are logged so far).
"""
from __future__ import annotations

import argparse
import csv
import os

import matplotlib

COLORS = {"max": "#534AB7", "swahe": "#D85A30", "convnext": "#D4537E", "vit": "#1D9E75",
          "vit_kd": "#0F6E56", "swin": "#378ADD", "swin_kd": "#0C447C"}
LABELS = {"max": "U-Net, max pool", "swahe": "U-Net, SWAHE pool", "convnext": "ConvNeXt-UNet",
          "vit": "Vision transformer", "vit_kd": "Vision transformer + teacher",
          "swin": "Swin-UNet", "swin_kd": "Swin-UNet + teacher"}


def read_history(path: str) -> dict[str, list[float]]:
    cols: dict[str, list[float]] = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            for k, v in row.items():
                cols.setdefault(k, []).append(float(v) if v not in ("", None) else float("nan"))
    return cols


def plot_run(run_dir: str, out: str | None = None, show: bool = False) -> str:
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    runs = {}
    for name in sorted(os.listdir(run_dir)):
        p = os.path.join(run_dir, name, "history.csv")
        if os.path.isfile(p):
            h = read_history(p)
            if h.get("step") or h.get("epoch"):
                runs[name] = h
    out = out or os.path.join(run_dir, "loss_curves.png")
    if not runs:
        print(f"no history.csv files with data under {run_dir}")
        return out

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [3, 2]})
    for name, h in runs.items():
        c = COLORS.get(name, None)
        lab = LABELS.get(name, name)
        xkey = "step" if "step" in h else "epoch"
        ep = h[xkey]
        b = min(range(len(ep)), key=lambda k: h["val_loss"][k])
        ax1.plot(ep, h["train_loss"], color=c, lw=1.8, label=f"{lab}: training")
        ax1.plot(ep, h["val_loss"], color=c, lw=1.8, ls="--",
                 label=f"{lab}: validation (best {h['val_loss'][b]:.3f} @ {xkey} {int(ep[b])})")
        ax1.scatter([ep[b]], [h["val_loss"][b]], color=c, s=30, zorder=3)
        ax2.plot(ep, h["val_dice"], color=c, lw=1.8, label=lab)

    xname = "Training step" if all("step" in h for h in runs.values()) else "Epoch"
    loss_name = "BCE + Dice"
    try:
        import json
        with open(os.path.join(run_dir, "args.json")) as f:
            targs = json.load(f)
        loss_name = {"bce_dice": "BCE + Dice", "dice": "Dice", "bce": "BCE",
                     "tversky": f"Tversky, beta = {targs.get('beta', 0.7):g}"}.get(
                         targs.get("loss", "bce_dice"), targs.get("loss"))
    except (OSError, ValueError):
        pass
    ax1.set(title=f"Training and validation loss ({loss_name})", xlabel=xname, ylabel="Loss")
    ax2.set(title="Validation Dice", xlabel=xname, ylabel="Dice", ylim=(0, 1))
    for ax in (ax1, ax2):
        ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    ax1.legend(fontsize=8, frameon=False)
    ax2.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    if show:
        plt.show()
    plt.close(fig)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--out")
    ap.add_argument("--show", action="store_true")
    a = ap.parse_args()
    print(plot_run(a.run_dir, a.out, a.show))
