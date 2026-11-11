"""Quick look at the SlideBook masks in a .sldy file.

    python view_masks_h3.py "C:/path/file.sldy"                      # 6 painted planes, evenly spaced
    python view_masks_h3.py "C:/path/file.sldy" --planes 0 50 100 150
    python view_masks_h3.py "C:/path/file.sldy" --mask "Mask 1" --channel 1 --save masks.png

Prints which planes each mask covers, then shows each chosen plane with the mask
drawn over it. Uses data_h3.py and the SBReadFile22-Python folder next to it.
"""
import argparse

import matplotlib
import numpy as np

from data_h3 import _resolve, normalize, open_sldy, shrink


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data", help="path to the .sldy file")
    ap.add_argument("--capture", default="0", help="capture index or name (default 0)")
    ap.add_argument("--mask", default="0", help="mask index or name (default 0)")
    ap.add_argument("--channel", default="0", help="image channel index or name (default 0)")
    ap.add_argument("--planes", type=int, nargs="+", help="planes to show (default: 6 painted planes)")
    ap.add_argument("--n", type=int, default=6, help="how many planes when --planes is not given")
    ap.add_argument("--downscale", type=int, default=2, help="shrink for display (1 = full size)")
    ap.add_argument("--save", help="save the figure to this file instead of opening a window")
    ap.add_argument("--sbreadfile-dir")
    a = ap.parse_args()

    r = open_sldy(a.data, a.sbreadfile_dir)
    c = _resolve(a.capture, [r.GetImageName(i) for i in range(r.GetNumCaptures())], "capture")
    names = r.GetMaskNames(c)
    if not names:
        raise SystemExit(f"capture {r.GetImageName(c)!r} has no masks")
    m = _resolve(a.mask, names, "mask")
    ch = _resolve(a.channel, [r.GetChannelName(c, i) for i in range(r.GetNumChannels(c))], "channel")
    print(f"capture {c} {r.GetImageName(c)!r}, masks: {names}")

    print(f"reading mask {names[m]!r} (SlideBook returns the whole stack)...", flush=True)
    mask = r.ReadMaskBuf(c, m, 0, True)
    painted = [z for z in range(mask.shape[0]) if mask[z].any()]
    labels = np.unique(mask[::max(1, mask.shape[0] // 20), ::4, ::4])
    print(f"  {len(painted)} of {mask.shape[0]} planes painted"
          + (f" (planes {painted[0]}-{painted[-1]})" if painted else "")
          + f"; values {labels.tolist()[:10]}{' ...' if len(labels) > 10 else ''}")
    if not painted and not a.planes:
        raise SystemExit("this mask is empty")

    if a.planes:
        planes = [z for z in a.planes if 0 <= z < mask.shape[0]]
    else:
        idx = np.linspace(0, len(painted) - 1, min(a.n, len(painted))).round().astype(int)
        planes = [painted[i] for i in idx]
    is_labels = len(labels) > 2

    if a.save:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cols = min(3, len(planes))
    rows = -(-len(planes) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 5 * rows), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, z in zip(axes.flat, planes):
        img = normalize(shrink(np.asarray(r.ReadImagePlaneBuf(c, 0, 0, z, ch, True)), a.downscale))
        mk = mask[z]
        f = a.downscale
        small = mk[: mk.shape[0] // f * f : f, : mk.shape[1] // f * f : f]   # nearest, keeps label ids
        ax.imshow(img, cmap="gray", vmin=0, vmax=1)
        if is_labels:
            ax.imshow(np.ma.masked_equal(small, 0), cmap="tab20", alpha=0.5, interpolation="nearest")
        else:
            ax.imshow(np.ma.masked_equal(small > 0, False), cmap="autumn", alpha=0.45,
                      interpolation="nearest")
        ax.set_title(f"plane {z}: {100 * np.count_nonzero(mk) / mk.size:.1f}% painted")
    fig.suptitle(f"{r.GetImageName(c)} · mask {names[m]!r} · channel {r.GetChannelName(c, ch)!r}")
    fig.tight_layout()
    if a.save:
        fig.savefig(a.save, dpi=120)
        print(f"saved {a.save}")
    else:
        plt.show()


if __name__ == "__main__":
    main()