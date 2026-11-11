"""Loads a .sldy file and its SlideBook mask the low-memory way used in ml3_project:
read one plane at a time, shrink it right away (1200 x 1200 -> 300 x 300 by
averaging 4 x 4 blocks), normalize it, and keep only planes that have mask
painted on them. The full-resolution stack is never held in memory.

SlideBook masks are read with ReadMaskBuf, which always returns the whole stack
for a timepoint; it is shrunk plane by plane and freed straight away.

Needs the SBReadFile22-Python folder next to these scripts (or --sbreadfile-dir).
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
import traceback

import numpy as np

DOWNSCALE = 4  # 1200 x 1200 becomes 300 x 300. Use 1 for no shrinking.

_HERE = os.path.dirname(os.path.abspath(__file__))
_DEFAULT_DIRS = ("SBReadFile22-Python", "sbreadfile22-python", "SBReadFile")


# ----------------------------------------------------------------------------- per-plane helpers (as in ml3_project/backend/data.py)
def normalize(arr):
    """Scale one plane to 0..1, ignoring the very darkest and brightest pixels."""
    arr = arr.astype(np.float32)
    lo, hi = np.percentile(arr, [1, 99.5])
    if hi <= lo:
        hi = lo + 1
    return np.clip((arr - lo) / (hi - lo), 0, 1)


def shrink(arr, factor):
    """Shrink a 2D array by averaging each factor x factor block into one pixel."""
    if factor == 1:
        return arr.astype(np.float32)
    h = arr.shape[0] // factor * factor
    w = arr.shape[1] // factor * factor
    blocks = arr[:h, :w].astype(np.float32).reshape(h // factor, factor, w // factor, factor)
    return blocks.mean(axis=(1, 3))


def make_sample(img, small_mask_cover, factor, name, plane):
    """Shrink one plane into the small form the trainer uses. small_mask_cover is the
    already-shrunk mask (fraction of each block that is painted); >= 0.5 counts as painted."""
    return {
        "img": normalize(shrink(img, factor)).astype(np.float16),
        "mask": (small_mask_cover >= 0.5).astype(np.uint8),
        "name": name,
        "plane": int(plane),
    }


# ----------------------------------------------------------------------------- opening the file
def _import_sbreadfile(sb_dir=None):
    candidates = [sb_dir, os.environ.get("SBREADFILE_DIR")]
    candidates += [os.path.join(base, d) for base in (_HERE, os.getcwd()) for d in _DEFAULT_DIRS]
    for d in candidates:
        if d and os.path.isfile(os.path.join(d, "SBReadFile.py")) and d not in sys.path:
            sys.path.insert(0, d)
    try:
        from SBReadFile import SBReadFile
    except ImportError as e:
        raise SystemExit("Could not import SBReadFile. Put the SBReadFile22-Python folder next to "
                         f"train_h3.py (or pass --sbreadfile-dir) and pip install pyyaml pyzstd.\n{e}") from e
    return SBReadFile


def _diagnose_open_failure(path):
    """SBReadFile.Open hides the real error; check the layout and replay its steps."""
    path = os.path.abspath(path)
    parent = os.path.dirname(path)
    listing = "\n".join("    " + n for n in sorted(os.listdir(parent))[:30]) if os.path.isdir(parent) else ""
    if not os.path.isfile(path):
        return f"File not found: {path}\nContents of {parent}:\n{listing}"
    root = re.sub(r"\.sldyz?$", ".dir", path)
    if not os.path.isdir(root):
        return (f"SlideBook data folder missing; expected\n  {root}\nnext to the .sldy file.\n"
                f"Contents of {parent}:\n{listing}")
    try:
        from DataLoader import DataLoader
        from CImageGroup import CImageGroup
        dl = DataLoader(path)
        if not dl.ReadSld():
            return f"Could not parse {path}. {dl.mErrorMessage}"
        for t in dl.mFile.GetListOfImageGroupTitles():
            CImageGroup(dl.mFile, t).Load(True)
    except UnicodeDecodeError:
        return "Text-encoding error in the metadata; rerun with: python -X utf8 train_h3.py ..."
    except Exception:
        return "SBReadFile failed while loading the metadata:\n" + traceback.format_exc()
    return "SBReadFile reported a failure, but replaying its steps worked. Paste this output."


def open_sldy(path, sb_dir=None):
    reader = _import_sbreadfile(sb_dir)()
    if not reader.Open(path, True, False):
        raise SystemExit(f"SBReadFile could not open {path}\n\n{_diagnose_open_failure(path)}")
    if reader.GetNumCaptures() == 0:
        raise SystemExit(f"{path} has no captures")
    return reader


def _resolve(value, names, what):
    if value is None or value == "all":
        return value
    s = str(value)
    if s.lstrip("-").isdigit():
        i = int(s)
        if not 0 <= i < len(names):
            raise SystemExit(f"{what} {i} out of range; available: {names}")
        return i
    if s not in names:
        raise SystemExit(f"{what} {s!r} not found; available: {names}")
    return names.index(s)


def inspect(path, sb_dir=None):
    """Captures, channels and masks, plus which planes each mask covers."""
    r = open_sldy(path, sb_dir)
    print(f"File: {path}\nCaptures: {r.GetNumCaptures()}", flush=True)
    for c in range(r.GetNumCaptures()):
        Z, Y, X = r.GetNumZPlanes(c), r.GetNumYRows(c), r.GetNumXColumns(c)
        print(f"\n  capture {c} {r.GetImageName(c)!r}: T={r.GetNumTimepoints(c)} "
              f"C={r.GetNumChannels(c)} Z={Z} Y={Y} X={X}")
        for ch in range(r.GetNumChannels(c)):
            print(f"    channel {ch}: {r.GetChannelName(c, ch)!r}")
        names = r.GetMaskNames(c)
        print(f"    masks: {names or 'none'}", flush=True)
        for m, name in enumerate(names):
            t0 = time.time()
            print(f"    reading mask {m} {name!r}...", end="", flush=True)
            mk = r.ReadMaskBuf(c, m, 0, True)
            painted = [z for z in range(mk.shape[0]) if mk[z].any()]
            fg = sum(int(np.count_nonzero(mk[z])) for z in painted) / mk.size
            del mk
            span = f"planes {painted[0]}-{painted[-1]}" if painted else "none"
            print(f" {time.time() - t0:.0f}s: {len(painted)} painted planes ({span}), "
                  f"{fg:.1%} of voxels", flush=True)


# ----------------------------------------------------------------------------- loading samples
def load_samples(path, capture=0, mask=None, image_channel=0, timepoint=0,
                 z_range=None, factor=DOWNSCALE, sb_dir=None):
    """One small sample per painted plane: {'img' float16, 'mask' uint8, 'name', 'plane'}.
    Planes with no mask are skipped, as in ml3_project ('not painted' is not 'nothing there')."""
    r = open_sldy(path, sb_dir)
    cap_names = [r.GetImageName(c) for c in range(r.GetNumCaptures())]
    c = _resolve(capture, cap_names, "capture")
    mnames = r.GetMaskNames(c)
    if not mnames:
        raise SystemExit(f"capture {cap_names[c]!r} has no SlideBook masks")
    m_sel = _resolve(mask, mnames, "mask")
    if m_sel is None:
        if len(mnames) > 1:
            raise SystemExit(f"several masks {mnames}; pass --mask <name|index> or --mask all")
        m_sel = 0
    m_ids = list(range(len(mnames))) if m_sel == "all" else [m_sel]
    ch_names = [r.GetChannelName(c, i) for i in range(r.GetNumChannels(c))]
    ch = _resolve(image_channel, ch_names, "image channel")

    Z = r.GetNumZPlanes(c)
    z0, z1 = (0, Z) if z_range is None else (max(0, z_range[0]), min(Z, z_range[1]))

    # ReadMaskBuf returns the whole stack: shrink each painted plane right away, then free it.
    t0 = time.time()
    print(f"  reading mask {'+'.join(mnames[i] for i in m_ids)!r}...", end="", flush=True)
    cover = {}                                   # plane -> shrunk painted fraction (float16)
    for mi in m_ids:
        full = r.ReadMaskBuf(c, mi, timepoint, True)
        for z in range(z0, z1):
            if full[z].any():
                small = shrink(full[z] > 0, factor).astype(np.float16)
                cover[z] = small if z not in cover else np.maximum(cover[z], small)
        del full
    keep = sorted(z for z in cover if (cover[z] >= 0.5).any())
    print(f" {time.time() - t0:.0f}s, {len(keep)} painted planes in {z0}-{z1 - 1}", flush=True)

    samples = []
    t0 = time.time()
    for n, z in enumerate(keep, 1):
        img = np.asarray(r.ReadImagePlaneBuf(c, 0, timepoint, z, ch, True))
        samples.append(make_sample(img, cover.pop(z), factor, cap_names[c], z))
        if n % 20 == 0 or n == len(keep):
            print(f"\r  reading and shrinking planes {n}/{len(keep)}", end="", flush=True)
    cover.clear()
    print(f"  ({time.time() - t0:.0f}s)")

    err = getattr(getattr(r, "mDL", None), "mErrorMessage", "")
    if err:
        print(f"  WARNING from SBReadFile (affected planes were read as zeros):\n{err}")
    if len(samples) < 2:
        raise SystemExit("need at least 2 painted planes (one to train on, one to test)")
    h, w = samples[0]["img"].shape
    mb = sum(s["img"].nbytes + s["mask"].nbytes for s in samples) / 1e6
    print(f"  {len(samples)} planes of {h} x {w} (shrunk {factor}x) from channel "
          f"{ch_names[ch]!r}, {mb:.0f} MB in memory")
    return samples


# ----------------------------------------------------------------------------- 80/20 split
def split_samples(samples, test_frac=0.2, mode="block", seed=0, n_blocks=10):
    """block : planes sorted by z are cut into n_blocks runs; ~20% of the runs are test.
               Neighbouring planes look almost the same, so this keeps test planes from
               having near-copies in the training set.
       random: shuffle planes, first 20% test (what ml3_project's app does)."""
    rng = np.random.default_rng(seed)
    order = sorted(range(len(samples)), key=lambda i: samples[i]["plane"])
    if mode == "random":
        perm = rng.permutation(len(samples))
        n_test = max(1, round(test_frac * len(samples)))
        test_idx = set(perm[:n_test].tolist())
    else:
        blocks = np.array_split(np.array(order), min(n_blocks, len(samples)))
        n_test = max(1, round(test_frac * len(blocks)))
        test_idx = set(np.concatenate([blocks[b] for b in rng.choice(len(blocks), n_test,
                                                                     replace=False)]).tolist())
    train = [samples[i] for i in order if i not in test_idx]
    test = [samples[i] for i in order if i in test_idx]
    return train, test


def save_split(path, train, test, info):
    with open(path, "w") as f:
        json.dump({"info": info,
                   "train_planes": [s["plane"] for s in train],
                   "test_planes": [s["plane"] for s in test]}, f, indent=1)