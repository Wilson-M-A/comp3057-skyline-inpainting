#!/usr/bin/env python3
"""Pilot for module 2 "structure hints": does mirroring / vertical continuation beat Telea?

NO neural network here.  For random square holes we compare, ON THE HOLE ONLY:
  * mean   - fill with the mean colour of the observed pixels          (done)
  * telea  - OpenCV inpainting, the baseline                          (done)
  * mirror - copy pixels across a vertical symmetry axis             (YOU write: TODO 1 + 2)
  * vcont  - join the observed rows above and below the hole          (YOU write: TODO 3)

Rule that makes it a fair test (the course says "no answer in the input"):
  the hint functions only receive `masked` (hole pixels set to 0) and `mask`.
  main() checks that their output does not change when the hole contains garbage instead.

Coordinates: image arrays are (H, W, 3) uint8 RGB, mask is (H, W) uint8 with 1 = hole.
A pixel is (y, x) = (row, column).

Usage (from the project root)
  uv run python src/hint_pilot.py                      # runs now: mean + Telea only
  uv run python src/hint_pilot.py --files "data/available data/*.jpg"
Outputs go to hint_pilot_out/ : results.json, per_hole.csv, panels_<side>.jpg
"""
import argparse
import csv
import glob
import json
import os

import cv2
import numpy as np
from PIL import Image, ImageDraw

SIZE = 256
# settings of find_symmetry_axis (chosen by looking at a few pilot images, not tuned on a test set)
MIN_PAIRS = 500        # at least this many compared pixel pairs
MIN_TEXTURE = 12.0     # std of the compared strip; below this the area is flat (sky / sea)
MAX_SCORE = 22.0       # mean abs colour difference; above this the "symmetry" is not trusted


# ----------------------------------------------------------------------------- done for you
def load_square(path, size=SIZE):
    """Short side -> size, then centre-crop to size x size (same as pilot_check.py)."""
    im = Image.open(path).convert("RGB")
    w, h = im.size
    s = size / min(w, h)
    im = im.resize((max(size, round(w * s)), max(size, round(h * s))), Image.BICUBIC)
    w, h = im.size
    left, top = (w - size) // 2, (h - size) // 2
    return np.asarray(im.crop((left, top, left + size, top + size)))


def make_hole(rng, side, size=SIZE):
    """Random square hole completely inside the image. Returns mask (H, W), 1 = hole."""
    y0 = int(rng.integers(0, size - side + 1))
    x0 = int(rng.integers(0, size - side + 1))
    mask = np.zeros((size, size), np.uint8)
    mask[y0:y0 + side, x0:x0 + side] = 1
    return mask


def blank_hole(img, mask):
    out = img.copy()
    out[mask == 1] = 0
    return out


def fill_mean(masked, mask):
    out = masked.copy()
    out[mask == 1] = masked[mask == 0].mean(axis=0).round().astype(np.uint8)
    return out


def fill_telea(masked, mask):
    return cv2.inpaint(masked, mask * 255, 3, cv2.INPAINT_TELEA)


def mae_mse(pred, gt, region):
    """MAE / MSE on the pixels where `region` is True (0-255 scale, all 3 channels)."""
    d = pred.astype(np.float64)[region] - gt.astype(np.float64)[region]
    return float(np.abs(d).mean()), float((d ** 2).mean())


def combine(base, fill, valid, mask):
    """Use the hint where it is valid inside the hole, Telea (`base`) everywhere else."""
    out = base.copy()
    use = (mask == 1) & valid
    out[use] = fill[use]
    return out


# ----------------------------------------------------------------------------- YOUR part
def find_symmetry_axis(masked, mask, search=40, half_width=24):
    """TODO 1 - find the vertical symmetry axis next to the hole, using OBSERVED pixels only.

    Return `axis2` = 2 * (axis position), an int, so that a pixel in column x has its mirror image
    in column  axis2 - x.  (axis2 = 2*cx + 1 means the axis lies between columns cx and cx+1.)
    Return None when no axis looks trustworthy.

    Suggested outline (change it if you have a better idea, but explain why):
      1. cx = middle column of the hole; rows = the hole's row range (maybe a few rows more).
      2. for every candidate axis2 in range(2*(cx - search), 2*(cx + search) + 1):
           for the columns x within `half_width` of the axis, compare column x with column
           axis2 - x, only at rows where BOTH pixels are observed (mask == 0) and inside the image;
           score = mean absolute colour difference (a symmetric building -> small score).
           ignore the candidate if fewer than ~500 pixel pairs could be compared.
      3. return the axis2 with the lowest score, or None if even the best score is above a
         threshold (decide one by looking at a few scores; do not tune it on the final test set).
    Think about: what does a sky-only region give?  (a perfect score for any axis!)
    """
    H, W = mask.shape
    ys_hole, xs_hole = np.where(mask == 1)
    cx = int(round(xs_hole.mean()))
    r0, r1 = max(0, ys_hole.min() - 16), min(H, ys_hole.max() + 17)      # rows near the hole
    rows = np.arange(r0, r1)
    img = masked.astype(np.int16)

    best_axis2, best_score = None, 1e9
    for axis2 in range(2 * (cx - search), 2 * (cx + search) + 1):
        xmax = (axis2 - 1) // 2                  # last column on the left of the axis
        xs = np.arange(xmax - half_width + 1, xmax + 1)
        xm = axis2 - xs                          # mirror columns
        ok = (xs >= 0) & (xm < W) & (xm >= 0) & (xs < W)
        xs, xm = xs[ok], xm[ok]
        if len(xs) < half_width // 2:            # axis too close to the image border
            continue
        a, b = img[np.ix_(rows, xs)], img[np.ix_(rows, xm)]
        seen = (mask[np.ix_(rows, xs)] == 0) & (mask[np.ix_(rows, xm)] == 0)   # both observed
        if seen.sum() < MIN_PAIRS:
            continue
        # a flat region (sky, sea) matches itself under ANY axis: demand some texture
        if a[seen].std(axis=0).mean() < MIN_TEXTURE:
            continue
        score = np.abs(a - b).mean(axis=2)[seen].mean()
        if score < best_score:
            best_axis2, best_score = axis2, score
    return best_axis2 if best_score <= MAX_SCORE else None


def mirror_fill(masked, mask, axis2):
    """TODO 2 - build the mirror candidate for every pixel of the hole.

    For a hole pixel (y, x) the source is (y, axis2 - x).  It is usable only if that column
    is inside the image AND the source pixel is observed (mask == 0).
    Return (fill, valid):
        fill  : (H, W, 3) uint8, the mirrored colours (anything where valid is False)
        valid : (H, W) bool, True where `fill` is usable
    Hint: build the source column index for all x at once with numpy, no Python loop per pixel.
    """
    H, W = mask.shape
    ys, xs = np.where(mask == 1)
    sx = axis2 - xs                                   # source column of every hole pixel
    inside = (sx >= 0) & (sx < W)
    sxc = np.clip(sx, 0, W - 1)
    observed = mask[ys, sxc] == 0                     # the source must not be in the hole itself
    ok = inside & observed
    fill = np.zeros_like(masked)
    valid = np.zeros(mask.shape, bool)
    fill[ys[ok], xs[ok]] = masked[ys[ok], sxc[ok]]
    valid[ys[ok], xs[ok]] = True
    return fill, valid


def vertical_continue(masked, mask):
    """TODO 3 - join what is above and below the hole.

    For each column x of the hole: take the observed pixel just above the hole and the one just
    below it, and fill the pixels between them (e.g. linear interpolation by row).  Tall buildings
    have mostly vertical outlines, so a vertical join should keep them continuous.
    Return (fill, valid) like mirror_fill; valid is False in columns where the hole touches the top
    or the bottom of the image (nothing above / below to join).
    """
    H, W = mask.shape
    fill = np.zeros_like(masked)
    valid = np.zeros(mask.shape, bool)
    for x in np.where(mask.any(axis=0))[0]:
        ys = np.where(mask[:, x] == 1)[0]
        above, below = ys[0] - 1, ys[-1] + 1          # last observed row above / first below
        if above < 0 or below >= H:
            continue                                  # hole touches the image border: nothing to join
        t = ((ys - above) / (below - above))[:, None]  # 0 at the top neighbour, 1 at the bottom one
        top, bot = masked[above, x].astype(np.float64), masked[below, x].astype(np.float64)
        fill[ys, x] = ((1 - t) * top + t * bot).round().astype(np.uint8)
        valid[ys, x] = True
    return fill, valid


# ----------------------------------------------------------------------------- plumbing
def run_mirror(masked, mask):
    axis2 = find_symmetry_axis(masked, mask)
    if axis2 is None:
        return np.zeros_like(masked), np.zeros(mask.shape, bool)
    return mirror_fill(masked, mask, axis2)


def run_vcont(masked, mask):
    return vertical_continue(masked, mask)


HINTS = {"mirror": run_mirror, "vcont": run_vcont}


def leak_check(name, fn, masked, mask, rng):
    """The hint must not read the hole: garbage inside the hole must not change the output."""
    garbage = masked.copy()
    garbage[mask == 1] = rng.integers(0, 256, size=(int(mask.sum()), 3), dtype=np.uint8)
    a, va = fn(masked, mask)
    b, vb = fn(garbage, mask)
    same = np.array_equal(va, vb) and np.array_equal(a[va & (mask == 1)], b[vb & (mask == 1)])
    return same


def panel(rows, side, path):
    """rows: list of (title, [images]) -> one jpg, one image row per hole."""
    n = len(rows[0][1])
    sheet = Image.new("RGB", (n * SIZE, len(rows) * SIZE), "white")
    for r, (_, ims) in enumerate(rows):
        for c, im in enumerate(ims):
            sheet.paste(Image.fromarray(im), (c * SIZE, r * SIZE))
    d = ImageDraw.Draw(sheet)
    for c, t in enumerate(rows[0][0]):
        d.text((c * SIZE + 4, 4), t, fill=(255, 0, 0))
    sheet.save(path, quality=90)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--files", default="data/pexels/pexels-*", help="glob of photos to use")
    ap.add_argument("--sides", type=int, nargs="*", default=[32, 64])
    ap.add_argument("--holes", type=int, default=5, help="random holes per image and size")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="hint_pilot_out")
    ap.add_argument("--panel-holes", type=int, default=10)
    args = ap.parse_args()

    paths = sorted(p for p in glob.glob(args.files) if p.lower().endswith((".jpg", ".jpeg", ".png")))
    if not paths:
        raise SystemExit(f"no images match {args.files!r}")
    os.makedirs(args.out, exist_ok=True)
    print(f"[data] {len(paths)} images, sizes {args.sides}, {args.holes} holes each, seed {args.seed}")

    imgs = [load_square(p) for p in paths]
    active = {}                       # hint name -> function, only those already implemented
    probe = make_hole(np.random.default_rng(args.seed), 32)
    probe_masked = blank_hole(imgs[0], probe)
    for name, fn in HINTS.items():
        try:
            fn(probe_masked, probe)
        except NotImplementedError as e:
            print(f"[todo] {name}: {e}")
            continue
        ok = leak_check(name, fn, probe_masked, probe, np.random.default_rng(1))
        print(f"[leak] {name}: {'OK, does not read the hole' if ok else 'FAIL - it reads the hole!'}")
        if not ok:
            raise SystemExit(f"{name} uses pixels from inside the hole; fix it first")
        active[name] = fn

    rows_csv, panels = [], {s: [] for s in args.sides}
    for i, (path, img) in enumerate(zip(paths, imgs)):
        for side in args.sides:
            for k in range(args.holes):
                rng = np.random.default_rng([args.seed, i, side, k])
                mask = make_hole(rng, side)
                region = mask == 1
                masked = blank_hole(img, mask)
                telea = fill_telea(masked, mask)
                rec = {"file": os.path.basename(path), "side": side, "k": k}
                rec["mean_mae"], rec["mean_mse"] = mae_mse(fill_mean(masked, mask), img, region)
                rec["telea_mae"], rec["telea_mse"] = mae_mse(telea, img, region)
                shown = [img, masked, telea]
                titles = ["original", "masked", "telea"]
                for name, fn in active.items():
                    fill, valid = fn(masked, mask)
                    valid = valid & region
                    pred = combine(telea, fill, valid, mask)
                    rec[f"{name}_valid"] = float(valid.sum() / region.sum())
                    rec[f"{name}_mae"], rec[f"{name}_mse"] = mae_mse(pred, img, region)
                    if valid.any():     # fair comparison on the SAME pixels
                        rec[f"{name}_mae_on_valid"], _ = mae_mse(fill, img, valid)
                        rec[f"telea_mae_on_{name}_valid"], _ = mae_mse(telea, img, valid)
                    shown.append(pred)
                    titles.append(name)
                rows_csv.append(rec)
                if len(panels[side]) < args.panel_holes and k == 0:
                    panels[side].append((titles, shown))

    cols = sorted({c for r in rows_csv for c in r})
    with open(os.path.join(args.out, "per_hole.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows_csv)
    for side, rows in panels.items():
        if rows:
            panel(rows, side, os.path.join(args.out, f"panels_{side}.jpg"))

    # ---- summary
    summary = {}
    print("\n===== SUMMARY (MAE/MSE on the hole, 0-255; mean +- std over holes) =====")
    for side in args.sides:
        rs = [r for r in rows_csv if r["side"] == side]
        s = {"n_holes": len(rs)}
        line = f"\n{side}px  n={len(rs)}\n"
        for m in ["mean", "telea"] + list(active):
            a = np.array([r[f"{m}_mae"] for r in rs])
            b = np.array([r[f"{m}_mse"] for r in rs])
            s[m] = {"mae": a.mean(), "mae_std": a.std(), "mse": b.mean()}
            line += f"  {m:7s} MAE {a.mean():6.2f} +- {a.std():5.2f}   MSE {b.mean():8.1f}\n"
        for name in active:
            v = np.array([r[f"{name}_valid"] for r in rs])
            both = [r for r in rs if f"{name}_mae_on_valid" in r and r[f"{name}_valid"] >= 0.25]
            win = np.mean([r[f"{name}_mae_on_valid"] < r[f"telea_mae_on_{name}_valid"] for r in both]) if both else float("nan")
            s[name].update(valid_fraction=float(v.mean()), holes_with_hint=len(both), win_rate_vs_telea=float(win))
            line += (f"  {name}: hint usable on {v.mean():.0%} of hole pixels; on the {len(both)} holes with "
                     f">=25% usable pixels it beats Telea on {win:.0%} of them\n")
        print(line)
        summary[str(side)] = s
    with open(os.path.join(args.out, "results.json"), "w") as f:
        json.dump(summary, f, indent=2, default=float)
    print(f"[out] {args.out}/  (per_hole.csv, results.json, panels_*.jpg)")


if __name__ == "__main__":
    main()
