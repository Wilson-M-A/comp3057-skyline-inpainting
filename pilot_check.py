#!/usr/bin/env python3
"""Pilot check for the patch-reconstruction project.

Reads the output of fetch_commons.py (metadata.csv + images/), takes a SMALL pilot sample
(one image per guessed series group, at most --max-per-author per photographer), covers random
squares of two sizes and MEASURES two simple fill baselines on the covered square only:
  * mean   - fill with the mean colour of the observed pixels
  * telea  - OpenCV inpainting (neighbouring-pixel based, Telea 2004)
Everything printed here is a MEASURED number on the pilot sample. A neural model has not been
trained yet, so anything you write about it in the proposal is an EXPECTATION.

Usage
  pip install pillow numpy opencv-python
  python3 pilot_check.py --data data_raw --out pilot_out
"""
import argparse
import csv
import json
import os
import random
import sys
from collections import Counter, defaultdict

import numpy as np
from PIL import Image, ImageDraw

try:
    import cv2
except ImportError:
    sys.exit("OpenCV missing: pip install opencv-python")


def load_square(path, size):
    """Resize so the short side == size, then centre-crop to size x size."""
    im = Image.open(path).convert("RGB")
    w, h = im.size
    s = size / min(w, h)
    im = im.resize((max(size, round(w * s)), max(size, round(h * s))), Image.BICUBIC)
    w, h = im.size
    left, top = (w - size) // 2, (h - size) // 2
    return np.asarray(im.crop((left, top, left + size, top + size)), dtype=np.uint8)


def pick_pilot(rows, n, seed, max_per_author):
    rng = random.Random(seed)
    groups = defaultdict(list)
    for r in rows:
        if not r.get("local_file"):
            continue
        try:
            ratio = float(r["width"]) / float(r["height"])
        except (ValueError, ZeroDivisionError):
            continue
        if ratio > 2.5 or ratio < 0.4:        # skip extreme panoramas
            continue
        groups[r["series_key"]].append(r)
    keys = list(groups)
    rng.shuffle(keys)
    chosen, per_author = [], Counter()
    for k in keys:
        r = rng.choice(groups[k])
        a = r.get("author") or "(unknown)"
        if per_author[a] >= max_per_author:
            continue
        per_author[a] += 1
        chosen.append(r)
        if len(chosen) == n:
            break
    return chosen


def fill_mean(img, mask):
    out = img.copy()
    observed = ~mask
    out[mask] = img[observed].reshape(-1, 3).mean(axis=0).astype(np.uint8)
    return out


def fill_telea(img, mask):
    bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    res = cv2.inpaint(bgr, mask.astype(np.uint8) * 255, 3, cv2.INPAINT_TELEA)
    return cv2.cvtColor(res, cv2.COLOR_BGR2RGB)


def masked_err(truth, pred, mask):
    d = (truth.astype(np.float64) - pred.astype(np.float64))[mask]
    return float(np.abs(d).mean()), float((d ** 2).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data_raw")
    ap.add_argument("--out", default="pilot_out")
    ap.add_argument("--n", type=int, default=30, help="pilot images")
    ap.add_argument("--size", type=int, default=256, help="working resolution (square)")
    ap.add_argument("--masks", type=int, nargs="+", default=[32, 64], help="square side lengths")
    ap.add_argument("--per-image", type=int, default=5, help="random masks per image and size")
    ap.add_argument("--max-per-author", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.data, "metadata.csv"), newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    pilot = pick_pilot(rows, args.n, args.seed, args.max_per_author)
    if not pilot:
        sys.exit("no usable rows in metadata.csv")

    rng = np.random.default_rng(args.seed)
    per_image = {m: {"mean": [], "telea": []} for m in args.masks}   # per-image MAE
    per_image_mse = {m: {"mean": [], "telea": []} for m in args.masks}
    lum, panels, used = [], [], []

    for idx, r in enumerate(pilot):
        path = os.path.join(args.data, r["local_file"])
        try:
            img = load_square(path, args.size)
        except Exception as e:
            print(f"[warn] cannot read {path}: {e}", file=sys.stderr)
            continue
        used.append(r["title"])
        lum.append(float(img.mean()))
        for m in args.masks:
            acc = {"mean": [], "telea": []}
            acc_mse = {"mean": [], "telea": []}
            for j in range(args.per_image):
                y = int(rng.integers(0, args.size - m + 1))
                x = int(rng.integers(0, args.size - m + 1))
                mask = np.zeros(img.shape[:2], dtype=bool)
                mask[y:y + m, x:x + m] = True
                preds = {"mean": fill_mean(img, mask), "telea": fill_telea(img, mask)}
                for k, p in preds.items():
                    mae, mse = masked_err(img, p, mask)
                    acc[k].append(mae)
                    acc_mse[k].append(mse)
                if idx < 8 and m == args.masks[-1] and j == 0:
                    shown = img.copy()
                    shown[mask] = 0
                    panels.append(np.concatenate([img, shown, preds["mean"], preds["telea"]], axis=1))
            for k in acc:
                per_image[m][k].append(float(np.mean(acc[k])))
                per_image_mse[m][k].append(float(np.mean(acc_mse[k])))

    if panels:
        Image.fromarray(np.concatenate(panels, axis=0)).save(os.path.join(args.out, "pilot_panels.jpg"), quality=90)
        # columns: original | masked | mean fill | Telea inpaint (largest mask size)

    n = len(used)
    res = {
        "pilot_images": n,
        "working_resolution": args.size,
        "mask_sizes": args.masks,
        "masks_per_image_and_size": args.per_image,
        "seed": args.seed,
        "authors_in_pilot": dict(Counter((r.get("author") or "(unknown)") for r in pilot)),
        "dark_images_mean_lum_lt_60": int(sum(l < 60 for l in lum)),
        "mean_luminance_min_max": [round(min(lum), 1), round(max(lum), 1)],
        "measured_masked_region_error": {},
        "note": "Pixel scale 0-255, error over the covered square only. Mean/std across pilot images.",
    }
    for m in args.masks:
        res["measured_masked_region_error"][f"mask_{m}"] = {
            k: {
                "MAE_mean": round(float(np.mean(per_image[m][k])), 2),
                "MAE_std": round(float(np.std(per_image[m][k])), 2),
                "MSE_mean": round(float(np.mean(per_image_mse[m][k])), 1),
            } for k in ("mean", "telea")
        }
    with open(os.path.join(args.out, "pilot_results.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    with open(os.path.join(args.out, "pilot_files.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(used))

    print("===== PILOT RESULT (MEASURED; paste this back to Claude) =====")
    print(json.dumps(res, indent=2, ensure_ascii=False))
    print(f"\nlook at: {os.path.join(args.out, 'pilot_panels.jpg')}  (original | masked | mean fill | Telea)")


if __name__ == "__main__":
    main()
