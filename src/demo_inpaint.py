"""Standalone skyline image completion demo CLI for COMP3057.

Given any skyline photograph and a square hole (x, y, side), completes the missing
region with OpenCV Telea, Base U-Net (#13), and MultiPrior-7 + Axial + FFC (#19),
strictly preserving all observed pixels outside the hole byte-for-byte, and saves:
  1. A comparison panel PNG (Masked Input | Telea | Base #13 | Ours #19 | Original | Gate Map)
  2. The standalone completed 256x256 image from #19 (``<out_stem>_completed.png``)

Example:
  .venv/bin/python src/demo_inpaint.py \\
      --image splits_v2/photos/val/香港/<file>.jpg \\
      --x 96 --y 96 --side 64 \\
      --out results/demo_sample.png
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from eval_common import PRIOR_COLORS_7, PRIOR_NAMES_7, REGION_EN, render_weight_map_rgb
from hint_pilot import load_square
from models import (
    FROZEN_MODELS,
    classify_hole_region,
    compute_telea,
    hole_metrics,
    load_frozen_model,
    predict_hole,
)


def _draw_box(img: np.ndarray, x: int, y: int, side: int, color=(220, 50, 47)) -> np.ndarray:
    out = img.copy()
    out[y : y + 2, x : x + side] = color
    out[y + side - 2 : y + side, x : x + side] = color
    out[y : y + side, x : x + 2] = color
    out[y : y + side, x + side - 2 : x + side] = color
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="COMP3057 Urban Skyline Image Completion Demo CLI.")
    parser.add_argument("--image", type=Path, required=True, help="Path to an input skyline image (JPG/PNG).")
    parser.add_argument("--side", type=int, default=64, choices=(32, 64), help="Square hole side length (32 or 64).")
    parser.add_argument("--x", type=int, default=None, help="Hole top-left x coordinate in [0, 256-side].")
    parser.add_argument("--y", type=int, default=None, help="Hole top-left y coordinate in [0, 256-side].")
    parser.add_argument("--center", action="store_true", help="Place the hole at the center of the 256x256 crop.")
    parser.add_argument("--no-tta", action="store_true", help="Disable horizontal-flip TTA for #19.")
    parser.add_argument("--out", type=Path, default=Path("results/demo_panel.png"), help="Output comparison panel path.")
    args = parser.parse_args()

    crop = load_square(args.image, size=256)
    side = args.side
    if args.center or (args.x is None and args.y is None):
        x = (256 - side) // 2
        y = (256 - side) // 2
    else:
        x = 0 if args.x is None else args.x
        y = 0 if args.y is None else args.y
    if not (0 <= x <= 256 - side and 0 <= y <= 256 - side):
        raise SystemExit(f"Hole ({x}, {y}, side={side}) out of bounds for 256x256 crop.")

    mask = np.zeros((256, 256), dtype=bool)
    mask[y : y + side, x : x + side] = True
    region = classify_hole_region(crop, x, y, side)
    device = torch.device("cpu")

    by_key = {s.key: s for s in FROZEN_MODELS}
    spec_base = by_key["13_base_ep200"]
    spec_ours = by_key["19_mp7_axial_ffc"]

    # 1. Telea
    t0 = time.perf_counter()
    pred_telea = compute_telea(crop, x, y, side)
    lat_telea = (time.perf_counter() - t0) * 1000.0
    assert np.array_equal(pred_telea[~mask], crop[~mask]), "Telea altered observed pixels!"
    m_telea = hole_metrics(pred_telea, crop, x, y, side)

    # 2. Base U-Net (#13)
    m_base_net = load_frozen_model(spec_base, device)
    t0 = time.perf_counter()
    pred_base, _ = predict_hole(m_base_net, spec_base, crop, x, y, side, device, pre_telea=pred_telea, use_tta=False)
    lat_base = (time.perf_counter() - t0) * 1000.0
    assert np.array_equal(pred_base[~mask], crop[~mask]), "Base U-Net altered observed pixels!"
    m_base = hole_metrics(pred_base, crop, x, y, side)

    # 3. MultiPrior-7 + Axial + FFC (#19)
    m_ours_net = load_frozen_model(spec_ours, device)
    t0 = time.perf_counter()
    pred_ours, w_ours = predict_hole(
        m_ours_net, spec_ours, crop, x, y, side, device, pre_telea=pred_telea, use_tta=not args.no_tta
    )
    lat_ours = (time.perf_counter() - t0) * 1000.0
    assert np.array_equal(pred_ours[~mask], crop[~mask]), "Ours #19 altered observed pixels!"
    m_ours = hole_metrics(pred_ours, crop, x, y, side)

    print(f"Image : {args.image}  |  Hole: ({x}, {y}) {side}x{side}  |  Region: {region} ({REGION_EN[region]})")
    print(f"Observed pixels outside hole: 100% byte-identical verified for all methods.")
    print(f"  OpenCV Telea       : MAE={m_telea['mae']:6.2f}  PSNR={m_telea['psnr']:5.2f} dB  SSIM={m_telea['ssim']:.4f}  ({lat_telea:.1f} ms)")
    print(f"  Base U-Net (#13)   : MAE={m_base['mae']:6.2f}  PSNR={m_base['psnr']:5.2f} dB  SSIM={m_base['ssim']:.4f}  ({lat_base:.1f} ms)")
    print(
        f"  Ours #19 ({'noTTA' if args.no_tta else 'TTA':5s}) : MAE={m_ours['mae']:6.2f}  "
        f"PSNR={m_ours['psnr']:5.2f} dB  SSIM={m_ours['ssim']:.4f}  ({lat_ours:.1f} ms)"
    )

    masked_vis = crop.copy()
    masked_vis[y : y + side, x : x + side] = 20
    masked_vis = _draw_box(masked_vis, x, y, side, color=(220, 50, 47))
    gt_vis = _draw_box(crop, x, y, side, color=(46, 160, 67))
    gate_vis = render_weight_map_rgb(w_ours, crop, x, y, side)

    panels = [
        ("Masked Input", masked_vis, f"{side}x{side} @ ({x},{y})"),
        ("OpenCV Telea", pred_telea, f"MAE {m_telea['mae']:.2f} | SSIM {m_telea['ssim']:.3f}"),
        ("Base U-Net (#13)", pred_base, f"MAE {m_base['mae']:.2f} | SSIM {m_base['ssim']:.3f}"),
        ("Ours #19 (MP7+Ax+FFC)", pred_ours, f"MAE {m_ours['mae']:.2f} | SSIM {m_ours['ssim']:.3f}"),
        ("Original (GT)", gt_vis, REGION_EN[region]),
        ("#19 Prior Gate Map", gate_vis, "7-prior Softmax"),
    ]

    pad = 10
    cell = 256
    w_tot = pad + len(panels) * (cell + pad)
    h_tot = 44 + cell + 46
    sheet = Image.new("RGB", (w_tot, h_tot), (255, 255, 255))
    draw = ImageDraw.Draw(sheet)
    f_hdr = ImageFont.load_default(size=14)
    f_sub = ImageFont.load_default(size=12)

    for i, (title, arr, sub) in enumerate(panels):
        cx = pad + i * (cell + pad)
        draw.text((cx, 8), title, font=f_hdr, fill=(20, 20, 20))
        sheet.paste(Image.fromarray(arr), (cx, 32))
        draw.text((cx, 32 + cell + 5), sub, font=f_sub, fill=(60, 60, 60))

    # Gate legend
    ly = 32 + cell + 24
    lx = pad
    draw.text((lx, ly), "Gate:", font=f_sub, fill=(30, 30, 30))
    lx += 44
    for p_i, pname in enumerate(PRIOR_NAMES_7):
        col = tuple(int(v) for v in PRIOR_COLORS_7[p_i])
        draw.rectangle([lx, ly + 2, lx + 12, ly + 13], fill=col, outline=(60, 60, 60))
        draw.text((lx + 16, ly), pname, font=f_sub, fill=(30, 30, 30))
        lx += 70

    args.out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(args.out)
    comp_out = args.out.with_name(f"{args.out.stem}_completed.png")
    Image.fromarray(pred_ours).save(comp_out)
    print(f"Saved panel    : {args.out}")
    print(f"Saved completed: {comp_out}")


if __name__ == "__main__":
    main()
