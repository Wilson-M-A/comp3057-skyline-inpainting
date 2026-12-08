"""Shared deterministic evaluation engine for validation analysis and one-shot test evaluation.

Strictly reads images via ``splits_v2/manifest.csv`` and ``splits_v2/fixed_masks.csv``,
verifies SHA-1 checksums, checks zero-leakage priors, asserts byte-exact invariance
outside every hole, and computes 3-city equal-weight macro metrics + stratified paired
photo-level Bootstrap 95% confidence intervals.
"""
from __future__ import annotations

import csv
import hashlib
import io
import math
import time
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from eval_telea import CITIES, SIDES, read_crop
from models import (
    FROZEN_MODELS,
    ModelSpec,
    MultiPrior7AxialFFCUNet,
    MultiPriorNoFFCUNet,
    build_input_tensor,
    classify_hole_region,
    compute_edge,
    compute_telea,
    hole_metrics,
    load_frozen_model,
)

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ROOT / "splits_v2"
REGIONS = ("纯天空或水面", "楼体与天空交界", "楼体及周边")
REGION_EN = {
    "纯天空或水面": "Pure Sky / Water",
    "楼体与天空交界": "Rooftop / Skyline Edge",
    "楼体及周边": "Building Facade / Urban",
}
PRIOR_NAMES_3 = ("telea", "vert", "horiz")
PRIOR_NAMES_7 = ("telea", "vert", "horiz", "top", "bot", "left", "right")
PRIOR_COLORS_7 = np.array(
    [
        [150, 150, 150],  # telea: neutral gray
        [20, 184, 166],   # vert: teal/cyan
        [245, 158, 11],   # horiz: amber/orange
        [59, 130, 246],   # top (sky-down): royal sky blue
        [220, 38, 38],    # bot (facade-up): crimson red
        [34, 197, 94],    # left: emerald green
        [168, 85, 247],   # right: vivid purple
    ],
    dtype=np.uint8,
)


def write_csv(path: Path, records: list[dict[str, Any]]) -> None:
    if not records:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(dict.fromkeys(k for r in records for k in r.keys()))
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fieldnames, restval="", lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)
    path.write_text(stream.getvalue(), encoding="utf-8-sig")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_zero_leakage_all_modes() -> None:
    """Assert that garbage inside the hole never alters any input tensor channel."""
    rng = np.random.default_rng(2026)
    img = rng.integers(0, 256, size=(256, 256, 3), dtype=np.uint8)
    garbage = img.copy()
    x, y, side = 72, 88, 64
    garbage[y : y + side, x : x + side] = rng.integers(0, 256, size=(side, side, 3), dtype=np.uint8)
    for mode in ("masked_4ch", "masked_edge_5ch", "telea_4ch", "telea_edge_5ch", "mp3_10ch", "mp7_24ch"):
        a = build_input_tensor(mode, img, x, y, side)
        b = build_input_tensor(mode, garbage, x, y, side)
        if not np.array_equal(a, b):
            raise RuntimeError(f"Zero-leakage check FAILED for input_mode={mode}")


def load_split_data(split: str, max_holes: int | None = None) -> tuple[dict[str, np.ndarray], list[dict[str, Any]]]:
    """Load verified 256x256 crops and fixed hole coordinates for ``split`` ('val' or 'test')."""
    if split not in ("val", "test"):
        raise ValueError(f"Expected split in ('val', 'test'), got {split!r}")
    with (SPLITS / "manifest.csv").open(encoding="utf-8-sig", newline="") as f:
        manifest = {r["sha1"]: r for r in csv.DictReader(f) if r["split"] == split}
    with (SPLITS / "fixed_masks.csv").open(encoding="utf-8-sig", newline="") as f:
        holes = [
            dict(
                split=r["split"],
                city=r["city"],
                file=r["file"],
                sha1=r["sha1"],
                side=int(r["side"]),
                number=int(r["number"]),
                x=int(r["x"]),
                y=int(r["y"]),
            )
            for r in csv.DictReader(f)
            if r["split"] == split
        ]
    if max_holes is not None:
        holes = holes[:max_holes]
        needed_shas = {h["sha1"] for h in holes}
        manifest = {k: v for k, v in manifest.items() if k in needed_shas}

    crops: dict[str, np.ndarray] = {}
    for sha, row in manifest.items():
        crops[sha] = read_crop(row)

    for h in holes:
        img = crops[h["sha1"]]
        h["region"] = classify_hole_region(img, h["x"], h["y"], h["side"])
    return crops, holes


def precompute_priors(
    crops: dict[str, np.ndarray], holes: list[dict[str, Any]]
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    """Precompute Telea, outer Canny edge, and horizontally flipped Telea once across all holes."""
    pre_telea: list[np.ndarray] = []
    pre_edge: list[np.ndarray] = []
    pre_flip_telea: list[np.ndarray] = []
    flipped_cache = {sha: np.ascontiguousarray(img[:, ::-1]) for sha, img in crops.items()}
    for h in holes:
        img = crops[h["sha1"]]
        x, y, side = h["x"], h["y"], h["side"]
        pre_telea.append(compute_telea(img, x, y, side))
        pre_edge.append(compute_edge(img, x, y, side))
        fx = 256 - x - side
        pre_flip_telea.append(compute_telea(flipped_cache[h["sha1"]], fx, y, side))
    return pre_telea, pre_edge, pre_flip_telea


def _hole_mae_f32(pred_f32_chw: np.ndarray, gt_u8: np.ndarray, x: int, y: int, side: int) -> float:
    pred_patch = np.clip(pred_f32_chw[:, y : y + side, x : x + side], 0.0, 1.0) * 255.0
    gt_patch = gt_u8[y : y + side, x : x + side].astype(np.float32).transpose(2, 0, 1)
    return float(np.abs(pred_patch - gt_patch).mean())


def evaluate_telea(
    crops: dict[str, np.ndarray],
    holes: list[dict[str, Any]],
    pre_telea: list[np.ndarray],
    save_pred_indices: set[int] | None = None,
) -> tuple[list[dict[str, Any]], float, dict[int, np.ndarray]]:
    """Evaluate OpenCV Telea baseline and measure single-image latency on CPU."""
    rows: list[dict[str, Any]] = []
    saved: dict[int, np.ndarray] = {}
    for idx, h in enumerate(holes):
        gt = crops[h["sha1"]]
        x, y, side = h["x"], h["y"], h["side"]
        pred = pre_telea[idx]
        # Verify outside pixels byte-identical
        mask = np.zeros((256, 256), dtype=bool)
        mask[y : y + side, x : x + side] = True
        if not np.array_equal(pred[~mask], gt[~mask]):
            raise RuntimeError("Telea modified pixels outside the hole!")
        m = hole_metrics(pred, gt, x, y, side)
        rows.append(dict(**h, model="telea", mae_f32=m["mae"], **m))
        if save_pred_indices and idx in save_pred_indices:
            saved[idx] = pred.copy()

    # Measure CPU latency over 10 runs on a 64px hole
    sample_h = next((h for h in holes if h["side"] == 64), holes[0])
    sample_img = crops[sample_h["sha1"]]
    _ = compute_telea(sample_img, sample_h["x"], sample_h["y"], sample_h["side"])
    t0 = time.perf_counter()
    n_rep = 10
    for _ in range(n_rep):
        _ = compute_telea(sample_img, sample_h["x"], sample_h["y"], sample_h["side"])
    latency_ms = (time.perf_counter() - t0) * 1000.0 / n_rep
    return rows, latency_ms, saved


@torch.inference_mode()
def evaluate_model_batched(
    spec: ModelSpec,
    crops: dict[str, np.ndarray],
    holes: list[dict[str, Any]],
    pre_telea: list[np.ndarray],
    pre_edge: list[np.ndarray],
    pre_flip_telea: list[np.ndarray],
    device: torch.device,
    batch_size: int = 16,
    use_tta: bool = False,
    save_pred_indices: set[int] | None = None,
) -> tuple[
    list[dict[str, Any]],
    int,
    float,
    float,
    dict[int, np.ndarray],
    dict[int, np.ndarray],
    list[dict[str, Any]],
]:
    """Run batched inference for one frozen model.

    Returns:
      (per_hole_rows, n_params, net_latency_ms, e2e_latency_ms, saved_preds, saved_weights, weight_rows)
    """
    model = load_frozen_model(spec, device)
    n_params = sum(p.numel() for p in model.parameters())
    has_weights = isinstance(model, (MultiPriorNoFFCUNet, MultiPrior7AxialFFCUNet))
    prior_names = PRIOR_NAMES_7 if isinstance(model, MultiPrior7AxialFFCUNet) else PRIOR_NAMES_3
    flipped_cache = {sha: np.ascontiguousarray(img[:, ::-1]) for sha, img in crops.items()} if use_tta else {}
    model_key = f"{spec.key}_tta" if use_tta else spec.key

    rows: list[dict[str, Any]] = []
    weight_rows: list[dict[str, Any]] = []
    saved_preds: dict[int, np.ndarray] = {}
    saved_weights: dict[int, np.ndarray] = {}

    n = len(holes)
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        batch_inps = []
        batch_flip_inps = []
        for idx in range(start, end):
            h = holes[idx]
            img = crops[h["sha1"]]
            x, y, side = h["x"], h["y"], h["side"]
            inp = build_input_tensor(
                spec.input_mode, img, x, y, side, pre_telea=pre_telea[idx], pre_edge=pre_edge[idx]
            )
            batch_inps.append(inp)
            if use_tta:
                fx = 256 - x - side
                inp_f = build_input_tensor(
                    spec.input_mode,
                    flipped_cache[h["sha1"]],
                    fx,
                    y,
                    side,
                    pre_telea=pre_flip_telea[idx],
                )
                batch_flip_inps.append(inp_f)

        x_t = torch.from_numpy(np.stack(batch_inps, axis=0)).to(device, memory_format=torch.channels_last)
        if has_weights:
            pred_t, w_t = model(x_t, return_weights=True)
            w_np = w_t.cpu().numpy()
        else:
            pred_t = model(x_t)
            w_np = None

        if use_tta:
            xf_t = torch.from_numpy(np.stack(batch_flip_inps, axis=0)).to(device, memory_format=torch.channels_last)
            pred_f = torch.flip(model(xf_t), dims=[3])
            pred_t = 0.5 * (pred_t + pred_f)

        pred_f32_np = pred_t.cpu().numpy()
        pred_u8_np = pred_t.clamp(0.0, 1.0).mul(255.0).round().byte().permute(0, 2, 3, 1).cpu().numpy()

        for b_i, idx in enumerate(range(start, end)):
            h = holes[idx]
            gt = crops[h["sha1"]]
            x, y, side = h["x"], h["y"], h["side"]
            comp = gt.copy()
            comp[y : y + side, x : x + side] = pred_u8_np[b_i, y : y + side, x : x + side]
            # Strict outside-pixel check
            mask = np.zeros((256, 256), dtype=bool)
            mask[y : y + side, x : x + side] = True
            if not np.array_equal(comp[~mask], gt[~mask]):
                raise RuntimeError(f"Model {model_key} modified pixels outside the hole!")

            m = hole_metrics(comp, gt, x, y, side)
            mae_f32 = _hole_mae_f32(pred_f32_np[b_i], gt, x, y, side)
            rows.append(dict(**h, model=model_key, mae_f32=mae_f32, **m))

            if w_np is not None:
                w_hole = w_np[b_i, :, y : y + side, x : x + side].mean(axis=(1, 2))
                w_rec = dict(
                    model=model_key,
                    region=h["region"],
                    side=side,
                    city=h["city"],
                    sha1=h["sha1"],
                    number=h["number"],
                )
                for p_i, pname in enumerate(prior_names):
                    w_rec[f"w_{pname}"] = float(w_hole[p_i])
                weight_rows.append(w_rec)

            if save_pred_indices and idx in save_pred_indices:
                saved_preds[idx] = comp
                if w_np is not None:
                    saved_weights[idx] = w_np[b_i].copy()

    # Measure single-image CPU latency (network-only & end-to-end) on a 64px hole
    sample_idx = next((i for i, h in enumerate(holes) if h["side"] == 64), 0)
    sh = holes[sample_idx]
    simg = crops[sh["sha1"]]
    sx, sy, sside = sh["x"], sh["y"], sh["side"]
    sinp_np = build_input_tensor(spec.input_mode, simg, sx, sy, sside)
    sinp = torch.from_numpy(sinp_np[None]).to(device, memory_format=torch.channels_last)
    # Warm up
    _ = model(sinp)
    n_rep = 8
    t0 = time.perf_counter()
    for _ in range(n_rep):
        _ = model(sinp)
        if use_tta:
            _ = model(sinp)
    net_latency_ms = (time.perf_counter() - t0) * 1000.0 / n_rep

    t1 = time.perf_counter()
    for _ in range(n_rep):
        arr = build_input_tensor(spec.input_mode, simg, sx, sy, sside)
        ten = torch.from_numpy(arr[None]).to(device, memory_format=torch.channels_last)
        out = model(ten)
        if use_tta:
            fimg = np.ascontiguousarray(simg[:, ::-1])
            arr_f = build_input_tensor(spec.input_mode, fimg, 256 - sx - sside, sy, sside)
            ten_f = torch.from_numpy(arr_f[None]).to(device, memory_format=torch.channels_last)
            _ = 0.5 * (out + torch.flip(model(ten_f), dims=[3]))
    e2e_latency_ms = (time.perf_counter() - t1) * 1000.0 / n_rep

    return rows, n_params, net_latency_ms, e2e_latency_ms, saved_preds, saved_weights, weight_rows


def aggregate_macro(per_hole_rows: list[dict[str, Any]]) -> tuple[dict[str, float], list[dict[str, Any]]]:
    """Compute exact 3-city equal-weight macro metrics (photo mean -> city mean -> 3-city -> 32/64 avg)."""
    by_photo: dict[tuple[int, str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in per_hole_rows:
        by_photo[(r["side"], r["city"], r["sha1"])].append(r)

    metrics = ("mae_f32", "mae", "mse", "psnr", "ssim")
    city_rows: list[dict[str, Any]] = []
    macro_by_side: dict[int, dict[str, float]] = {}

    for side in SIDES:
        city_stats = []
        for scope in (*CITIES, "全部照片"):
            groups = [
                grp
                for (s, city, _), grp in by_photo.items()
                if s == side and (scope == "全部照片" or city == scope)
            ]
            if not groups:
                continue
            rec: dict[str, Any] = dict(
                model=per_hole_rows[0]["model"],
                side=side,
                scope=scope,
                photos=len(groups),
                holes=sum(len(g) for g in groups),
            )
            for mk in metrics:
                vals = [mean(r[mk] for r in grp) for grp in groups]
                rec[mk] = mean(vals)
            sp = sum(r["sobel_pred_sum"] for grp in groups for r in grp)
            sg = sum(r["sobel_gt_sum"] for grp in groups for r in grp)
            rec["sharpness_ratio"] = sp / max(sg, 1e-6)
            city_rows.append(rec)
            if scope in CITIES:
                city_stats.append(rec)

        if city_stats:
            macro = dict(
                model=per_hole_rows[0]["model"],
                side=side,
                scope="三城等权",
                photos=sum(c["photos"] for c in city_stats),
                holes=sum(c["holes"] for c in city_stats),
            )
            for mk in metrics:
                macro[mk] = mean(c[mk] for c in city_stats)
            all_side = [r for r in per_hole_rows if r["side"] == side]
            macro["sharpness_ratio"] = sum(r["sobel_pred_sum"] for r in all_side) / max(
                sum(r["sobel_gt_sum"] for r in all_side), 1e-6
            )
            city_rows.append(macro)
            macro_by_side[side] = macro

    overall: dict[str, float] = {}
    for mk in metrics:
        overall[f"{mk}_32"] = macro_by_side[32][mk] if 32 in macro_by_side else float("nan")
        overall[f"{mk}_64"] = macro_by_side[64][mk] if 64 in macro_by_side else float("nan")
        avail = [macro_by_side[s][mk] for s in SIDES if s in macro_by_side]
        overall[f"{mk}_overall"] = mean(avail) if avail else float("nan")

    total_sp = sum(r["sobel_pred_sum"] for r in per_hole_rows)
    total_sg = sum(r["sobel_gt_sum"] for r in per_hole_rows)
    overall["sharpness_32"] = macro_by_side[32]["sharpness_ratio"] if 32 in macro_by_side else float("nan")
    overall["sharpness_64"] = macro_by_side[64]["sharpness_ratio"] if 64 in macro_by_side else float("nan")
    overall["sharpness_overall"] = total_sp / max(total_sg, 1e-6)
    return overall, city_rows


def aggregate_by_region(per_hole_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Aggregate metrics across the 3 skyline semantic regions (overall, 32px, 64px)."""
    model_key = per_hole_rows[0]["model"]
    out: list[dict[str, Any]] = []
    for reg in REGIONS:
        for side_label, side_filter in (("overall", None), ("32", 32), ("64", 64)):
            subset = [
                r for r in per_hole_rows if r["region"] == reg and (side_filter is None or r["side"] == side_filter)
            ]
            if not subset:
                continue
            sp = sum(r["sobel_pred_sum"] for r in subset)
            sg = sum(r["sobel_gt_sum"] for r in subset)
            out.append(
                dict(
                    model=model_key,
                    region=reg,
                    region_en=REGION_EN[reg],
                    side=side_label,
                    holes=len(subset),
                    mae=mean(r["mae"] for r in subset),
                    mae_f32=mean(r["mae_f32"] for r in subset),
                    mse=mean(r["mse"] for r in subset),
                    psnr=mean(r["psnr"] for r in subset),
                    ssim=mean(r["ssim"] for r in subset),
                    sharpness_ratio=sp / max(sg, 1e-6),
                )
            )
    return out


def aggregate_gate_weights_by_region(weight_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Average learned Softmax prior weights across the 3 semantic regions."""
    if not weight_rows:
        return []
    model_key = weight_rows[0]["model"]
    w_cols = [k for k in weight_rows[0].keys() if k.startswith("w_")]
    out: list[dict[str, Any]] = []
    for reg in (*REGIONS, "全部区域"):
        subset = weight_rows if reg == "全部区域" else [r for r in weight_rows if r["region"] == reg]
        if not subset:
            continue
        rec: dict[str, Any] = dict(
            model=model_key,
            region=reg,
            region_en="All Regions" if reg == "全部区域" else REGION_EN[reg],
            holes=len(subset),
        )
        for c in w_cols:
            rec[c] = mean(r[c] for r in subset)
        out.append(rec)
    return out


def paired_bootstrap_ci(
    rows_a: list[dict[str, Any]],
    rows_b: list[dict[str, Any]],
    metric: str = "mae",
    n_boot: int = 5000,
    seed: int = 42,
) -> dict[str, Any]:
    """City-stratified photo-level paired Bootstrap CI for delta = B - A (negative => B is better for MAE)."""
    def _photo_map(rows: list[dict[str, Any]]) -> dict[tuple[str, str], dict[int, float]]:
        tmp: dict[tuple[str, str, int], list[float]] = defaultdict(list)
        for r in rows:
            tmp[(r["city"], r["sha1"], r["side"])].append(r[metric])
        out: dict[tuple[str, str], dict[int, float]] = defaultdict(dict)
        for (city, sha, side), vals in tmp.items():
            out[(city, sha)][side] = mean(vals)
        return out

    map_a = _photo_map(rows_a)
    map_b = _photo_map(rows_b)
    common_keys = sorted(set(map_a.keys()) & set(map_b.keys()))

    by_city_32: dict[str, np.ndarray] = {}
    by_city_64: dict[str, np.ndarray] = {}
    photo_wins = 0
    for city in CITIES:
        ckeys = [k for k in common_keys if k[0] == city]
        if not ckeys:
            continue
        d32 = np.array([map_b[k][32] - map_a[k][32] for k in ckeys if 32 in map_a[k] and 32 in map_b[k]], dtype=np.float64)
        d64 = np.array([map_b[k][64] - map_a[k][64] for k in ckeys if 64 in map_a[k] and 64 in map_b[k]], dtype=np.float64)
        by_city_32[city] = d32
        by_city_64[city] = d64
        for k in ckeys:
            av = mean(map_a[k].values())
            bv = mean(map_b[k].values())
            if bv < av:
                photo_wins += 1

    cities_present = [c for c in CITIES if c in by_city_32 and len(by_city_32[c]) > 0]
    obs_32 = float(mean(by_city_32[c].mean() for c in cities_present))
    obs_64 = float(mean(by_city_64[c].mean() for c in cities_present))
    obs_all = 0.5 * (obs_32 + obs_64)

    rng = np.random.default_rng(seed)
    boot_32 = np.zeros(n_boot, dtype=np.float64)
    boot_64 = np.zeros(n_boot, dtype=np.float64)
    for c in cities_present:
        n_c = len(by_city_32[c])
        idx = rng.integers(0, n_c, size=(n_boot, n_c))
        boot_32 += by_city_32[c][idx].mean(axis=1) / len(cities_present)
        boot_64 += by_city_64[c][idx].mean(axis=1) / len(cities_present)
    boot_all = 0.5 * (boot_32 + boot_64)

    return dict(
        model_a=rows_a[0]["model"],
        model_b=rows_b[0]["model"],
        metric=metric,
        delta_32=obs_32,
        ci32_lo=float(np.percentile(boot_32, 2.5)),
        ci32_hi=float(np.percentile(boot_32, 97.5)),
        p_b_better_32=float((boot_32 < 0).mean()),
        delta_64=obs_64,
        ci64_lo=float(np.percentile(boot_64, 2.5)),
        ci64_hi=float(np.percentile(boot_64, 97.5)),
        p_b_better_64=float((boot_64 < 0).mean()),
        delta_overall=obs_all,
        ci_lo=float(np.percentile(boot_all, 2.5)),
        ci_hi=float(np.percentile(boot_all, 97.5)),
        p_b_better=float((boot_all < 0).mean()),
        photo_wins=photo_wins,
        total_photos=len(common_keys),
    )


def render_weight_map_rgb(weights_chw: np.ndarray, crop_uint8: np.ndarray, x: int, y: int, side: int) -> np.ndarray:
    """Visualize pixel-wise Softmax prior selection inside the hole (blended onto dimmed context)."""
    vis = (crop_uint8.astype(np.float32) * 0.45).astype(np.uint8)
    k = weights_chw.shape[0]
    palette = PRIOR_COLORS_7[:k].astype(np.float32)  # (K, 3)
    w_hole = weights_chw[:, y : y + side, x : x + side]  # (K, side, side)
    # Soft color blend by weights so transitions are visible
    rgb = np.tensordot(w_hole.transpose(1, 2, 0), palette, axes=([2], [0]))
    vis[y : y + side, x : x + side] = np.clip(np.rint(rgb), 0, 255).astype(np.uint8)
    # Thin white frame around hole
    vis[y : y + 1, x : x + side] = 255
    vis[y + side - 1 : y + side, x : x + side] = 255
    vis[y : y + side, x : x + 1] = 255
    vis[y : y + side, x + side - 1 : x + side] = 255
    return vis


def _draw_box(img: np.ndarray, x: int, y: int, side: int, color=(235, 64, 52), width: int = 2) -> np.ndarray:
    out = img.copy()
    out[y : y + width, x : x + side] = color
    out[y + side - width : y + side, x : x + side] = color
    out[y : y + side, x : x + width] = color
    out[y : y + side, x + side - width : x + side] = color
    return out


def render_comparison_grid(
    case_indices: list[int],
    holes: list[dict[str, Any]],
    crops: dict[str, np.ndarray],
    preds_by_model: dict[str, dict[int, np.ndarray]],
    model_cols: list[tuple[str, str]],
    out_path: Path,
    weights_by_idx: dict[int, np.ndarray] | None = None,
    title: str = "",
    per_hole_mae: dict[tuple[str, int], float] | None = None,
    show_zoom: bool = True,
) -> None:
    """Render a clean publication-ready comparison grid (full 256x256 + optional 128px zoomed hole strip)."""
    n_rows = len(case_indices)
    if n_rows == 0:
        return
    cols_total = 1 + len(model_cols) + 1 + (1 if weights_by_idx is not None else 0)  # Input + models + GT [+ Gate]
    cell = 160
    zoom_h = 84 if show_zoom else 0
    row_h = cell + zoom_h + 30
    pad = 8
    header_h = 46 if title else 28
    legend_h = 26 if weights_by_idx is not None else 0
    w_img = pad + cols_total * (cell + pad)
    h_img = header_h + n_rows * (row_h + pad) + legend_h + pad

    sheet = Image.new("RGB", (w_img, h_img), (255, 255, 255))
    draw = ImageDraw.Draw(sheet)
    font_title = ImageFont.load_default(size=15)
    font_hdr = ImageFont.load_default(size=12)
    font_sm = ImageFont.load_default(size=11)

    if title:
        draw.text((pad, 6), title, font=font_title, fill=(20, 20, 20))
    col_y = 26 if title else 6
    col_headers = ["Masked Input"] + [lbl for _, lbl in model_cols] + ["Ground Truth"]
    if weights_by_idx is not None:
        col_headers.append("#19 Prior Gate")
    for c_i, hdr in enumerate(col_headers):
        draw.text((pad + c_i * (cell + pad) + 2, col_y), hdr, font=font_hdr, fill=(30, 30, 30))

    city_en = {"香港": "HK", "上海": "SH", "曼哈顿": "NYC"}
    for r_i, h_idx in enumerate(case_indices):
        h = holes[h_idx]
        gt = crops[h["sha1"]]
        x, y, side = h["x"], h["y"], h["side"]
        top = header_h + r_i * (row_h + pad)

        row_lbl = (
            f"{city_en.get(h['city'], h['city'])} | {side}px | {REGION_EN[h['region']]} "
            f"| ({x},{y}) | {Path(h['file']).name}"
        )
        draw.text((pad, top), row_lbl, font=font_sm, fill=(60, 60, 60))

        masked_vis = gt.copy()
        masked_vis[y : y + side, x : x + side] = 20
        masked_vis = _draw_box(masked_vis, x, y, side, color=(220, 50, 47), width=2)

        panels: list[tuple[np.ndarray, str]] = [(masked_vis, "")]
        for mkey, _ in model_cols:
            pred = preds_by_model[mkey][h_idx]
            mae_txt = f"MAE {per_hole_mae[(mkey, h_idx)]:.1f}" if per_hole_mae and (mkey, h_idx) in per_hole_mae else ""
            panels.append((pred, mae_txt))
        panels.append((_draw_box(gt, x, y, side, color=(46, 160, 67), width=2), "GT"))
        if weights_by_idx is not None:
            w_vis = render_weight_map_rgb(weights_by_idx[h_idx], gt, x, y, side)
            panels.append((w_vis, "7-prior"))

        img_y = top + 16
        for c_i, (arr, sub_lbl) in enumerate(panels):
            cx = pad + c_i * (cell + pad)
            thumb = Image.fromarray(arr).resize((cell, cell), Image.BILINEAR)
            sheet.paste(thumb, (cx, img_y))
            if sub_lbl:
                # Draw subtle translucent badge at bottom-left
                draw.rectangle([cx + 2, img_y + cell - 16, cx + 66, img_y + cell - 2], fill=(20, 20, 20))
                draw.text((cx + 5, img_y + cell - 15), sub_lbl, font=font_sm, fill=(255, 255, 255))

            if show_zoom:
                # Extract hole + 16px margin context crop and scale to (cell, zoom_h) square centered
                margin = 16
                y0, y1 = max(0, y - margin), min(256, y + side + margin)
                x0, x1 = max(0, x - margin), min(256, x + side + margin)
                patch = arr[y0:y1, x0:x1]
                z_img = Image.fromarray(patch).resize((zoom_h, zoom_h), Image.NEAREST)
                zx = cx + (cell - zoom_h) // 2
                zy = img_y + cell + 4
                sheet.paste(z_img, (zx, zy))
                draw.rectangle([zx - 1, zy - 1, zx + zoom_h, zy + zoom_h], outline=(180, 180, 180))

    if weights_by_idx is not None:
        ly = h_img - legend_h
        draw.text((pad, ly + 4), "Gate Legend:", font=font_sm, fill=(30, 30, 30))
        lx = pad + 82
        for p_i, pname in enumerate(PRIOR_NAMES_7):
            col = tuple(int(v) for v in PRIOR_COLORS_7[p_i])
            draw.rectangle([lx, ly + 4, lx + 14, ly + 16], fill=col, outline=(60, 60, 60))
            draw.text((lx + 18, ly + 3), pname, font=font_sm, fill=(30, 30, 30))
            lx += 74

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path)
