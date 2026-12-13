"""Comprehensive validation analysis, reproducibility verification, and report chart generator.

Evaluates OpenCV Telea + all 12 frozen checkpoints (+ TTA for #18/#17/#19) on the
frozen 61 validation photos (610 fixed holes), verifies exact reproducibility against
recorded Colab ``run.json`` MAEs, computes MAE/MSE/PSNR/SSIM/Sobel sharpness/latency,
runs the 3-region skyline breakdown & gate-weight interpretability analysis, computes
5,000-resample city-stratified paired Bootstrap 95% CIs, and renders SVG charts and
PNG comparison grids into ``results/validation_analysis/``.
"""
from __future__ import annotations

import csv
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from eval_common import (
    REGION_EN,
    REGIONS,
    aggregate_by_region,
    aggregate_gate_weights_by_region,
    aggregate_macro,
    evaluate_model_batched,
    evaluate_telea,
    load_split_data,
    paired_bootstrap_ci,
    precompute_priors,
    render_comparison_grid,
    verify_zero_leakage_all_modes,
    write_csv,
)
from models import FROZEN_MODELS, ROOT

OUT_DIR = ROOT / "results" / "validation_analysis"

VISUAL_MODELS = [
    ("telea", "Telea"),
    ("13_base_ep200", "Base #13"),
    ("10_attn", "Attn #10"),
    ("14_telea_res", "TeleaRes #14"),
    ("17_mp3_ffc", "MP3+FFC #17"),
    ("19_mp7_axial_ffc_tta", "MP7+Ax+FFC #19"),
]
VISUAL_KEYS = {k for k, _ in VISUAL_MODELS}

BOOTSTRAP_PAIRS = [
    ("13_base_ep200", "10_attn"),
    ("13_base_ep200", "09_edge"),
    ("09_edge", "11_edge_attn"),
    ("telea", "14_telea_res"),
    ("13_base_ep200", "14_telea_res"),
    ("14_telea_res", "15_fusion"),
    ("14_telea_res", "16_gan_best"),
    ("14_telea_res", "18_mp3_noffc"),
    ("18_mp3_noffc", "17_mp3_ffc"),
    ("17_mp3_ffc", "19_mp7_axial_ffc"),
    ("19_mp7_axial_ffc", "19_mp7_axial_ffc_tta"),
    ("telea", "19_mp7_axial_ffc_tta"),
    ("13_base_ep200", "19_mp7_axial_ffc_tta"),
]


def _read_recorded_mae(spec_ckpt_rel: str, spec_key: str) -> float | None:
    rj = (ROOT / spec_ckpt_rel).parent / "run.json"
    if not rj.exists():
        return None
    data = json.loads(rj.read_text(encoding="utf-8"))
    if spec_key == "16_gan_final" and "final_mae" in data:
        return float(data["final_mae"])
    if "best_mae" in data:
        return float(data["best_mae"])
    return None


def _read_history(spec_ckpt_rel: str) -> list[tuple[int, float]]:
    hc = (ROOT / spec_ckpt_rel).parent / "history.csv"
    if not hc.exists():
        return []
    pts = []
    with hc.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            pts.append((int(float(row["epoch"])), float(row["selection_mae"])))
    return pts


# ─────────────────────────────────────────────────────────────────────────────
# Pure-Python publication-ready SVG chart renderers
# ─────────────────────────────────────────────────────────────────────────────
def _svg_escape(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def render_fig1_training_curves(out_path: Path, telea_mae: float) -> None:
    """2-panel vector SVG: (A) Pure-network 4-group ablation; (B) Hybrid & Multi-Prior evolution."""
    by_key = {s.key: s for s in FROZEN_MODELS}
    panel_a = [
        ("13_base_ep200", "Base U-Net (#13)", "#6b7280", "none"),
        ("09_edge", "+Edge M1 (#09)", "#d97706", "4,3"),
        ("10_attn", "+Mask-Aware M2 (#10)", "#2563eb", "none"),
        ("11_edge_attn", "+M1+M2 (#11)", "#7c3aed", "2,2"),
    ]
    panel_b = [
        ("14_telea_res", "Telea Residual (#14)", "#6b7280", "none"),
        ("15_fusion", "Telea+Attn+Edge (#15)", "#d97706", "4,3"),
        ("18_mp3_noffc", "MP3 no-FFC (#18)", "#059669", "none"),
        ("17_mp3_ffc", "MP3 + FFC (#17)", "#2563eb", "none"),
        ("19_mp7_axial_ffc", "MP7 + Axial + FFC (#19)", "#dc2626", "none"),
    ]

    W, H = 1040, 410
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<style>'
        'text { font-family: "Helvetica Neue", Arial, sans-serif; fill: #1f2937; }'
        '.title { font-size: 14px; font-weight: 700; }'
        '.axis { font-size: 11px; fill: #4b5563; }'
        '.legend { font-size: 11px; }'
        '</style>',
    ]

    def draw_panel(
        ox: int,
        oy: int,
        pw: int,
        ph: int,
        title: str,
        series_cfg: list[tuple[str, str, str, str]],
        x_min: int,
        x_max: int,
        y_min: float,
        y_max: float,
        x_ticks: list[int],
        y_ticks: list[float],
        x_offset_map: dict[str, int] | None = None,
        show_telea: bool = False,
        x_label: str = "Epoch",
    ) -> None:
        def sx(v: float) -> float:
            return ox + (v - x_min) / (x_max - x_min) * pw

        def sy(v: float) -> float:
            return oy + ph - (v - y_min) / (y_max - y_min) * ph

        lines.append(f'<text x="{ox + pw / 2:.1f}" y="{oy - 14}" text-anchor="middle" class="title">{_svg_escape(title)}</text>')
        # Gridlines
        for yt in y_ticks:
            yy = sy(yt)
            lines.append(f'<line x1="{ox}" y1="{yy:.1f}" x2="{ox + pw}" y2="{yy:.1f}" stroke="#e5e7eb" stroke-width="1"/>')
            lines.append(f'<text x="{ox - 8}" y="{yy + 4:.1f}" text-anchor="end" class="axis">{yt:.1f}</text>')
        for xt in x_ticks:
            xx = sx(xt)
            lines.append(f'<line x1="{xx:.1f}" y1="{oy}" x2="{xx:.1f}" y2="{oy + ph}" stroke="#f3f4f6" stroke-width="1"/>')
            lines.append(f'<text x="{xx:.1f}" y="{oy + ph + 18}" text-anchor="middle" class="axis">{xt}</text>')

        # Axes border
        lines.append(f'<rect x="{ox}" y="{oy}" width="{pw}" height="{ph}" fill="none" stroke="#9ca3af" stroke-width="1.2"/>')
        lines.append(f'<text x="{ox + pw / 2:.1f}" y="{oy + ph + 38}" text-anchor="middle" class="axis">{_svg_escape(x_label)}</text>')
        lines.append(
            f'<text x="{ox - 42}" y="{oy + ph / 2:.1f}" text-anchor="middle" class="axis" '
            f'transform="rotate(-90 {ox - 42} {oy + ph / 2:.1f})">Validation Macro MAE (0-255)</text>'
        )

        if show_telea and y_min <= telea_mae <= y_max:
            ty = sy(telea_mae)
            lines.append(
                f'<line x1="{ox}" y1="{ty:.1f}" x2="{ox + pw}" y2="{ty:.1f}" '
                f'stroke="#111827" stroke-width="1.3" stroke-dasharray="6,4"/>'
            )
            lines.append(
                f'<text x="{ox + 8}" y="{ty - 6:.1f}" text-anchor="start" class="legend" font-weight="700" fill="#111827">'
                f'Telea baseline ({telea_mae:.2f})</text>'
            )

        # Curves (plot exact untruncated values)
        for k, lbl, color, dash in series_cfg:
            pts = _read_history(by_key[k].ckpt_rel)
            off = x_offset_map.get(k, 0) if x_offset_map else 0
            coords = []
            for ep, val in pts:
                ex = ep + off
                if x_min <= ex <= x_max:
                    coords.append(f"{sx(ex):.1f},{sy(val):.1f}")
            if coords:
                da = f' stroke-dasharray="{dash}"' if dash != "none" else ""
                sw = "2.4" if k in ("10_attn", "19_mp7_axial_ffc") else "1.8"
                lines.append(
                    f'<polyline fill="none" stroke="{color}" stroke-width="{sw}"{da} points="{" ".join(coords)}"/>'
                )

        # Legend box top-right
        leg_w = 205 if show_telea else 195
        lx = ox + pw - leg_w - 8
        ly = oy + (32 if show_telea else 10)
        bh = 18 * len(series_cfg) + 12
        lines.append(f'<rect x="{lx}" y="{ly}" width="{leg_w}" height="{bh}" rx="4" fill="#ffffff" fill-opacity="0.94" stroke="#d1d5db"/>')
        for i, (_, lbl, color, dash) in enumerate(series_cfg):
            ry = ly + 17 + i * 18
            da = f' stroke-dasharray="{dash}"' if dash != "none" else ""
            lines.append(f'<line x1="{lx + 10}" y1="{ry - 4}" x2="{lx + 30}" y2="{ry - 4}" stroke="{color}" stroke-width="2.2"{da}/>')
            lines.append(f'<text x="{lx + 36}" y="{ry}" class="legend">{_svg_escape(lbl)}</text>')

    draw_panel(
        ox=68,
        oy=44,
        pw=420,
        ph=300,
        title="(a) Pure-Network 4-Group Ablation (Warm-Start ep. 101-200)",
        series_cfg=panel_a,
        x_min=1,
        x_max=100,
        y_min=18.0,
        y_max=21.0,
        x_ticks=[1, 20, 40, 60, 80, 100],
        y_ticks=[18.0, 18.5, 19.0, 19.5, 20.0, 20.5, 21.0],
        show_telea=False,
        x_label="Fine-Tuning Epoch (from ep. 100 Base U-Net)",
    )
    draw_panel(
        ox=580,
        oy=44,
        pw=430,
        ph=300,
        title="(b) Residual & Multi-Prior Progression (Validation MAE)",
        series_cfg=panel_b,
        x_min=1,
        x_max=120,
        y_min=13.8,
        y_max=18.4,
        x_ticks=[1, 20, 40, 60, 80, 100, 120],
        y_ticks=[14.0, 14.5, 15.0, 15.5, 16.0, 16.5, 17.0, 17.5, 18.0],
        show_telea=True,
        x_label="Training Epoch",
    )

    lines.append("</svg>")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")


def render_fig2_model_progression(out_path: Path, summary_rows: list[dict[str, Any]]) -> None:
    """Horizontal grouped progression chart (32px, 64px, overall macro MAE) across key models."""
    order = [
        ("base_ep100", "Base U-Net (ep.100)"),
        ("09_edge", "+Edge M1 (#09)"),
        ("13_base_ep200", "Base U-Net (ep.200, #13)"),
        ("11_edge_attn", "+Edge+Attn (#11)"),
        ("10_attn", "+Mask-Aware Attn (#10)"),
        ("telea", "OpenCV Telea (Baseline)"),
        ("15_fusion", "Telea Res+Attn+Edge (#15)"),
        ("14_telea_res", "Telea Residual (#14)"),
        ("16_gan_best", "Telea Res + GAN (#16)"),
        ("18_mp3_noffc", "MultiPrior-3 no-FFC (#18)"),
        ("17_mp3_ffc", "MultiPrior-3 + FFC (#17)"),
        ("19_mp7_axial_ffc", "MP7 + Axial + FFC (#19)"),
        ("19_mp7_axial_ffc_tta", "MP7 + Axial + FFC + TTA"),
    ]
    by_m = {r["model"]: r for r in summary_rows}
    items = [(k, lbl, by_m[k]) for k, lbl in order if k in by_m]

    W, row_h = 920, 34
    ox, oy, pw = 215, 58, 560
    ph = len(items) * row_h + 10
    H = oy + ph + 54
    x_min, x_max = 10.0, 22.0

    def sx(v: float) -> float:
        return ox + (v - x_min) / (x_max - x_min) * pw

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<style>'
        'text { font-family: "Helvetica Neue", Arial, sans-serif; fill: #1f2937; }'
        '.title { font-size: 15px; font-weight: 700; }'
        '.lbl { font-size: 11.5px; }'
        '.val { font-size: 10.5px; font-weight: 600; }'
        '.axis { font-size: 11px; fill: #4b5563; }'
        '</style>',
        f'<text x="{W / 2:.1f}" y="26" text-anchor="middle" class="title">'
        'Validation Performance Progression Across Frozen Models (3-City Macro MAE, Lower is Better)</text>',
    ]
    # Legend
    lx = ox
    for color, name in (("#93c5fd", "32x32 Hole MAE"), ("#2563eb", "Overall Macro MAE"), ("#1e3a8a", "64x64 Hole MAE")):
        lines.append(f'<rect x="{lx}" y="38" width="12" height="10" fill="{color}" rx="2"/>')
        lines.append(f'<text x="{lx + 16}" y="47" class="axis">{name}</text>')
        lx += 145

    for xt in range(10, 23, 2):
        xx = sx(xt)
        lines.append(f'<line x1="{xx:.1f}" y1="{oy}" x2="{xx:.1f}" y2="{oy + ph}" stroke="#e5e7eb" stroke-width="1"/>')
        lines.append(f'<text x="{xx:.1f}" y="{oy + ph + 18}" text-anchor="middle" class="axis">{xt}</text>')

    telea_x = sx(by_m["telea"]["mae_overall"])
    lines.append(
        f'<line x1="{telea_x:.1f}" y1="{oy}" x2="{telea_x:.1f}" y2="{oy + ph}" '
        f'stroke="#dc2626" stroke-width="1.3" stroke-dasharray="5,4"/>'
    )

    for i, (k, lbl, row) in enumerate(items):
        cy = oy + 8 + i * row_h
        is_best = k == "19_mp7_axial_ffc_tta"
        is_telea = k == "telea"
        fw = ' font-weight="700"' if (is_best or is_telea) else ""
        lines.append(f'<text x="{ox - 10}" y="{cy + 16}" text-anchor="end" class="lbl"{fw}>{_svg_escape(lbl)}</text>')

        c_main = "#dc2626" if is_best else ("#f59e0b" if is_telea else "#2563eb")
        for sub_i, (val, col) in enumerate(
            ((row["mae_32"], "#93c5fd"), (row["mae_overall"], c_main), (row["mae_64"], "#1e3a8a"))
        ):
            bw = max(2.0, sx(val) - ox)
            by = cy + sub_i * 8
            lines.append(f'<rect x="{ox}" y="{by}" width="{bw:.1f}" height="7" fill="{col}" rx="1.5"/>')

        txt_x = sx(max(row["mae_32"], row["mae_overall"], row["mae_64"])) + 6
        lines.append(
            f'<text x="{txt_x:.1f}" y="{cy + 15}" class="val" fill="{c_main}">'
            f'{row["mae_overall"]:.2f} ({row["mae_32"]:.2f} / {row["mae_64"]:.2f})</text>'
        )

    lines.append(f'<text x="{ox + pw / 2:.1f}" y="{oy + ph + 38}" text-anchor="middle" class="axis">Hole-Only MAE (0-255 Scale)</text>')
    lines.append("</svg>")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")


def render_fig3_region_breakdown(out_path: Path, region_rows: list[dict[str, Any]]) -> None:
    """Grouped bar chart comparing 5 key models across the 3 semantic regions (64px & overall)."""
    models_show = [
        ("telea", "Telea", "#9ca3af"),
        ("13_base_ep200", "Base #13", "#f59e0b"),
        ("14_telea_res", "TeleaRes #14", "#10b981"),
        ("17_mp3_ffc", "MP3+FFC #17", "#2563eb"),
        ("19_mp7_axial_ffc_tta", "MP7+Axial+FFC #19 (TTA)", "#dc2626"),
    ]
    lookup = {(r["model"], r["region"], r["side"]): r for r in region_rows}

    W, H = 900, 420
    ox, oy, pw, ph = 72, 62, 780, 278
    reg_order = ["纯天空或水面", "楼体及周边", "楼体与天空交界"]
    max_bar = max(lookup[(mkey, reg, "overall")]["mae"] for mkey, _, _ in models_show for reg in reg_order)
    y_min = 0.0
    y_max = max(28.0, math.ceil(max_bar / 4.0) * 4.0 + 4.0)

    def sy(v: float) -> float:
        return oy + ph - (v - y_min) / (y_max - y_min) * ph

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<style>'
        'text { font-family: "Helvetica Neue", Arial, sans-serif; fill: #1f2937; }'
        '.title { font-size: 15px; font-weight: 700; }'
        '.lbl { font-size: 12px; font-weight: 600; }'
        '.val { font-size: 10px; font-weight: 600; }'
        '.axis { font-size: 11px; fill: #4b5563; }'
        '</style>',
        f'<text x="{W / 2:.1f}" y="26" text-anchor="middle" class="title">'
        'Validation MAE by Semantic Skyline Region (All 610 Holes, Highlighting the Rooftop Bottleneck)</text>',
    ]
    # Legend
    lx = ox
    for _, lbl, col in models_show:
        lines.append(f'<rect x="{lx}" y="40" width="12" height="10" fill="{col}" rx="2"/>')
        lines.append(f'<text x="{lx + 16}" y="49" class="axis">{_svg_escape(lbl)}</text>')
        lx += 140 if len(lbl) < 16 else 185

    for yt in range(0, int(y_max) + 1, 4):
        yy = sy(yt)
        lines.append(f'<line x1="{ox}" y1="{yy:.1f}" x2="{ox + pw}" y2="{yy:.1f}" stroke="#e5e7eb" stroke-width="1"/>')
        lines.append(f'<text x="{ox - 8}" y="{yy + 4:.1f}" text-anchor="end" class="axis">{yt}</text>')

    lines.append(f'<rect x="{ox}" y="{oy}" width="{pw}" height="{ph}" fill="none" stroke="#9ca3af" stroke-width="1.2"/>')
    lines.append(
        f'<text x="{ox - 44}" y="{oy + ph / 2:.1f}" text-anchor="middle" class="axis" '
        f'transform="rotate(-90 {ox - 44} {oy + ph / 2:.1f})">Hole-Only MAE (0-255)</text>'
    )

    group_w = pw / len(reg_order)
    bar_w = 34
    gap = 6
    total_bars_w = len(models_show) * bar_w + (len(models_show) - 1) * gap

    for g_i, reg in enumerate(reg_order):
        gx0 = ox + g_i * group_w + (group_w - total_bars_w) / 2
        n_holes = lookup[("telea", reg, "overall")]["holes"]
        # Subtle highlight behind rooftop group
        if reg == "楼体与天空交界":
            lines.append(
                f'<rect x="{ox + g_i * group_w + 10:.1f}" y="{oy + 2}" width="{group_w - 20:.1f}" '
                f'height="{ph - 4}" fill="#fef2f2" opacity="0.65"/>'
            )
        for m_i, (mkey, _, col) in enumerate(models_show):
            val = lookup[(mkey, reg, "overall")]["mae"]
            bx = gx0 + m_i * (bar_w + gap)
            by = sy(val)
            bh = oy + ph - by
            lines.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w}" height="{bh:.1f}" fill="{col}" rx="2"/>')
            lines.append(f'<text x="{bx + bar_w / 2:.1f}" y="{by - 5:.1f}" text-anchor="middle" class="val">{val:.2f}</text>')

        cx = ox + (g_i + 0.5) * group_w
        lines.append(f'<text x="{cx:.1f}" y="{oy + ph + 20}" text-anchor="middle" class="lbl">{REGION_EN[reg]}</text>')
        lines.append(f'<text x="{cx:.1f}" y="{oy + ph + 36}" text-anchor="middle" class="axis">(n = {n_holes} holes)</text>')

    lines.append("</svg>")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    t_start = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cpu")

    print("[1/5] Verifying zero-leakage input builders across all 6 input modes...")
    verify_zero_leakage_all_modes()

    print("[2/5] Loading 61 validation photos & 610 fixed holes (SHA-1 verified)...")
    crops, holes = load_split_data("val")
    print(f"      Loaded {len(crops)} photos, {len(holes)} holes.")
    for reg in REGIONS:
        c = sum(1 for h in holes if h["region"] == reg)
        print(f"      Region '{reg}' ({REGION_EN[reg]}): {c} holes ({c / len(holes):.1%})")

    print("[3/5] Precomputing Telea, outer Canny edges, and flipped Telea once...")
    pre_telea, pre_edge, pre_flip_telea = precompute_priors(crops, holes)
    save_indices = {i for i, h in enumerate(holes) if h["side"] == 64}

    all_per_hole: dict[str, list[dict[str, Any]]] = {}
    summary_rows: list[dict[str, Any]] = []
    city_rows_all: list[dict[str, Any]] = []
    region_rows_all: list[dict[str, Any]] = []
    gate_rows_all: list[dict[str, Any]] = []
    saved_preds: dict[str, dict[int, np.ndarray]] = {}
    saved_weights_19: dict[int, np.ndarray] = {}

    print("[4/5] Evaluating Telea + 12 frozen models (+ TTA for #18/#17/#19)...")
    t_rows, t_lat, t_preds = evaluate_telea(crops, holes, pre_telea, save_pred_indices=save_indices)
    all_per_hole["telea"] = t_rows
    saved_preds["telea"] = t_preds
    t_macro, t_city = aggregate_macro(t_rows)
    city_rows_all.extend(t_city)
    region_rows_all.extend(aggregate_by_region(t_rows))
    summary_rows.append(
        dict(
            model="telea",
            label="OpenCV Telea (Baseline)",
            group="baseline",
            params=0,
            run_json_mae=17.9882,
            repro_diff=t_macro["mae_overall"] - 17.9882,
            net_latency_ms=t_lat,
            e2e_latency_ms=t_lat,
            **t_macro,
        )
    )
    print(
        f"  [ok] {'telea':22s} MAE={t_macro['mae_overall']:6.4f} (32:{t_macro['mae_32']:6.3f} 64:{t_macro['mae_64']:6.3f}) "
        f"PSNR={t_macro['psnr_overall']:5.2f} SSIM={t_macro['ssim_overall']:.4f} sharp={t_macro['sharpness_overall']:.3f} "
        f"lat={t_lat:.1f}ms"
    )

    repro_failures: list[str] = []
    for spec in FROZEN_MODELS:
        tta_modes = [False, True] if spec.supports_tta else [False]
        for use_tta in tta_modes:
            mkey = f"{spec.key}_tta" if use_tta else spec.key
            need_save = save_indices if mkey in VISUAL_KEYS else None
            rows, n_params, net_ms, e2e_ms, preds, weights, w_rows = evaluate_model_batched(
                spec=spec,
                crops=crops,
                holes=holes,
                pre_telea=pre_telea,
                pre_edge=pre_edge,
                pre_flip_telea=pre_flip_telea,
                device=device,
                batch_size=16,
                use_tta=use_tta,
                save_pred_indices=need_save,
            )
            all_per_hole[mkey] = rows
            if need_save is not None:
                saved_preds[mkey] = preds
            if mkey == "19_mp7_axial_ffc_tta":
                saved_weights_19 = weights

            macro, c_rows = aggregate_macro(rows)
            city_rows_all.extend(c_rows)
            region_rows_all.extend(aggregate_by_region(rows))
            if w_rows and not use_tta:
                gate_rows_all.extend(aggregate_gate_weights_by_region(w_rows))

            rec_mae = None if use_tta else _read_recorded_mae(spec.ckpt_rel, spec.key)
            repro_diff = (macro["mae_overall"] - rec_mae) if rec_mae is not None else float("nan")
            if rec_mae is not None and abs(repro_diff) > 0.02:
                repro_failures.append(f"{mkey}: local={macro['mae_overall']:.4f} vs run.json={rec_mae:.4f}")

            lbl = f"{spec.label} + TTA" if use_tta else spec.label
            summary_rows.append(
                dict(
                    model=mkey,
                    label=lbl,
                    group=spec.group,
                    params=n_params,
                    run_json_mae="" if rec_mae is None else rec_mae,
                    repro_diff="" if rec_mae is None else repro_diff,
                    net_latency_ms=net_ms,
                    e2e_latency_ms=e2e_ms,
                    **macro,
                )
            )
            diff_str = f"diff={repro_diff:+.4f}" if rec_mae is not None else "TTA"
            print(
                f"  [ok] {mkey:22s} MAE={macro['mae_overall']:6.4f} (f32={macro['mae_f32_overall']:6.4f}, {diff_str}) "
                f"PSNR={macro['psnr_overall']:5.2f} SSIM={macro['ssim_overall']:.4f} "
                f"sharp={macro['sharpness_overall']:.3f} e2e={e2e_ms:.1f}ms"
            )

    if repro_failures:
        print("\nWARNING: Reproducibility mismatch > 0.02 MAE:")
        for msg in repro_failures:
            print("  -", msg)
    else:
        print("\n[REPRODUCIBILITY PASS] All 12 frozen checkpoints match Colab run.json within <= 0.02 MAE!")

    print("[5/5] Computing Bootstrap 95% CIs and generating CSVs, SVG charts, and visual grids...")
    boot_rows = [paired_bootstrap_ci(all_per_hole[a], all_per_hole[b], metric="mae", n_boot=5000, seed=42) for a, b in BOOTSTRAP_PAIRS]

    write_csv(OUT_DIR / "summary_all_models.csv", summary_rows)
    write_csv(OUT_DIR / "by_city.csv", city_rows_all)
    write_csv(OUT_DIR / "region_breakdown.csv", region_rows_all)
    write_csv(OUT_DIR / "gate_weights_by_region.csv", gate_rows_all)
    write_csv(OUT_DIR / "bootstrap_cis.csv", boot_rows)
    write_csv(OUT_DIR / "per_hole_scores.csv", [r for rows in all_per_hole.values() for r in rows])

    # Render SVG charts
    render_fig1_training_curves(OUT_DIR / "fig1_training_curves.svg", telea_mae=t_macro["mae_overall"])
    render_fig2_model_progression(OUT_DIR / "fig2_model_progression.svg", summary_rows)
    render_fig3_region_breakdown(OUT_DIR / "fig3_region_breakdown.svg", region_rows_all)

    # Build per-hole MAE lookup for visual labels
    per_hole_mae: dict[tuple[str, int], float] = {}
    for mkey in VISUAL_KEYS:
        for idx, r in enumerate(all_per_hole[mkey]):
            per_hole_mae[(mkey, idx)] = r["mae"]

    # Pick 6 representative 64px cases (2 per region) where #19 strongly outperforms Telea, distinct photos
    rep_cases: list[int] = []
    used_photos: set[str] = set()
    for reg in ("纯天空或水面", "楼体及周边", "楼体与天空交界"):
        cands = [
            (
                per_hole_mae[("telea", i)] - per_hole_mae[("19_mp7_axial_ffc_tta", i)],
                i,
            )
            for i, h in enumerate(holes)
            if h["side"] == 64 and h["region"] == reg
        ]
        cands.sort(reverse=True)
        picked = 0
        for _, idx in cands:
            sha = holes[idx]["sha1"]
            if sha in used_photos:
                continue
            rep_cases.append(idx)
            used_photos.add(sha)
            picked += 1
            if picked == 2:
                break

    render_comparison_grid(
        case_indices=rep_cases,
        holes=holes,
        crops=crops,
        preds_by_model=saved_preds,
        model_cols=VISUAL_MODELS,
        out_path=OUT_DIR / "fig4_val_comparison_grid.png",
        weights_by_idx=saved_weights_19,
        title="Validation 64x64 Visual Comparison Across Semantic Regions (2 Sky/Water, 2 Facade, 2 Rooftop Edge)",
        per_hole_mae=per_hole_mae,
        show_zoom=True,
    )

    # Pick 4 hardest rooftop-termination 64px failure cases (highest MAE for #19 on rooftop region, distinct photos)
    roof_cands = [
        (per_hole_mae[("19_mp7_axial_ffc_tta", i)], i)
        for i, h in enumerate(holes)
        if h["side"] == 64 and h["region"] == "楼体与天空交界"
    ]
    roof_cands.sort(reverse=True)
    hard_rooftops: list[int] = []
    used_r: set[str] = set()
    for _, idx in roof_cands:
        sha = holes[idx]["sha1"]
        if sha in used_r:
            continue
        hard_rooftops.append(idx)
        used_r.add(sha)
        if len(hard_rooftops) == 4:
            break

    render_comparison_grid(
        case_indices=hard_rooftops,
        holes=holes,
        crops=crops,
        preds_by_model=saved_preds,
        model_cols=VISUAL_MODELS,
        out_path=OUT_DIR / "fig5_rooftop_failure_cases.png",
        weights_by_idx=saved_weights_19,
        title="Hardest Validation 64x64 Rooftop/Skyline-Edge Failure Cases & #19 Learned Prior Gate Maps",
        per_hole_mae=per_hole_mae,
        show_zoom=True,
    )

    elapsed = time.perf_counter() - t_start
    print(f"\nDone in {elapsed:.1f}s. Outputs saved to {OUT_DIR}")


if __name__ == "__main__":
    main()
