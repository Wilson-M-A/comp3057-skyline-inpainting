"""Strict one-shot test-set evaluation script for frozen COMP3057 models.

SAFETY GUARD:
  Per course rules, the 62-photo (620-hole) test set may only be evaluated ONCE
  after all models are frozen and validation reproducibility is verified.
  This script REFUSES to read or evaluate test data unless ``--confirm-one-shot-test``
  is explicitly passed, and refuses to overwrite an existing ``results/test_final/``
  run unless ``--force`` is also passed.

  To smoke-test the full pipeline without touching any test image, pass ``--dry-run-val``
  (runs on 10 validation holes into ``results/test_dry_run_val/``).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import torch

from analyze_validation import (
    BOOTSTRAP_PAIRS,
    VISUAL_KEYS,
    VISUAL_MODELS,
    render_fig2_model_progression,
    render_fig3_region_breakdown,
)
from eval_common import (
    REGION_EN,
    REGIONS,
    SPLITS,
    aggregate_by_region,
    aggregate_gate_weights_by_region,
    aggregate_macro,
    evaluate_model_batched,
    evaluate_telea,
    load_split_data,
    paired_bootstrap_ci,
    precompute_priors,
    render_comparison_grid,
    sha256_file,
    verify_zero_leakage_all_modes,
    write_csv,
)
from models import FROZEN_MODELS, ROOT


def _git_head() -> str:
    try:
        out = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        return out
    except Exception:
        return "unknown"


def _patch_svg_title(svg_path: Path, old: str, new: str) -> None:
    txt = svg_path.read_text(encoding="utf-8")
    svg_path.write_text(txt.replace(old, new), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="One-shot frozen test-set evaluation for COMP3057.")
    parser.add_argument(
        "--confirm-one-shot-test",
        action="store_true",
        help="Explicitly unlock the single allowed evaluation on splits_v2 test split (62 photos / 620 holes).",
    )
    parser.add_argument(
        "--dry-run-val",
        action="store_true",
        help="Pipeline smoke test on 10 validation holes ONLY (never reads test images).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Allow overwriting an existing results/test_final/summary_all_models.csv.",
    )
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()

    if args.confirm_one_shot_test and args.dry_run_val:
        sys.exit("Error: --confirm-one-shot-test and --dry-run-val are mutually exclusive.")

    if not args.confirm_one_shot_test and not args.dry_run_val:
        print(
            "REFUSED: Test-set evaluation is locked by default.\n"
            "  - To verify the pipeline without touching test data:  --dry-run-val\n"
            "  - To run the ONE-SHOT final test evaluation:          --confirm-one-shot-test",
            file=sys.stderr,
        )
        sys.exit(2)

    if args.dry_run_val:
        split = "val"
        max_holes = 10
        out_dir = ROOT / "results" / "test_dry_run_val"
        n_boot = 200
        print("[DRY-RUN] Running on 10 VALIDATION holes only. Test split is NOT touched.")
    else:
        split = "test"
        max_holes = None
        out_dir = ROOT / "results" / "test_final"
        n_boot = 5000
        if (out_dir / "summary_all_models.csv").exists() and not args.force:
            sys.exit(
                f"REFUSED: {out_dir / 'summary_all_models.csv'} already exists. "
                "The test set has already been evaluated once (pass --force only if strictly necessary)."
            )
        print("[ONE-SHOT TEST] Evaluating frozen models on splits_v2 test split (62 photos / 620 holes).")

    t_start = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cpu")

    print("[1/5] Verifying zero-leakage input builders across all 6 input modes...")
    verify_zero_leakage_all_modes()

    print(f"[2/5] Loading '{split}' split via splits_v2/manifest.csv + fixed_masks.csv (SHA-1 verified)...")
    crops, holes = load_split_data(split, max_holes=max_holes)
    print(f"      Loaded {len(crops)} photos, {len(holes)} holes.")
    for reg in REGIONS:
        c = sum(1 for h in holes if h["region"] == reg)
        print(f"      Region '{reg}' ({REGION_EN[reg]}): {c} holes ({c / max(len(holes), 1):.1%})")

    print("[3/5] Precomputing Telea, outer Canny edges, and flipped Telea once...")
    pre_telea, pre_edge, pre_flip_telea = precompute_priors(crops, holes)
    save_indices = {i for i, h in enumerate(holes) if h["side"] == 64}
    if not save_indices:
        save_indices = set(range(len(holes)))

    all_per_hole: dict[str, list[dict[str, Any]]] = {}
    summary_rows: list[dict[str, Any]] = []
    city_rows_all: list[dict[str, Any]] = []
    region_rows_all: list[dict[str, Any]] = []
    gate_rows_all: list[dict[str, Any]] = []
    saved_preds: dict[str, dict[int, Any]] = {}
    saved_weights_19: dict[int, Any] = {}
    ckpt_hashes: dict[str, str] = {}

    print("[4/5] Evaluating Telea + 12 frozen checkpoints (+ TTA for #18/#17/#19)...")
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
            net_latency_ms=t_lat,
            e2e_latency_ms=t_lat,
            **t_macro,
        )
    )
    print(
        f"  [ok] {'telea':22s} MAE={t_macro['mae_overall']:6.4f} (32:{t_macro['mae_32']:6.3f} 64:{t_macro['mae_64']:6.3f}) "
        f"PSNR={t_macro['psnr_overall']:5.2f} SSIM={t_macro['ssim_overall']:.4f} sharp={t_macro['sharpness_overall']:.3f}"
    )

    for spec in FROZEN_MODELS:
        ckpt_hashes[spec.key] = sha256_file(ROOT / spec.ckpt_rel)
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
                batch_size=args.batch_size,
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

            lbl = f"{spec.label} + TTA" if use_tta else spec.label
            summary_rows.append(
                dict(
                    model=mkey,
                    label=lbl,
                    group=spec.group,
                    params=n_params,
                    net_latency_ms=net_ms,
                    e2e_latency_ms=e2e_ms,
                    **macro,
                )
            )
            print(
                f"  [ok] {mkey:22s} MAE={macro['mae_overall']:6.4f} (32:{macro['mae_32']:6.3f} 64:{macro['mae_64']:6.3f}) "
                f"PSNR={macro['psnr_overall']:5.2f} SSIM={macro['ssim_overall']:.4f} sharp={macro['sharpness_overall']:.3f}"
            )

    print("[5/5] Writing CSVs, Bootstrap CIs, charts, visual panels, and audit receipt...")
    boot_rows = [
        paired_bootstrap_ci(all_per_hole[a], all_per_hole[b], metric="mae", n_boot=n_boot, seed=42)
        for a, b in BOOTSTRAP_PAIRS
    ]
    write_csv(out_dir / "summary_all_models.csv", summary_rows)
    write_csv(out_dir / "by_city.csv", city_rows_all)
    write_csv(out_dir / "region_breakdown.csv", region_rows_all)
    write_csv(out_dir / "gate_weights_by_region.csv", gate_rows_all)
    write_csv(out_dir / "bootstrap_cis.csv", boot_rows)
    write_csv(out_dir / "per_hole_scores.csv", [r for rows in all_per_hole.values() for r in rows])

    if not args.dry_run_val:
        prog_svg = out_dir / "fig_test_progression.svg"
        render_fig2_model_progression(prog_svg, summary_rows)
        _patch_svg_title(prog_svg, "Validation Performance Progression", "Final Test-Set Performance Progression")

        reg_svg = out_dir / "fig_test_region_breakdown.svg"
        render_fig3_region_breakdown(reg_svg, region_rows_all)
        _patch_svg_title(reg_svg, "Validation MAE by Semantic Skyline Region (All 610 Holes", f"Test-Set MAE by Semantic Skyline Region (All {len(holes)} Holes")

    per_hole_mae: dict[tuple[str, int], float] = {}
    for mkey in VISUAL_KEYS:
        for idx, r in enumerate(all_per_hole[mkey]):
            per_hole_mae[(mkey, idx)] = r["mae"]

    pool_idx = sorted(save_indices)

    # Top success cases (2 per region where #19 beats Telea most strongly, distinct photos)
    success_cases: list[int] = []
    used_s: set[str] = set()
    for reg in ("纯天空或水面", "楼体及周边", "楼体与天空交界"):
        cands = [
            (per_hole_mae[("telea", i)] - per_hole_mae[("19_mp7_axial_ffc_tta", i)], i)
            for i in pool_idx
            if holes[i]["region"] == reg
        ]
        cands.sort(reverse=True)
        picked = 0
        for _, idx in cands:
            sha = holes[idx]["sha1"]
            if sha in used_s and len(crops) >= 6:
                continue
            success_cases.append(idx)
            used_s.add(sha)
            picked += 1
            if picked == 2:
                break

    if success_cases:
        render_comparison_grid(
            case_indices=success_cases,
            holes=holes,
            crops=crops,
            preds_by_model=saved_preds,
            model_cols=VISUAL_MODELS,
            out_path=out_dir / "test_success_cases.png",
            weights_by_idx=saved_weights_19,
            title=f"{'Test' if split == 'test' else 'Dry-Run Val'} 64x64 Success Cases Across Semantic Regions",
            per_hole_mae=per_hole_mae,
            show_zoom=True,
        )

    # Hardest failure cases (top 6 highest MAE of #19 across distinct photos)
    fail_cands = sorted(
        ((per_hole_mae[("19_mp7_axial_ffc_tta", i)], i) for i in pool_idx),
        reverse=True,
    )
    fail_cases: list[int] = []
    used_f: set[str] = set()
    for _, idx in fail_cands:
        sha = holes[idx]["sha1"]
        if sha in used_f and len(crops) >= 6:
            continue
        fail_cases.append(idx)
        used_f.add(sha)
        if len(fail_cases) == 6:
            break

    if fail_cases:
        render_comparison_grid(
            case_indices=fail_cases,
            holes=holes,
            crops=crops,
            preds_by_model=saved_preds,
            model_cols=VISUAL_MODELS,
            out_path=out_dir / "test_failure_cases.png",
            weights_by_idx=saved_weights_19,
            title=f"{'Test' if split == 'test' else 'Dry-Run Val'} 64x64 Hardest / Failure Cases (Highest #19 MAE)",
            per_hole_mae=per_hole_mae,
            show_zoom=True,
        )

    receipt = dict(
        evaluated_at_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
        split=split,
        dry_run=args.dry_run_val,
        git_head=_git_head(),
        photos=len(crops),
        holes=len(holes),
        manifest_sha256=sha256_file(SPLITS / "manifest.csv"),
        fixed_masks_sha256=sha256_file(SPLITS / "fixed_masks.csv"),
        checkpoint_sha256s=ckpt_hashes,
        elapsed_seconds=round(time.perf_counter() - t_start, 2),
    )
    (out_dir / "test_eval_receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"\nDone in {receipt['elapsed_seconds']}s. Saved to {out_dir}")


if __name__ == "__main__":
    main()
