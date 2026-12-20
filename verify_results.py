"""Check the public archive offline using only Python's standard library.

This reads metadata, checkpoint bytes and archived scores. It does not access
photos, load PyTorch models, run inference, or regenerate any results.
"""

import csv
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from operator import itemgetter
from pathlib import Path
from statistics import fmean

ROOT = Path(__file__).resolve().parent
SPLITS = ROOT / "splits_v2"
RESULTS = ROOT / "results"
SIDES = ("32", "64")
HOLE = itemgetter("split", "city", "file", "sha1", "side", "number", "x", "y")
WEIGHTS = {
    "base_ep100": "unet_baseline_resume_result 100/best.pt",
    "13_base_ep200": "unet256_baseline_continue_result 200/best.pt",
    "09_edge": "unet256_edge_result/best.pt",
    "10_attn": "unet256_attention_result new10/best.pt",
    "11_edge_attn": "unet256_edge_attention_result/best.pt",
    "14_telea_res": "unet256_telea_residual_result 14/best.pt",
    "15_fusion": "unet256_telea_res_fusion_result15/best.pt",
    "16_gan_best": "unet256_telea_res_gan_result 16/best_mae.pt",
    "16_gan_final": "unet256_telea_res_gan_result 16/final_gan.pt",
    "18_mp3_noffc": "unet256_multiprior_noffc_result 18/best.pt",
    "17_mp3_ffc": "unet256_multiprior_ffc_result 17/best.pt",
    "19_mp7_axial_ffc": "unet256_multiprior7_axial_ffc_result 19/best.pt",
}
TTA = {"18_mp3_noffc_tta", "17_mp3_ffc_tta", "19_mp7_axial_ffc_tta"}
MODELS = set(WEIGHTS) | TTA | {"telea"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def matches(value, recorded):
    return math.isfinite(value) and math.isclose(value, float(recorded), rel_tol=0, abs_tol=1e-8)


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def check_hash(path, expected):
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    require(actual == expected, f"SHA-256 mismatch in {path.relative_to(ROOT)}")


def check_receipt():
    path = RESULTS / "test_final/test_eval_receipt.json"
    receipt = json.loads(path.read_text(encoding="utf-8"))
    require(receipt["split"] == "test" and receipt["dry_run"] is False
            and (receipt["photos"], receipt["holes"]) == (62, 620), "Unexpected test receipt")
    check_hash(SPLITS / "manifest.csv", receipt.get("public_manifest_sha256", receipt["manifest_sha256"]))
    check_hash(SPLITS / "fixed_masks.csv", receipt["fixed_masks_sha256"])
    hashes = receipt["checkpoint_sha256s"]
    require(isinstance(hashes, dict) and hashes.keys() == WEIGHTS.keys(),
            "Unexpected checkpoint list in receipt")
    for model, filename in WEIGHTS.items():
        check_hash(ROOT / filename, hashes[model])
    print("PASS  Public manifest, fixed masks and 12 checkpoint hashes match the receipt.")


def check_splits():
    photos = rows(SPLITS / "manifest.csv")
    by_id = {r["sha1"]: r for r in photos}
    require(len(by_id) == len(photos) == len({r["file"] for r in photos}) == 512,
            "Missing or duplicate photo IDs or filenames")
    require(Counter(r["split"] for r in photos) == {"train": 389, "val": 61, "test": 62},
            "Unexpected split counts")
    groups = {}
    for r in photos:
        require(all(r[k] for k in ("sha1", "group", "city", "file")), "Incomplete photo metadata")
        require(groups.setdefault(r["group"], r["split"]) == r["split"],
                f"Photo group {r['group']} crosses splits")
    require(len(groups) == 425, "Unexpected number of photo groups")

    fixed = rows(SPLITS / "fixed_masks.csv")
    expected = {(sha, side, str(i)) for sha, r in by_id.items() if r["split"] != "train"
                for side in SIDES for i in range(1, 6)}
    keys = {(r["sha1"], r["side"], r["number"]) for r in fixed}
    require(keys == expected and len(fixed) == len(expected), "Missing or repeated fixed mask IDs")
    positions = set()
    for r in fixed:
        require(all(r[k] == by_id[r["sha1"]][k] for k in ("split", "city", "file")),
                f"Mask assigned to the wrong photo: {r['file']}")
        x, y = int(r["x"]), int(r["y"])
        require(0 <= min(x, y) and max(x, y) <= 256 - int(r["side"]),
                f"Mask outside the crop: {r['file']}")
        positions.add((r["sha1"], r["side"], x, y))
    require(len(positions) == len(fixed), "Repeated fixed mask positions")
    print("PASS  512 photos, 425 disjoint groups and 1,230 fixed masks.")
    return fixed


def check_scores(split, folder, fixed):
    expected = Counter(HOLE(r) for r in fixed if r["split"] == split)
    scores = defaultdict(list)
    for r in rows(RESULTS / folder / "per_hole_scores.csv"):
        scores[r["model"]].append(r)
    summary = rows(RESULTS / folder / "summary_all_models.csv")
    require(len(summary) == len(MODELS) and {r["model"] for r in summary} == set(scores) == MODELS,
            f"Missing or duplicate configurations for {split}")

    for row in summary:
        key = row["model"]
        label = f"{split} / {key}"
        require(Counter(map(HOLE, scores[key])) == expected, f"{label}: fixed masks differ")
        # Every photo contributes exactly five holes per size, so a city mean
        # over holes gives each photo equal weight within that city.
        for metric in ("mae", "mse", "psnr", "ssim"):
            groups = defaultdict(list)
            for r in scores[key]:
                groups[r["side"], r["city"]].append(float(r[metric]))
            require(len(groups) == 6, f"{label}: expected three cities and two sizes")
            values = {s: fmean(fmean(v) for (side, _), v in groups.items() if side == s) for s in SIDES}
            values["overall"] = fmean(values.values())
            for size, result in values.items():
                column = f"{metric}_{size}"
                require(matches(result, row[column]),
                        f"{label}: {column} differs from per-hole scores")
        if split == "val" and key in TTA:
            require(row["run_json_mae"] == row["repro_diff"] == "",
                    f"{label}: TTA has no training-run reference")
        elif split == "val":
            diff = float(row["mae_overall"]) - float(row["run_json_mae"])
            require(matches(diff, row["repro_diff"]),
                    f"{label}: repro_diff should equal mae_overall minus run_json_mae")
    print(f"PASS  {split}: 16 configurations × {len(expected)} holes. MAE, MSE, PSNR and SSIM agree.")


if __name__ == "__main__":
    try:
        check_receipt()
        masks = check_splits()
        check_scores("val", "validation_analysis", masks)
        check_scores("test", "test_final", masks)
        print("Archive checks complete. No photos or model inference were used.")
    except (OSError, ValueError, KeyError, TypeError, csv.Error) as exc:
        sys.exit(f"Verification failed: {exc}")
