#!/usr/bin/env python3
"""Download extra photos from several Commons categories (2026-11-11).

Why: the teacher advised a more homogeneous dataset (daytime, Victoria Harbour visible, HK Island
skyline) and the original 278 files will shrink after filtering, so we add files from:
    Category:Hong Kong skylines (Central and Western District)
    Category:Hong Kong skylines (Wan Chai District)
    Category:Tsim Sha Tsui Promenade
Only files directly in these categories (no sub-categories) -- see --include-subcats.

What it does (reuses the functions in fetch_commons_v2.py, which is left unchanged)
  1. Lists the files of each category through the official API (author, licence, sha1, ...).
  2. Keeps jpeg/png only; drops files whose sha1 is already in data_v2/metadata.csv
     (those are the SAME photo, so it must not be counted twice) and files listed twice here.
  3. Downloads 1280-px-wide thumbnails (same as data_v2) into <out>/images/ with the
     "<sha1[:10]>_<slug>.jpg" names, so names can never clash.
  4. Near-duplicate check (dhash, Hamming <= threshold) inside the new files AND against data_v2
     images; every pair goes to near_dup_pairs.csv (used later for the split: same-group files
     must stay on one side).
  5. Writes metadata.csv, download_info.json (with download date), overlap_with_v2.csv.

Usage:  uv run python fetch_commons_extra.py            (downloads)
        uv run python fetch_commons_extra.py --no-download   (metadata only)
"""
import argparse
import csv
import datetime as dt
import json
import os
import sys
import time
from collections import Counter, defaultdict

import fetch_commons_v2 as fc   # reuse api/list_files/local_name/series_key/dhash/hamming

CATEGORIES = [
    "Category:Hong Kong skylines (Central and Western District)",
    "Category:Hong Kong skylines (Wan Chai District)",
    "Category:Tsim Sha Tsui Promenade",
]
FIELDS = ["title", "series_key", "author", "licence", "licence_url", "date_taken", "uploaded",
          "width", "height", "bytes", "mime", "sha1", "dup_of_sha1", "near_dup_of",
          "page_url", "orig_url", "thumb_url", "local_file", "source_category", "also_in",
          "download_date"]


def read_v2(v2_dir):
    """sha1 -> title, and title -> local path, of the files we already have."""
    sha, path = {}, {}
    with open(os.path.join(v2_dir, "metadata.csv"), encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            sha[r["sha1"]] = r["title"]
            path[r["title"]] = os.path.join(v2_dir, r["local_file"])
    return sha, path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data_extra")
    ap.add_argument("--v2", default="data_v2")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--include-subcats", action="store_true")
    ap.add_argument("--no-download", action="store_true")
    ap.add_argument("--delay", type=float, default=0.7, help="seconds between downloads (be polite, 429!)")
    ap.add_argument("--phash-threshold", type=int, default=6)
    args = ap.parse_args()

    # generic client name: no personal contact is sent to Wikimedia
    ua = "COMP3057-student-project/1.0 (HKBU coursework; contact: course project, non-commercial)"
    img_dir = os.path.join(args.out, "images")
    os.makedirs(img_dir, exist_ok=True)

    v2_sha, v2_path = read_v2(args.v2)
    print(f"[info] data_v2 has {len(v2_sha)} files")

    cats = list(CATEGORIES)
    if args.include_subcats:
        for c in list(cats):
            cats += fc.list_subcategories(c, ua)

    # ---- 1. list
    rows, by_sha, overlap, skipped_type = [], {}, [], 0
    for c in cats:
        info = fc.category_count(c, ua)
        n_new = n_v2 = n_same = 0
        for r in fc.list_files(c, ua, args.width):
            if r["mime"] not in ("image/jpeg", "image/png"):
                skipped_type += 1
                continue
            if r["sha1"] in v2_sha:                      # already in data_v2
                overlap.append((r["title"], v2_sha[r["sha1"]], c))
                n_v2 += 1
                continue
            if r["sha1"] in by_sha:                      # already listed in an earlier category here
                by_sha[r["sha1"]]["also_in"] += ("; " if by_sha[r["sha1"]]["also_in"] else "") + c
                n_same += 1
                continue
            r["also_in"] = ""
            by_sha[r["sha1"]] = r
            rows.append(r)
            n_new += 1
        print(f"[list] {c}: category reports {info.get('files')} files -> "
              f"new {n_new}, already in data_v2 {n_v2}, repeated here {n_same}")
        time.sleep(1)
    print(f"[filter] new files: {len(rows)}   skipped non-jpeg/png: {skipped_type}")

    today = dt.date.today().isoformat()
    for r in rows:
        r["series_key"] = fc.series_key(r["title"])
        r["local_file"] = os.path.join("images", fc.local_name(r))
        r["download_date"] = today
        r["dup_of_sha1"] = ""
        r["near_dup_of"] = ""
    names = defaultdict(list)
    for r in rows:
        names[r["local_file"].lower()].append(r["title"])
    clashes = {k: v for k, v in names.items() if len(v) > 1}
    if clashes:
        sys.exit(f"[error] local file names clash: {clashes}")

    # ---- 2. download
    pairs, on_disk = [], None
    if not args.no_download:
        failed = []
        for i, r in enumerate(rows, 1):
            dest = os.path.join(args.out, r["local_file"])
            if os.path.exists(dest) and os.path.getsize(dest) > 0:
                continue
            try:
                with open(dest, "wb") as f:
                    f.write(fc.http_get(r["thumb_url"], ua, binary=True))
            except Exception as e:
                failed.append(r["title"])
                r["local_file"] = ""
                print(f"[warn] failed {r['title']}: {e}", file=sys.stderr)
            if i % 25 == 0:
                print(f"[download] {i}/{len(rows)}")
            time.sleep(args.delay)

        # ---- 3. near duplicates: new vs new, and new vs data_v2
        new_h = {r["title"]: fc.dhash(os.path.join(args.out, r["local_file"]))
                 for r in rows if r["local_file"]}
        new_h = {k: v for k, v in new_h.items() if v is not None}
        v2_h = {t: fc.dhash(p) for t, p in v2_path.items() if os.path.exists(p)}
        v2_h = {k: v for k, v in v2_h.items() if v is not None}
        by_title = {r["title"]: r for r in rows}
        titles = list(new_h)
        for i, a in enumerate(titles):
            for b in titles[:i]:
                d = fc.hamming(new_h[a], new_h[b])
                if d <= args.phash_threshold:
                    pairs.append((b, a, d, "new-new"))
                    by_title[a]["near_dup_of"] = by_title[a]["near_dup_of"] or b
            for b, hb in v2_h.items():
                d = fc.hamming(new_h[a], hb)
                if d <= args.phash_threshold:
                    pairs.append((b, a, d, "v2-new"))
                    by_title[a]["near_dup_of"] = by_title[a]["near_dup_of"] or b
        with open(os.path.join(args.out, "near_dup_pairs.csv"), "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["title_a", "title_b", "hamming", "kind"])
            w.writerows(pairs)

        on_disk = len([x for x in os.listdir(img_dir) if not x.startswith(".")])
        missing = [r["title"] for r in rows if not r["local_file"]]
        print(f"[check] rows={len(rows)} files_on_disk={on_disk} failed={len(missing)}")

    # ---- 4. write
    with open(os.path.join(args.out, "metadata.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(args.out, "overlap_with_v2.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["title_here", "title_in_v2", "category"])
        w.writerows(overlap)

    lic = Counter(r["licence"] or "(unknown)" for r in rows)
    authors = Counter(r["author"] or "(unknown)" for r in rows)
    wide = sum(1 for r in rows if r["height"] and r["width"] / r["height"] > 2.5)
    small = sum(1 for r in rows if min(r["width"], r["height"]) < 512)
    summary = {
        "categories": cats, "download_date": today, "include_subcats": args.include_subcats,
        "thumb_width": args.width, "new_files": len(rows), "overlap_with_v2": len(overlap),
        "files_on_disk": on_disk, "near_dup_pairs": len(pairs),
        "new_files_with_near_dup": sum(1 for r in rows if r["near_dup_of"]),
        "very_wide_aspect_gt_2.5": wide, "short_side_lt_512": small,
        "script": "fetch_commons_extra.py",
    }
    with open(os.path.join(args.out, "download_info.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print("\n===== SUMMARY =====")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print("top authors:", authors.most_common(8))
    print("licences:", dict(lic))


if __name__ == "__main__":
    main()
