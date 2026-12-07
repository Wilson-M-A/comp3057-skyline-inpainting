#!/usr/bin/env python3
"""Download Hong Kong skyline photos (mostly Flickr) through the Openverse API.  (2026-11-11)

Openverse (https://openverse.org, run by WordPress) indexes openly licensed images and gives
author, licence and the original page for each. Anonymous access works for light use.

What it does
  1. For each search phrase in QUERIES, asks the API for Flickr images whose licence allows
     commercial use AND modification (cc0, pdm, by, by-sa). NC / ND licences are excluded.
  2. Removes repeats (same Openverse id / same image url) and tiny or panorama-shaped images.
  3. Downloads the image the API links to (usually about 1024 px wide) into <out>/images/,
     named "<sha1[:10]>_<slug>.jpg" (sha1 of the bytes we downloaded).
  4. Compares a perceptual hash (dhash) with every image in --compare dirs (default: data_v2,
     data_extra and "available data") and inside the new set. Pairs within the threshold are
     written to near_dup_pairs.csv and flagged in metadata.csv. NOTHING is deleted: the same
     photo is often uploaded to both Flickr and Commons, and you decide which copy stays.
  5. Writes metadata.csv (author, licence, source page, query that found it, download date)
     and download_info.json.

Search results are noisy (camera tests, people, other cities), so every image still needs your
eye. `query` in metadata.csv shows which phrase found it.

Usage
  uv run python fetch_openverse.py                  # search + download
  uv run python fetch_openverse.py --no-download    # metadata only
The API may answer 429 (rate limit). The script then waits, and if it keeps happening it stops
and keeps what it already has -- just run it again later (files already downloaded are skipped).
"""
import argparse
import csv
import datetime as dt
import hashlib
import io
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter, defaultdict

import fetch_commons_v2 as fc   # only for dhash() / hamming()

API = "https://api.openverse.org/v1/images/"
UA = "COMP3057-student-project/1.0 (HKBU coursework; non-commercial)"

QUERIES = [
    "hong kong skyline",
    "hong kong island skyline",
    "victoria harbour",
    "victoria harbour hong kong skyline",
    "hong kong central skyline harbour",
    "hong kong wan chai harbour",
    "hong kong convention exhibition centre",
    "tsim sha tsui promenade skyline",
    "hong kong harbour view",
    "hong kong cityscape",
]
LICENCES = "cc0,pdm,by,by-sa"          # allow commercial use + modification
FIELDS = ["id", "title", "creator", "licence", "licence_version", "licence_url", "source",
          "page_url", "image_url", "width", "height", "query", "sha1", "near_dup_of",
          "near_dup_dist", "local_file", "download_date"]


def get(url, binary=False, retries=4):
    delay = 5.0
    for attempt in range(retries):
        req = urllib.request.Request(url, headers={"User-Agent": UA})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                data = r.read()
                return data if binary else data.decode("utf-8")
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503, 504) and attempt < retries - 1:
                try:
                    wait = float(e.headers.get("Retry-After", delay))
                except (TypeError, ValueError):
                    wait = delay
                print(f"   [wait] HTTP {e.code}, sleeping {max(wait, delay):.0f}s", flush=True)
                time.sleep(max(wait, delay))
                delay *= 2
                continue
            raise
        except (urllib.error.URLError, TimeoutError):
            if attempt < retries - 1:
                time.sleep(delay)
                delay *= 2
                continue
            raise


def search(query, page, args):
    params = dict(q=query, source="flickr", license=LICENCES, page_size=20, page=page)
    return json.loads(get(API + "?" + urllib.parse.urlencode(params)))


def slugify(title):
    s = re.sub(r"[^A-Za-z0-9-]+", "_", title or "").strip("_")[:60]
    return s


def existing_hashes(dirs):
    """dhash of every jpg/png directly inside the given dirs (or their images/ subfolder)."""
    out = {}
    for d in dirs:
        for root in (d, os.path.join(d, "images")):
            if not os.path.isdir(root):
                continue
            for name in os.listdir(root):
                if name.lower().endswith((".jpg", ".jpeg", ".png")):
                    h = fc.dhash(os.path.join(root, name))
                    if h is not None:
                        out[os.path.join(os.path.basename(d), name)] = h
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data_openverse")
    ap.add_argument("--max-pages", type=int, default=6, help="pages (20 results each) per query")
    ap.add_argument("--min-short-side", type=int, default=512)
    ap.add_argument("--max-aspect", type=float, default=2.5)
    ap.add_argument("--delay", type=float, default=1.0, help="seconds between requests")
    ap.add_argument("--compare", nargs="*", default=["data_v2", "data_extra", "available data"])
    ap.add_argument("--phash-threshold", type=int, default=6)
    ap.add_argument("--no-download", action="store_true")
    args = ap.parse_args()

    img_dir = os.path.join(args.out, "images")
    os.makedirs(img_dir, exist_ok=True)
    today = dt.date.today().isoformat()

    # ---- 1. search
    rows, seen_id, seen_url = [], set(), set()
    for q in QUERIES:
        got = new = 0
        for page in range(1, args.max_pages + 1):
            try:
                d = search(q, page, args)
            except urllib.error.HTTPError as e:
                print(f"[stop] query {q!r} page {page}: HTTP {e.code} -> next query", flush=True)
                break
            res = d.get("results", [])
            if not res:
                break
            for r in res:
                got += 1
                w, h = r.get("width") or 0, r.get("height") or 0
                if r["id"] in seen_id or r["url"] in seen_url:
                    continue
                if not w or not h or min(w, h) < args.min_short_side or w / h > args.max_aspect:
                    continue
                seen_id.add(r["id"])
                seen_url.add(r["url"])
                new += 1
                rows.append({
                    "id": r["id"], "title": (r.get("title") or "").strip(),
                    "creator": r.get("creator") or "", "licence": r.get("license") or "",
                    "licence_version": r.get("license_version") or "",
                    "licence_url": r.get("license_url") or "", "source": r.get("source") or "",
                    "page_url": r.get("foreign_landing_url") or "", "image_url": r["url"],
                    "width": w, "height": h, "query": q, "sha1": "", "near_dup_of": "",
                    "near_dup_dist": "", "local_file": "", "download_date": today})
            time.sleep(args.delay)
            if page >= d.get("page_count", page):
                break
        print(f"[search] {q!r}: {got} results seen, {new} new kept (total {len(rows)})", flush=True)

    # ---- 2. download
    pairs = []
    if not args.no_download:
        failed = 0
        for i, r in enumerate(rows, 1):
            try:
                data = get(r["image_url"], binary=True)
                from PIL import Image
                with Image.open(io.BytesIO(data)) as im:
                    im.verify()
                r["sha1"] = hashlib.sha1(data).hexdigest()
            except Exception as e:
                failed += 1
                print(f"[warn] failed {r['image_url']}: {e}", file=sys.stderr, flush=True)
                continue
            ext = ".png" if data[:4] == b"\x89PNG" else ".jpg"
            name = f"{r['sha1'][:10]}_{slugify(r['title'])}".rstrip("_") + ext
            r["local_file"] = os.path.join("images", name)
            dest = os.path.join(args.out, r["local_file"])
            if not os.path.exists(dest):
                with open(dest, "wb") as f:
                    f.write(data)
            if i % 25 == 0:
                print(f"[download] {i}/{len(rows)}", flush=True)
            time.sleep(args.delay)

        # exact repeats among the new files (same bytes under two ids)
        by_sha = defaultdict(list)
        for r in rows:
            if r["sha1"]:
                by_sha[r["sha1"]].append(r)
        n_exact = 0
        for group in by_sha.values():
            for r in group[1:]:
                r["near_dup_of"], r["near_dup_dist"] = group[0]["id"], 0
                n_exact += 1

        # ---- 3. perceptual duplicates: vs other folders, and new vs new
        old = existing_hashes(args.compare)
        print(f"[dedup] hashed {len(old)} existing images from {args.compare}", flush=True)
        new_h = {}
        for r in rows:
            if r["local_file"]:
                h = fc.dhash(os.path.join(args.out, r["local_file"]))
                if h is not None:
                    new_h[r["id"]] = h
        by_id = {r["id"]: r for r in rows}
        ids = list(new_h)
        for i, a in enumerate(ids):
            for b in ids[:i]:
                dist = fc.hamming(new_h[a], new_h[b])
                if dist <= args.phash_threshold:
                    pairs.append((by_id[b]["local_file"], by_id[a]["local_file"], dist, "new-new"))
                    if not by_id[a]["near_dup_of"]:
                        by_id[a]["near_dup_of"], by_id[a]["near_dup_dist"] = by_id[b]["local_file"], dist
            for name, hb in old.items():
                dist = fc.hamming(new_h[a], hb)
                if dist <= args.phash_threshold:
                    pairs.append((name, by_id[a]["local_file"], dist, "old-new"))
                    if not by_id[a]["near_dup_of"]:
                        by_id[a]["near_dup_of"], by_id[a]["near_dup_dist"] = name, dist
        with open(os.path.join(args.out, "near_dup_pairs.csv"), "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["file_a", "file_b", "hamming", "kind"])
            w.writerows(pairs)
        on_disk = len([x for x in os.listdir(img_dir) if not x.startswith(".")])
        print(f"[check] rows={len(rows)} files_on_disk={on_disk} failed={failed} "
              f"exact_repeats={n_exact}", flush=True)
    else:
        on_disk = None

    # ---- 4. write
    with open(os.path.join(args.out, "metadata.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    lic = Counter(f"{r['licence']} {r['licence_version']}".strip() for r in rows)
    creators = Counter(r["creator"] or "(unknown)" for r in rows)
    summary = {
        "api": API, "download_date": today, "source_filter": "flickr", "licences_allowed": LICENCES,
        "queries": QUERIES, "max_pages_per_query": args.max_pages,
        "rows": len(rows), "files_on_disk": on_disk,
        "rows_flagged_near_dup": sum(1 for r in rows if r["near_dup_of"]),
        "compared_against": args.compare, "script": "fetch_openverse.py",
    }
    with open(os.path.join(args.out, "download_info.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print("\n===== SUMMARY =====")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print("licences:", dict(lic))
    print("top creators:", creators.most_common(8))


if __name__ == "__main__":
    main()
