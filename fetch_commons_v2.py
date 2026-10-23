#!/usr/bin/env python3
"""Download a Wikimedia Commons category (pilot data) with provenance metadata.  -- version 2

COMP3057 project: patch reconstruction on
https://commons.wikimedia.org/wiki/Category:Hong_Kong_skylines_(Hong_Kong_Island)

Why version 2 (bug found 2026-10-23 in fetch_commons.py)
  v1 built local file names from the title alone and replaced every non-ASCII character
  (Chinese, etc.) with "_". Different files then got the same name ("_-_panoramio.jpg"), and
  macOS ignores case, so "_.JPG" and "_.jpg" were also the same file. The download loop skipped
  "already existing" files, so 4 of the 278 files were never downloaded and their metadata rows
  pointed at someone else's image. Fixes in v2:
    * local name = first 10 hex chars of the file's sha1 + an ASCII slug of the title,
      so two different files can never share a name (case-insensitively)
    * the script stops if two rows would still map to the same name
    * after downloading it checks that every row has its own file on disk
    * near duplicates: every pair within the threshold is written to near_dup_pairs.csv

What it does
  1. Lists every file in the category through the official MediaWiki API
     (optionally including sub-categories with --include-subcats).
  2. Saves per-file metadata (author, licence, size, sha1, upload time, ...) to metadata.csv.
  3. Downloads a downscaled copy (default 1024 px wide) of each file -- NOT the originals.
  4. Flags exact duplicates (same sha1), near duplicates (perceptual hash, needs Pillow),
     and guesses a "series_key" so burst shots / numbered sequences can be split together.
  5. Prints a summary and writes download_info.json (category, date, counts).

Usage
  python3 fetch_commons_v2.py --contact "your@email" --out data_v2
  python3 fetch_commons_v2.py --contact "your@email" --out data_v2 --no-download   # metadata only

Only the Python standard library is required. Pillow is optional (near-duplicate detection).
Wikimedia asks API clients to identify themselves, so put a real contact in --contact.
"""
import argparse
import csv
import datetime as dt
import html
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter, defaultdict

API = "https://commons.wikimedia.org/w/api.php"
DEFAULT_CATEGORY = "Category:Hong_Kong_skylines_(Hong_Kong_Island)"


# ----------------------------------------------------------------------------- HTTP
def http_get(url, ua, retries=5, binary=False):
    delay = 2.0
    for attempt in range(retries):
        req = urllib.request.Request(url, headers={"User-Agent": ua})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                data = r.read()
                return data if binary else data.decode("utf-8")
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503, 504) and attempt < retries - 1:
                wait = float(e.headers.get("Retry-After", delay)) if e.headers else delay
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


def api(params, ua):
    q = dict(params, format="json", formatversion="2")
    return json.loads(http_get(API + "?" + urllib.parse.urlencode(q), ua))


# ----------------------------------------------------------------------------- listing
def list_subcategories(cat, ua):
    out, cont = [], {}
    while True:
        d = api(dict(action="query", list="categorymembers", cmtitle=cat,
                     cmtype="subcat", cmlimit="500", **cont), ua)
        out += [m["title"] for m in d["query"]["categorymembers"]]
        if "continue" not in d:
            return out
        cont = d["continue"]


def category_count(cat, ua):
    d = api(dict(action="query", prop="categoryinfo", titles=cat), ua)
    page = d["query"]["pages"][0]
    return page.get("categoryinfo", {})


def strip_html(s):
    return html.unescape(re.sub(r"<[^>]+>", "", s or "")).strip()


def list_files(cat, ua, thumb_width):
    """Yield one metadata dict per file in a single category."""
    cont = {}
    while True:
        d = api(dict(
            action="query", generator="categorymembers", gcmtitle=cat,
            gcmtype="file", gcmlimit="50", prop="imageinfo",
            iiprop="url|size|mime|sha1|timestamp|extmetadata",
            iiurlwidth=str(thumb_width), **cont), ua)
        for p in d.get("query", {}).get("pages", []):
            ii = (p.get("imageinfo") or [None])[0]
            if not ii:
                continue
            em = ii.get("extmetadata", {})
            g = lambda k: strip_html(em.get(k, {}).get("value", ""))
            yield {
                "title": p["title"],
                "page_url": ii.get("descriptionurl", ""),
                "orig_url": ii.get("url", ""),
                "thumb_url": ii.get("thumburl") or ii.get("url", ""),
                "width": ii.get("width", 0),
                "height": ii.get("height", 0),
                "mime": ii.get("mime", ""),
                "bytes": ii.get("size", 0),
                "sha1": ii.get("sha1", ""),
                "uploaded": ii.get("timestamp", ""),
                "author": g("Artist"),
                "licence": g("LicenseShortName"),
                "licence_url": g("LicenseUrl"),
                "date_taken": g("DateTimeOriginal"),
                "source_category": cat,
            }
        if "continue" not in d:
            return
        cont = d["continue"]
        time.sleep(0.3)


# ----------------------------------------------------------------------------- grouping
def series_key(title):
    """Guess which burst / numbered series a file belongs to.

    'File:Grand Harbour view 0297.jpg' -> 'grand harbour view'
    'File:Hong Kong (2017) - 1,224.jpg' -> 'hong kong (2017)'
    'File:Central (Hong Kong) (9578076465).jpg' -> 'central (hong kong)'
    It is only a heuristic: always inspect the biggest groups by eye.
    """
    s = re.sub(r"^File:", "", title)
    s = re.sub(r"\.[A-Za-z0-9]+$", "", s)
    s = s.lower()
    s = re.sub(r"\(\d{6,}\)", "", s)            # flickr ids like (9578076465)
    s = re.sub(r"- panoramio( \(\d+\))?", "", s)  # panoramio suffix
    s = re.sub(r"[\s,\-_]*\(?\d[\d,.]*\)?\s*$", "", s)   # trailing counters
    s = re.sub(r"[\s,\-_]*\(\d{1,3}\)\s*$", "", s)   # '(3)' counters, but keep '(2017)' years
    s = re.sub(r"\s+", " ", s).strip(" -_,")
    return s or title.lower()


def local_name(r):
    """Unique, file-system-safe name: '<sha1[:10]>_<ascii slug>.<jpg|png>'.

    The sha1 is a fingerprint of the file content, so different files get different prefixes.
    The slug is only there so a human can still recognise the file; it may be empty for titles
    written entirely in Chinese, which is fine because the prefix alone is unique.
    """
    ext = ".png" if r["mime"] == "image/png" else ".jpg"     # always lower case
    stem = re.sub(r"\.[A-Za-z0-9]+$", "", r["title"][5:])     # drop 'File:' and extension
    slug = re.sub(r"[^A-Za-z0-9-]+", "_", stem).strip("_")[:80]
    prefix = (r["sha1"] or "nosha1")[:10]
    return f"{prefix}_{slug}{ext}" if slug else prefix + ext


def dhash(path, size=8):
    try:
        from PIL import Image
    except ImportError:
        return None
    try:
        with Image.open(path) as im:
            im = im.convert("L").resize((size + 1, size))
            px = list(im.getdata())
    except Exception:
        return None
    bits = 0
    for r in range(size):
        for c in range(size):
            bits = (bits << 1) | (px[r * (size + 1) + c] > px[r * (size + 1) + c + 1])
    return bits


def hamming(a, b):
    return bin(a ^ b).count("1")


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--contact", required=True, help="your e-mail or URL (put in User-Agent, Wikimedia policy)")
    ap.add_argument("--category", default=DEFAULT_CATEGORY)
    ap.add_argument("--out", default="data_raw")
    ap.add_argument("--width", type=int, default=1024, help="thumbnail width in px (default 1024)")
    ap.add_argument("--include-subcats", action="store_true", help="also take files from direct sub-categories")
    ap.add_argument("--no-download", action="store_true", help="metadata only, skip image download")
    ap.add_argument("--delay", type=float, default=0.5, help="seconds between image downloads")
    ap.add_argument("--phash-threshold", type=int, default=6, help="max Hamming distance to call near-duplicate")
    args = ap.parse_args()

    ua = f"COMP3057-student-project/1.0 (HKBU coursework; contact: {args.contact})"
    os.makedirs(args.out, exist_ok=True)
    img_dir = os.path.join(args.out, "images")
    os.makedirs(img_dir, exist_ok=True)

    cat = args.category if args.category.startswith("Category:") else "Category:" + args.category
    info = category_count(cat, ua)
    print(f"[info] {cat}: files={info.get('files')} subcats={info.get('subcats')} pages={info.get('pages')}")

    cats = [cat]
    if args.include_subcats:
        subs = list_subcategories(cat, ua)
        print(f"[info] including {len(subs)} sub-categories: {subs}")
        cats += subs

    rows, seen_titles = [], set()
    for c in cats:
        n_before = len(rows)
        for r in list_files(c, ua, args.width):
            if r["title"] in seen_titles:      # same file listed in two categories
                continue
            seen_titles.add(r["title"])
            rows.append(r)
        print(f"[list] {c}: +{len(rows) - n_before} new files")

    # keep only still images the training code can read
    ok_mime = {"image/jpeg", "image/png"}
    skipped = [r for r in rows if r["mime"] not in ok_mime]
    rows = [r for r in rows if r["mime"] in ok_mime]
    print(f"[filter] kept {len(rows)} jpeg/png, skipped {len(skipped)} other types")

    for r in rows:
        r["series_key"] = series_key(r["title"])
        r["local_file"] = os.path.join("images", local_name(r))
        r["download_date"] = dt.date.today().isoformat()
        r["dup_of_sha1"] = ""
        r["near_dup_of"] = ""

    # v2: refuse to continue if two rows would still share a file (compared case-insensitively,
    # because the macOS file system treats "a.JPG" and "a.jpg" as the same file)
    by_name = defaultdict(list)
    for r in rows:
        by_name[r["local_file"].lower()].append(r["title"])
    clashes = {k: v for k, v in by_name.items() if len(v) > 1}
    if clashes:
        sys.exit(f"[error] local file names clash: {clashes}")

    # exact duplicates
    first_by_sha = {}
    for r in rows:
        if r["sha1"] in first_by_sha:
            r["dup_of_sha1"] = first_by_sha[r["sha1"]]
        else:
            first_by_sha[r["sha1"]] = r["title"]

    # download thumbnails
    if not args.no_download:
        for i, r in enumerate(rows, 1):
            dest = os.path.join(args.out, r["local_file"])
            if os.path.exists(dest) and os.path.getsize(dest) > 0:
                continue
            try:
                data = http_get(r["thumb_url"], ua, binary=True)
                with open(dest, "wb") as f:
                    f.write(data)
            except Exception as e:  # keep going, report at the end
                r["local_file"] = ""
                print(f"[warn] failed {r['title']}: {e}", file=sys.stderr)
            if i % 25 == 0:
                print(f"[download] {i}/{len(rows)}")
            time.sleep(args.delay)

        # near duplicates (needs Pillow)
        hashes = {}
        for r in rows:
            if r["local_file"]:
                h = dhash(os.path.join(args.out, r["local_file"]))
                if h is not None:
                    hashes[r["title"]] = h
        pairs = []
        if hashes:
            by_title = {r["title"]: r for r in rows}
            titles = list(hashes)
            for i, a in enumerate(titles):
                for b in titles[:i]:
                    d = hamming(hashes[a], hashes[b])
                    if d <= args.phash_threshold:
                        pairs.append((b, a, d))
                        if not by_title[a]["near_dup_of"]:      # same column as v1: first earlier match
                            by_title[a]["near_dup_of"] = b
            with open(os.path.join(args.out, "near_dup_pairs.csv"), "w", newline="", encoding="utf-8-sig") as f:
                w = csv.writer(f)
                w.writerow(["title_a", "title_b", "hamming"])
                w.writerows(pairs)
        else:
            print("[info] Pillow not installed -> near-duplicate check skipped (pip install pillow)")

        # v2: every row must have its own, non-empty file on disk
        missing = [r["title"] for r in rows
                   if not r["local_file"] or not os.path.getsize(os.path.join(args.out, r["local_file"]))]
        on_disk = len([f for f in os.listdir(img_dir) if not f.startswith(".")])
        print(f"[check] rows={len(rows)} files_on_disk={on_disk} missing={len(missing)}")
        if missing or on_disk != len(rows):
            print(f"[warn] not every row has its own file: {missing}", file=sys.stderr)

    # write metadata
    fields = ["title", "series_key", "author", "licence", "licence_url", "date_taken", "uploaded",
              "width", "height", "bytes", "mime", "sha1", "dup_of_sha1", "near_dup_of",
              "page_url", "orig_url", "thumb_url", "local_file", "source_category", "download_date"]
    meta_path = os.path.join(args.out, "metadata.csv")
    with open(meta_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    # summary
    groups = defaultdict(list)
    for r in rows:
        groups[r["series_key"]].append(r)
    sizes = Counter(len(v) for v in groups.values())
    big = sorted(groups.items(), key=lambda kv: -len(kv[1]))[:15]
    authors = Counter(r["author"] or "(unknown)" for r in rows)
    lic = Counter(r["licence"] or "(unknown)" for r in rows)
    wide = [r for r in rows if r["width"] and r["height"] and r["width"] / r["height"] > 2.5]
    small = [r for r in rows if min(r["width"], r["height"]) < 512]
    n_dup = sum(1 for r in rows if r["dup_of_sha1"])
    n_near = sum(1 for r in rows if r["near_dup_of"])

    summary = {
        "category": cat,
        "category_url": "https://commons.wikimedia.org/wiki/" + cat.replace(" ", "_"),
        "download_date": dt.date.today().isoformat(),
        "category_reported_files": info.get("files"),
        "files_listed": len(rows) + len(skipped),
        "files_kept_jpeg_png": len(rows),
        "series_groups_guess": len(groups),
        "exact_duplicates": n_dup,
        "near_duplicates": n_near,
        "near_duplicate_pairs": len(pairs) if not args.no_download else None,
        "files_on_disk": on_disk if not args.no_download else None,
        "script": "fetch_commons_v2.py",
        "very_wide_aspect_gt_2.5": len(wide),
        "short_side_lt_512": len(small),
        "include_subcats": args.include_subcats,
        "thumb_width": args.width,
    }
    with open(os.path.join(args.out, "download_info.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\n===== SUMMARY (paste this back to Claude) =====")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print("group size -> number of groups:", dict(sorted(sizes.items())))
    print("largest guessed series:")
    for k, v in big:
        print(f"  {len(v):3d}  {k}")
    print("top authors:", authors.most_common(8))
    print("licences:", dict(lic))
    print(f"\nmetadata -> {meta_path}")


if __name__ == "__main__":
    main()
