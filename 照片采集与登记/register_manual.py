#!/usr/bin/env python3
"""Register photos downloaded by hand (e.g. from Pexels) into data_manual/sources.csv.  (2026-11-11)

Put the photos you downloaded into  data_manual/images/  WITHOUT renaming or editing them, then run

    uv run python register_manual.py

For every image file it writes one row to data_manual/sources.csv:
    file, site, page_url, author, licence, download_date, group, sha1, width, height,
    near_dup_of, near_dup_dist, status, notes

How the fields are filled (Pexels file names look like  pexels-<photographer>-<photo id>.jpeg
or, when the photographer is missing,  pexels-photo-<photo id>.jpeg):
    page_url       https://www.pexels.com/photo/<photo id>/        (Pexels redirects to the real page)
    author         the <photographer> part of the file name (a user name, not always the display name)
    licence        "Pexels License"
    download_date  the date the file was created on this Mac (earlier of creation / modification time).
                   Run the script right after downloading: copying the file later changes the date.
    group          "pexels_<photographer>" -- same photographer = same group for the train/val/test
                   split. Edit by hand if two photographers are really one source, or if one
                   photographer's photos are from different places.
    sha1, size     computed from the file
    near_dup_of    a file (in data_v2 / data_extra / data_openverse / "available data" or earlier in this
                   list) whose dhash is within --phash-threshold. Nothing is deleted: you decide.
    status         ok            -> everything was read from the file name
                   needs_manual  -> not a Pexels-style name: fill page_url, author, licence, site yourself
    notes          free text for you (e.g. "daytime, HKCEC visible", "watermark")

Rows already in sources.csv are KEPT: anything you typed by hand is not overwritten; only sha1, size
and the duplicate columns are refreshed. A row whose file is gone is reported (not deleted).

Pexels terms forbid automated scraping / bulk copying, so this script only reads files you
downloaded yourself, one by one. It makes no request to any website.
"""
import argparse
import csv
import datetime as dt
import hashlib
import os
import re
import sys

import fetch_commons_v2 as fc      # dhash() / hamming()

FIELDS = ["file", "site", "page_url", "author", "licence", "download_date", "group", "sha1",
          "width", "height", "near_dup_of", "near_dup_dist", "status", "notes"]
IMG_EXT = (".jpg", ".jpeg", ".png")


def parse_pexels(name):
    """'pexels-kirandeepsingh-35262286.jpeg' -> ('kirandeepsingh', '35262286'); None if not Pexels-style."""
    m = re.fullmatch(r"pexels-(?:(?P<who>.+)-)?(?P<id>\d{4,})(?:-\d+)?\.(?:jpe?g|png)", name, re.I)
    if not m:
        return None
    who = m.group("who")
    if who and who.lower() == "photo":
        who = ""
    return who or "", m.group("id")


def file_date(path):
    st = os.stat(path)
    t = min(getattr(st, "st_birthtime", st.st_mtime), st.st_mtime)
    return dt.datetime.fromtimestamp(t).date().isoformat()


def sha1_of(path):
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def other_hashes(dirs, skip_dir):
    """dhash of images already in other folders (the folder itself and its images/ subfolder)."""
    out = {}
    for d in dirs:
        for root in (d, os.path.join(d, "images")):
            if not os.path.isdir(root) or os.path.abspath(root) == os.path.abspath(skip_dir):
                continue
            for name in os.listdir(root):
                if name.lower().endswith(IMG_EXT):
                    h = fc.dhash(os.path.join(root, name))
                    if h is not None:
                        out[os.path.join(os.path.basename(d), name)] = h
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="data_manual", help="folder holding images/ and sources.csv")
    ap.add_argument("--compare", nargs="*",
                    default=["data/data_v2", "data/data_extra", "data/data_openverse", "data/available data"])
    ap.add_argument("--phash-threshold", type=int, default=6)
    ap.add_argument("--images", default=None,
                    help="folder with the photos (default: <dir>/images); sources.csv goes into --dir")
    args = ap.parse_args()

    img_dir = args.images or os.path.join(args.dir, "images")
    csv_path = os.path.join(args.dir, "sources.csv")
    os.makedirs(img_dir, exist_ok=True)

    # ---- existing rows are kept
    rows = {}
    if os.path.exists(csv_path):
        with open(csv_path, encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                rows[r["file"]] = r

    files = sorted(n for n in os.listdir(img_dir) if n.lower().endswith(IMG_EXT))
    gone = [n for n in rows if n not in files]

    # ---- new rows from the file name
    n_new = 0
    for name in files:
        if name in rows:
            continue
        path = os.path.join(img_dir, name)
        r = {k: "" for k in FIELDS}
        r.update(file=name, download_date=file_date(path), notes="")
        p = parse_pexels(name)
        if p:
            who, pid = p
            r.update(site="Pexels", page_url=f"https://www.pexels.com/photo/{pid}/",
                     author=who, licence="Pexels License",
                     group=f"pexels_{who}" if who else f"pexels_id{pid}", status="ok")
            if not who:
                r["notes"] = "no photographer in file name: open the page and fill author"
                r["status"] = "needs_manual"
        else:
            r["status"] = "needs_manual"
            r["notes"] = "not a Pexels-style file name: fill site, page_url, author, licence, group"
        rows[name] = r
        n_new += 1

    # ---- refresh sha1 / size / duplicates for every file on disk
    from PIL import Image
    old = other_hashes(args.compare, img_dir)
    print(f"[dedup] hashed {len(old)} images from {args.compare}")
    mine = {}
    for name in files:
        path = os.path.join(img_dir, name)
        r = rows[name]
        try:
            with Image.open(path) as im:
                r["width"], r["height"] = im.size
        except Exception as e:
            r["status"], r["notes"] = "needs_manual", f"cannot open as image: {e}"
            continue
        r["sha1"] = sha1_of(path)
        h = fc.dhash(path)
        r["near_dup_of"], r["near_dup_dist"] = "", ""
        if h is None:
            continue
        best = None
        for other, ho in list(old.items()) + list(mine.items()):
            d = fc.hamming(h, ho)
            if d <= args.phash_threshold and (best is None or d < best[1]):
                best = (other, d)
        if best:
            r["near_dup_of"], r["near_dup_dist"] = best
        mine[os.path.join("manual", name)] = h

    out = [rows[n] for n in sorted(rows)]
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(out)

    # ---- report
    bad = [r["file"] for r in out if r["status"] == "needs_manual"]
    dup = [(r["file"], r["near_dup_of"], r["near_dup_dist"]) for r in out if r["near_dup_of"]]
    groups = {}
    for r in out:
        groups.setdefault(r["group"] or "(none)", []).append(r["file"])
    print(f"[done] {len(files)} images on disk, {n_new} new rows -> {csv_path}")
    if gone:
        print(f"[warn] rows whose file is missing from images/: {gone}")
    if bad:
        print(f"[todo] {len(bad)} rows need manual info (status=needs_manual):")
        for b in bad:
            print("   ", b)
    if dup:
        print(f"[dup]  {len(dup)} images look like photos you already have:")
        for a, b, d in dup:
            print(f"    {a}  ~  {b}  (hamming {d})")
    print("groups:", {k: len(v) for k, v in sorted(groups.items(), key=lambda kv: -len(kv[1]))})
    print(f"licences: {sorted({r['licence'] or '(empty)' for r in out})}")


if __name__ == "__main__":
    main()
