"""Run the Telea validation baseline using the frozen three-city split."""
import csv
import hashlib
import io
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from hint_pilot import SIZE, blank_hole, fill_telea, load_square, mae_mse

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ROOT / "splits_v2"
RESULTS = ROOT / "results" / "telea"
SIDES = (32, 64)
CITIES = ("香港", "上海", "曼哈顿")
CITY_LABEL = dict(zip(CITIES, ("Hong Kong", "Shanghai", "Manhattan")))


def csv_text(records):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, records[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)
    return stream.getvalue()


def fixed_masks(rows):
    records = []
    for row in rows:
        if row["split"] not in ("val", "test"):
            continue
        for side in SIDES:
            key = f"42/{row['sha1']}/{side}".encode()
            rng = np.random.default_rng(int.from_bytes(hashlib.sha256(key).digest()[:8], "big"))
            positions = SIZE - side + 1
            picks = rng.choice(positions ** 2, size=5, replace=False)
            for number, index in enumerate(picks, start=1):
                y, x = divmod(int(index), positions)
                records.append(dict(split=row["split"], city=row["city"], file=row["file"],
                                    sha1=row["sha1"], side=side, number=number, x=x, y=y))
    path = SPLITS / "fixed_masks.csv"
    content = csv_text(records)
    if path.exists() and path.read_text(encoding="utf-8") != content:
        raise ValueError(f"Frozen mask coordinates differ from the current configuration: {path}")
    if not path.exists():
        path.write_text(content, encoding="utf-8")
    return records


def read_crop(row):
    path = SPLITS / "photos" / row["split"] / row["city"] / Path(row["file"]).name
    if hashlib.sha1(path.read_bytes()).hexdigest() != row["sha1"]:
        raise ValueError(f"Photo differs from the split manifest: {path}")
    return load_square(path)


def complete(image, x, y, side):
    mask = np.zeros((SIZE, SIZE), np.uint8)
    mask[y:y + side, x:x + side] = 1
    hidden = blank_hole(image, mask)
    prediction = fill_telea(hidden, mask)
    if mask.sum() != side ** 2 or not np.array_equal(prediction[mask == 0], image[mask == 0]):
        raise ValueError("Mask bounds or observed pixels changed")
    return hidden, prediction, mae_mse(prediction, image, mask.astype(bool))


def summarize(scores):
    # Treat original photographs as observations, with five holes per size.
    by_photo = defaultdict(list)
    for row in scores:
        by_photo[row["side"], row["city"], row["sha1"]].append(row)
    summaries = []
    for side in SIDES:
        cities = []
        for scope in (*CITIES, "全部照片"):
            photos = [group for (s, city, _), group in by_photo.items()
                      if s == side and (scope == "全部照片" or city == scope)]
            stats = dict(side=side, scope=scope, photos=len(photos), holes=sum(map(len, photos)))
            for metric in ("mae", "mse"):
                values = [mean(r[metric] for r in holes) for holes in photos]
                stats[metric] = mean(values)
                stats[metric + "_photo_sd"] = stdev(values)
            summaries.append(stats)
            if scope in CITIES:
                cities.append(stats)
        overall = summaries[-1].copy()
        overall["scope"] = "三城等权"
        for metric in ("mae", "mse"):
            overall[metric] = mean(city[metric] for city in cities)
            overall[metric + "_photo_sd"] = ""
        summaries.append(overall)
    return summaries


def training_examples(rows):
    # Show the same central location for each photo, independent of Telea's result.
    examples = []
    for city in CITIES:
        pool = sorted((r for r in rows if r["split"] == "train" and r["city"] == city),
                      key=lambda r: r["sha1"])
        examples.extend(zip(pool[:2], SIDES))
    sheet = Image.new("RGB", (3 * SIZE + 40, len(examples) * (SIZE + 38) + 42), "white")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=18)
    for col, title in enumerate(("Original", "Masked input", "Telea")):
        draw.text((10 + col * (SIZE + 10), 9), title, font=font, fill="black")
    records = []
    for i, (row, side) in enumerate(examples):
        image = read_crop(row)
        x, y = (SIZE - side) // 2, 144 - side // 2
        hidden, prediction, _ = complete(image, x, y, side)
        top = 42 + i * (SIZE + 38)
        draw.text((10, top), f"{CITY_LABEL[row['city']]}   |   {side} x {side}",
                  font=font, fill="black")
        for col, pixels in enumerate((image, hidden, prediction)):
            sheet.paste(Image.fromarray(pixels), (10 + col * (SIZE + 10), top + 25))
        records.append(dict(file=row["file"], sha1=row["sha1"], side=side, x=x, y=y))
    sheet.save(RESULTS / "training_examples.png")
    (RESULTS / "training_examples.csv").write_text(csv_text(records), encoding="utf-8-sig")


def main():
    with (SPLITS / "manifest.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    masks = fixed_masks(rows)
    by_photo = defaultdict(list)
    for rec in masks:
        if rec["split"] == "val":
            by_photo[rec["sha1"]].append(rec)
    RESULTS.mkdir(parents=True, exist_ok=True)
    scores = []
    for records in by_photo.values():
        image = read_crop(records[0])
        for rec in records:
            _, _, (mae, mse) = complete(image, rec["x"], rec["y"], rec["side"])
            scores.append(dict(**rec, mae=mae, mse=mse))
    (RESULTS / "validation_scores.csv").write_text(csv_text(scores), encoding="utf-8-sig")
    (RESULTS / "validation_summary.csv").write_text(csv_text(summarize(scores)), encoding="utf-8-sig")
    training_examples(rows)


if __name__ == "__main__":
    main()
