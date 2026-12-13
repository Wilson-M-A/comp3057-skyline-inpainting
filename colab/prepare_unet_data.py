"""Build the train/validation upload for the Colab baseline; preserve resized RGB pixels losslessly."""
import csv
import hashlib
import io
import json
import zipfile
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ROOT / 'splits_v2'


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as handle:
        return list(csv.DictReader(handle))


def _write_deterministic(archive: zipfile.ZipFile, name: str, payload: bytes) -> None:
    """Write a ZIP entry with fixed metadata timestamp for reproducible hashing."""
    info = zipfile.ZipInfo(filename=name, date_time=(2026, 12, 7, 0, 0, 0))
    info.compress_type = zipfile.ZIP_STORED
    archive.writestr(info, payload)


def compute_bundle_content_sha256(zip_path: Path) -> str:
    """Timestamp-independent SHA-256 over sorted filenames and file payloads."""
    with zipfile.ZipFile(zip_path) as zf:
        h = hashlib.sha256()
        for name in sorted(zf.namelist()):
            h.update(name.encode("utf-8"))
            h.update(b"\x00")
            h.update(hashlib.sha256(zf.read(name)).digest())
    return h.hexdigest()


def main():
    rows = [r for r in read_csv(SPLITS / 'manifest.csv') if r['split'] in ('train', 'val')]
    output = Path(__file__).with_name('unet_train_val.zip')
    temporary = output.with_suffix('.tmp')
    records = []
    with zipfile.ZipFile(temporary, 'w') as archive:
        for row in rows:
            p = SPLITS / 'photos' / row['split'] / row['city'] / Path(row['file']).name
            if hashlib.sha1(p.read_bytes()).hexdigest() != row['sha1']:
                raise ValueError(f'Mismatched photograph: {p}')
            with Image.open(p) as photo:
                rgb = photo.convert('RGB')
                w, h = rgb.size
                scale = 256 / min(w, h)
                photo = rgb.resize((round(w * scale), round(h * scale)), Image.Resampling.BICUBIC)
                if row['split'] == 'val':
                    x, y = (photo.width - 256) // 2, (photo.height - 256) // 2
                    photo = photo.crop((x, y, x + 256, y + 256))
                data = io.BytesIO()
                photo.save(data, format='PNG')
            _write_deterministic(archive, row['sha1'] + '.png', data.getvalue())
            records.append({k: row[k] for k in ('sha1', 'file', 'city', 'split')})
        fixed = [r for r in read_csv(SPLITS / 'fixed_masks.csv') if r['split'] == 'val']
        baseline = read_csv(ROOT / 'results/telea/validation_scores.csv')
        if fixed != [{k: row[k] for k in fixed[0]} for row in baseline]:
            raise ValueError('Telea coordinates differ from the frozen validation masks')
        meta_bytes = json.dumps({'images': records, 'validation': baseline}, ensure_ascii=False).encode('utf-8')
        _write_deterministic(archive, 'metadata.json', meta_bytes)
    temporary.replace(output)
    raw_sha = hashlib.sha256(output.read_bytes()).hexdigest()
    content_sha = compute_bundle_content_sha256(output)
    print(output, output.stat().st_size, f'raw_sha256={raw_sha}', f'content_sha256={content_sha}', flush=True)


if __name__ == '__main__':
    main()
