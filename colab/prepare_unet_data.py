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
            archive.writestr(row['sha1'] + '.png', data.getvalue())
            records.append({k: row[k] for k in ('sha1', 'file', 'city', 'split')})
        fixed = [r for r in read_csv(SPLITS / 'fixed_masks.csv') if r['split'] == 'val']
        baseline = read_csv(ROOT / 'results/telea/validation_scores.csv')
        if fixed != [{k: row[k] for k in fixed[0]} for row in baseline]:
            raise ValueError('Telea coordinates differ from the frozen validation masks')
        archive.writestr('metadata.json', json.dumps({'images': records, 'validation': baseline}, ensure_ascii=False))
    temporary.replace(output)
    print(output, output.stat().st_size, hashlib.sha256(output.read_bytes()).hexdigest(), flush=True)


if __name__ == '__main__':
    main()
