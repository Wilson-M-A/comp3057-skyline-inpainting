"""Build pixel-aligned 512 inputs, fixed Telea scores and a train-only preview."""
import csv
import hashlib
import io
import json
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from prepare_unet_data import ROOT, SPLITS, read_csv

OUT = ROOT / 'results/resolution_512'
PACKAGE = ROOT / 'colab/unet_512_train_val.zip'
CITIES = {'香港': 'Hong Kong', '上海': 'Shanghai', '曼哈顿': 'Manhattan'}


def png_bytes(img):
    buffer = io.BytesIO()
    img.save(buffer, format='PNG', compress_level=2)
    return buffer.getvalue()


def center(img, side):
    x, y = (img.width - side) // 2, (img.height - side) // 2
    return img.crop((x, y, x + side, y + side))


def errors(pred, truth):
    diff = pred.astype(np.float64) - truth
    return float(np.abs(diff).mean()), float((diff ** 2).mean())


def measure_telea(img, ref, case):
    x, y, s = (int(case[k]) for k in ('x', 'y', 'side'))
    region = np.s_[2*y:2*(y+s), 2*x:2*(x+s)]
    mask = np.zeros(img.shape[:2], dtype=np.uint8)
    mask[region] = 255
    hidden = img.copy()
    hidden[region] = 0
    completed = cv2.inpaint(hidden, mask, 6, cv2.INPAINT_TELEA)
    assert np.array_equal(completed[mask == 0], img[mask == 0])
    patch = completed[region]
    small = patch.reshape(s, 2, s, 2, 3).mean(axis=(1, 3)).round()
    return (*errors(small, ref[y:y+s, x:x+s]), *errors(patch, img[region]))


def preview(examples):
    canvas = Image.new('RGB', (778, 60 + len(examples)*244), 'white')
    draw = ImageDraw.Draw(canvas)
    for x, title in zip((10,270,522), ('Training crop / detail box','256 input / enlarged detail','512 input / same detail')):
        draw.text((x,12),title,fill='black')
    for i, (city, (low, high)) in enumerate(examples.items()):
        # Pick a textured detail near the middle of the skyline, without using model scores.
        edges = np.abs(cv2.Laplacian(np.asarray(low.convert('L')),cv2.CV_32F))
        _, x, y = max((edges[y:y+64,x:x+64].mean(),x,y)
                      for y in range(64,153,8) for x in range(40,153,8))
        region = (x,y,x+64,y+64)
        detail = low.crop(region).resize((224,224), Image.Resampling.NEAREST)
        detail_hi = high.crop(tuple(2*n for n in region)).resize((224,224),Image.Resampling.NEAREST)
        frame = low.copy()
        ImageDraw.Draw(frame).rectangle((x,y,x+63,y+63),outline='#ff382e',width=2)
        top = 34+i*244
        for left, item in zip((10,270,522),(frame.resize((224,224)),detail,detail_hi)):
            canvas.paste(item,(left,top))
        draw.text((10,top+224),CITIES[city],fill='black')
    canvas.save(OUT/'training_detail.jpg',quality=96)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    val = read_csv(ROOT/'unet_baseline_result/validation_scores.csv')
    fixed = [r for r in read_csv(SPLITS/'fixed_masks.csv') if r['split']=='val']
    assert fixed == [{k:r[k] for k in fixed[0]} for r in val]
    groups = defaultdict(list)
    for row in val:
        groups[row['sha1']].append(row)
    selected = {r['sha1'] for r in read_csv(ROOT/'results/telea/training_examples.csv')[::2]}
    examples = {}
    counts = Counter()
    records = []
    temporary = PACKAGE.with_suffix('.tmp')
    with zipfile.ZipFile(ROOT/'colab/unet_train_val.zip') as old, zipfile.ZipFile(temporary,'w') as z:
        old_records=json.loads(old.read('metadata.json'))['images']
        rows = [r for r in read_csv(SPLITS/'manifest.csv') if r['split'] in ('train','val')]
        for row in rows:
            key,split,city = (row[k] for k in ('sha1','split','city'))
            path=SPLITS/'photos'/split/city/Path(row['file']).name
            assert hashlib.sha1(path.read_bytes()).hexdigest()==key
            with Image.open(path) as img:
                rgb=img.convert('RGB')
                short=min(rgb.size)
                counts[(split,short < 512)]+=1
                w,h=(round(n*(256/short)) for n in rgb.size)
                high=rgb.resize((2*w,2*h),Image.Resampling.BICUBIC)
            if split=='val' or key in selected:
                data=old.read(key+'.png')
                small=Image.open(io.BytesIO(data)).convert('RGB')
                x,y=(w-256)//2,(h-256)//2
                square=high.crop((2*x,2*y,2*x+512,2*y+512))
                if split=='val':
                    assert small.size==(256,256)
                    high=square
                    z.writestr('ref/'+key+'.png',data)
                    pixels,reference=np.asarray(high),np.asarray(small)
                    for case in groups[key]:
                        values=measure_telea(pixels,reference,case)
                        case.update(zip(('telea512_mae','telea512_mse','telea512_native_mae','telea512_native_mse'),values))
                else:
                    examples[city]=(center(small,256),square)
            z.writestr(key+'.png',png_bytes(high))
            records.append({k: row[k] for k in ('sha1','file','city','split')})
        assert records == old_records and len(val)==610 and len(groups)==61 and len(examples)==3
        z.writestr('metadata.json',json.dumps({'images':records,'validation':val},ensure_ascii=False))
    temporary.replace(PACKAGE)
    preview(examples)
    with (OUT/'telea_paired.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=list(val[0]))
        writer.writeheader()
        writer.writerows(val)
    print(counts, PACKAGE.stat().st_size,hashlib.sha256(PACKAGE.read_bytes()).hexdigest())


if __name__=='__main__':
    main()
