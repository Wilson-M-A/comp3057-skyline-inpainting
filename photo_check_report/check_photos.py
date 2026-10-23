from pathlib import Path
from PIL import Image, ImageOps, ImageDraw
import numpy as np
import hashlib, json, itertools, collections

ROOT=Path(__file__).resolve().parent.parent
OUT=Path(__file__).resolve().parent
EXT={'.jpg','.jpeg','.png','.webp','.bmp','.tif','.tiff','.heic','.gif'}
files=sorted(p for p in ROOT.rglob('*') if p.suffix.lower() in EXT and OUT not in p.parents)
n=32
dct=np.cos(np.pi*(np.arange(n)[None,:]+.5)*np.arange(n)[:,None]/n)
rows=[]; errors=[]; thumbs=[]
for p in files:
 try:
  sha=hashlib.sha256(p.read_bytes()).hexdigest()
  with Image.open(p) as src:
   im=ImageOps.exif_transpose(src).convert('RGB')
   pix=hashlib.sha256(str(im.size).encode()+im.tobytes()).hexdigest()
   gray=im.convert('L')
   a=np.array(gray.resize((32,32),Image.Resampling.LANCZOS),dtype=float)
   c=(dct@a@dct.T)[:8,:8].ravel()[1:]
   ph=c>np.median(c)
   b=np.array(gray.resize((9,8),Image.Resampling.LANCZOS),dtype=float)
   dh=(b[:,1:]>b[:,:-1]).ravel()
   thumb=ImageOps.contain(im,(280,180))
   thumbs.append(thumb.copy())
   thumb.save(OUT/f'thumb_{len(rows):03d}.jpg',quality=85)
   rows.append(dict(file=str(p.relative_to(ROOT)),size=p.stat().st_size,width=im.width,height=im.height,sha256=sha,pixel_hash=pix,ph=ph.tolist(),dh=dh.tolist(),small=np.array(im.resize((64,64)),dtype=float).tolist()))
 except Exception as e: errors.append(dict(file=str(p),error=str(e)))
groups=lambda key:[ids for ids in _group(key).values() if len(ids)>1]
def _group(key):
 g=collections.defaultdict(list)
 for i,r in enumerate(rows):g[r[key]].append(i)
 return g
exact=groups('sha256'); pixels=groups('pixel_hash')
reps=[ids[0] for ids in _group('pixel_hash').values()]
pairs=[]
for i,j in itertools.combinations(reps,2):
 a,b=rows[i],rows[j]
 ph=int(np.count_nonzero(np.array(a['ph'])!=b['ph']))
 dh=int(np.count_nonzero(np.array(a['dh'])!=b['dh']))
 x,y=np.array(a['small']),np.array(b['small'])
 mae=float(np.mean(np.abs(x-y)))
 corr=float(np.corrcoef(x.mean(axis=2).ravel(),y.mean(axis=2).ravel())[0,1])
 if ph<=16 or dh<=10 or (corr>.90 and mae<35):
  pairs.append(dict(i=i,j=j,phash_distance=ph,dhash_distance=dh,mae=round(mae,2),correlation=round(corr,4)))
pairs.sort(key=lambda x:(x['phash_distance']+x['dhash_distance'])/2)
for r in rows:
 for k in ['ph','dh','small']:r.pop(k)
result=dict(files=rows,errors=errors,exact_groups=exact,pixel_groups=pixels,candidates=pairs)
(OUT/'analysis.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
for start in range(0,len(reps),40):
 batch=reps[start:start+40]
 sheet=Image.new('RGB',(1200,220*((len(batch)+3)//4)),'white');draw=ImageDraw.Draw(sheet)
 for k,idx in enumerate(batch):
  x=(k%4)*300;y=(k//4)*220
  sheet.paste(thumbs[idx],(x,y))
  name=rows[idx]['file']
  draw.text((x+3,y+182),f'{idx}: {name[:42]}',fill='black')
  draw.text((x+3,y+197),name[42:85],fill='black')
 sheet.save(OUT/f'contact_{start//40+1}.jpg')
print(json.dumps(dict(total=len(rows),errors=errors,exact_groups=exact,pixel_groups=pixels,unique_pixels=len(reps),candidate_count=len(pairs),top_pairs=[dict(a=rows[p['i']]['file'],b=rows[p['j']]['file'],**p) for p in pairs[:60]]),ensure_ascii=False,indent=2))
