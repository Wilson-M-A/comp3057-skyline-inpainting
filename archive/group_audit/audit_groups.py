import csv,json,collections,itertools,hashlib
from pathlib import Path
import numpy as np
import cv2
from PIL import Image,ImageOps,ImageDraw
OUT = Path(__file__).resolve().parent
PROJECT = OUT.parents[1]
ROOT = PROJECT / '天际线合并去重'
with (ROOT / 'metadata.csv').open(encoding='utf-8-sig', newline='') as source:
    rows = list(csv.DictReader(source))
# Reproduce the split that was being audited, before the group corrections.
with (PROJECT / 'splits_v2' / 'manifest.csv').open(encoding='utf-8-sig', newline='') as source:
    previous_splits = {r['file']: r['previous_split'] for r in csv.DictReader(source)}
for row in rows:
    row['split'] = previous_splits[row['file']]
sift=cv2.SIFT_create(nfeatures=450)
features=[]; thumbs=[]; groups=collections.defaultdict(list)
for i,r in enumerate(rows):
 with Image.open(ROOT/r['file']) as im:
  im=ImageOps.exif_transpose(im).convert('RGB'); im.thumbnail((480,360));thumbs.append(im.copy())
 gray=cv2.cvtColor(np.array(im),cv2.COLOR_RGB2GRAY)
 small=cv2.resize(gray,(32,32)).astype(np.float32)
 dct=cv2.dct(small)[:8,:8].flatten()[1:];ph=dct>np.median(dct)
 dhim=cv2.resize(gray,(17,16));dh=(dhim[:,1:]>dhim[:,:-1]).flatten()
 kp,des=sift.detectAndCompute(gray,None)
 features.append((ph,dh,kp,des));groups[r['group']].append(i)
 if i%80==0:print('read',i,flush=True)
def tile(canvas,idx,xy,size=(240,190)):
 x,y=xy; im=ImageOps.contain(thumbs[idx],(size[0],size[1]-30));canvas.paste(im,(x+(size[0]-im.width)//2,y))
 d=ImageDraw.Draw(canvas);r=rows[idx];d.text((x+3,y+size[1]-28),f'{idx:03d} {r["split"]} {r["file"].split("/")[-1][:28]}',fill='black')
multi=[(g,ids) for g,ids in groups.items() if len(ids)>1]
# Each group occupies rows of five thumbnails. Pages hold up to 8 thumbnail rows.
page=0; y=35;canvas=Image.new('RGB',(1250,1650),'white');draw=ImageDraw.Draw(canvas)
for g,ids in multi:
 height=((len(ids)+4)//5)*190+30
 if y+height>1640:
  canvas.save(OUT/f'groups_{page:02d}.jpg');page+=1;y=35;canvas=Image.new('RGB',(1250,1650),'white');draw=ImageDraw.Draw(canvas)
 draw.text((10,y),g+' | IDs '+','.join(map(str,ids)),fill='black');y+=25
 for k,idx in enumerate(ids):tile(canvas,idx,(10+(k%5)*245,y+(k//5)*190))
 y+=((len(ids)+4)//5)*190+5
canvas.save(OUT/f'groups_{page:02d}.jpg')
ph=np.stack([f[0] for f in features]);dh=np.stack([f[1] for f in features])
pairs=set()
for i,r in enumerate(rows):
 eligible=[j for j in range(len(rows)) if rows[j]['city']==r['city'] and rows[j]['group']!=r['group']]
 pd=np.count_nonzero(ph[eligible]!=ph[i],axis=1);dd=np.count_nonzero(dh[eligible]!=dh[i],axis=1)
 for positions in [np.argsort(pd)[:7],np.argsort(dd)[:7]]:
  for pos in positions:pairs.add(tuple(sorted((i,eligible[pos]))))
 for j in eligible:
  if rows[j]['author'].casefold()==r['author'].casefold():pairs.add(tuple(sorted((i,j))))
for i in range(len(rows)):
 for j in range(i+1,len(rows)):
  if rows[i]["split"] != rows[j]["split"]: pairs.add((i,j))
bf=cv2.BFMatcher();records=[]
for n,(i,j) in enumerate(sorted(pairs)):
 _,_,ki,di=features[i];_,_,kj,dj=features[j]
 good=[]
 if di is not None and dj is not None and len(dj)>1:
  matches=bf.knnMatch(di,dj,k=2)
  good=[m for pair in matches if len(pair)==2 for m,nxt in [pair] if m.distance<.72*nxt.distance]
 inliers=0;ratio=0.;coverage=0.
 if len(good)>=6:
  a=np.float32([ki[m.queryIdx].pt for m in good]);b=np.float32([kj[m.trainIdx].pt for m in good])
  H,mask=cv2.findHomography(a,b,cv2.RANSAC,3)
  if mask is not None:
   valid=mask.ravel().astype(bool);inliers=int(valid.sum());ratio=inliers/len(good)
   if inliers>=3:
    areas=[]
    for pts,img in [(a[valid],thumbs[i]),(b[valid],thumbs[j])]:areas.append(cv2.contourArea(cv2.convexHull(pts))/(img.width*img.height))
    coverage=min(areas)
 pd=int(np.count_nonzero(ph[i]!=ph[j]));dd=int(np.count_nonzero(dh[i]!=dh[j]))
 records.append(dict(i=i,j=j,phash=pd,dhash=dd,matches=len(good),inliers=inliers,ratio=round(ratio,3),coverage=round(coverage,3),cross=rows[i]['split']!=rows[j]['split']))
 if n%300==0:print('matched',n,'/',len(pairs),flush=True)
records.sort(key=lambda r:-(r['inliers']*r['coverage']))
(OUT/'audit_data.json').write_text(json.dumps({'rows':rows,'multi_groups':multi,'pairs':records},ensure_ascii=False,indent=2))
# Broad candidate selection, reviewed visually; metrics alone do not establish duplication.
candidates=[r for r in records if r['cross'] and ((r['inliers']>=10 and r['coverage']>=.08) or r['phash']<=12 or r['dhash']<=48)]
for start in range(0,len(candidates),8):
 canvas=Image.new('RGB',(1100,8*210),'white');d=ImageDraw.Draw(canvas)
 for k,r in enumerate(candidates[start:start+8]):
  y=k*210;tile(canvas,r['i'],(0,y),(420,205));tile(canvas,r['j'],(430,y),(420,205))
  d.text((855,y+40),f'Pair {start+k}\n{r["i"]} / {r["j"]}\npHash {r["phash"]}\ndHash {r["dhash"]}\ninliers {r["inliers"]}\ncoverage {r["coverage"]}',fill='black')
 canvas.save(OUT/f'cross_{start//8:02d}.jpg')
(OUT/'cross_candidates.json').write_text(json.dumps(candidates,indent=2))
print('DONE',len(rows),'photos',len(multi),'multi groups',page+1,'group pages',len(pairs),'screened pairs',len(candidates),'cross candidates',flush=True)
