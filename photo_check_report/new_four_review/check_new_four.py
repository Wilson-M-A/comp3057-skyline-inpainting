from pathlib import Path
import csv,json,hashlib
import numpy as np
import cv2
from PIL import Image,ImageOps,ImageDraw
ROOT=Path('/Users/mmy/Documents/COMP3057/picture-project')
SRC=ROOT/'data_raw/images'; OUT=Path(__file__).resolve().parent
TARGETS=['710ef0f12e_-_panoramio.jpg','85a0306488_-_panoramio.jpg','8b42433042.jpg','32e06bfe20.jpg']
files=sorted(p for p in SRC.iterdir() if p.suffix.lower() in {'.jpg','.jpeg','.png'})
meta=list(csv.DictReader((ROOT/'data_v2/metadata.csv').open(encoding='utf-8-sig')))
bysha={hashlib.sha256((ROOT/'data_v2'/m['local_file']).read_bytes()).hexdigest():m for m in meta}
sift=cv2.SIFT_create(nfeatures=1800); matcher=cv2.BFMatcher(); data=[]; features=[]; thumbs=[]
for i,p in enumerate(files):
 im=ImageOps.exif_transpose(Image.open(p)).convert('RGB'); sha=hashlib.sha256(p.read_bytes()).hexdigest()
 gray=np.asarray(im.convert('L').resize((32,32)),dtype=np.float32); coef=cv2.dct(gray)[:8,:8].ravel()[1:]; ph=coef>np.median(coef)
 sm=np.array(im.convert('L').resize((9,8)),dtype=float); dh=(sm[:,1:]>sm[:,:-1]).ravel()
 crop=ImageOps.fit(im,(256,256),method=Image.Resampling.LANCZOS); cg=np.asarray(crop.convert('L'),dtype=np.float32)
 ccoef=cv2.dct(cv2.resize(cg,(32,32)))[:8,:8].ravel()[1:]
 work=ImageOps.contain(im,(1000,1000)); kp,des=sift.detectAndCompute(np.asarray(work.convert('L')),None)
 features.append((kp,des,ph,dh,ccoef>np.median(ccoef)))
 m=bysha.get(sha,{})
 data.append(dict(id=i,file=p.name,width=im.width,height=im.height,ratio=round(im.width/im.height,4),sha256=sha,pixel_sha256=hashlib.sha256(str(im.size).encode()+im.tobytes()).hexdigest(),author=m.get('author'),date_taken=m.get('date_taken'),title=m.get('title'),source_local_file=m.get('local_file')))
 thumbs.append(ImageOps.contain(im,(360,230)))
 if i%60==0: print('features',i,flush=True)
rows=[]
for target in TARGETS:
 ti=next(i for i,p in enumerate(files) if p.name==target); ka,da,ph,dh,ch=features[ti]
 for j,p in enumerate(files):
  if j==ti:continue
  kb,db,pb,dhb,chb=features[j]; good=[]; nin=0; cov=0
  if da is not None and db is not None:
   good=[m for pair in matcher.knnMatch(da,db,k=2) if len(pair)==2 for m,n in [pair] if m.distance<.7*n.distance]
   if len(good)>=8:
    a=np.float32([ka[m.queryIdx].pt for m in good]); b=np.float32([kb[m.trainIdx].pt for m in good]); H,mask=cv2.findHomography(a,b,cv2.RANSAC,4.0)
    if mask is not None:
     mask=mask.ravel().astype(bool);nin=int(mask.sum())
     if nin>=4:
      area=cv2.contourArea(cv2.convexHull(a[mask]));imarea=min(1000/data[ti]['width'],1000/data[ti]['height'],1)**2*data[ti]['width']*data[ti]['height'];cov=round(area/imarea,4)
  rows.append(dict(target=target,other=p.name,file_equal=data[ti]['sha256']==data[j]['sha256'],pixel_equal=data[ti]['pixel_sha256']==data[j]['pixel_sha256'],phash_distance=int(np.count_nonzero(ph!=pb)),dhash_distance=int(np.count_nonzero(dh!=dhb)),crop_phash_distance=int(np.count_nonzero(ch!=chb)),sift_good=len(good),sift_inliers=nin,sift_coverage=cov))
 print('compared',target,flush=True)
(OUT/'metrics.json').write_text(json.dumps(dict(scope='images top-level original files; excludes generated previews and archived copies',files=data,pairs=rows),ensure_ascii=False,indent=2))
with (OUT/'all_comparisons.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def sheet(ids,path,labels=None,cols=4):
 out=Image.new('RGB',(cols*380,290*((len(ids)+cols-1)//cols)), '#eeeeee');d=ImageDraw.Draw(out)
 for k,i in enumerate(ids):
  x=k%cols*380;y=k//cols*290;out.paste(thumbs[i],(x,y));name=f'{i}: {data[i]["file"]}';d.text((x+4,y+232),name[:48],fill='black');d.text((x+4,y+247),name[48:96],fill='black')
  if labels:d.text((x+4,y+265),labels[k],fill='black')
 out.save(OUT/path)
for target in TARGETS:
 rr=[r for r in rows if r['target']==target];choices=[]
 for key,rev in [('sift_inliers',True),('phash_distance',False),('dhash_distance',False),('crop_phash_distance',False)]:
  for r in sorted(rr,key=lambda x:x[key],reverse=rev)[:6]:
   if r['other'] not in choices:choices.append(r['other'])
 ti=next(i for i,p in enumerate(files) if p.name==target);ids=[ti]+[next(i for i,p in enumerate(files) if p.name==n) for n in choices]
 labels=['TARGET']+[f'pH {next(r for r in rr if r["other"]==n)["phash_distance"]} / SIFT {next(r for r in rr if r["other"]==n)["sift_inliers"]}' for n in choices]
 sheet(ids,target[:10]+'_candidates.jpg',labels)
 print(target,json.dumps(sorted(rr,key=lambda r:r['sift_inliers'],reverse=True)[:6],ensure_ascii=False),flush=True)
for start in range(0,len(data),32):sheet(list(range(start,min(start+32,len(data)))),f'all_{start//32+1:02d}.jpg')
sheet([next(i for i,p in enumerate(files) if p.name==n) for n in TARGETS],'four.jpg',cols=2)
print('DONE',len(data),len(rows),sum(r['file_equal'] for r in rows),sum(r['pixel_equal'] for r in rows))
