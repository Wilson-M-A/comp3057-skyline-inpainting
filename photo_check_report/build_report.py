from pathlib import Path
import json, html, csv

OUT=Path(__file__).resolve().parent
d=json.loads((OUT/'analysis.json').read_text()); rows=d['files']
review=json.loads((OUT/'review.json').read_text())
def card(i):
 r=rows[i]; name=html.escape(r['file'])
 from urllib.parse import quote
 return f'<a class="card" href="../{quote(r["file"])}" target="_blank"><img loading="lazy" src="thumb_{i:03d}.jpg"><span>{name}</span><small>{r["width"]} × {r["height"]} · {r["size"]/1024:.0f} KB</small></a>'
parts=['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>照片重复与相似检查</title><style>body{font:16px system-ui,sans-serif;background:#f3f5f8;color:#162336;max-width:1300px;margin:36px auto;padding:0 24px}h1{font-size:30px}h2{margin-top:36px}.group{background:white;padding:20px;border-radius:14px;margin:16px 0}.cards{display:flex;flex-wrap:wrap;gap:16px}.card{width:280px;text-decoration:none;color:inherit;overflow-wrap:anywhere}.card img{width:280px;height:180px;object-fit:contain;background:#eef1f5}.card span,.card small{display:block;margin:8px 0}.card small{color:#657084}p{line-height:1.7}.badge{font-weight:600;color:#1d527a}</style><h1>照片重复与相似检查</h1>']
exact=d['exact_groups']; pixel=[g for g in d['pixel_groups'] if len({rows[i]['sha256'] for i in g})>1]
parts.append(f'<p>检查 {len(rows)} 张照片；完全重复 {len(exact)} 组；内容像素相同但文件不同 {len(pixel)} 组。原始照片未作修改。</p>')
parts.append('<p>方法：SHA-256 文件比对、按 EXIF 方向解码后的 RGB 像素比对，以及 pHash、dHash 和缩略图相关性筛选，再对候选缩略图目视核对。相似不代表同一张照片；裁剪、明显改变视角等情况可能漏检。点击照片可查看原图。</p>')
for title,groups in [('完全重复（文件字节一致）',exact),('像素重复（文件不同，画面像素一致）',pixel)]:
 parts.append(f'<h2>{title}</h2>')
 if not groups:parts.append('<p>未发现。</p>')
 for n,g in enumerate(groups,1):parts.append(f'<div class="group"><h3>第 {n} 组</h3><div class="cards">'+''.join(card(i) for i in g)+'</div></div>')
for category in ['高度相似','同场景相似']:
 groups=[g for g in review if g['category']==category]
 parts.append(f'<h2>{category}：{len(groups)} 组</h2>')
 for n,g in enumerate(groups,1):
  parts.append(f'<div class="group"><h3>{n}. {html.escape(g["label"])}</h3><p>{html.escape(g["note"])}</p><div class="cards">'+''.join(card(i) for i in g['ids'])+'</div></div>')
parts.append('<h2>其他算法候选</h2><p>以下仅为算法筛选结果，可能只是天空、水面或天际线分布相近，不宜据此删除。</p><details><summary>展开查看所有候选对</summary>')
for p in d['candidates']:
 parts.append(f'<div class="group"><p>pHash 距离 {p["phash_distance"]}/63；dHash 距离 {p["dhash_distance"]}/64（越小越相近，并非相似百分比）</p><div class="cards">'+card(p['i'])+card(p['j'])+'</div></div>')
parts.append('</details></html>')
(OUT/'report.html').write_text('\n'.join(parts))
with (OUT/'similar_pairs.csv').open('w',encoding='utf-8-sig',newline='') as f:
 w=csv.writer(f);w.writerow(['文件A','文件B','pHash距离_63位','dHash距离_64位','平均像素差','灰度相关性'])
 for p in d['candidates']:w.writerow([rows[p['i']]['file'],rows[p['j']]['file'],p['phash_distance'],p['dhash_distance'],p['mae'],p['correlation']])
print(json.dumps(dict(exact_groups=len(exact),exact_files=sum(map(len,exact)),redundant_files=sum(len(g)-1 for g in exact),pixel_groups=len(pixel),review_groups=len(review),review_unique_files=len(set(i for g in review for i in g['ids'])))))
