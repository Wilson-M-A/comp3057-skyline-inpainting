from pathlib import Path
from urllib.parse import quote
import json, hashlib, html

ROOT=Path(__file__).resolve().parent.parent
OUT=Path(__file__).resolve().parent
rows=json.loads((OUT/'inventory.json').read_text())
groups=[]
def group(location,series,ids):
 groups.append(dict(location=location,series=series,ids=list(ids)))
a='01_尖沙咀星光大道_湾仔方向'
b='02_尖沙咀海滨_红磡湾至北角方向'
c='03_尖沙咀天星码头'
group(a,'Grand_Harbour_view',range(81,95))
group(a,'Grand_Harbour_Wan_Chai_view',range(74,81))
group(a,'Rosewood_Avenue_Grand_Harbour_View_Room',range(213,220))
group(a,'Grand_Harbour_Sunset',range(70,74))
group(b,'Boat_Corner_in_Avenue',range(32,39))
group(b,'Cheung_Po_Tsai',range(52,59))
group(b,'Hung_Hom_Bay_Family_Suite',range(173,187))
group(b,'Hung_Hom_Bay_from_Avenue',range(187,194))
group(b,'Rosewood_Avenue_Harbour_View_Room',range(220,227))
group(b,'Hung_Hom_North_Point_sunset',range(194,198))
group(b,'Multi_Boats_of_Harbour_view',range(203,207))
group(b,'Red_North_Point_View',range(209,213))
group(c,'Tsim_Sha_Tsui_Ferry_Pier',[244,245])

non={}
def mark(ids,reason):
 for i in ids: non[i]=reason
mark([40,106,107,199,201],'主体为人物、雕塑、登船活动或摊位；远处楼宇只是背景。')
mark([21,50,59,62,97,101,102,103,125,126,150,154,159,160,169,198,207,208,227,236,237,238,243],'主体为码头、道路、交通设施、工地、单体建筑或桥梁；不属于以城市天际线为主体的构图。')
mark([63,108,110,111,112,114,124,147,231,233,273],'主体为船只或船体近景，楼宇主要作为背景。')
border={}
def flag(ids,reason):
 for i in ids:border[i]=reason
flag([25,26,49,51,67,96,105,115,118,121,239,240,242,244,245,250,264,269],'前景步道、码头、人物或设施占比较大，但仍有可辨识的城市天际线；按数据集定义决定是否保留。')
flag([95,100,109,113,228,230,234,235,254],'船只或港口活动显著，但建筑轮廓仍较完整；不是明确排除项。')
flag([39,167,170,200,229,260,261],'内陆城市景观或高处俯瞰视角，不是典型对岸天际线；仍可能符合广义城市天际线定义。')
wide=[r['id'] for r in rows if r['width']/r['height']>=2.5]
near=[r['id'] for r in rows if 2.2<=r['width']/r['height']<2.5]

plan=[]
for g in groups:
 for i in g['ids']:
  r=rows[i]
  assert r['file'].startswith(g['series']), (i,r['file'],g['series'])
  dst=Path('高相似度照片')/g['location']/g['series']/r['file']
  plan.append(dict(id=i,original=r['file'],destination=str(dst),sha256=r['sha256']))
assert len(plan)==88 and len({p['original'] for p in plan})==88
for p in plan:
 src=ROOT/p['original']; dst=ROOT/p['destination']
 assert src.is_file(),src
 assert not dst.exists(),dst
 assert hashlib.sha256(src.read_bytes()).hexdigest()==p['sha256']
(OUT/'移动清单.json').write_text(json.dumps(plan,ensure_ascii=False,indent=2))
for p in plan:
 src=ROOT/p['original'];dst=ROOT/p['destination']
 dst.parent.mkdir(parents=True,exist_ok=True)
 src.rename(dst)
for r in rows:r['current_path']=r['file']
for p in plan:rows[p['id']]['current_path']=p['destination']
for r in rows:
 assert hashlib.sha256((ROOT/r['current_path']).read_bytes()).hexdigest()==r['sha256']
(OUT/'分类结果.json').write_text(json.dumps(dict(files=rows,similar_groups=groups,non_skyline=non,borderline=border,wide=wide,near_wide=near,wide_ratio_threshold=2.5),ensure_ascii=False,indent=2))

def link(i):
 r=rows[i]
 return f'[{r["file"]}](../{quote(r["current_path"])})'
lines=['# 分类结果','',f'检查 {len(rows)} 张原始照片；移动高相似度照片 88 张至「高相似度照片」，原目录剩余 186 张。未删除、重编码或覆盖原图。','',
 '地点根据文件名和可见场景归纳到拍摄区域／朝向，未经 GPS 核实；系列名保留原文件命名，不代表已核实的酒店或房间位置。','',
 f'非天际线主体：{len(non)} 张；边界候选：{len(border)} 张；超宽全景（宽高比 ≥ 2.5）：{len(wide)} 张。以下筛选项仅列出和预览，未另外移动原文件。','',
 '「非天际线主体」不等于完全没有楼宇：以人物、船只近景、道路、设施等为主要内容。边界候选保留单独判断。','',
 '## 高相似度照片的地点分组','']
for loc in [a,b,c]:
 gs=[g for g in groups if g['location']==loc]
 lines += [f'### {loc}：{sum(len(g["ids"]) for g in gs)} 张','']
 for g in gs:lines.append(f'- {g["series"]}：{len(g["ids"])} 张')
 lines.append('')
for title,data in [('非天际线主体',non),('边界候选，需按用途判断',border)]:
 lines += [f'## {title}：{len(data)} 张','']
 for i,reason in data.items():lines.append(f'- {link(i)} — {reason}')
 lines.append('')
for title,ids in [('超宽全景（≥ 2.5:1）',wide),('接近超宽阈值（2.2–2.5:1）',near)]:
 lines += [f'## {title}','']
 for i in ids:
  r=rows[i];lines.append(f'- {link(i)} — {r["width"]} × {r["height"]}，{r["width"]/r["height"]:.2f}:1')
 lines.append('')
(OUT/'分类清单.md').write_text('\n'.join(lines))
(ROOT/'高相似度照片'/'分类说明.md').write_text('\n'.join(lines[:lines.index('## 非天际线主体：39 张')]) if len(non)==39 else '\n'.join(lines[:18]))

def card(i,note=''):
 r=rows[i]
 return f'<a class="card" href="../{quote(r["current_path"])}" target="_blank"><img loading="lazy" src="thumb_{i:03d}.jpg"><b>{html.escape(r["file"])}</b><small>{r["width"]} × {r["height"]} · {r["width"]/r["height"]:.2f}:1</small><p>{html.escape(note)}</p></a>'
parts=['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>照片分类检查</title><style>body{font:16px system-ui,sans-serif;max-width:1380px;margin:36px auto;padding:0 24px;background:#f4f6f9;color:#1c2d42}h1{font-size:30px}h2{margin-top:40px}.cards{display:flex;gap:16px;flex-wrap:wrap}.card{display:block;width:320px;background:white;border-radius:12px;padding:12px;text-decoration:none;color:inherit;overflow-wrap:anywhere}.card img{width:320px;height:210px;object-fit:contain;background:#e9edf2}.card b,.card small{display:block;margin-top:10px}small{color:#627085}p{line-height:1.6}.note{background:white;padding:18px;border-radius:12px}summary{cursor:pointer;padding:18px;font-weight:600}</style><h1>照片分类检查</h1>',
 f'<p class="note">共 274 张。已移动 88 张高相似度照片至 3 个地点／视角目录，并保留 13 个系列子目录。另标出 {len(non)} 张非天际线主体照片、{len(border)} 张边界候选、{len(wide)} 张超宽全景。除高相似度照片外，其余照片保持原位置。点击缩略图查看原图。</p>',
 '<p>地点由文件名及可见场景归纳，未经 GPS 核实。非天际线按画面主体判断，即使背景有楼宇也可能被列入。宽高比阈值为 2.5:1，不根据文件名是否含 panorama 判定。</p>']
for title,ids,notes in [('超宽全景（≥ 2.5:1）',wide,{}),('接近阈值（2.2–2.5:1）',near,{}),('非天际线主体',list(non),non),('边界候选：仍包含可用天际线',list(border),border)]:
 parts += [f'<h2>{title} · {len(ids)} 张</h2><div class="cards">',''.join(card(i,notes.get(i,'')) for i in ids),'</div>']
parts.append('<h2>已移动的高相似度照片 · 88 张</h2>')
for loc in [a,b,c]:
 parts.append(f'<h3>{loc}</h3>')
 for g in [g for g in groups if g['location']==loc]:
  parts.append(f'<details><summary>{g["series"]} · {len(g["ids"])} 张</summary><div class="cards">'+''.join(card(i) for i in g['ids'])+'</div></details>')
parts.append('</html>')
(OUT/'分类预览.html').write_text('\n'.join(parts))
print(json.dumps(dict(moved=len(plan),non_skyline=len(non),borderline=len(border),wide=[rows[i]['file'] for i in wide],locations={loc:sum(len(g['ids']) for g in groups if g['location']==loc) for loc in [a,b,c]}),ensure_ascii=False,indent=2))
