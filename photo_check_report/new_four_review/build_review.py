from pathlib import Path
import json,csv,html
from urllib.parse import quote
from PIL import Image,ImageOps
OUT=Path(__file__).resolve().parent
SRC=Path('/Users/mmy/Documents/COMP3057/picture-project/data_raw/images')
d=json.loads((OUT/'metrics.json').read_text());by={r['file']:r for r in d['files']}
reviews=[
 dict(file='710ef0f12e_-_panoramio.jpg',skyline='符合：楼群轮廓完整，红帆船只占较小部分。',decision='建议保留；与同来源照片保守分组。',group='ken93110_2013_harbour',similar=['_-_panoramio.jpg','85a0306488_-_panoramio.jpg'],note='未发现明确近重复。与 _-_panoramio.jpg 的建筑区域重合，但船、码头前景及取景范围不同；与 85a0306488 同作者、同一原站上传日期、相近场景，作为保守分组，而非认定为同一原片或同一拍摄时刻。'),
 dict(file='85a0306488_-_panoramio.jpg',skyline='边界候选：步道、栏杆、灯柱、人物占比较大，天际线为背景。',decision='若采用“天际线为主体”的严格口径，建议排除；宽松口径可保留并分组。',group='ken93110_2013_harbour',similar=['710ef0f12e_-_panoramio.jpg','_-_panoramio.jpg','Tsim_Sha_Tsui_Hong_Kong_-_panoramio_-_ken93110_3_.jpg'],note='未发现明确近重复。与 Tsim_Sha_Tsui_Hong_Kong_-_panoramio_-_ken93110_3_.jpg 为同一星光大道设施附近、同作者，但机位、朝向、天气和人群不同；该旧图元数据记录为 2016 年，不应据此称为连拍。做严格的作者隔离时可将 ken93110 的 8 张照片整体归组。'),
 dict(file='8b42433042.jpg',skyline='符合：港岛楼群轮廓清楚，右侧步道为次要前景；天空占比较大。',decision='建议保留，但必须与 32e06bfe20.jpg 同组划分；也可二选一。',group='hung_hom_promenade_dusk',similar=['32e06bfe20.jpg'],note='与 32e06bfe20.jpg 场景明显相似，含同一组建筑、瑰丽酒店、海滨栏杆，视角/焦距、云层、水面和行人不同。局部特征匹配经几何验证得到 45 个内点（反向 44），支持建筑区域重合。不能认定为同一原片或连拍；本地元数据记录日期分别为 2026-05-05 和 2026-05-12。未发现与原有 274 张照片的明确近重复。'),
 dict(file='32e06bfe20.jpg',skyline='符合：港岛天际线可辨，右侧及下方栏杆较显著，属于含步道的天际线景观。',decision='建议保留，但必须与 8b42433042.jpg 同组划分；也可二选一。',group='hung_hom_promenade_dusk',similar=['8b42433042.jpg'],note='与 8b42433042.jpg 为同作者、相近机位、相似黄昏场景，取景更宽、建筑更小。与原有夜景/湾仔海滨照片存在共同地标，但未发现明确近重复。')]
for r in reviews:
 r.update({k:by[r['file']][k] for k in ['width','height','ratio','author','date_taken']});r['exact_duplicate_found']=False;r['ultrawide']=r['ratio']>=2.5
 im=ImageOps.exif_transpose(Image.open(SRC/r['file'])).convert('RGB');ImageOps.fit(im,(256,256),method=Image.Resampling.LANCZOS).save(OUT/(r['file'][:10]+'_crop256.jpg'))
result=dict(date='2026-10-23',scope_originals=278,old_originals=274,unique_pairs=1102,exact_duplicates_involving_targets=0,pixel_duplicates_involving_targets=0,ultrawide_threshold=2.5,reviews=reviews,limitations='相似度检索、局部特征及目视检查不能保证检出所有裁剪、变换或共同来源；本次未创建或审计 train/val/test 划分。')
(OUT/'review.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
lines=['# 新补四张照片检查','', '检查日期：2026-10-23。检查 images 根目录现有 278 张原图，将新补 4 张分别与原有 274 张及彼此比较，共 1102 个不重复配对。全部正常解码。','',
 '结果：涉及这四张的文件 SHA-256 完全重复为 0，EXIF 方向归一化后的 RGB 像素完全重复为 0。未发现明显的同一原片裁剪/重编码版本。四张均非超宽全景（沿用已有报告宽高比 ≥ 2.5 的筛选标准；panoramio 是来源名称，不代表全景）。','',
 '方法：文件/像素哈希；全图 pHash、dHash；256×256 中心裁剪的 pHash；SIFT 局部特征匹配与 RANSAC 几何验证；278 张总览及候选图目视核对。数值仅用于找候选，建筑重复纹理和共同地标也可匹配，不能单独证明同一原片。','']
for r in reviews:
 lines += [f'## {r["file"]}', '',f'- 尺寸：{r["width"]} × {r["height"]}；宽高比 {r["ratio"]:.2f}:1；非超宽。',f'- 天际线：{r["skyline"]}',f'- 相似关系：{r["note"]}',f'- 建议：{r["decision"]}',f'- 建议 group_id：`{r["group"]}`','']
lines += ['## 划分建议','',
 '1. 将 8b42433042.jpg 与 32e06bfe20.jpg 绑定为一组，再划分 train/val/test；并非必须删除其中一张。',
 '2. 将 710ef0f12e_-_panoramio.jpg、85a0306488_-_panoramio.jpg（若保留）和 _-_panoramio.jpg 保守归为一组。三者同作者，元数据中的 2013-05-09 是原站上传日期，并不是已核实的拍摄日期。',
 '3. 若目标是对新摄影师泛化，则按作者进一步归组；若仅评估同类天际线补全，不必把所有出现相同地标的照片都认定为重复。先按原图/相似场景组划分，再生成裁剪、增强与遮挡，所有派生样本跟随原图的划分。','',
 '## 当前目录中的额外风险（已实测）','',
 '`images/高相似度照片/` 下的 88 张 JPEG，在 images 根目录均存在同名、SHA-256 相同的副本。旧分类说明写着“已移动、根目录剩余 186 张”，已不反映当前状态：现在根目录为 278 张。',
 '`images/分类检查报告/` 中还有 278 张 JPEG 预览/拼图。训练数据加载应使用明确的原图清单或只读根目录，排除报告和备份子目录；若使用递归 glob，会混入副本和报告图片。此处尚未审计实际训练加载器，因此这是条件性加载风险，不是已确认发生了跨集合泄漏。',
 '本次报告在 photo_check_report/new_four_review 中，未移动、修改或删除原照片。','',
 '## 文件与局限','',
 '- report.html：逐张结论、原图对照及 256×256 中心裁剪预览。',
 '- all_comparisons.csv / metrics.json：全部比对结果；1108 条方向记录，四张彼此比较有 6 个反向重复记录，对应 1102 个唯一配对。',
 '- review.json：逐张结论及建议分组；尚未应用到实际数据划分。',
 '- archive_copy_check.json：88 个归档副本核对清单。',
 '- 相似度检索加目视检查仍可能漏掉大幅裁剪/编辑或未记录的共同来源，不能据此保证零泄漏。本次没有重新审计旧照片之间的所有相似关系。',
 '- 来源作者与日期来自本地 data_v2/metadata.csv，并通过实际文件 SHA-256 映射；未在线重新核实来源。']
(OUT/'summary.md').write_text('\n'.join(lines),encoding='utf-8')
e=html.escape
parts=['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>新补四张照片检查</title><style>body{font:16px system-ui;max-width:1200px;margin:32px auto;padding:0 24px;color:#203043;background:#f5f7fa;line-height:1.7}article{background:white;padding:24px;margin:24px 0;border-radius:12px}h2,figcaption{overflow-wrap:anywhere}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:18px}figure{margin:0}img{width:100%;height:270px;object-fit:contain;background:#edf0f3}small{color:#54647a}.warn{background:#fff0d4;padding:18px}a{color:#1466ae}</style><h1>新补四张照片检查</h1><p>2026-10-23 · 当前原图 278 张 · 涉及新增照片的 1102 个唯一配对</p><p><b>完全重复 0；超宽全景 0；1 张题材边界照片；2 张黄昏照应绑定分组。</b>未发现明确同一原片变体；没有修改或删除照片。</p><p class="warn">另发现：高相似度照片子目录中的 88 张，在根目录各有相同副本。请用原图清单加载训练数据，排除备份及分类报告图片。当前尚未审计实际训练加载器。</p>']
def card(n):
 url=quote('../../data_raw/images/'+n)
 return f'<figure><a href="{url}"><img loading="lazy" src="{url}" alt="{e(n)}"></a><figcaption>{e(n)}</figcaption></figure>'
for r in reviews:
 parts += [f'<article><h2>{e(r["file"])}</h2><p>{r["width"]} × {r["height"]} · {r["ratio"]:.2f}:1 · 非超宽</p><p><b>{e(r["decision"])}</b></p><p>{e(r["skyline"])}</p><p>{e(r["note"])}</p><p>建议 group_id：<code>{r["group"]}</code>（仅建议，未实际划分）</p><div class="grid">',card(r['file']),f'<figure><img src="{r["file"][:10]}_crop256.jpg"><figcaption>256×256 中心裁剪预览</figcaption></figure></div><h3>相关照片</h3><div class="grid">',''.join(card(n) for n in r['similar']),'</div></article>']
parts+=['<p>同场景相似不等于同一原片。两张黄昏照的 pHash 距离为 34，单靠感知哈希阈值容易漏掉；局部特征、来源与目视检查支持将其归为一组。共同建筑也可能产生局部匹配，SIFT 内点数不是重复概率。</p><p>方法：文件与像素哈希、全图和中心裁剪感知哈希、SIFT/RANSAC、总览及候选目视核对。本次不保证穷尽所有相似关系，也没有创建或审计 train/val/test 划分。</p><p><a href="summary.md">完整文字报告</a> · <a href="all_comparisons.csv">全部比对数据</a> · <a href="review.json">结构化结论</a></p></html>']
(OUT/'report.html').write_text(''.join(parts),encoding='utf-8')
with (OUT/'suggested_groups.csv').open('w',encoding='utf-8-sig',newline='') as f:
 w=csv.writer(f);w.writerow(['file','suggested_group_id','status'])
 for r in reviews:w.writerow([r['file'],r['group'],r['decision']])
 w.writerow(['_-_panoramio.jpg','ken93110_2013_harbour','保守来源分组；不是确认为同一原片'])
print('Written summary.md, report.html, review.json, suggested_groups.csv')
