# Proposal 修改清单

提交前要改的地方都记在这里，每发现一个问题就加一条。改完把状态从「待改」换成「已改」，写上日期。
Proposal 源文件：`proposal/make_proposal.py`（生成 `proposal.docx` / `proposal.pdf`）。

| # | 发现日期 | 位置 | 问题 | 要怎么改 | 状态 |
|---|---|---|---|---|---|
| 1 | 2026-10-23 | 第 2 节 Data and pilot check | 下载脚本 v1 有文件名冲突 bug：278 个文件只下载了 274 张，近似重复数 44 里有 4 个是假的。已用 `fetch_commons_v2.py` 重新下载到 `data_v2/`，278 张全部到齐。详见下方「#1 详情」。 | 用户决定：pilot 直接在 v2 上重跑（`pilot_out_v2/`），第 2 节按 v2 重写，当作没有 v1。 | **已改 2026-10-23**：下载日期 23 October 2026，"all 278 files downloaded"，近似重复 40，pilot 数字换成 v2（均值 47.8 / 47.1，Telea 14.1±6.3 / 18.3±7.0），加了一句视觉检查（39 张主体不是天际线）。导出仍是一页。 |
| 2 | 2026-10-23 | 第 2 节最后一句 | "masked MAE about 15" 是 Claude 粗估的，没有实验依据。v2 上 Telea 64px 是 18.3。 | 用户决定用折中写法：低于 Telea 的 18.3，大约 15 到 17，并给出理由。依据：上限是 baseline；只有约 280 张图、从零训练，只预期小幅改进（约 10–20%）；32px 的方块里大多数像素离边缘近，Telea 已经不错。 | **已改 2026-10-23**：64px 写成 "below Telea's 18.3 (roughly 15 to 17)" 加理由；32px 写成 "may only match Telea's 14.1" 加理由。"15 to 17" 用不换行空格连在一起。导出仍是一页，页底约空 4 行。 |
| 3 | 2026-10-22 | 全文 | LibreOffice 导出是一页，Word 排版可能多出一两行。 | 用 Word 打开确认一页；全文改成自己的话；核对第 6 节 AI 使用声明。 | 待改 |
| 4 | 2026-10-23 | 第 2 节 / 第 5 节 | 第 2 节现在写了"视觉检查标出 39 张主体不是天际线"（来自 `photo_check_report/分类检查报告`，另有 35 张边界候选），但没说这些图怎么处理。 | 先决定口径（见 CLAUDE.md 第 9 节），再在第 5 节加半句，例如 "they are kept out of validation and test"。注意保持一页。 | **已改 2026-10-24（用户决定）**：39 张非天际线和 4 张超宽全景只进训练集，不进验证集和测试集；第 5 节写了理由（和任务不匹配，但仍能教模型边缘和纹理）。 |

| 5 | 2026-10-24 | 第 2 节 Measured 那句 | 用户想直接写"88 张高度相似"。"按地点"不准确：88 张是按拍摄系列分成 13 组，地点是从文件名推断的，没核实过。单一来源的信息要保留，因为第 5 节用到了。 | 改成 "0 exact duplicates, 4 wide panoramas; a visual check found 88 highly similar photos in 13 series, 86 of them (31%) shot on one day from the Tsim Sha Tsui promenade by one source, and 39 files whose main subject is …"；删掉了 dHash 的 "40 files with a near-duplicate"（第 3 节的分组仍然用到近似重复）。 | **已改 2026-10-24**：仍是一页，但页底只剩 1–2 行。之后再加字（例如 #4）要同时删别处的字。 |

| 6 | 2026-10-24 | 第 2、3、5 节 | **事实错误**：说 86 张来自 "hotel-window source"。用户目视发现这批照片是在尖沙咀海滨步道上站在地面拍的（看得到护栏、步道、人群），不是在酒店窗口拍的。Claude 当初只凭系列名（Rosewood / View Room / Family Suite）就下了结论。metadata 显示 86 张都是 2026-05-28 拍的。 | 第 2 节改成 "86 of them (31%) shot on one day from the Tsim Sha Tsui promenade by one source"；第 3、5 节的 "the hotel source" 改成 "the one-day set"。 | **已改 2026-10-24**：仍是一页。 |

| 7 | 2026-10-24 | 第 2、3、5 节 | 用户认为单日来源那句没用，决定删掉；改为在第 5 节交代划分：88 张连拍系列、4 张全景、39 张非天际线都只进训练集，验证集和测试集只从其余天际线照片里按整组选。Claude 核对理由时改了两处：(1) 防泄漏靠的是「同组放在同一侧」，把 88 张放进训练集是在这个基础上的选择，额外好处是测试集不会被某一个系列占满；(2) 用户原话"放到测试集里面可以学到更多"应为"放到训练集"。 | 第 2 节："88 near-identical photos in 13 burst series and 39 files whose main subject is …"；第 3 节分组依据改为 "visual similarity"；第 5 节加两句划分说明。 | **已改 2026-10-24**：仍是一页，但页面已经全满，Word 里一定要核对。 |

| 8 | 2026-10-25 | 第 2–5 节 | 外部审阅（ChatGPT/Codex）的意见，Claude 逐条核对后，用户决定按优先级改，AI 使用声明暂不改。 | (1) 模块 1：输入 = 遮挡图 + 掩码 + 在遮挡图上算的 Canny 边缘，并去掉方块自身的边框边缘；完整原图的边缘只当训练目标；边缘 CNN 只用训练集训练。(2) 模块 2：改名为 Contextual-attention layer，放在 64×64 的解码器特征图上（16×16 的瓶颈太粗，窗户细节保不住）；动机改为"普通 U-Net 没有显式复制远处相似纹理的机制"；只从已观测位置取特征。(3) 删掉 "an M3 Pro GPU trains it … in hours"（用户要求）；不用预训练的理由改为"模型小、实现简单"；"still teach" 改为 "should still teach"。(4) pilot 的 ± 注明是跨图片的标准差。为了留在一页，压缩了第 2 节的预期句、第 3 节第 (4) 条（与第 5 节重复）、第 5 节 baseline 的说法、模块 1 的问题描述。 | **已改 2026-10-25**：一页，已全满。 |
| 9 | 2026-10-25 | 第 3 节 | 删掉 M3 Pro 那句以后，第 3 节不再提算力。大纲要求网络选择要 "in relation to your data **and computing resources**"。 | 加几个字说明算力，但不写没测过的训练时长，例如 "small enough for a laptop GPU (Apple M3 Pro)"。加字就要在别处删同样长度的字。 | **已改 2026-10-25（用户提出）**：第 3 节网络那句改为 "trained from scratch; it suits our data (about 280 images, too few for a large GAN) and computing resources (an Apple M3 Pro laptop GPU)."。为保持一页，删掉了"不用预训练编码器让模型小而简单"这个理由。导出一页，已全满。 |
| 10 | 2026-10-25 | 第 6 节 | 用了 ChatGPT/Codex 审阅，但 AI 使用声明里只写了 Claude。 | 用户决定暂不改；提交前要决定，声明要如实。 | **已改 2026-10-25（用户决定）**：第 6 节加上 "and ChatGPT (OpenAI) to review the draft"。仍是一页。 |

| 11 | 2026-10-25 | 第 2、3 节 | 用户提出两点：(1) "roughly 15 to 17" 没有依据；(2) 第 3 节第 (4) 条压缩时漏掉了卡片明确要求的"展示成功与失败的补全"。Claude 认为两点都合理：(1) 大纲允许写 "clear observable outcome"，但建议保留"低于 Telea 的 18.3"这个有依据的门槛；(2) 是之前压缩篇幅时删错了。 | (1) 改成 "the U-Net's advantage should be larger on 64 px squares (masked MAE below Telea's 18.3) … The experiments will test this."；(2) 第 (4) 条改成 "Compare with simple fills using fixed test masks; report masked MAE/MSE separately for each mask size and show successful and failed reconstructions."。为了保持一页，模块 2 和第 5 节各压缩了几个词（"too coarse"、"windows and floors"、"Fixed-seed test masks are shared…" 等）。 | **已改 2026-10-25**：一页，已全满。 |

| 12 | 2026-10-25 | 第 6 节 | 用户在 Word 里改过的定稿（13:22 导出）里，第 6 节**没有 ChatGPT**。很可能是 Word 打开的旧文件覆盖了 Claude 在 02:0x 生成的、加了 ChatGPT 的版本（02:06 有 Word 锁文件 ~$oposal.docx）。用户 10-25 明确决定要写进去。 | 在 Word 里把第 6 节第一句改成 "… and draft this text, and ChatGPT (OpenAI) to review the draft."；改完确认仍是一页。 | 待改 |
| 13 | 2026-10-25 | 全文 | **从现在起 Word 里的 proposal.docx 是唯一的正本**。make_proposal.py 不包含用户在 Word 里的修改（例如第 5 节 "to reduce the risk of near-duplicate leakage and prevent burst series from dominating the test set"、第 6 节 "checked measured results and images"）。再运行它会**覆盖**用户的修改。 | 不要再运行 make_proposal.py；之后的修改都直接在 Word 里做。 | 已记录 |

| 14 | 2026-10-25 | 第 3 节 | 用户在 Word 里把算力改成 "(an Apple M3 Pro laptop GPU or colab)"。已知主实验只在一个平台上跑（同一组消融不能跨平台）。 | 建议把 "colab" 写成 "Google Colab"（专有名词首字母大写）。改完 docx 后要**重新导出 PDF**，目前的 proposal.pdf 还是 13:22 的旧版。LibreOffice 估算 14:00 的 docx 是 2 页（第 6 节溢出 3 行），以 Word 为准；超出就把 "(four levels, a few million parameters)" 缩成 "(four levels)"。 | 待改 |

| 15 | 2026-10-26 | 第 2、3、4、5 节；页边距 | 用户修改版 `~/Downloads/proposal_telea_modules.docx`：(1) 去掉均值填充，baseline 只留 Telea（第 2 节删掉均值填充的数字，第 3 节第 (4) 条改成 "Compare with Telea"，第 5 节改成 "Simple non-learning baseline: OpenCV Telea inpainting"）；(2) 模块 2 的问题描述改成 "no explicit mechanism to retrieve similar appearance features from distant observed regions"，不再依赖"重复的窗户和楼层"这类说法；(3) 在模块 2 段末加了两个模块各自适用场景和"效果不一定能叠加，用消融检验"的假设；(4) 页边距从 1.9/1.6 cm 改成 1.27 cm（Word 的"窄"边距）。 | Claude 核对：格式符合（TNR 12、单倍、两端对齐、A4），LibreOffice 估算一页，还有几行余量。建议：① 模块 2 的问题保留一个具体例子（例如同一栋楼重复的窗户），让它更像"针对本任务"的问题；② 两个模块的假设那几句是关于两个模块的，单独成段或放到第 5 节更清楚；③ 仍未改："colab" → "Google Colab"、第 6 节没写 ChatGPT（#12、#14）；④ 定稿要复制回 `proposal/proposal.docx` 并重新导出 PDF。 | 待用户确认 |

| 16 | 2026-10-26 | 全文 | 用户把 Downloads 里的修改版导出为 proposal.pdf（11:46）。Claude 核对：PDF 一页、A4、正文全是 TNR，和 Word 内容逐字一致；两个模块的假设已经另起一行。已把这个 Word 文件复制成 `proposal/proposal.docx`，**以后改这一份**。 | 仍未改：第 3 节 "colab" → "Google Colab"；第 6 节没写 ChatGPT；（可选）模块 2 的问题加一个具体例子。页底还有约 3 行余量。 | 待用户决定 |

## #1 详情：文件名冲突 bug

### 原因
v1 用标题生成本地文件名，把中文等非 ASCII 字符全换成 `_`；而 macOS 文件系统不区分大小写。于是不同文件撞了名，下载循环看到"文件已存在"就跳过，并且没有报错：
- `_-_panoramio.jpg`：維港 / 維多利亞港 / 尖沙咀星光大道 三个文件共用一个名字；
- `_.JPG` 和 `_.jpg`（在 Mac 上是同一个文件）：由觀塘海濱花園 / 前紅磡海濱花園 / 疫情下的黃埔海濱 三个文件共用一个名字。

### 修复（fetch_commons_v2.py）
- 文件名 = sha1 的前 10 位 + 标题的 ASCII 部分，例如 `710ef0f12e_-_panoramio.jpg`；
- 两行如果会撞名（不区分大小写），脚本直接停止；
- 下载完核对每一行都有自己的文件；
- 近似重复的所有配对另存到 `near_dup_pairs.csv`（共 86 对）。

### v2 下载结果（2026-10-23）
- 278 行，硬盘上 278 个文件，缺失 0；
- 其余 274 张与 v1 的文件逐字节相同。

### 新补下来的 4 张（缩略图拼在 `data_v2/new_4_photos.jpg`）
| 标题 | v2 文件名 | 作者 | 内容 |
|---|---|---|---|
| File:維多利亞港 - panoramio.jpg | 710ef0f12e_-_panoramio.jpg | ken93110 | 白天，维港和帆船，正常天际线 |
| File:尖沙咀星光大道 - panoramio.jpg | 85a0306488_-_panoramio.jpg | ken93110 | 白天，尖沙咀海滨栈桥，远处天际线 |
| File:前紅磡海濱花園與瑰麗酒店及維多利亞港.jpg | 8b42433042.jpg | Hung Hom Promenade | 阴天黄昏，楼群亮灯 |
| File:疫情下的黃埔海濱與瑰麗酒店.jpg | 32e06bfe20.jpg | Hung Hom Promenade | 阴天黄昏，楼群亮灯 |

这 4 张都不是任何图的近似重复。v1 里它们被标成近似重复，只是因为指向了同一个文件。

### 数字对比
| 项目 | v1（data_raw，10-22） | v2（data_v2，10-23） |
|---|---|---|
| metadata 行数 | 278 | 278 |
| 硬盘上的图片 | 274 | 278 |
| 精确重复 | 0 | 0 |
| 有近似重复的文件数 | 44（含 4 个假的） | 40 |
| 近似重复配对数 | 未记录 | 86 |
| 系列分组 / 全景 / 短边 < 512 | 125 / 4 / 0 | 125 / 4 / 0 |

### 对 pilot 的影响
pilot 里"疫情下的黃埔海濱與瑰麗酒店"那一行，实际读到的是"由觀塘海濱花園"那张图。所以 pilot 的数字仍是在 30 张真实照片上测的，只是 `pilot_out/pilot_files.txt` 里这张图的名字标错了。
