# 和教授见面：问题清单（草稿）

见面前带上：proposal.pdf（一页）、`pilot_out_v2/pilot_panels.jpg`（对比图）、这份清单。
每个问题先用一句话交代背景，再问。英文是可以直接说的版本，中文是给你自己看的"为什么要问"。
时间有限的话，按顺序问前 5 个。见面后把回答记在每题下面的「回答」里，再更新 `proposal_revisions.md`。

---

## 一、会影响 Proposal 和评分的（优先问）

### 1. 两个创新模块够不够"实质性"
**English:** "My two innovation modules are a simplified edge-guided branch, adapted from EdgeConnect, and a contextual-attention bottleneck, simplified from Yu et al. 2018. Are they substantial enough to count as custom modules, or is a simplified re-implementation of published methods too close to 'changing a library model'?"
**为什么问：** 模块占代码 40 分里的一大块。规则说"可以借鉴已发表的方法，要引用"，但又说"换个库模型不算"。简化版的边界在哪里，只有教授能定。
**回答：**

### 2. 单日来源占 31%，这样划分可以吗
**English:** "31% of the images (86 of 278) were taken by one source on a single day from two spots on the Tsim Sha Tsui promenade, in near-identical burst series. I plan to keep that whole group in training and build validation and test only from other photographers. Is that acceptable, or would you prefer a random split by photo group?"
**为什么问：** 这比题目要求的划分更严格，测试的是对新摄影师的泛化，分数可能更难看。先确认教授认可这个设计，报告里才好解释。
**回答：**

### 3. 非天际线照片怎么处理（Proposal 修改清单 #4）
**English:** "A visual check flagged 39 images whose main subject is a person, ship, road or pier rather than the skyline. My plan is to keep them for training, because inpainting can still learn from them, but exclude them from validation and test. Is that reasonable?"
**为什么问：** 这直接决定 Proposal 第 5 节怎么写。问完就能把 #4 定下来。
**回答：**

### 4. 测试集大小和随机种子数
**English:** "The test set will be about 40 photos, each with fixed saved masks at 32 and 64 px. For the four ablation variants I plan 3 seeds each. Is that enough, or should I use more masks per image or more seeds?"
**为什么问：** 消融要做 4 组 × 3 个种子 = 12 次训练。种子再多，时间就不够了。先问清楚教授期望的严谨程度。
**回答：**

### 5. 指标够不够
**English:** "I will report masked-region MAE and MSE per mask size as the card requires, plus PSNR and SSIM. MAE tends to reward blurry fills. Should I add a perceptual metric such as LPIPS, or are visual comparisons enough to discuss blur?"
**为什么问：** L1 训练出来的结果往往偏模糊，但 MAE 不会惩罚模糊。教授如果在意这一点，要提前加。
**回答：**

---

## 二、有时间再问的

### 6. 从零训练还是用预训练编码器
**English:** "I train the U-Net from scratch so the ablations stay clean. Would using a pretrained encoder be allowed, or does it count as 'changing a library model'?"
**回答：**

### 7. 能不能加数据（只加到训练集）
**English:** "If overfitting is severe, may I add images from the sub-categories of the Commons category, to training only, with the test set always from the main category?"
**回答：**

### 8. 演示视频
**English:** "For the demo, I plan to use photos I take myself in Hong Kong, kept out of all training data. Is a recorded run of a script enough, or do you expect an interactive interface?"
**回答：**

### 9. AI 使用证据
**English:** "I used Claude to help write scripts and draft text. What format of evidence do you prefer: exported conversation records, git history, or both?"
**回答：**

---

## 见面后
- [ ] 把回答填进上面每题的「回答」
- [ ] 需要改 Proposal 的地方加进 `proposal_revisions.md`
- [ ] 影响后续计划的决定写进 `CLAUDE.md` 第 3 节（已做出的决定）或第 9 节（尚未确认的事项）
- [ ] `git add` + `git commit` 记录下来
