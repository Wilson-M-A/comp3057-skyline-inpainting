# Office hour：问题清单（2026-10-25 更新，对应定稿版 Proposal）

## 怎么准备
- **带上**：proposal.pdf（一页）、`pilot_out_v2/pilot_panels.jpg`（Telea 补全对比图）、`pilot_out_v2/pilot_steps_example.jpg`（流程示意），以及这份清单。
- **开场先说 30 秒**，例如："My project is patch reconstruction on Hong Kong Island skyline photos. I have downloaded the data, run a pilot with two baselines, and submitted the proposal. I'd like your advice on a few design choices before I start building the model."
- **只问教授才能回答的问题**：评分标准怎么解读、哪种设计教授认可。技术细节自己能查的就不要占用时间。
- 每个问题先用一句话交代背景，再问。英文是可以直接说的版本，中文是写给你自己的"为什么要问"。
- 时间不够就按顺序问前 4 题。**当场记下回答**，见面后整理到下面每题的「回答」里。

---

## 一、会影响评分的（优先问）

### 1. 两个创新模块够不够"实质性"
**English:** "My two modules are an edge-guided branch adapted from EdgeConnect (Nazeri et al., 2019), and a contextual-attention layer simplified from Yu et al., 2018, placed on a 64×64 decoder feature map. Are simplified re-implementations of published methods substantial enough to count as custom modules?"
**为什么问：** 模块的设计、贡献是代码 40 分的重点。规则说"可以借鉴已发表的方法、要引用"，但又说"换一个库里的模型不算"。简化版算不算，只有教授能定。
**回答：**

### 2. 数据划分方案教授认不认可
**English:** "88 photos are near-identical burst series, 86 of them from one source on a single day. I keep those, plus 4 wide panoramas and 39 non-skyline photos, in training only. Validation and test come from the remaining 147 skyline photos, split by whole similarity groups. Is this split acceptable?"
**为什么问：** 这个划分比题目要求的更严格，测试集里只有其他摄影师的照片，分数可能更难看。先确认教授认可，报告里才好解释"为什么这样分"。
**回答：**

### 3. 边缘模块的防泄漏设计对不对
**English:** "For the edge module, the input edges are computed on the masked image with the square's border edges removed, and the full-image edges are only used as training targets. Is there any other leakage I should watch for?"
**为什么问：** "输入里不能含答案"是题目的硬性规则。请教授确认这个设计没有漏洞。
**回答：**

### 4. 实验要做到多严谨
**English:** "The test set will be about 40 photos with fixed masks at 32 and 64 px. For the four ablation variants I plan 3 seeds each, so 12 training runs. Is that enough, or would you expect more seeds or more masks per image?"
**为什么问：** 4 组 × 3 个种子 = 12 次训练。种子再多，时间可能就不够了。要知道教授期望的严谨程度在哪里。
**回答：**

---

## 二、方法细节（有时间再问）

### 5. 指标够不够
**English:** "I report masked MAE and MSE per mask size, plus PSNR and SSIM. MAE tends to reward blurry fills. Should I add a perceptual metric such as LPIPS, or are visual comparisons enough to discuss blur?"
**为什么问：** L1 训练出来的结果往往偏模糊，但 MAE 不会惩罚模糊。如果教授在意这一点，就要提前加指标。
**回答：**

### 6. 模块没有提升怎么办
**English:** "If a module does not improve the metrics, is an honest negative result with analysis acceptable, or should I keep iterating on the design?"
**为什么问：** 规则里说负面结果可以写，但想知道教授更看重分析还是更看重"做出提升"。这会影响后期的时间怎么分配。
**回答：**

### 7. 能不能加数据（只加到训练集）
**English:** "If overfitting is severe, may I add photos from the sub-categories of the same Commons category, to training only, with the test set always from the main category?"
**回答：**

### 8. 能不能用预训练编码器
**English:** "I train the U-Net from scratch to keep the model small and simple. Would a pretrained encoder be allowed, or would it count as 'changing a library model'?"
**回答：**

---

## 三、交付物（最后问）

### 9. 演示视频的形式
**English:** "For the demo I'll use photos I take myself in Hong Kong, kept out of all training data. Is a recorded run of a script enough, or do you expect an interactive interface?"
**回答：**

### 10. AI 使用证据
**English:** "I used Claude to help write scripts and draft text, and ChatGPT to review the draft. What evidence would you like: exported conversation records, the git history, or both?"
**回答：**

---

## 见面后
- [ ] 把回答整理进每题的「回答」
- [ ] 影响后续计划的决定写进 `CLAUDE.md`：已定的写第 3 节（已做出的决定），没定的写第 9 节（尚未确认的事项）
- [ ] 如果教授的意见需要改报告或方案，记一条待办
- [ ] `git add proposal/professor_meeting.md CLAUDE.md` + `git commit`

---

## 微信版（2026-11-06：没去 office hour，改为微信问）
只问最影响后续工作的 3 题（对应上面第 2、1、4 题）。一次发完，别分很多条。老师回复后，把回答抄到上面对应题目的「回答」里。

> Dear Professor, this is Wilson (COMP3057, patch reconstruction on Hong Kong Island skyline photos). I have submitted the proposal and am starting the data split. Could I check three design choices with you?
>
> 1. Split: 88 photos are near-identical burst series (86 from one photographer on one day). I keep these, plus 4 wide panoramas and 39 non-skyline photos, in training only; validation and test (about 40 photos each) come from the remaining 147 skyline photos, split by whole similarity groups. Is this acceptable?
> 2. Modules: my two modules are simplified re-implementations of published methods (edge guidance adapted from EdgeConnect, Nazeri et al. 2019; a contextual-attention layer from Yu et al. 2018), written by me and switchable for the ablation. Do these count as custom modules?
> 3. Rigour: is 4 variants × 3 seeds (12 training runs) on the same fixed test masks enough?
>
> Thank you very much!

**回答（微信）：**
