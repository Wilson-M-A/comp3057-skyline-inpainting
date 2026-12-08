# 项目计划（2026-12-08 更新，截止 12/20）

最终截止：**12/20（周六）23:59**，目标 12/19 前交。每完成一步就 `git commit`。

---

## 已完成

- [x] Proposal 于 10/26 提交（`archive/proposal/proposal.pdf`）
- [x] 环境改用 uv（`.venv/`，PyTorch 2.14.1，MPS 可用）
- [x] 数据划分与整理：移除低质量图、针对性裁切并扩充，512 张图冻结为 train 389 / val 61 / test 62（训练集 290→389：上海 46→92，曼哈顿 146→198，香港 98→99；测试集未动）
- [x] 旧数据历史基线留档（290 张，仅作背景参考）：旧 Telea 综合 MAE 15.6594；基础 U-Net 第 93 轮 19.1562；局部 GAN A/B 对照第 68 轮差 0.0034（无显著收益，不入消融）
- [x] 工作区整理：删除旧 zip，历史实验结果归入 `archive/`
- [x] **路线 A：数据基准重建（12/07）**
  - [x] A-1：更新 `splits_v2/manifest.csv`（248 张变动图重算 sha1 / 宽高）
  - [x] A-2：重建 `splits_v2/fixed_masks.csv`（610 个固定验证洞）并重跑 Telea 基准：综合 MAE **17.99**（32px 16.16 / 64px 19.81，见 `results/telea/validation_summary.csv`）
  - [x] A-3：生成新 Colab 输入包 `colab/unet_train_val.zip`（SHA-256 `d08f14761b7433819891efdb5a98e65b987a906dc87851c965b163ddfb81975a`）
- [x] **正式基础 U-Net 基线（12/07）**：`02_unet_baseline.ipynb`（0→30 轮，MAE 21.93）+ `08_unet256_resume_to100.ipynb`（30→100 轮），best_epoch=100，验证综合 MAE **19.69**（32px 18.30 / 64px 21.08；结果存于 `unet_baseline_resume_result 100/`）
- [x] **创新模块方案定稿与笔记本编写（12/07）**：弃用原 Transformer 粗预测，定稿 4 组消融（基础 / +边缘 / +Attention / +两者）+ Partial Conv 附加对照，完成 `09`/`10`/`11`/`12` 四个 Colab 笔记本
- [x] **模块一：边缘引导 U-Net（12/08）**：`09_unet256_edge.ipynb` 修复 Sobel `sqrt(0)` NaN（加 `1e-6`）并调参（`EDGE_WEIGHT=5.0`、`LR=5e-5`、`PATIENCE=15`）后跑满 100 轮，best_epoch=100，验证综合 MAE **18.33**（32px 16.74 / 64px 19.93，较基础改善 1.36；结果存于 `unet256_edge_result/`）

---

## 阶段 3：两个创新模块 + 附加对照（12/08–12/14）

4 组正式消融：**基础 U-Net / +模块一（边缘） / +模块二（Attention） / +两者（边缘+Attention）**。Partial Conv 单独一行进报告，不进消融。

> **统一训练设置**（09/10/11/13 相同）：从基础 U-Net ep.100 出发，lr=5e-5，耐心值 15，最多再训 100 轮，`rng=default_rng(42)` 重新开始（四组每轮采样序列逐一相同），`torch.manual_seed(42)`。

### 同等训练量对照：基础 U-Net 续训（已完成）
- [x] `colab/13_unet256_baseline_continue.ipynb`：普通 4 通道 U-Net 按统一设置续训 100 轮（总 200 轮），**验证综合 MAE 18.28（18.2843）**（32px 16.71 / 64px 19.86，MSE 777.41 / 1006.27；结果存于 `unet256_baseline_continue_result 200/`）
  - **关键发现**：排除多训练 100 轮与 lr 降至 5e-5 的影响后，纯基础 U-Net 已从 19.69 降至 18.28，与 M1（18.33）和 M1+M2（18.2774）极接近；该发现本身是消融严谨性的核心亮点，待 10 号（纯 Mask-Aware Attention）与 14 号（Telea 残差）跑完后统一分析

### 模块一：边缘引导（已完成）
- [x] `colab/09_unet256_edge.ipynb`：5 通道输入（遮挡 RGB + 掩码 + 洞外 Canny 边缘，洞及外扩 4px 清零）+ Sobel 辅助损失（权重 5.0）
  - 从基础模型 ep.100 权重出发，第 5 通道卷积核零初始化，lr=5e-5，训练 100 轮，耐心值 15
  - 验证综合 MAE **18.33**（已验证有效；可选待办：若时间充裕可续训至 150 轮观察是否再降 0.2–0.3）
  - 参考：EdgeConnect（Nazeri et al., ICCV Workshop 2019）

### 模块二：Mask-Aware Attention U-Net（已完成）
- [x] `colab/10_unet256_attention.ipynb`：4 通道输入，3 个跳跃连接处加掩码感知 Attention Gate（`Wm` 分支显式注入对应分辨率空洞掩码，3 个 gate 共 8,291 参数、占比 1.69%，其中 `Wm` 仅 56 参数）
  - 从基础模型 ep.100 权重出发（随机初始化 gate 起点 26.21），lr=5e-5，耐心值 15，跑满 100 轮
  - **验证综合 MAE 18.26（18.2564）**（32px **16.66** / 64px **19.85**，MSE **776.64 / 1005.72**；结果存于 `unet256_attention_result new10/`），在同等 200 轮预算的 4 组纯网络消融中四项核心指标全部第一
  - 参考：改编自 Attention U-Net（Oktay et al., MIDL 2018）

### 模块一 + 二组合（已完成）
- [x] `colab/11_unet256_edge_attention.ipynb`：5 通道边缘输入 + Sobel 辅助损失（权重 5.0）+ 3 处 Mask-Aware Attention Gate（与 10 号逐行一致），跑满 100 轮
  - 从基础模型 ep.100 权重出发（第 5 通道零初始化 + Mask-Aware Attention Gate 随机初始化，起点 26.46），lr=5e-5，耐心值 15
  - **验证综合 MAE 18.28**（32px 16.68 / 64px 19.87，MSE 783.84 / 1014.53；结果存于 `unet256_edge_attention_result/`），当前纯神经网络最佳，32px 与 64px 均小幅优于单独 M1（18.33）

### 附加扩展探索（已完成，突破性结果）：Telea 残差精修
- [x] `colab/14_unet256_telea_residual.ipynb`（方案 A，不进 4 组纯网络消融，报告单列）：先仅用洞外可见像素做 Telea 预填充（内置零泄漏断言），再输入同结构 4 通道 U-Net（483,619 参数），最后一层零初始化只学残差 `delta = tanh(output)`；第 0 轮起点精确对齐 Telea（17.9881），从零训练 100 轮（`lr=2e-4` + cosine 退火至 `2e-5`，耐心值 15）
  - **best_epoch=94，验证综合 MAE 15.28（15.2769）**（32px **13.55** / 64px **17.00**；MSE **654.39 / 912.05**；结果存于 `unet256_telea_residual_result 14/`）
  - 较 Telea（17.99）暴降 **2.71（-15.1%）**，较此前纯网络最佳新 10 号（18.26）降 **2.98**，三城 × 两档 6 项 MAE 与 MSE 全面碾压 Telea；`examples.png` 的 `|Residual|` 热力图清晰显示网络精准消除 Telea 的 X 形伪影并保持天空近零残差

### 复合创新融合 + 感知微调对照（12/08–12/11）
- [x] `colab/15_unet256_telea_res_fusion.ipynb`（复合创新）：**Telea 残差 + Mask-Aware Attention（3 处跳跃门控）+ 洞外 Canny 边缘第 5 通道**（总参数 492,054，gate 占 1.68%），同预算从零训 100 轮
  - **best_epoch=95，验证综合 MAE 15.30（15.2963）**（32px 13.55 / 64px 17.04；**32px MSE 648.32 优于 14 号 654.39**，64px MSE 913.22；清晰度比 0.392；结果存于 `unet256_telea_res_fusion_result15/`），与 14 号（15.28）基本持平（说明单 Telea 先验 + 3 层小骨干已逼近 ~15.3 瓶颈）
- [x] `colab/16_unet256_telea_res_gan.ipynb`（感知微调对照，从 14 号 `best.pt` 15.28 出发，谱归一化 Local Patch GAN 微调 30 轮）：训练极稳（`disc_loss` 0.693→0.659）；**ep.23 刷新全场新低：综合 MAE 15.21（15.2095，32px 13.46 / 64px 16.96 首次破 17，MSE 642.67 / 909.75），清晰度比 0.388→0.399**；ep.30 MAE 15.26、清晰度比进一步升至 **0.404**（MSE 654.3 / 927.2，呈现温和感知–失真权衡）；局部放大图 `examples_zoom.png` 清晰暴露单 Telea 先验在 64px 洞心仍残留 X 形折痕，进一步验证了 17 号方向性多先验融合的必要性（结果存于 `unet256_telea_res_gan_result 16/`）

### 进阶创新架构（已完成，断层式突破！）
- [x] `colab/17_unet256_multiprior_ffc.ipynb`（方向性多先验自适应融合 + 瓶颈 FFC 频域块，616,729 参数，同预算从零训 100 轮）：
  - **best_epoch=100，验证综合 MAE 14.38（14.3757）**（32px **12.38** / 64px **16.38**；MSE **602.94 / 905.37**；水平翻转 TTA **14.35**；结果存于 `unet256_multiprior_ffc_result 17/`）
  - 较 Telea（17.99）暴降 **3.61（-20.1%）**，较 14 号（15.28）再降 **0.90**，且不靠 GAN 就把洞内清晰度比从 0.388 暴升至 **0.595（+53.5%）**！
  - `examples.png` 的 RGB 权重图惊艳：网络无监督学会天空亮绿（横向）、摩天大楼亮红（竖向），彻底消除 Telea 的 X 形伪影（学得权重：Telea 20.6% / 竖向 36.3% / 横向 43.1%）

### 后续收官冲刺实验（12/08–12/10）
- [x] `colab/18_unet256_multiprior_noffc.ipynb`（拆解消融）：与 17 号逐行一致、**仅移除瓶颈 `FFCResBlock`**（492,825 参数，同预算 100 轮）
  - **best_epoch=98，验证综合 MAE 14.47（14.4693；TTA 14.45）**（32px 12.60 / **64px 16.34，MSE 894.38 刷新 64px 新低**；香港 64px 16.06 优于 14 与 17 号；锐度比 0.573；结果存于 `unet256_multiprior_noffc_result 18/`）
  - **精准拆解结论**：14→17 的 `-0.90` 总提升中，**方向一（方向性三先验门控）贡献 `-0.81`（占 90%，仅增 9K 参数！）**，**方向二（瓶颈 FFC）再贡献 `-0.094`（主要强化 32px 与上海/曼哈顿高楼，并将锐度比从 0.573 提至 0.595）**
- [x] `colab/19_unet256_multiprior7_axial_ffc.ipynb`（方向三终极版，1,896,750 参数，120 轮 cosine 退火）：**7 路方向性边界先验库** + 洞内相对坐标 + **4 层 16×16 轴向条状与 FFC 瓶颈** + 4 级 Mask-Aware Attention + 解耦残差头
  - **best_epoch=119，验证综合 MAE 14.09（14.0858；精确 TTA 14.06）**——全场绝对第一！
  - 32px **12.28**（TTA 12.25）/ **64px 15.89（TTA 15.87，历史首次跌破 16！MSE 880.01 新低）**；较 Telea（17.99）暴降 **3.90（-21.7%）**，较 17 号 64px 再降 **0.49**（彻底攻克香港 64px：16.39 → **15.57**）；全三城 × 两档 6 项 MAE 全面包揽第一（结果存于 `unet256_multiprior7_axial_ffc_result 19/`）
  - **训练阶段正式收官！所有模型冻结，进入本地汇总分析与一次性 620 洞测试集评分。**
- [ ] 课程结束后的发论文规划已单列至 [PAPER_PLAN.md](PAPER_PLAN.md)
- [ ] `colab/12_unet256_partial_conv.ipynb`（可选对照，现已低于上述主线优先级）

---

## 阶段 4：消融定稿与测试集评分（12/08–12/16）

- [x] 冻结全部 12 份模型权重，建立统一本地架构库 `src/models.py` + 共享评测引擎 `src/eval_common.py`
- [x] 运行本地验证集深度分析与 100% 复现性核验（`src/analyze_validation.py` → `results/validation_analysis/`）：全部 12 份 `.pt` 权重复现精度 ≤ 0.0001 MAE，补齐 PSNR / SSIM / Sobel 锐度 / CPU 单图延迟、三区域细分、门控可解释性与 5,000 次分层配对 Bootstrap 95% CI，并生成 5 套报告图表
- [x] 编写统一一次性测试集评分脚本 `src/eval_test_once.py`（默认锁定，需 `--confirm-one-shot-test` 解封；已通过 `--dry-run-val` 跑通全流程且零触碰测试集）
- [x] 编写并验证单图推理演示 CLI `src/demo_inpaint.py`（洞外像素逐位不变断言通过，输出 6 列对比与门控图）
- [x] **一次性测试集最终评分完成（2026-12-08，commit `97b03ef`）**：运行 `.venv/bin/python src/eval_test_once.py --confirm-one-shot-test`（62 张未见测试图 / 620 固定洞，输出至 `results/test_final/`，附 SHA-256 审计回执 `test_eval_receipt.json`）
  - 4 组纯网络消融排名与验证集 100% 一致：`#10 Mask-Aware M2`（**17.10**）显著优于同预算基线 `#13`（17.19，`-0.090`，p=99.9%）
  - 最终冠军 `#19 + TTA` 实测综合 MAE **12.92**（单次 **12.96**；32px **10.40** / 64px **15.44**；PSNR **25.60 dB** / SSIM **0.6742**），较 Telea（16.00）降 **-3.08 (-19.2%)**（61/62 胜，p=100%），较基础 `#13`（17.19）降 **-4.27 (-24.8%)**（62/62 全胜）；轻量 `#18 + TTA`（493K）亦达 **12.98**（64px **15.38**），凸显纯方向性多先验在未裁切水面测试图上的极强鲁棒性

---

## 阶段 5：交付（12/16–12/19）

- [ ] 报告（3–6 页 PDF，对照 `report.md` 逐节完成）：引言、数据、方法、消融结果与分析、结论；引用 Telea（2004）、EdgeConnect（Nazeri et al., 2019）、Attention U-Net（Oktay et al., 2018）、Partial Conv（Liu et al., 2018）
- [ ] 视频（约 3 分钟）：问题 20s、基础演示 40s、模块各 30s、消融结果 40s、失败案例 20s
- [x] README：环境配置、复现命令、随机种子、数据来源与下载日期、核心图表与 12 份冻结权重（`README.md`，已就绪可直接推送 GitHub）
- [ ] AI 使用证据：整理并补齐阶段性 `git commit` 历史 + 导出对话记录
- [ ] 留 12/19 一天缓冲检查，确保 12/20 23:59 前提交

---

## 贯穿全程的规则

1. **测试集只在最后用一次**。调参、选模型、比较模块都只看验证集。
2. **数据只按 manifest 读**，不递归扫描文件夹。
3. **每次实验都记录**：配置、随机种子、git 提交号、结果数字。
4. **结果不好也照实写**：负面结果加分析，同样能拿分。
5. **每一步都要能解释**：报告和视频里每段代码、每个数字都要能讲清楚。
