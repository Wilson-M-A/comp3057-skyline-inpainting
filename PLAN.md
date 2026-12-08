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
- [ ] `colab/15_unet256_telea_res_fusion.ipynb`（复合创新）：**Telea 残差 + Mask-Aware Attention（3 处跳跃门控）+ 洞外 Canny 边缘第 5 通道**（纯洞内 L1 损失，不加会拖累 MAE 的重 Sobel 损失；总参数 492,054，gate 占 1.68%）；与 14 号同预算从零训 100 轮（`lr=2e-4` + cosine 至 `2e-5`，耐心值 15），只需上传 `unet_train_val.zip`
- [ ] `colab/16_unet256_telea_res_gan.ipynb`（感知微调对照）：从 15 号（或 14 号，自动识别 5/4 通道）最佳 `best.pt` 出发，复用 06 号局部判别器并加 Spectral Norm（42,673 参数）微调 30 轮（`G_LR=5e-5` / `D_LR=1e-4` / `ADV_WEIGHT=0.01`，T4 约 30–40 分钟）；同时保存 `best_mae.pt` 与 `final_gan.pt`，跟踪 `sharpness_ratio` 并生成 64px 局部放大锐度对比图 `examples_zoom.png`

### 后续进阶探索备选池（视 15/16 结果与时间逐步实践）
- [ ] **方向性多先验自适应融合残差**：同时构造 Telea + 竖向线性延续（大楼立面）+ 横向线性延续（天空/水面），像素级 Softmax 门控融合 + 零初始化残差
- [ ] **频域/大感受野架构**：瓶颈层 Fast Fourier Convolution（FFC，LaMa 思路）或轴向条状卷积（`7×1` / `1×7`）+ 空洞金字塔，专攻 64px 周期窗户
- [ ] **推理期 TTA**：水平翻转集成，零训练成本再提分
- [ ] `colab/12_unet256_partial_conv.ipynb`（可选对照，现优先级低于 15/16 与上述探索）

---

## 阶段 4：消融定稿与测试集评分（12/14–12/16）

- [ ] 冻结 4 组纯网络正式消融方案（13 同等预算基线、09 边缘、10 Mask-Aware Attention、11 组合）及混合残差扩展（14 Telea 残差、15 复合融合、16 Local GAN 感知微调及后续定稿探索模型）
- [ ] 编写统一测试集评分笔记本，在同一批 **620 个固定测试洞**（62 张测试图 × 10）上对 Telea 与上述模型各评一次（**测试集只用这一次**）
- [ ] 汇总指标：两种尺寸 MAE / MSE、各城成绩、成功和失败示例图
- [ ] 验证演示流程：输入新照片与指定方洞，确保洞外像素逐位不变
- [ ] 记录每个模块的参数量增加、训练时间与推理时间

---

## 阶段 5：交付（12/16–12/19）

- [ ] 报告（3–6 页 PDF，对照 `report.md` 逐节完成）：引言、数据、方法、消融结果与分析、结论；引用 Telea（2004）、EdgeConnect（Nazeri et al., 2019）、Attention U-Net（Oktay et al., 2018）、Partial Conv（Liu et al., 2018）
- [ ] 视频（约 3 分钟）：问题 20s、基础演示 40s、模块各 30s、消融结果 40s、失败案例 20s
- [ ] README：环境配置、复现命令、随机种子、数据来源与下载日期
- [ ] AI 使用证据：整理并补齐阶段性 `git commit` 历史 + 导出对话记录
- [ ] 留 12/19 一天缓冲检查，确保 12/20 23:59 前提交

---

## 贯穿全程的规则

1. **测试集只在最后用一次**。调参、选模型、比较模块都只看验证集。
2. **数据只按 manifest 读**，不递归扫描文件夹。
3. **每次实验都记录**：配置、随机种子、git 提交号、结果数字。
4. **结果不好也照实写**：负面结果加分析，同样能拿分。
5. **每一步都要能解释**：报告和视频里每段代码、每个数字都要能讲清楚。
