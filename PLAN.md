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

### 同等训练量对照：基础 U-Net 续训（12/08）
- [ ] `colab/13_unet256_baseline_continue.ipynb`：普通 4 通道 U-Net，不加任何模块，按上述统一设置续训；作为消融表中「基础 U-Net」一行的正式比较对象（排除「多训 100 轮」带来的提升）

### 模块一：边缘引导（已完成）
- [x] `colab/09_unet256_edge.ipynb`：5 通道输入（遮挡 RGB + 掩码 + 洞外 Canny 边缘，洞及外扩 4px 清零）+ Sobel 辅助损失（权重 5.0）
  - 从基础模型 ep.100 权重出发，第 5 通道卷积核零初始化，lr=5e-5，训练 100 轮，耐心值 15
  - 验证综合 MAE **18.33**（已验证有效；可选待办：若时间充裕可续训至 150 轮观察是否再降 0.2–0.3）
  - 参考：EdgeConnect（Nazeri et al., ICCV Workshop 2019）

### 模块二：Mask-Aware Attention U-Net（12/08–12/10）
- [ ] `colab/10_unet256_attention.ipynb`：4 通道输入，3 个跳跃连接处加掩码感知 Attention Gate（`Wm` 分支显式注入对应分辨率空洞掩码，3 个 gate 共 8,291 参数、占比 1.69%，其中 `Wm` 仅 56 参数）
  - 从基础模型 ep.100 权重出发，Mask-Aware Attention Gate 随机初始化（固定种子），lr=5e-5，训练至多 100 轮，耐心值 15
  - 注：首次运行用的是原版 gate + lr=1e-4 / 耐心值 8（12/08 凌晨），该结果仅作参考，正式消融以掩码感知版 + 统一设置重跑为准
  - 参考：改编自 Attention U-Net（Oktay et al., MIDL 2018）

### 模块一 + 二组合（12/09–12/12）
- [ ] `colab/11_unet256_edge_attention.ipynb`：5 通道边缘输入 + Sobel 辅助损失（权重 5.0）+ 3 处 Mask-Aware Attention Gate（与 10 号逐行一致），完成 4 组消融的最后一组
  - 从基础模型 ep.100 权重出发（第 5 通道零初始化 + Mask-Aware Attention Gate 随机初始化），lr=5e-5，训练至多 100 轮，耐心值 15

### 附加扩展探索（优先级高于 12 号）：Telea 残差精修（12/08–12/12）
- [ ] `colab/14_unet256_telea_residual.ipynb`（方案 A，不进 4 组纯网络消融，报告单列）：先仅用洞外可见像素做 Telea 预填充（内置零泄漏断言），再输入同结构 4 通道 U-Net（483,619 参数），最后一层零初始化只学残差 `delta = tanh(output)`；第 0 轮起点即精确等于 Telea（17.99），从零训练至多 100 轮（`lr=2e-4` + cosine 退火至 `2e-5`，耐心值 15）；T4 约 1.5–2 小时

### 可选附加对照：Partial Convolution（12/12–12/13，视剩余时间决定）
- [ ] `colab/12_unet256_partial_conv.ipynb`：编码器与解码器卷积替换为 PartialConv，先过 8 图 300 步过拟合检查，再从零训练（100 轮上限，与基础 U-Net 从零训练的总轮数一致；lr=1e-3 + cosine 退火至 1e-4，耐心值 15），单独一行进报告
  - 参考：Partial Convolutions（Liu et al., ECCV 2018）

---

## 阶段 4：消融定稿与测试集评分（12/14–12/16）

- [ ] 冻结 4 组正式消融方案（13 同等预算基线、09 边缘、10 Mask-Aware Attention、11 组合）及附加扩展（14 Telea 残差精修；如已跑则含 12 Partial Conv）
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
