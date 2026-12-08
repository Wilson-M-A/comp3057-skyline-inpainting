# COMP3057 天际线图像补全——交接日志

用户：mmy（Wilson），HKBU 计算机系，Mac M3 Pro 36GB。交流用中文，英文术语首次出现时保留。
最终截止：**2026-12-20（周六）23:59**。详细计划见 PLAN.md。

每完成一个关键步骤在此追加一条记录，格式：`## YYYY-MM-DD  <步骤名>`。
接手时先读最新几条，再看 PLAN.md 确认下一步。

---

## 课程规则摘要（不变）

- 代码 40 分，报告 30 分（3–6 页 PDF），视频 30 分（约 3 分钟）
- 必须有 baseline、基础 U-Net、**2 个创新模块**，4 组消融（仅基础 / +M1 / +M2 / +两者）
- 测试集只在所有模型定稿后评一次，调参只看验证集
- 数据规则：引用来源和下载日期；输入里不能含答案；同一原图的所有副本只能在一侧

---

## 2026-10-26  Proposal 提交

Proposal 已提交 Moodle，PDF 与 `archive/proposal/proposal.pdf` 逐字节相同。

---

## 2026-11-19  基础 U-Net 第 93 轮（当前最佳参照）

- 训练集 290 张，验证集 61 张，610 个固定验证洞
- 验证综合 MAE **19.1562**（32px 16.71 / 64px 21.60）
- Telea 基准 **15.6594**（32px 12.52 / 64px 18.79）——Telea 仍优于 U-Net
- 权重原存于 `~/Downloads/unet256_A_68to100_result.zip`，SHA-256：`bd3d814a665a9cc7b24dc7e864525d3883e3a54d8d4cd172e3563cac6620833a`
- A/B 局部 GAN 对照：第 68 轮 MAE 差 0.0034，无显著收益，GAN 保留为研究分支

---

## 2026-12-06  训练数据质量整理与扩充

- 移除香港和曼哈顿训练集中质量低（有杂物、极端光照）的图片
- 对训练集和验证集图片做针对性裁切（去除非天际线区域），内容已变更
- 新增上海和曼哈顿训练图：训练集从 290 张增至 **389 张**
  - 上海 46→92，曼哈顿 146→198，香港 98→99
- 裁切前原图备份：`results/training_photo_review_2026-12-06/裁切前备份/`
- **验证集 47 张内容也已裁切**（非意外），导致旧 Telea 基准失效，需重建

---

## 2026-12-07  工作区整理

- 删除旧 Colab zip（5 个，~371 MB）及旧数据包
- 历史实验结果归入 `archive/`（交接文档、pilot、proposal、group_audit、旧训练结果等）
- 清理所有 `__pycache__` 和 `.DS_Store`

---

## 2026-12-07  路线 A：数据基准重建

> 因训练集和验证集图片内容变更，需重建 manifest、Telea 基准和 Colab 输入包。
> 测试集完好，未做任何修改。

**A-1**：更新 `splits_v2/manifest.csv`，对 248 张变动图重算 sha1 并更新宽高。
**A-2**：删除旧 `fixed_masks.csv`（坐标基于旧 val 内容），重新生成并重跑 `src/eval_telea.py`，
　　　得到新 Telea 验证基准（新数字见 `results/telea/validation_summary.csv`）。
**A-3**：重新运行 `colab/prepare_unet_data.py`，生成新 `colab/unet_train_val.zip`。

完成后，旧的第 93 轮权重与新数据不兼容（训练图内容已变），所有模型需从第 0 轮重训。

新 Telea 验证基准（重建后）：
- 32px 三城等权 MAE **16.16**（香港 14.13 / 上海 18.12 / 曼哈顿 16.23）
- 64px 三城等权 MAE **19.81**（香港 18.39 / 上海 20.68 / 曼哈顿 20.38）
- 综合（两档等权）**17.99**
- 详见 `results/telea/validation_summary.csv`

新 Colab 输入包：`colab/unet_train_val.zip`（79.4 MB）
- SHA-256：`d08f14761b7433819891efdb5a98e65b987a906dc87851c965b163ddfb81975a`
- 包含训练集 389 张 + 验证集 61 张 + 新 fixed_masks 下的 610 个验证洞

---

## 下一步（接手时从这里开始）

1. 确认 `results/telea/validation_summary.csv` 里新 Telea 基准数字已记录
2. 确认 `colab/unet_train_val.zip` 已生成，SHA-256 已打印
3. 按 PLAN.md「阶段 3 模块一」准备五通道边缘引导输入包和笔记本 `08_unet256_edge.ipynb`
4. 在 Colab（A100）上从第 0 轮开始训练普通 U-Net 作为新基线，同时准备模块一训练包

---

## 2026-12-07  基础 U-Net 新数据首轮训练（30 轮）

- 笔记本 `02_unet_baseline.ipynb`（断言已改为 389/61/450/610）
- T4 上训练 30 轮，best_epoch=30（仍在下降，被轮数上限截断）
- 验证 MAE：32px 20.71 / 64px 23.15 / 综合 **21.93**
- 结果包：`~/Downloads/unet_baseline_result (1)/`
- 续训笔记本 `08_unet256_resume_to100.ipynb`：从第 30 轮接训至最多 100 轮，耐心值 8，RNG 重放保证采样连续

---

## 2026-12-07  模块方案调整（弃 Transformer，定稿三个方向）

与用户讨论后确定的最终结构：

| 角色 | 内容 | 笔记本 |
|---|---|---|
| 模块一 | 洞外 Canny 边缘第 5 通道 + Sobel 辅助损失（权重 0.1） | `09_unet256_edge.ipynb` |
| 模块二 | Attention U-Net（3 个跳跃连接加 Attention Gate） | `10_unet256_attention.ipynb` |
| 附加对照 | Partial Convolution（不进 4 组消融，单独一行报告） | `12_unet256_partial_conv.ipynb` |
| 组合组 | 模块一 + 模块二 | `11_unet256_edge_attention.ipynb` |

四个笔记本均已写好，等待基础模型续训完成后依次上 Colab 跑。模块一和组合版都从基础模型 best.pt 出发（enc1 第 5 通道零初始化）；Attention gate 随机初始化；Partial Conv 从零训练（60 轮上限，内含过拟合检查单元）。

参考文献：
- EdgeConnect: Nazeri et al., ICCV Workshop 2019
- Attention U-Net: Oktay et al., MIDL 2018
- Partial Conv: Liu et al., ECCV 2018

---

## 2026-12-07  基础 U-Net 续训完成（正式基线）

- `08_unet256_resume_to100.ipynb` 在 T4 上跑完，best_epoch=100
- 验证 MAE：32px **18.30** / 64px **21.08** / 综合 **19.69**
- 与第 30 轮相比改善 2.24；最后 10 轮波动 <0.5，视为收敛
- 结果包：`~/Downloads/unet_baseline_resume_result/`
- examples.png 因 val_df 漏了 `number:int` 是空白图；本地已重新生成为 `examples_fixed.png`
- 同一 bug 已在 09/10/11/12 号笔记本中修复，重跑时不会再出现

---

# 详细训练操作步骤（交接给后续执行者）

> 目标：完成 4 组消融（基础 / +边缘 / +Attention / +两者）和 1 个附加对照（Partial Conv）。
> 所有笔记本都在 `colab/` 目录，输入包统一为 `colab/unet_train_val.zip`
> （SHA-256 `d08f14761b7433819891efdb5a98e65b987a906dc87851c965b163ddfb81975a`）。
> 基础模型权重：`~/Downloads/unet_baseline_resume_result/best.pt`（epoch 100，综合 MAE 19.69）。

## 通用准备（每个会话都要做）

1. 打开 Colab，新建笔记本，「更改运行时类型」选 **T4 GPU**（12 号可选 A100 加速）
2. 每个 ipynb 按单元格顺序运行，遇到上传提示时上传对应文件
3. 训练期间不要关页面；结束后按提示下载结果 zip
4. 下载的结果包建议存到 `~/Downloads/<笔记本名>_result/` 并解压留档

## 第 1 组：模块一（边缘引导）— 09_unet256_edge.ipynb

上传文件：`unet_train_val.zip` + 基础模型 `best.pt`（epoch 100）

1. 单元 1：上传两个文件，自动校验 SHA-256
2. 单元 2：模型定义（5 通道输入）
3. 单元 3：数据加载 + Canny 边缘计算函数
4. 单元 4：Sobel 辅助损失 + 评估函数
5. 单元 5：加载基础权重，第 5 通道零初始化，打印起点 MAE
   - **检查点**：起点综合 MAE 应约 19.7（和基础模型一致，因为第 5 通道是零）
6. 单元 6：训练循环，最多 100 轮，早停 8
   - 预计 T4 上每轮约 1–2 分钟（比基础慢，因为每 batch 要算 Canny），总计 2–3 小时
7. 单元 7：示例图 + 下载 `unet256_edge_result.zip`

验收：起点 MAE ≈19.7；训练后综合 MAE 若低于 19.69 说明边缘引导有正收益

## 第 2 组：模块二（Attention U-Net）— 10_unet256_attention.ipynb

上传文件：`unet_train_val.zip` + 基础模型 `best.pt`

1. 单元 1：上传文件
2. 单元 2：AttentionGate + AttentionUNet 定义
3. 单元 3：数据加载 + 采样评估
4. 单元 4：加载基础权重（encoder/decoder 复制，attention gate 随机初始化），打印起点 MAE
   - **检查点**：起点综合 MAE 会略高于 19.7（attention gate 随机初始化扰动特征），属正常
5. 单元 5：训练循环（最多 100 轮，早停 8）；预计 1.5–2.5 小时
6. 单元 6：示例图 + 参数量统计 + 下载 `unet256_attention_result.zip`

验收：训练后综合 MAE 低于 19.69 说明 attention 有正收益；run.json 里记录了 attn_params 占比

## 第 3 组：组合（边缘 + Attention）— 11_unet256_edge_attention.ipynb

上传文件：`unet_train_val.zip` + 基础模型 `best.pt`

1. 单元 1：上传文件
2. 单元 2：EdgeAttentionUNet 定义（5 通道 + attention gate）
3. 单元 3：数据加载 + 边缘函数 + Sobel 损失
4. 单元 4：加载基础权重（第 5 通道零初始化 + gate 随机初始化）
5. 单元 5：训练循环（最多 100 轮，早停 8）；预计 2.5–3.5 小时
6. 单元 6：示例图 + 下载 `unet256_edge_attention_result.zip`

验收：看两个模块是否叠加增益

## 第 4 组：附加对照（Partial Conv）— 12_unet256_partial_conv.ipynb

上传文件：仅 `unet_train_val.zip`（不需要基础权重）

1. 单元 1：上传数据包
2. 单元 2：PartialConv 层 + PartialUNet 定义
3. 单元 3：数据加载
4. 单元 4：**过拟合检查**——先在 8 张图上跑 300 步，batch MAE 应降到 10 以下
   - 若降不下来说明 PartialConv 实现有 bug，停止并回报，不要继续训练
5. 单元 5：从零训练（最多 60 轮，早停 8，lr 1e-3 + cosine 退火）；预计 2–3 小时
6. 单元 6：示例图 + 下载 `unet256_partial_result.zip`

验收：综合 MAE 与基础 19.69 对比；此组不进 4 组消融，报告单独一行

## 结果收集（每组跑完后）

每个结果包解压后，把以下数字汇总到 `report.md` 第 4.1 节的消融表：

1. `run.json` → best_epoch、best_mae
2. `comparison.csv` → 32px / 64px 的 unet_mae
3. `by_city.csv` → 各城分项（报告第 4.2 节用）
4. `examples.png` → 成功/失败案例图（报告第 4.3 节用）
5. `history.csv` → 训练曲线（报告附图）

## 测试集评分（所有模型定稿后，只做一次）

前置条件：4 组消融全部完成且方案冻结。需要新写一个评分笔记本
（读取 62 张测试图 + 620 个固定测试洞，对 Telea / 基础 / 模块一 / 模块二 / 组合 / PartialConv
各评一次）。写法参照 `02_unet_baseline.ipynb` 的 evaluate 函数，数据源换成 test split。
**在完成之前不要碰测试集。**

## 时间预算（T4 参考值）

| 组 | 预计时长 |
|---|---|
| 09 边缘 | 2–3 小时 |
| 10 Attention | 1.5–2.5 小时 |
| 11 组合 | 2.5–3.5 小时 |
| 12 Partial Conv | 2–3 小时 |

四组可开多个 Colab 账号并行；也可以串行，总计一个下午到一天。

---

## 2026-12-08  模块一（边缘引导）结果：首个有效模块 ✅

- `09_unet256_edge.ipynb` 修复后（EDGE_WEIGHT 5.0 / LR 5e-5 / PATIENCE 15）重跑，跑满 100 轮
- **best_epoch=100，验证综合 MAE 18.33**（32px 16.74 / 64px 19.93）
- 对比基础 U-Net 19.69：**改善 1.36**；对比 Telea 17.99：差距缩至 0.34
- 32px 16.74 已接近 Telea 16.16；香港 32px 14.46 vs Telea 14.13
- 首轮跑挂的教训记录：①sobel sqrt(0) 反向梯度无穷 → NaN（已加 1e-6）；②EDGE_WEIGHT=0.1 时边缘损失被 L1 淹没（0.0008 vs 0.076），首轮 14 轮早停只有 19.46
- 结果包：`~/Downloads/unet256_edge_result/`（注意第一轮的旧包已被这次覆盖，旧数字 19.46 只作历史记录）
- 待办：MAX_EPOCH 提到 150 可能还有 0.2–0.3 收益，视时间决定
- GAN 结论（再次确认）：对 MAE 无益，A/B 实验已证；仅感知质量需要时可作附加探索，不进消融


---

## 2026-12-08  11/12 号笔记本跑前检查

- `12_unet256_partial_conv.ipynb` 修复：enc1 输入通道 4→3（原版必崩）；解码器 mask 传播改为同步上采样 + 通道级拼接（原版会把洞内重建特征再次清零）；重归一化改为标准 k²/sum(M)；过拟合检查加 assert，正式训练前重置种子
- 12 号轮数 60→**100**、耐心 8→**15**（与基础 U-Net 从零训练总轮数对齐，避免因少训而吃亏）；预计 T4 3–4 小时，可选 A100
- `11_unet256_edge_attention.ipynb`：超参保持与 09 一致（lr 5e-5 / 耐心 15 / EDGE_WEIGHT 5.0），模块定义与 09/10 逐行一致；新增 `torch.manual_seed(SEED)` 固定 gate 初始化，run.json 增加 start_mae、attn_params
- **待处理的公平性问题**：
  1. 模块一 / 组合版都是从基础 ep.100 再训 100 轮（总计 200 轮），需补一组「基础 U-Net 从 ep.100 以 lr 5e-5 / 耐心 15 续训 100 轮」的对照，否则 1.36 的提升可能部分来自多训练
  2. 10 号（M2）用的是 lr 1e-4 / 耐心 8，且未设 torch 种子，与 09/11 不一致；跑完后视结果和时间决定是否以 5e-5 / 15 重跑

## 2026-12-08  统一消融训练设置 + 新增 13 号对照

- **10 号与 11 号升级为 Mask-Aware Attention Gate**（改编自 Oktay et al., 2018）：3 处跳跃连接 gate 新增 1×1 掩码分支 `Wm`（`area` 下采样对应分辨率空洞掩码），共多 56 参数（gate 总计 8,291 参数，占 1.69%）；10 号同时改为 lr 5e-5 / 耐心 15 并加 `torch.manual_seed(SEED)`、`run.json` 记录 `mask_aware=True` 与 `start_mae`；首次（原版 gate + 1e-4 / 8）的运行结果仅作参考，正式数字以 Mask-Aware 重跑为准
- **新增 `13_unet256_baseline_continue.ipynb`**：普通 4 通道 U-Net 从 ep.100 续训，lr 5e-5 / 耐心 15 / 最多 100 轮，rng 从 seed 42 重新开始（不重放），与 09/10/11 每轮采样序列逐一相同；结果包 `unet256_baseline_continue_result.zip`
- 本地已用真实 ep.100 权重核对 13 号起点 MAE 与 19.69 一致
- 消融表的「基础 U-Net」正式比较对象改为 13 号结果；原 ep.100 的 19.69 作为「各组共同起点」列出
- **新增 `14_unet256_telea_residual.ipynb`（方案 A：混合扩展探索，优先级高于 12 号 Partial Conv）**：仅用洞外可见像素跑 Telea（内置零泄漏断言，610 洞预计算仅 0.67s），同骨干 U-Net（483,619 参数）零初始化最后一层只学残差 `delta=tanh(output)`，第 0 轮起点精确对齐 Telea 17.9882；从零训至多 100 轮（lr 2e-4 + cosine 至 2e-5，耐心 15）；单元 6 附 5 列残差幅值热力图；结果包 `unet256_telea_residual_result.zip`
- 运行顺序建议：11（现在）→ 13 / 10 重跑 / 14（三者互不依赖，可并行）→ 12（时间有余再跑）


---

## 2026-12-08  组合组（M1 边缘 + M2 Mask-Aware Attention）结果 ✅

- `11_unet256_edge_attention.ipynb`（Mask-Aware 版，lr 5e-5 / 耐心 15 / EDGE_WEIGHT 5.0）在 T4 上跑满 100 轮
- 起点 MAE 26.46（随机初始化 gate 扰动），第 6 轮即追平基础 19.70，第 64 轮反超单独 M1（18.65 vs 18.69）
- **best_epoch=100，验证综合 MAE 18.28**（32px **16.68** / 64px **19.87**；MSE **783.84 / 1014.53**），为当前纯神经网络最佳
- 对比 M1 单独（18.33）：三座城市、32px 与 64px 的 MAE 全部小幅占优（总体 -0.056）；对比 Telea（17.99）仅差 0.29，其中上海 32px（17.95 vs 18.12）和 64px（19.99 vs 20.68）均优于 Telea，且三城全尺寸 MSE 均低于 Telea
- 曲线分析：09 与 11 在 ep.100 均仍处于稳定下降期且无过拟合（train_mae ~18.6 vs val ~18.3），待 13 / 10 / 14 全部跑完 100 轮后，再统一评估是否将四组消融同步续训至 200 轮
- 结果包：`unet256_edge_attention_result/`


---

## 2026-12-08  13 号同等训练量基线对照结果（重要方法论发现！）

- `13_unet256_baseline_continue.ipynb`（普通 4 通道 U-Net，ep.100→200，lr 5e-5 / 耐心 15 / rng=42）跑满 100 轮
- **best_epoch=100（总 200 轮），验证综合 MAE 18.2843**（32px **16.71** / 64px **19.86**；MSE **777.41 / 1006.27**）
- **核心发现（及时排除了重大混淆因素）**：
  - 此前 09（18.33）与 11（18.28）相较 ep.100 起点（19.69）看似有 ~1.40 的大幅提升，实际上绝大部分来自**额外 100 轮训练 + 学习率降为 5e-5**
  - 同等 200 轮预算下横向对比：`13 纯基线` **18.2843**（MSE 777/1006）vs `09 +边缘` **18.3339**（+0.05，Sobel 梯度损失与纯 L1 指标权衡）vs `11 +边缘+Mask-Aware Attention` **18.2774**（-0.0069，从 26.46 追回且 32px 16.68 / 上海均略优）
  - 侧面印证：11 比 09 强 0.056，说明不含 Sobel 权衡的 **新版 10 号（纯 Mask-Aware Attention）** 有望超过 13 号；同时 **14 号（Telea 残差精修）** 成为打破 ~18.2 纯网络小样本瓶颈的关键实验
- 结果包：`unet256_baseline_continue_result 200/`


---

## 2026-12-08  新 10 号（Mask-Aware Attention M2）结果：4 组纯网络消融全部完成 ✅

- `10_unet256_attention.ipynb`（Mask-Aware 版，lr 5e-5 / 耐心 15 / seed 42）在 T4 上跑满 100 轮
- 起点 MAE 26.21（随机 gate 扰动），**best_epoch=100，验证综合 MAE 18.2564**（32px **16.66** / 64px **19.85**；MSE **776.64 / 1005.72**）
- **4 组正式纯网络消融（同等 200 轮预算）全部集齐，2×2 效应非常清晰**：
  - `13 基础 U-Net`：18.2843（MSE 777.41 / 1006.27）
  - `09 +边缘 M1`：18.3339（MSE 787.03 / 1015.95）→ +0.050（Sobel 梯度权衡）
  - `10 +Mask-Aware M2`：**18.2564**（MSE **776.64 / 1005.72**）→ **-0.028**（四项指标全部第一，6/6 分城×尺寸 MAE 全部胜过 13 号）
  - `11 +M1+M2`：18.2774（MSE 783.84 / 1014.53）→ 相对 09 改善 **-0.056**（说明 M2 无论是否叠加 M1 均带来一致正向收益）
- 结果包：`unet256_attention_result new10/`；下一步优先跑 **14 号（Telea 残差精修）**


---

## 2026-12-08  14 号（Telea 残差精修）突破性结果 🎉🎉

- `14_unet256_telea_residual.ipynb`（4 通道 `[Telea RGB, mask]`，零初始化残差输出，同骨干 483,619 参数，从零训 100 轮，lr 2e-4 cosine 至 2e-5）
- 起点校验精确对齐 Telea：**17.9881**（vs 17.9882）；第 1 轮即降到 17.87，**best_epoch=94，验证综合 MAE 15.2769**
- 32px MAE **13.55**（Telea 16.16，-2.61；MSE **654.39** vs 923.32）；64px MAE **17.00**（Telea 19.81，-2.81；MSE **912.05** vs 1220.62）
- **较 Telea 17.99 暴降 2.71（-15.1%）**，**较最佳纯网络新 10 号 18.26 暴降 2.98**；三城 × 两档全部 6 项 MAE 与 MSE 均大幅反超 Telea（上海 32px 14.53 vs 18.12、64px 17.22 vs 20.68；香港 32px 11.84 vs 14.13）
- 视觉 `examples.png` 中的 `|Residual|` 热力图极佳：平坦天空处残差几乎纯黑为 0，强残差高度聚焦在 Telea 产生的 X 形涂抹伪影与建筑/天空轮廓边界（如上海屋顶、曼哈顿楼间天空、香港 IFC 立面）
- 结果包：`unet256_telea_residual_result 14/`；下一步可推进 **15 号复合创新（Telea 残差 + Mask-Aware Attention + 洞外 Canny 边缘）** 与 **16 号 Local GAN 感知微调对照**


---

## 2026-12-08  15 号复合创新 + 16 号 Local GAN 感知微调笔记本就绪

- **新增 `colab/15_unet256_telea_res_fusion.ipynb`（复合创新融合）**：
  - 结构：5 通道输入（Telea RGB + mask + 洞外 Canny 边缘）+ 3 处 Mask-Aware Attention Gate + 零初始化残差输出（总参数 492,054，gate 8,291 占 1.68%）
  - 损失：纯洞内 L1（不加会拖累 MAE 的重 Sobel 权重）；训练预算与 14 号严格对齐（从零 100 轮，lr 2e-4 cosine 至 2e-5，耐心 15），只需上传 `unet_train_val.zip`
  - 本地验证通过：双重零泄漏断言（Telea + Canny）通过、610 洞预计算仅 0.63s、第 0 轮零初始化精确对齐 Telea、15 步本地过拟合 `9.51 → 7.25` 且 `Wm` 与第 5 通道梯度正常
- **新增 `colab/16_unet256_telea_res_gan.ipynb`（Local Patch GAN 感知微调对照）**：
  - 自动识别 15 号（5 通道）或 14 号（4 通道）的起点 `best.pt`，复用 06 号局部判别器并加 Spectral Norm（42,673 参数），固定微调 30 轮（`G_LR=5e-5` / `D_LR=1e-4` / `ADV_WEIGHT=0.01`，T4 约 30–40 分钟）
  - 双指标 + 双权重保存：每轮跟踪 MAE/MSE 与 `sharpness_ratio`，同时保存 `best_mae.pt` 与第 30 轮 `final_gan.pt`，输出全局 5 列图 `examples.png` 与 64px 局部放大图 `examples_zoom.png`
  - 本地已用真实 14 号 `best.pt` 及 15 号 5 通道结构完成完整 G/D 对抗步冒烟验证
- **下一步**：先跑 15 号（对比 14 号 15.28）→ 再选 14/15 中更强的 `best.pt` 跑 16 号（感知锐度对照）→ 视结果再逐步尝试备选池中的「方向性多先验融合（Telea+竖向+横向）」、「FFC 频域瓶颈」、「轴向条状卷积」或「TTA 推理集成」


---

## 2026-12-08  15 号复合创新（Telea 残差 + Mask-Aware + Edge）结果

- `15_unet256_telea_res_fusion.ipynb`（从零训 100 轮，与 14 号同预算）完成，**best_epoch=95，验证综合 MAE 15.2963**（32px 13.55 / 64px 17.04；MSE **648.32 / 913.22**；`sharpness_ratio=0.392`）
- 对比 14 号（15.2769，MSE 654.39 / 912.05）：综合 MAE 基本持平（+0.019），32px MSE 反降 6.1（上海 32px MAE 14.39 vs 14.53、MSE 734.2 vs 759.2 改善明显）
- 关键诊断：① 纯 L1 下的洞内梯度清晰度比仅 0.392（仅真图 39%），凸显 16 号 Local GAN 感知微调的价值；② 14 与 15 同卡在 ~15.28–15.30，说明瓶颈在于**单一各向同性 Telea 先验 + 3 层小感受野骨干**，下一步值得直接验证「方向性多先验融合（Telea + 竖向 + 横向）」与「FFC 频域瓶颈」
- 结果包：`unet256_telea_res_fusion_result15/`


---

## 2026-12-08  17 号（方向性多先验自适应融合 + FFC 频域瓶颈）就绪

- 本地 610 验证洞先验基准实测：Telea 17.99 / 竖向延续 `vert` 18.52（32px **15.17** 直接胜 Telea 1.00！）/ 横向延续 `horiz` 21.07 / 三者简单均权 **17.13** / 每洞三选一上限 **14.63** / 逐像素三选一上限 **8.76**
- **新增 `colab/17_unet256_multiprior_ffc.ipynb`**：10 通道输入（`P_telea`, `P_vert`, `P_horiz`, `mask`）+ 3 处 Mask-Aware Attention + 32×32 瓶颈 `FFCResBlock`（LaMa 思路）+ 零初始化像素级 Softmax 门控与残差输出（总参数 616,729：FFC 123,904 / Attn 8,291），从零训 100 轮（lr 2e-4 cosine 至 2e-5，耐心 15），单元 6 附 RGB 权重可解释图（R=竖向/G=横向/B=Telea）与水平翻转 TTA 评测
- 本地验证通过：三重零泄漏断言 PASS、610 洞三先验预计算仅 0.54s、第 0 轮起点精确 17.1339、15 步本地测试 `9.47 → 6.48`（较 14/15 下降更猛）且 FFC/gate/res/Wm 梯度均正常


---

## 2026-12-08  16 号（Local Patch GAN 微调对照）结果 ✅

- 从 14 号 `best.pt`（MAE 15.2769，`sharpness_ratio=0.388`）出发，加 Spectral Norm Local Patch GAN 微调 30 轮，全程极稳（`disc_loss` 0.693 → 0.659）
- **ep.23（`best_mae.pt`）刷新当前全场最低**：综合 MAE **15.2095**（32px **13.46** / 64px **16.96**，64px 首次跌破 17！MSE **642.67 / 909.75**），同时清晰度比从 `0.388` 提至 **`0.399`**
- **ep.30（`final_gan.pt`）**：综合 MAE **15.2570**（仍优于 14 号起点），清晰度比进一步提至 **`0.404`**（+4.3%），MSE 略抬至 654.28 / 927.21，清晰体现温和的感知–失真权衡
- **视觉诊断（`examples_zoom.png`）**：64px 局部放大图里，单 Telea 先验产生的 45° X 形交叉涂抹折痕在洞中心仍有残留（如香港 IFC 竖向塔身被左右灰影拦腰涂抹），正中 **17 号（方向性多先验融合 + FFC 频域瓶颈）** 要解决的核心靶心
- 结果包：`unet256_telea_res_gan_result 16/`


---

## 2026-12-08  17 号（方向性多先验融合 + FFC 频域瓶颈）断层式突破 🎉🎉🎉

- `17_unet256_multiprior_ffc.ipynb`（10 通道三先验 + Mask-Aware Attention + 32×32 FFC + 门控残差，616,729 参数，同预算 100 轮）跑完
- **best_epoch=100，验证综合 MAE 14.3757**（水平翻转 TTA **14.3489**）
  - 32px MAE **12.38**（TTA 12.35；MSE **602.94** vs Telea 923.32，-35%）；香港 32px 降至 **10.87**，上海 32px **13.00**（比 Telea 18.12 狂降 5.12！）
  - 64px MAE **16.38**（TTA 16.35；MSE **905.37**）；上海 64px **16.05**（-4.63 vs Telea），曼哈顿 64px **16.68**（-3.70 vs Telea）
- **较 Telea（17.99）暴降 3.61（-20.1%）**，**较 14 号（15.28）再暴降 0.90**，**较基础 U-Net ep.200（18.28）暴降 3.91（-21.4%）**
- **洞内清晰度比直接从 0.388 跃升至 0.595（+53.5%，远超 16 号 GAN 的 0.404！）**
- **视觉与可解释性极佳（`examples.png`）**：彻底消除 Telea 的 X 形交叉伪影，上海屋顶蓝天、曼哈顿楼间空隙与香港 IFC 竖向塔身清晰自然；RGB 权重图显示网络无监督学会天空/水岸选横向（亮绿）、摩天大楼立面选竖向（亮红），最终洞内平均权重：Telea 20.6% / 竖向 36.3% / 横向 43.1%
- 结果包：`unet256_multiprior_ffc_result 17/`


---

## 2026-12-08  18 号拆解对照 + 19 号冲刺 13.x 笔记本 + 论文规划文档就绪

- 前序 15 / 16 / 17 结果与文档已 commit（`689a707`）
- **新增 `colab/18_unet256_multiprior_noffc.ipynb`（方向一 vs 方向二精确拆解）**：与 17 号逐行一致仅移除 `FFCResBlock`（492,825 参数，同预算 100 轮），本地验证编译与零初始化通过
- **新增 `colab/19_unet256_multiprior7_axial_ffc.ipynb`（方向三冲刺 13.x）**：
  - 本地 610 验证洞先验理论上界实测：3 先验 `8.76`（64px 9.95）→ 5 先验 `6.21`（64px 7.23）→ **7 先验（Telea/Vert/Horiz + 单侧直推 Top/Bot/Left/Right）`5.14`（64px 6.03！）**
  - 结构：24 通道输入（7 先验 + mask + 洞内相对坐标 `rel_y/rel_x`）+ 4 层下采样 16×16 瓶颈（`AxialStripContext` 含 `3×3` / `dilation=2` / `7×1` / `1×7` + `FFCResBlock`）+ 4 级 Mask-Aware Attention + 偏置初始化 7 路门控 + 独立 3×3 残差精修头（总参数 1,896,750；120 轮 cosine 退火，耐心 20，附精确翻转图 TTA）
  - 本地验证通过：七重零泄漏断言 PASS、第 0 轮起点精确 17.4933、同 2 洞 15 步本地测试 `9.91 → 5.47`（较 17 号的 `9.47 → 6.48` 下降更快）、全五路梯度正常
- **新增 `PAPER_PLAN.md`**：详列课程结束后冲击 IEEE ICIP / ICME / WACV / 顶会 Workshop 的定位、7 大核心差距诊断、不规则掩码通用化升级方案、公开数据集与强基线（LaMa / MI-GAN / AOT-GAN）实验表、定量可解释性方案、论文提纲与半年时间线


---

## 2026-12-08  18 号（无 FFC 拆解对照）结果：方向一 vs 方向二贡献精准拆清 ✅

- `18_unet256_multiprior_noffc.ipynb`（492,825 参数，17 号去掉 `FFCResBlock`，同预算 100 轮）跑完
- **best_epoch=98，验证综合 MAE 14.4693**（TTA **14.4488**）：32px **12.60**（MSE 614.17）/ 64px **16.34**（MSE **894.38**，当前全场 64px 新低！），锐度比 **0.573**（权重 T/V/H = 21.2% / 31.9% / 46.9%）
- **清晰拆解 14 → 18 → 17 的独立贡献**：
  - `14（单 Telea，15.2769）→ 18（+三先验门控，14.4693）`：**-0.8076 MAE**（占总提升 **89.6%**，参数几乎不变，锐度比 0.388 → 0.573；香港 64px 降至 16.06 优于 14 与 17）
  - `18（无 FFC，14.4693）→ 17（+FFC，14.3757）`：**-0.0936 MAE**（32px 12.60 → 12.38 降 0.22，上海/曼哈顿 32px 与 64px 全部明显更优，锐度比 0.573 → 0.595）
- 结果包：`unet256_multiprior_noffc_result 18/`；等待 19 号（7 先验 + 16×16 轴向 + FFC）收官冲刺 13.x


---

## 2026-12-08  19 号（7 先验 + 16×16 轴向条状 + FFC）收官之战：64px 首次破 16，全场绝对最佳 🏆

- `19_unet256_multiprior7_axial_ffc.ipynb`（1,896,750 参数，120 轮 cosine 退火）跑完，**best_epoch=119**
- **验证综合 MAE 14.0858**（精确翻转 TTA **14.0599**）——**较 Telea（17.99）暴降 3.90（-21.7%），较基础 U-Net ep.200（18.28）暴降 4.20（-23.0%）！**
- **32px MAE 12.28**（TTA 12.25，MSE 614.01）；**64px MAE 15.89**（TTA **15.87**，**历史首次跌破 16！MSE 880.01 新低**），锐度比 **0.568**
- **三城 × 两档全部 6 项 MAE 全面包揽第一**，尤其彻底攻克 17 号唯一短板（香港 64px：16.39 → **15.57**，直降 0.82；MSE 846.1 → **783.2**）；上海 64px **15.76**（-4.92 vs Telea），曼哈顿 64px **16.33**（-4.05 vs Telea）
- 结果包：`unet256_multiprior7_axial_ffc_result 19/`；**验证集训练调参阶段正式收官，准备冻结模型进入本地分析出图与一次性 620 洞测试集评估**
