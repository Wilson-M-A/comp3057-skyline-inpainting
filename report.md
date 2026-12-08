# Report 写作备忘

> 本文件记录 Report 各节要写什么、关键数字从哪里来、需要注意的表述。
> 写 Report 时对照此文件逐节填充，完成一节打一个勾。
> 格式要求：3–6 页 PDF，Times New Roman 12 号，单倍行距，两端对齐。

---

## 1. Introduction（引言）

- 一句话说明研究问题：在三座城市（香港、上海、曼哈顿）的天际线照片中挖去方形区域，用神经网络恢复被遮挡的图像内容
- 说明任务难点：方洞截断建筑轮廓与天空交界，普通局部卷积缺少显式结构引导，且跳跃连接易把洞内零值污染传入解码器
- 点出本文贡献：在传统 Telea 插值与基础 U-Net 之上，设计 **2 个创新模块**（洞外边缘引导 + Sobel 辅助损失、掩码感知 Mask-Aware Attention Gate 跳跃门控），完成 4 组纯神经网络消融（含同等训练量基线对照），并进一步提出原创的 **Telea 残差精修（Hybrid Telea + Residual U-Net）** 混合扩展探索（另备 Partial Convolution 机制对照）

---

## 2. Data（数据）

### 2.1 数据来源与划分
- 三座城市：香港、上海、曼哈顿
- 来源：Unsplash、Wikimedia Commons、Flickr（经 Openverse）、Pexels（报告与 README 需列明下载日期）
- 总计 512 张：train 389 / val 61 / test 62（统一按 `splits_v2/manifest.csv` 读取）
- 按原图和拍摄组划分，同一拍摄序列整组分配，防止同场景跨集合泄漏

| 城市 | 训练 | 验证 | 测试 |
|------|------|------|------|
| 香港 | 99 | 21 | 21 |
| 上海 | 92 | 9 | 10 |
| 曼哈顿 | 198 | 31 | 31 |
| 合计 | 389 | 61 | 62 |

### 2.2 数据质量整理（可写进 Data 节）
- **动机**：原始训练集（290 张）存在前景杂物、极端光照，且城市样本严重不平衡（上海仅 46 张）
- **操作**：移除低质量图片，对训练集和验证集做针对性裁切（去除非天际线区域）；扩充上海（46→92）和曼哈顿（146→198）训练图
- **结果**：训练集从 290 张增至 **389 张**；重建 `splits_v2/manifest.csv`、`splits_v2/fixed_masks.csv` 与 Colab 输入包（`colab/unet_train_val.zip`，SHA-256 `d08f14761b7433819891efdb5a98e65b987a906dc87851c965b163ddfb81975a`）；新验证集 Telea 综合 MAE 为 **17.99**
- **注意表述**：裁切和扩充决策仅基于训练集和验证集观察，**全程未接触测试集**
- **诚实说明**：验证集图片内容（47 张）同步做了裁切，新旧验证基准不可直接比较，旧数据结果仅作背景说明，两套数字分开报告

### 2.3 评分方式
- 训练图：短边缩到 256，每轮沿长边随机取 256×256 裁片，随机水平翻转，随机挖 32×32 或 64×64 像素方洞
- 验证和测试：固定中心裁片，每张照片每种尺寸 5 个固定位置（坐标见 `splits_v2/fixed_masks.csv`）
- 验证 61×10＝**610 洞**，测试 62×10＝**620 洞**
- 指标：洞内像素 MAE 与 MSE（0–255 尺度，严格校验洞外像素零改动）；先算各城均值，再三城等权平均，最后 32px 与 64px 两档等权平均得到综合 MAE

---

## 3. Method（方法）

### 3.1 Baseline：Telea 插值
- OpenCV `cv2.inpaint`（`INPAINT_TELEA`，基于 Fast Marching Method 的传统扩散插值）
- 验证集新基准：32px MAE **16.16**（MSE 923.32）/ 64px MAE **19.81**（MSE 1220.62）/ 综合 MAE **17.99**
- 数据来源：`results/telea/validation_summary.csv`

### 3.2 基础 U-Net
- 输入 4 通道（遮挡 RGB，洞内清零 + 二值掩码），输出 3 通道 RGB（sigmoid 归一化至 [0, 1]）
- 编码器 3 层（16 / 32 / 64 通道），瓶颈层 128，解码器对称，采用 Conv3×3 + GroupNorm(4) + ReLU
- 损失：仅在洞内像素计算逐图归一化的 L1；Adam `lr=1e-4`，`batch_size=8`，`seed=42`
- 训练过程：新数据从第 0 轮训起（`02_unet_baseline.ipynb` 0→30 轮，验证综合 MAE 21.93；`08_unet256_resume_to100.ipynb` RNG 重放接训至 100 轮，耐心值 8）
- 正式基线起点（`unet_baseline_resume_result 100/`）：best_epoch=100，32px MAE **18.30**（MSE 853.96）/ 64px MAE **21.08**（MSE 1060.65）/ 综合 MAE **19.69**
- **同等训练量基线对照**（`colab/13_unet256_baseline_continue.ipynb`，结果在 `unet256_baseline_continue_result 200/`）：因模块一、模块二和组合版均从 ep.100 权重出发再训至多 100 轮，为排除「多训练 100 轮 + lr 降为 5e-5」的混淆因素，另设普通 4 通道 U-Net 按完全相同设置续训 100 轮（总 200 轮）。结果 best_epoch=100（总 200 轮），32px MAE **16.71**（MSE 777.41）/ 64px MAE **19.86**（MSE 1006.27）/ 综合 MAE **18.28**（18.2843）——证实单纯续训 + 降 lr 即可带来 1.40 的大幅下降，凸显同等预算对照的必要性
- 背景说明（不参与正式消融）：旧 290 张数据第 93 轮基础 U-Net 综合 MAE 为 19.1562（对应旧 Telea 15.6594）；另在旧数据上做过局部 GAN A/B 对照，第 68 轮 MAE 仅差 0.0034，对像素重建精度无显著收益，故不纳入正式消融

### 3.3 模块一：洞外边缘引导 + Sobel 辅助损失（Edge-Guided U-Net）
- **问题**：方洞截断建筑轮廓，纯像素 L1 易产生平滑模糊，网络缺少显式边缘方向与梯度约束
- **输入设计**：先挖洞、再对遮挡图可见区域计算灰度 Canny 边缘（阈值 50 / 150）；将二值掩码向外膨胀 4 像素（`BORDER=4`）并将该区域边缘清零，防止方洞边界本身泄漏为虚假边缘；边缘图作为第 5 输入通道送入 U-Net
- **辅助损失**：总损失 = 洞内像素 L1 + `EDGE_WEIGHT` × 洞内预测图与原图灰度 Sobel 梯度幅值的 L1 差（幅值计算加 `1e-6` 防止 `sqrt(0)` 处反向梯度无穷大导致 NaN）
- **集成与训练**（`colab/09_unet256_edge.ipynb`）：从基础 U-Net 第 100 轮权重出发，仅将 `enc1` 首层卷积核扩至 5 通道且第 5 通道零初始化（保证起点与基础模型一致，约 19.69）；最终超参 `EDGE_WEIGHT=5.0`、`lr=5e-5`、`patience=15`、`max_epoch=100`
- **关键调试与对照发现（可写进方法/消融分析）**：初期 `EDGE_WEIGHT=0.1` 时 Sobel 损失量级（~0.0008）远小于 L1（~0.076），14 轮早停仅达 19.46；调大权重至 5.0 并降低学习率至 5e-5 后验证综合 MAE 降至 **18.33**（较 ep.100 起点 19.69 降 1.36）。但经 13 号同等 200 轮预算对照（18.28）检验后发现，大部分 MAE 下降来自额外 100 轮低学习率训练，纯像素 MAE 上 M1 反略逊于纯 L1 基线 0.05（原因在于 Sobel 梯度项强制锐化边缘，与纯 L1 指标存在权衡，后续需结合视觉清晰度与屋顶交界区域分项分析）
- **参考文献**：EdgeConnect（Nazeri et al., ICCV Workshop 2019）

### 3.4 模块二：Mask-Aware Attention U-Net（掩码感知跳跃门控）与组合模型
- **问题**：普通 U-Net 的跳跃连接（Skip Connection）将编码器浅层特征直接拼接到解码器，洞内零值造成的失真特征容易污染重建；而原版 Attention U-Net（Oktay et al., 2018）面向医学图像分割，其门控单元无法显式感知空洞位置
- **结构设计**（`colab/10_unet256_attention.ipynb`）：保持 4 通道输入，在 3 个跳跃连接处加入**掩码感知 Attention Gate**（`att3(64,128,32)`、`att2(32,64,16)`、`att1(16,32,8)`）；在经典 `Wx(x) + Wg(g)` 基础上新增掩码分支 `Wm(m)`（将空洞掩码按 `area` 模式缩放到当前分辨率，保留洞边界占比），经 BN + ReLU + 1×1 卷积 + sigmoid 输出 [0, 1] 空间注意力图对跳跃特征加权，显式抑制洞区受损激活并强化可见结构上下文（3 个 gate 共增加 8,291 参数、占比 1.69%，其中 `Wm` 仅 56 参数）
- **集成与训练**：从基础 U-Net 第 100 轮权重出发（编码器与解码器 64/64 参数块完整复制，Mask-Aware Attention Gate 以 `seed=42` 随机初始化）；沿用洞内 L1 损失，超参与 M1 / 组合组 / 13 号基线对照完全统一：`lr=5e-5`、`patience=15`、`max_epoch=100`
- **组合模型（M1 + M2）**（`colab/11_unet256_edge_attention.ipynb`）：同时启用 5 通道 Canny 边缘输入 + Sobel 辅助损失（`EDGE_WEIGHT=5.0`）与 3 处 Mask-Aware Attention Gate（与 10 号逐行一致），从基础模型第 100 轮权重出发（第 5 通道零初始化 + Mask-Aware Attention Gate 随机初始化），超参与 M1 保持一致（`lr=5e-5`、`patience=15`、`max_epoch=100`）
- **参考文献**：改编自 Attention U-Net（Oktay et al., MIDL 2018）

### 3.5 附加扩展探索：Telea 残差精修 U-Net（原创混合架构，不进 4 组纯网络消融，报告单列）
- **动机**：小样本条件下，Telea 在平坦天空与 32px 小洞误差极低，但易模糊建筑结构（MSE 偏高）；而神经网络能大幅降低大误差（MSE 全面优于 Telea），但在平滑区易有色差。因此提出粗到细混合思路——传统方法负责平滑背景初始化，网络只学残差修正建筑结构
- **实现与零泄漏设计**（`colab/14_unet256_telea_residual.ipynb`）：先将洞内清零，仅用洞外可见像素跑 `cv2.inpaint(..., r=3, INPAINT_TELEA)`（代码内置洞内随机噪声替换断言确认零泄漏），输入 `[telea_rgb, mask]` 到与基础模型同参数量的 U-Net（483,619 参数）；最后一层 1×1 卷积**零初始化**，输出残差 `delta = tanh(output)`，预测为 `telea_rgb + delta`（推理/评估时截断至 `[0, 1]`），第 0 轮起点即精确对齐 Telea 17.99；从零训练至多 100 轮（`lr=2e-4` + CosineAnnealingLR 退火至 `2e-5`，`patience=15`）
- **复合创新融合（15 号）**（`colab/15_unet256_telea_res_fusion.ipynb`）：在 14 号 Telea 残差骨干之上，同时融合 **Mask-Aware Attention Gate（3 处跳跃连接）** 与 **洞外 Canny 边缘第 5 通道**（共 492,054 参数，gate 占 1.68%；双重零泄漏自检；纯洞内 L1 损失避免重 Sobel 权衡），与 14 号严格同预算从零训 100 轮（`lr=2e-4` + cosine 至 `2e-5`）
- **进阶创新：方向性多先验自适应融合 + FFC 频域瓶颈（17 号）**（`colab/17_unet256_multiprior_ffc.ipynb`）：针对天际线强竖直（高楼）与水平（天空/水面）各向异性，仅用洞外像素同时构造三份零泄漏先验——Telea、`P_vert`（竖向线性延续，32px 单独 15.17 胜 Telea 16.16）、`P_horiz`（横向线性延续）；三者均权起点即 17.13（逐像素三选一理论上界 8.76）。网络在 32×32 瓶颈加入轻量 Fast Fourier Convolution（借鉴 LaMa, Suvorov et al., WACV 2022）获取全图频域感受野，3 处跳跃连接沿用 Mask-Aware Attention，输出像素级 Softmax 门控权重 + 零初始化残差（总参数 616,729），并附 RGB 权重可解释图与水平翻转 TTA 评测
- **18 号拆解消融（无 FFC 对照）**（`colab/18_unet256_multiprior_noffc.ipynb`）：与 17 号逐行一致仅移除 `FFCResBlock`（492,825 参数），用于精准分离方向性三先验门控与 FFC 频域瓶颈各自的独立贡献
- **19 号方向三冲刺版（7 路边界先验 + 16×16 轴向条状 + FFC）**（`colab/19_unet256_multiprior7_axial_ffc.ipynb`）：在 3 先验外补充 4 路单侧边界直推先验（`Top/Bot/Left/Right`，64px 逐像素理论上界由 9.95 降至 6.03）与洞内相对坐标 `(rel_y, rel_x)`，升级为 4 层下采样 16×16 瓶颈（`AxialStripContext` 含 3×3 / dilation=2 / 竖向 7×1 / 横向 1×7 + `FFCResBlock`）+ 4 级 Mask-Aware Attention + 解耦残差精修头（1,896,750 参数，120 轮 cosine 退火），专攻 64px 锐利屋顶与建筑轮廓
- **感知微调对照（16 号）**（`colab/16_unet256_telea_res_gan.ipynb`）：从 15 号（或 14 号，自动识别通道）最佳权重出发，加谱归一化 `LocalDiscriminator`（42,673 参数）微调 30 轮（`G_LR=5e-5` / `D_LR=1e-4` / `ADV_WEIGHT=0.01`），同步记录 `sharpness_ratio` 与 `examples_zoom.png`，分析「感知清晰度 vs 像素失真」权衡

### 3.6 可选附加对照：Partial Convolution U-Net（不进 4 组消融，视时间选做）
- **动机**：区别于在跳跃连接加门控的软抑制方式，Partial Convolution 在每一层卷积计算中直接屏蔽无效像素并按有效像素比例重归一化，同时逐层更新传播掩码使空洞收缩，从底层消除洞内零值污染
- **实现与训练**（`colab/12_unet256_partial_conv.ipynb`）：编码器与解码器卷积替换为简化版 PartialConv；因卷积语义改变无法复用基础权重，从第 0 轮训练（先做 8 图 300 步过拟合自检；正式训练至多 100 轮以与基础 U-Net 从零训练的总轮数对齐，`lr=1e-3` + CosineAnnealingLR 退火至 `1e-4`，`patience=15`）
- **参考文献**：Partial Convolutions（Liu et al., ECCV 2018）

---

## 4. Experiments（实验与结果）

### 4.1 验证集消融结果表（610 个固定洞，三城等权）

| 模型 | Best Epoch | 32px MAE | 64px MAE | 综合 MAE | 32px / 64px MSE | 数据来源 |
|------|-----------|----------|----------|----------|-----------------|----------|
| Telea（传统对照） | — | 16.16 | 19.81 | 17.99 | 923.32 / 1220.62 | `results/telea/validation_summary.csv` |
| 基础 U-Net（ep.100 共同起点） | 100 | 18.30 | 21.08 | 19.69 | 853.96 / 1060.65 | `unet_baseline_resume_result 100/comparison.csv` |
| 基础 U-Net（+100 轮同等预算对照） | 100 (总200) | 16.71 | 19.86 | 18.28 | 777.41 / 1006.27 | `unet256_baseline_continue_result 200/comparison.csv` |
| U-Net + 边缘 M1 | 100 | 16.74 | 19.93 | 18.33 | 787.03 / 1015.95 | `unet256_edge_result/comparison.csv` |
| U-Net + Mask-Aware Attention M2 | 100 | **16.66** | **19.85** | **18.26** | **776.64 / 1005.72** | `unet256_attention_result new10/comparison.csv` |
| U-Net + M1 + M2 | 100 | 16.68 | 19.87 | 18.28 | 783.84 / 1014.53 | `unet256_edge_attention_result/comparison.csv` |
| *Telea 残差精修 U-Net（混合扩展，14 号）* | 94 | **13.55** | **17.00** | **15.28** | **654.39 / 912.05** | `unet256_telea_residual_result 14/comparison.csv` |
| *Telea 残差 + Mask-Aware + Edge（15 号）* | 95 | 13.55 | 17.04 | 15.30 | **648.32** / 913.22 | `unet256_telea_res_fusion_result15/comparison.csv` |
| *方向性三先验（无 FFC 拆解，18 号，单次 / TTA）* | 98 | 12.60 / 12.57 | **16.34** / **16.32** | 14.47 / 14.45 | 614.17 / **894.38**（锐度比 0.573） | `unet256_multiprior_noffc_result 18/comparison.csv` |
| *方向性多先验融合 + FFC（17 号，单次 / TTA）* | 100 | **12.38** / **12.35** | **16.38** / **16.35** | **14.38** / **14.35** | **602.94 / 905.37**（锐度比 **0.595**） | `unet256_multiprior_ffc_result 17/comparison.csv` |
| *7 先验 + 16×16 轴向条状 + FFC（19 号，单次 / TTA）* | 119 | **12.28** / **12.25** | **15.89** / **15.87** | **14.09** / **14.06** | 614.01 / **880.01**（锐度比 0.568） | `unet256_multiprior7_axial_ffc_result 19/comparison.csv` |
| *Telea 残差 + Local GAN 微调（16 号，ep.23 best / ep.30 final）* | 23 / 30 | **13.46** / 13.47 | **16.96** / 17.04 | **15.21** / 15.26 | **642.67 / 909.75**（ep.30: 654.28 / 927.21） | `unet256_telea_res_gan_result 16/comparison.csv` |
| *Partial Conv U-Net（可选对照）* | 待填 | 待填 | 待填 | 待填 | 待填 | `unet256_partial_result/comparison.csv` |

> 以上均为验证集三城等权结果。测试集（620 个固定洞）另列最终评分表，在所有模型定稿后一次性评出填入。

### 4.2 各城与分区域分析

**已测验证集各城 MAE / MSE（来源：各结果包 `by_city.csv`）**：

| 洞尺寸 | 城市 | Telea MAE (MSE) | 基础 ep.200 MAE (MSE) | +Mask-Aware M2 (10号) | *Telea 残差 (14号)* | *三先验无FFC (18号)* | *三先验+FFC (17号)* | *7先验+轴向+FFC (19号)* |
|--------|------|-----------------|-----------------------|-----------------------|---------------------|----------------------|---------------------|-------------------------|
| 32px | 香港 | 14.13 (684.88) | 14.46 (566.13) | 14.43 (564.10) | 11.84 (478.36) | 11.04 (452.26) | 10.87 (**444.14**) | **10.82** (459.25) |
| 32px | 上海 | 18.12 (1180.36) | 18.00 (892.00) | 17.96 (895.09) | 14.53 (759.15) | 13.29 (687.98) | 13.00 (**669.72**) | **12.89** (689.49) |
| 32px | 曼哈顿 | 16.23 (904.73) | 17.67 (874.10) | 17.60 (870.72) | 14.28 (725.67) | 13.45 (702.26) | 13.26 (694.96) | **13.14** (**693.28**) |
| 64px | 香港 | 18.39 (1018.16) | 18.74 (884.27) | 18.74 (885.94) | 16.15 (792.94) | 16.06 (799.55) | 16.39 (846.07) | **15.57** (**783.20**) |
| 64px | 上海 | 20.68 (1341.78) | 20.02 (1025.71) | 20.01 (1021.64) | 17.22 (956.23) | 16.14 (924.34) | 16.05 (920.85) | **15.76** (**908.88**) |
| 64px | 曼哈顿 | 20.38 (1301.90) | 20.80 (1108.82) | 20.80 (1109.58) | 17.64 (986.99) | 16.83 (959.24) | 16.68 (949.20) | **16.33** (**947.94**) |

- **核心发现**：
  - 纯网络 4 组消融中，Mask-Aware Attention（M2）是唯一全指标胜过同等预算基线（13 号）的模块，且在叠加 M1 时显著改善（95% CI `[-0.096, -0.019]`，99.9% 显著）；
  - **14 号 Telea 残差精修**首次突破 Telea（17.99 → **15.28**，-15.1%），16 号谱归一化 Local GAN 微调在保持低 MAE（**15.21**）的同时温和提升清晰度比（0.388 → 0.404）；
  - **18 → 17 号方向性三先验与 FFC 拆解**：18 号（仅三先验无 FFC，493K 参数）将 MAE 从 15.28 直降至 **14.47（-0.81，100% 显著，占总提升 90%）**；17 号叠加密集 FFC 后再降至 **14.38（-0.094；32px 净降 -0.22 100% 显著）**，清晰度比跃升至 **0.595**，61/61 全胜 Telea；
  - **19 号（7 先验 + 16×16 轴向条状 + FFC，1.90M 参数）刷新全场绝对最佳**：综合 MAE 直降至 **14.09**（精确水平翻转 TTA **14.06**，较 Telea 17.99 暴降 **3.90 / -21.7%**，较基础 U-Net ep.200 降 **4.20 / -23.0%**），**64px 首次跌破 16（15.89，TTA 15.87；MSE 880.01）**，三城 × 两档全部 6 项 MAE 全面第一（尤其彻底补齐香港 64px 短板：16.39 → **15.57**，直降 0.82！）
- **解读限制**：上海验证集仅 9 张（45 洞/尺寸）、测试集仅 10 张，单图方差较大，结论需谨慎解读
- **分区域分析**：如报告屋顶/天空交界、楼体、纯天空的分区域 MAE，需先核对旧区域标签 `results/validation_256/validation_regions.csv` 是否需要按 12/07 新 `fixed_masks.csv` 重建

### 4.3 成功与失败案例
- 各取 2–3 个典型案例，并排展示：遮挡图 / Telea / 基础 U-Net / 最佳消融模型 / 原图
- 素材来源：`unet_baseline_resume_result 100/examples_fixed.png`、`unet256_edge_result/examples.png` 及后续各组 `examples.png`（最终测试集可统一出对比图）
- 失败情况重点记录：建筑线条错位、密集玻璃幕墙纹理过密或平滑、雾天低对比度 Canny 漏检、夜景灯光模糊

### 4.4 模块代价
- **参数量增加**：
  - M1（边缘引导）：仅 `enc1` 首层卷积核多 1 个输入通道（16×1×3×3 = 144 参数），几乎零额外参数，但训练/推理前需计算 Canny 边缘
  - M2（Mask-Aware Attention Gate）：3 个门控块共 8,291 参数（占总参数 491,910 的 1.69%，其中新增掩码分支 `Wm` 仅 56 参数），详见 `unet256_attention_result/run.json`
  - M1+M2（总参数 492,054，gate 占 1.68%）与 Partial Conv（总参数 483,475）：详见各自 `run.json`
- **时间代价**：对比各组 T4 单轮训练耗时、收敛轮数及单图推理时间（ms）

---

## 5. Conclusion（结论）

- 总结 4 组消融及 Partial Conv 对照的核心发现（边缘结构引导 vs 跳跃连接门控 vs 两者协同）
- 诚实讨论局限：
  - 训练集虽从 290 扩至 389 张，对高多样性城市建筑纹理仍偏少，上海验证/测试样本量小
  - 在 32px 小洞与平坦天空区，传统 Telea 扩散插值仍具竞争力
  - 实验受算力时间限制为单随机种子（`seed=42`），未做多种子方差估计
- 未来方向：更大规模多城市数据集、更深骨干网络、结合感知损失（Perceptual Loss）或两阶段结构-纹理补全

---

## 6. References（参考文献）

- Telea, A. (2004). An Image Inpainting Technique Based on the Fast Marching Method. *Journal of Graphics Tools*, 9(1), 23–34.
- Oktay, O., Schlemper, J., Folgoc, L. L., Lee, M., Heinrich, M., Misawa, K., Mori, K., McDonagh, S., Hammerla, N. Y., Kainz, B., Glocker, B., & Rueckert, D. (2018). Attention U-Net: Learning Where to Look for the Pancreas. *MIDL 2018*.
- Liu, G., Reda, F. A., Shih, K. J., Wang, T.-C., Tao, A., & Catanzaro, B. (2018). Image Inpainting for Irregular Holes Using Partial Convolutions. *ECCV 2018*.
- Nazeri, K., Ng, E., Joseph, T., Qureshi, F. Z., & Ebrahimi, M. (2019). EdgeConnect: Structure Guided Image Inpainting using Edge Prediction. *ICCV Workshop 2019*.
- Suvorov, R., Logacheva, E., Mashikhin, A., Remizova, A., Ashukha, A., Silvestrov, A., Kong, N., Goka, H., Park, K., & Lempitsky, V. (2022). Resolution-robust Large Mask Inpainting with Fourier Convolutions (LaMa). *WACV 2022*.

---

## 写作注意事项

1. **数字来源要标清**：每个 MAE / MSE 数字都要能追溯到对应 `run.json`、`comparison.csv`、`by_city.csv` 或 `validation_summary.csv`
2. **区分已测量和待填**：尚未完成训练的模型和未解封的测试集结果一律标「待填」
3. **新旧数据分开报告**：290 张旧数据的第 93 轮结果（19.1562）和旧 Telea（15.6594）仅作背景参考，不参与正式消融比较
4. **不能说"测试集上验证后才做调整"**：数据清洗、裁切与超参调整全部基于训练集和验证集
5. **负面结果照实写**：若模块二、组合或 Partial Conv 无增益，也要如实分析原因，不影响评分
