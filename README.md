# Urban Skyline Image Completion (HKBU COMP3057)

> **Directional Multi-Prior Gating, Mask-Aware Skip Attention, and Axial-Spectral Refinement for Urban Skyline Inpainting**
> HKBU COMP3057 Course Project — Cross-City Benchmark across **Hong Kong (香港)**, **Shanghai (上海)**, and **Manhattan (曼哈顿)**

---

## Highlights

- **Problem**: Given a $256 \times 256$ daytime urban skyline photograph with a $32 \times 32$ or $64 \times 64$ square missing hole, reconstruct the occluded region while keeping every observed pixel outside the hole **byte-for-byte unchanged** and guaranteeing **zero ground-truth leakage** into any input channel or prior.
- **Frozen Champion (`#19 MultiPrior-7 + Axial + FFC + TTA`, 1.90M params)** evaluated **once** on the strictly unseen 62-photo / 620-hole test set:
  - **12.92 MAE** (32px `10.40` / 64px `15.44`), **25.60 dB PSNR**, **0.6742 SSIM**, **47.4 ms/image** single-pass on Apple M3 Pro CPU.
  - Beats OpenCV Telea (`16.00`) by **-3.08 MAE (-19.2%)**, **+2.60 dB PSNR**, **+0.0612 SSIM** (95% CI `[-3.53, -2.64]`, **61/62 test photos won**, $p = 100\%$).
  - Beats the same-budget pure-network Base U-Net (`#13`, `17.19`) by **-4.27 MAE (-24.8%)** (**62/62 test photos won**, $p = 100\%$).
- **Rigorous 4-Group Pure-Network Ablation** (identical 200-epoch budget, `lr=5e-5`, `seed=42`):
  - **Mask-Aware Attention Gate (M2, `#10`)** is #1 on both validation (`18.26` vs `18.28`) and unseen test set (**`17.10` vs `17.19`**, `-0.090` MAE, 95% CI `[-0.152, -0.032]`, **$p = 99.9\%$**; 64px `-0.129`, $p = 99.98\%$) while adding only **8,291 parameters (1.69%)**.
  - **Outer Canny Edge + Sobel Loss (M1, `#09`)** raises hole Sobel sharpness ratio by **+31.9% on test** (`0.400 → 0.527`) with a small L1 trade-off (`+0.038`), consistently rescued when combined with M2 (`#11`, `-0.070` vs `#09`, $p = 99.2\%$).
- **Interpretable Directional Prior Gating**: Without any semantic segmentation supervision, the pixel-wise Softmax gate automatically routes **horizontal continuation** (`69.8%–73.6%`) to sky/water bands, **vertical continuation** (`37.1%–51.3%`) to skyscraper facades, and cleanly partitions building silhouettes against the sky inside blind $64 \times 64$ holes.
- **100% Local Reproducibility**: All 12 frozen `.pt` checkpoints are included (~27 MB total), verified with `strict=True`, and reproduce Colab validation MAEs within **$\le 0.0001$ MAE** on CPU.

---

## Visual Results (Unseen 620-Hole Test Set)

### Representative $64 \times 64$ Completions & `#19` Learned Prior Gate Maps
*Left to right: Masked Input, OpenCV Telea, Base U-Net (#13), Mask-Aware Attn (#10), Telea Residual (#14), MultiPrior-3+FFC (#17), MultiPrior-7+Axial+FFC (#19), Ground Truth, and `#19`'s pixel-wise Softmax prior selection map (teal = vertical continuation, orange = horizontal continuation).*

![Test Set Success Cases](results/test_final/test_success_cases.png)

### Model Progression Across All Frozen Checkpoints (Test Set)

![Test Set Model Progression](results/test_final/fig_test_progression.svg)

---

## Method Progression

All models strictly preserve observed pixels (`comp[~mask] = gt[~mask]`) and pass automated zero-leakage tests (`verify_zero_leakage_all_modes()` replaces hidden hole pixels with random noise and asserts bit-identical input tensors).

| Track | Model Key | Architecture & Core Idea | Input Channels | Params | Notebook |
|---|---|---|---|---:|---|
| Baseline | `telea` | OpenCV Fast Marching Method (`INPAINT_TELEA`, $r=3$) | RGB + mask | 0 | `src/eval_telea.py` |
| Pure-Net Ablation | `base_ep100` | 3-level U-Net (16/32/64/128, GroupNorm, hole-only L1), shared warm-start | 4 (`RGB_0, M`) | 483,619 | `colab/02`, `08` |
| Pure-Net Ablation | `13_base_ep200` | Same-budget control (+100 ep, `lr=5e-5`, `seed=42`) | 4 (`RGB_0, M`) | 483,619 | `colab/13` |
| Pure-Net Ablation | `09_edge` | **M1**: Outer Canny edge (hole dilated 4px zeroed) + Sobel loss ($\lambda=5.0$) | 5 (`RGB_0, M, E`) | 483,763 | `colab/09` |
| Pure-Net Ablation | `10_attn` | **M2**: 3× **Mask-Aware Attention Gate** (`Wx + Wg + Wm(m)`) on skips | 4 (`RGB_0, M`) | 491,910 | `colab/10` |
| Pure-Net Ablation | `11_edge_attn` | **M1 + M2** combined | 5 (`RGB_0, M, E`) | 492,054 | `colab/11` |
| Hybrid Residual | `14_telea_res` | Zero-init residual U-Net (`Telea + tanh(delta)`) | 4 (`Telea, M`) | 483,619 | `colab/14` |
| Hybrid Residual | `15_fusion` | Telea Residual + Mask-Aware Attention + Outer Canny Edge | 5 (`Telea, M, E`) | 492,054 | `colab/15` |
| Perceptual Fine-Tune | `16_gan_best` / `final` | `#14` + Spectral-Norm Local Patch GAN (30 ep, ep.23 / ep.30) | 4 (`Telea, M`) | 483,619 | `colab/16` |
| Multi-Prior Ablation | `18_mp3_noffc` | 3 zero-leakage directional priors (`Telea`, `Vert`, `Horiz`) + Softmax gate + M2 | 10 (`3×RGB, M`) | 492,825 | `colab/18` |
| Multi-Prior + FFC | `17_mp3_ffc` | `#18` + $32 \times 32$ **Fast Fourier Convolution (`FFCResBlock`)** bottleneck | 10 (`3×RGB, M`) | 616,729 | `colab/17` |
| **Final Champion** | **`19_mp7_axial_ffc`** | **7 directional priors** (`Telea, Vert, Horiz, Top, Bot, Left, Right`) + `(rel_y, rel_x)` + 4-level $16 \times 16$ **`AxialStripContext` (`7×1`/`1×7`) + `FFCResBlock`** + 4× M2 + decoupled residual head | 24 (`7×RGB, M, y, x`) | 1,896,750 | `colab/19` |

*An additional standalone Partial Convolution U-Net (Liu et al., ECCV 2018) implementation is provided in `colab/12_unet256_partial_conv.ipynb` (deprioritized after the stronger multi-prior track emerged).*

---

## Quantitative Results

### 1. Unified Benchmark: Validation (610 Holes) & One-Shot Test (620 Holes)

All scores follow the frozen evaluation protocol: hole-only 0–255 metrics, averaged per photo (5 holes), then per city, then **3-city equal-weight macro-average**, then equal-weight average of $32 \times 32$ and $64 \times 64$. Full tables: [Validation Summary](results/validation_analysis/summary_all_models.csv) | [Test Summary](results/test_final/summary_all_models.csv).

| Model | Params | Val MAE (32 / 64) | Val PSNR / SSIM | **Test MAE (32 / 64)** | Test MSE | **Test PSNR / SSIM** | Test Sharpness | CPU Latency |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| OpenCV Telea | — | 17.99 (16.16 / 19.81) | 23.22 / 0.5969 | **16.00** (13.60 / 18.39) | 856.57 | 23.00 / 0.6130 | 0.412 | 1.2 ms |
| Base U-Net (ep.100) | 483,619 | 19.69 (18.30 / 21.08) | 21.69 / 0.5721 | 18.49 (16.26 / 20.72) | 820.49 | 21.72 / 0.5822 | 0.383 | 22.6 ms |
| Base U-Net ep.200 (`#13`) | 483,619 | 18.28 (16.71 / 19.86) | 22.48 / 0.5857 | 17.19 (14.82 / 19.55) | 757.77 | 22.39 / 0.5952 | 0.400 | 22.8 ms |
| +Edge M1 (`#09`) | 483,763 | 18.33 (16.74 / 19.93) | 22.51 / 0.5814 | 17.23 (14.85 / 19.60) | 762.58 | 22.36 / 0.5854 | **0.527** | 23.4 ms |
| +Mask-Aware M2 (`#10`) | 491,910 | **18.26** (16.66 / 19.85) | 22.51 / 0.5841 | **17.10** (14.77 / 19.42) | **752.36** | **22.41** / 0.5940 | 0.397 | 26.9 ms |
| +M1+M2 (`#11`) | 492,054 | 18.28 (16.68 / 19.87) | 22.54 / 0.5800 | 17.16 (14.80 / 19.51) | 759.33 | 22.39 / 0.5858 | 0.516 | 26.3 ms |
| Telea Residual (`#14`) | 483,619 | 15.28 (13.55 / 17.00) | 25.08 / 0.6298 | 13.70 (11.50 / 15.91) | 617.57 | 24.63 / 0.6397 | 0.423 | 25.4 ms |
| Telea+Attn+Edge (`#15`) | 492,054 | 15.30 (13.55 / 17.04) | 25.05 / 0.6293 | 13.86 (11.68 / 16.04) | 628.92 | 24.53 / 0.6375 | 0.427 | 28.0 ms |
| Telea Res + GAN ep.30 (`#16`) | 483,619 | 15.26 (13.47 / 17.04) | 25.09 / 0.6325 | 13.60 (11.47 / 15.73) | 619.87 | 24.66 / 0.6415 | 0.441 | 22.8 ms |
| MultiPrior-3 no-FFC (`#18`) | 492,825 | 14.47 (12.60 / 16.34) | 26.10 / 0.6781 | 13.04 (10.64 / 15.44) | 607.48 | 25.55 / 0.6742 | 0.613 | 30.2 ms |
| MultiPrior-3 no-FFC + TTA | 492,825 | 14.45 (12.57 / 16.32) | 26.12 / 0.6791 | 12.98 (10.58 / **15.38**) | **601.73** | **25.60** / **0.6758** | 0.610 | 67.2 ms |
| MultiPrior-3 + FFC (`#17`) | 616,729 | 14.38 (12.38 / 16.38) | 26.09 / 0.6807 | 13.18 (10.61 / 15.76) | 615.73 | 25.48 / 0.6731 | **0.630** | 32.5 ms |
| MP7 + Axial + FFC (`#19`) | 1,896,750 | 14.09 (12.28 / 15.89) | 26.30 / 0.6814 | 12.96 (10.43 / 15.49) | 608.44 | 25.57 / 0.6731 | 0.607 | 51.2 ms |
| **#19 + Horizontal-Flip TTA** | 1,896,750 | **14.06** (12.25 / 15.87) | **26.32 / 0.6824** | **12.92** (**10.40** / 15.44) | 604.27 | **25.60** / 0.6742 | 0.603 | 91.5 ms |

### 2. Paired Bootstrap Statistical Significance (5,000 City-Stratified Photo Resamples, Test Set)

| Comparison (`B` vs `A`) | $\Delta$ Overall MAE | 95% Bootstrap CI | $P(B < A)$ | Photo Wins |
|---|---:|---:|---:|---:|
| `#10 Mask-Aware M2` vs `#13 Base ep.200` | **-0.090** | `[-0.152, -0.032]` | **99.9%** | 36 / 62 |
| `#11 M1+M2` vs `#09 Edge M1` | **-0.070** | `[-0.128, -0.013]` | **99.2%** | 39 / 62 |
| `#14 Telea Residual` vs `Telea` | **-2.294** | `[-2.639, -1.965]` | **100.0%** | 61 / 62 |
| `#18 MP3 no-FFC` vs `#14 Telea Residual` | **-0.667** | `[-0.871, -0.439]` | **100.0%** | 53 / 62 |
| `#19 MP7+Axial+FFC` vs `#17 MP3+FFC` | **-0.224** | `[-0.355, -0.090]` | **99.96%** | 42 / 62 |
| `#19 + TTA` vs `#19` (single-pass) | **-0.036** | `[-0.063, -0.011]` | **99.8%** | 44 / 62 |
| **`#19 + TTA` vs `OpenCV Telea`** | **-3.077** | `[-3.532, -2.642]` | **100.0%** | **61 / 62** |
| **`#19 + TTA` vs `#13 Base ep.200`** | **-4.266** | `[-4.761, -3.804]` | **100.0%** | **62 / 62** |

### 3. Semantic Region Breakdown & Training Curves

| Semantic Region (Test Holes) | Telea MAE | Base `#13` | TeleaRes `#14` | MP3 noFFC `#18` (TTA) | **`#19` (TTA)** | `#19` PSNR / SSIM | `#19` Gate Weights (`H / V / T`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Pure Sky / Water ($n=125$) | 3.20 | 6.00 | 2.48 | 1.83 | **1.79** | 40.99 dB / 0.9629 | **69.8%** / 20.8% / 8.8% |
| Rooftop / Skyline Edge ($n=183$) | 15.59 | 17.13 | 13.45 | 12.70 | **12.57** | 22.63 dB / 0.7166 | **52.6%** / 29.6% / 17.1% |
| Building Facade / Urban ($n=312$) | 21.30 | 21.77 | 18.42 | **17.71** | 17.77 | 21.29 dB / 0.5267 | 41.6% / **37.1%** / 20.1% |

![Test Region Breakdown](results/test_final/fig_test_region_breakdown.svg)
![Validation Training Curves](results/validation_analysis/fig1_training_curves.svg)

### 4. Honest Failure Analysis (Unseen Test Set)

Inspecting the 6 hardest $64 \times 64$ test holes highlights three clear physical and distribution limitations:
1. **Waterline domain shift** (Row 2, Hudson River): Because `train`/`val` were cropped tighter to dense skylines while `test` remained untouched with wider river foregrounds, a hole whose top edge barely touches dark piers can cause vertical priors to drag building shadows downward into open water.
2. **Single-view rooftop termination ambiguity** (Rows 3–4, Manhattan & Shanghai): When a skyscraper crown lies entirely inside a $64 \times 64$ blind hole (sky on top, left, and right; tower shaft only on bottom), exact roof height is physically ill-posed from a single cropped view.
3. **Non-rectilinear landmarks** (Row 1, Hong Kong Convention & Exhibition Centre curved roof) where orthogonal horizontal/vertical priors cannot extrapolate local curves.

![Test Set Failure Cases](results/test_final/test_failure_cases.png)

---

## Dataset Provenance, Split Rules & Download Dates

- **Split Summary** (`splits_v2/manifest.csv`, 512 photos total):
  - **Hong Kong (香港)**: 99 train / 21 val / 21 test (141 total)
  - **Shanghai (上海)**: 92 train / 9 val / 10 test (111 total)
  - **Manhattan (曼哈顿)**: 198 train / 31 val / 31 test (260 total)
  - **Total**: **389 train / 61 val (610 fixed holes) / 62 test (620 fixed holes)**
- **Leakage Prevention**: Photos are grouped by shooting sequence and near-duplicate visual check (`splits_v2/README.md`) so all views from the same shooting session stay on one side of the split. All evaluation scripts read strictly from `splits_v2/manifest.csv` and `splits_v2/fixed_masks.csv` with SHA-1 file verification.
- **Data Hygiene**: Training/validation curation and cropping (2026-12-01 & 2026-12-06) were performed strictly without viewing or modifying the 62 test photos. The test set was evaluated **exactly once** after freezing all checkpoints (SHA-256 audit log: `results/test_final/test_eval_receipt.json`).

### Image Sources, Licenses & Download Dates (All 512 Photos)

Full per-image URLs, authors, licenses, SHA-1 hashes, and download dates are recorded in `splits_v2/manifest.csv`.

| Source Platform | Photo Count | Download Date Range | Licenses |
|---|---:|---|---|
| Wikimedia Commons | 286 | `2026-10-23` – `2026-11-30` | CC BY-SA 4.0 / 3.0, CC BY 4.0 / 2.0, CC0 / PD |
| Unsplash | 103 | `2026-11-14` – `2026-11-15` | Unsplash License |
| Flickr (via Openverse) | 72 | `2026-11-11` – `2026-11-30` | CC BY 2.0, CC BY-SA 2.0 |
| Pexels | 46 | `2026-11-11` – `2026-11-16` | Pexels License |
| Rawpixel (via Openverse) | 3 | `2026-11-30` | CC0 |
| Public Domain Pictures | 1 | `2026-11-14` | CC0 |
| U.S. National Park Service | 1 | `2026-11-14` | Public Domain |

*Note: Raw `.jpg` photographs are excluded from git via `.gitignore` to respect repository size and third-party image distribution terms; acquisition scripts live in `照片采集与登记/` and every photo's source URL + SHA-1 is logged in `splits_v2/manifest.csv`.*

---

## Quick Start & Reproducibility

### 1. Environment Setup (`pip` or `uv`)

```bash
# Option A: minimal pip install (works on Windows/macOS/Linux CPU & Google Colab)
pip install -r requirements.txt

# Option B: exact Python 3.12 lockfile via uv
uv sync
```

Core dependencies: `torch>=2.0.0`, `numpy>=1.24.0`, `opencv-python>=4.8.0`, `pillow>=10.0.0`.
All experiments use **`seed = 42`** across data splitting, fixed hole generation (`splits_v2/fixed_masks.csv`), PyTorch initialization, Colab training loops, and 5,000-resample Bootstrap CIs.

### 2. Run the Standalone Completion Demo CLI or `demo_quickstart.ipynb` (Works Out-of-the-Box)

Because all 12 frozen checkpoints and four validation skyline samples (`demo_samples/`) are included in this repository, you can immediately test our frozen `#19` champion on CPU (~100 ms/image):

```bash
python src/demo_inpaint.py \
  --image demo_samples/hk_rooftop_val.png \
  --x 164 --y 34 --side 64 \
  --out demo_outputs/hk_demo.png
```

Or open **[`demo_quickstart.ipynb`](demo_quickstart.ipynb)** (locally in Jupyter/VS Code or on Google Colab) and click **Run All** to verify all 12 frozen checkpoints (`strict=True`), run zero-leakage unit checks across all 6 input modes, and visualize completions across Hong Kong, Shanghai, and Manhattan samples.

This runs OpenCV Telea, Base U-Net (`#13`), and our final `#19` model (with horizontal-flip TTA; pass `--no-tta` for single-pass), verifies byte-exact preservation of all observed pixels outside the hole, prints MAE / PSNR / SSIM / latency, and saves both the 6-panel comparison (`demo_outputs/hk_demo.png`) and standalone completed crop (`demo_outputs/hk_demo_completed.png`).

### 3. Reproduce Full Validation Analysis & Checkpoints Check (Requires Local `splits_v2/photos/`)

```bash
# Verifies zero-leakage, loads all 12 checkpoints (strict=True), reproduces Colab MAEs <= 0.0001,
# and regenerates results/validation_analysis/ (CSVs, SVGs, PNG grids)
uv run python src/analyze_validation.py
```

### 4. One-Shot Test Evaluator (Locked by Default)

```bash
# Safe pipeline check on 10 validation holes only (never reads test images)
uv run python src/eval_test_once.py --dry-run-val

# Final locked test evaluation (protected guard: refuses to overwrite archived results/test_final/
# unless --force is explicitly passed)
uv run python src/eval_test_once.py --confirm-one-shot-test --force
```

### 5. Retraining on Google Colab (T4 GPU)

1. Package the 389 train + 61 val crops locally with `python colab/prepare_unet_data.py` (`colab/unet_train_val.zip`; deterministic ZIP metadata, content SHA-256 `ba31a5bbf4908ae8e5574be5ce1a87e286ca0ea240137d80c2c027aed4b1d1c7`, archived raw ZIP SHA-256 `d08f14761b7433819891efdb5a98e65b987a906dc87851c965b163ddfb81975a`). Notebooks `08`–`19` validate inner bundle contents (timestamp-independent).
2. Upload the zip to the corresponding notebook in `colab/`:
   - **Warm-start chain**: `colab/02_unet_baseline.ipynb` (ep. 1–30) → `colab/08_unet256_resume_to100.ipynb` (ep. 31–100), or upload the frozen ep. 100 checkpoint `unet_baseline_resume_result 100/best.pt` directly.
   - **Formal 4-group pure-network ablation (M1 & M2)**: `colab/13_unet256_baseline_continue.ipynb`, `09_unet256_edge.ipynb`, `10_unet256_attention.ipynb`, `11_unet256_edge_attention.ipynb` (`12_unet256_partial_conv.ipynb` is an exploratory standalone reference excluded from the 4-group ablation).
   - **Extended residual & directional multi-prior experiments**: `14_unet256_telea_residual.ipynb`, `15_unet256_telea_res_fusion.ipynb`, `16_unet256_telea_res_gan.ipynb`, `18_unet256_multiprior_noffc.ipynb`, `17_unet256_multiprior_ffc.ipynb`, `19_unet256_multiprior7_axial_ffc.ipynb`.

---

## Repository Structure

```text
.
├── README.md                          # Project overview, results, provenance & reproduction guide
├── pyproject.toml / uv.lock           # Reproducible Python 3.12 environment
├── src/
│   ├── models.py                      # All 9 frozen PyTorch architectures, zero-leakage builders & metrics
│   ├── eval_common.py                 # Shared batched inference, macro metrics, Bootstrap CI & visual renderer
│   ├── analyze_validation.py          # Full 610-hole validation analysis & 100% checkpoint repro verifier
│   ├── eval_test_once.py              # Locked one-shot 620-hole test evaluator with SHA-256 audit receipt
│   ├── demo_inpaint.py                # Standalone single-photo skyline inpainting CLI
│   ├── eval_telea.py                  # Frozen Telea baseline evaluator & mask generator
│   └── hint_pilot.py                  # Early geometric hint pilot (symmetry & vertical continuation)
├── colab/                             # Self-contained Colab T4 training notebooks (02–19) & data packer
├── splits_v2/                         # Frozen manifest.csv, fixed_masks.csv, split lists & split README
├── results/
│   ├── telea/                         # Frozen Telea baseline validation scores
│   ├── validation_analysis/           # Complete 610-hole validation CSVs, SVGs & visual grids
│   └── test_final/                    # One-shot 620-hole test CSVs, SVGs, visual grids & audit receipt
├── unet*_result*/                     # Per-experiment Colab logs (run.json, history.csv, comparison.csv) & frozen .pt weights
├── 照片采集与登记/                     # Image acquisition & metadata registration scripts
└── archive/                           # Submitted proposal PDF & pre-curation historical logs
```

---

## References

1. **Telea, A.** (2004). An Image Inpainting Technique Based on the Fast Marching Method. *Journal of Graphics Tools*, 9(1), 23–34.
2. **Oktay, O., et al.** (2018). Attention U-Net: Learning Where to Look for the Pancreas. *MIDL 2018*.
3. **Liu, G., Reda, F. A., Shih, K. J., Wang, T.-C., Tao, A., & Catanzaro, B.** (2018). Image Inpainting for Irregular Holes Using Partial Convolutions. *ECCV 2018*.
4. **Nazeri, K., Ng, E., Joseph, T., Qureshi, F. Z., & Ebrahimi, M.** (2019). EdgeConnect: Structure Guided Image Inpainting using Edge Prediction. *ICCV Workshop 2019*.
5. **Suvorov, R., et al.** (2022). Resolution-robust Large Mask Inpainting with Fourier Convolutions (LaMa). *WACV 2022*.
6. **Wang, Z., Bovik, A. C., Sheikh, H. R., & Simoncelli, E. P.** (2004). Image Quality Assessment: From Error Visibility to Structural Similarity. *IEEE Transactions on Image Processing*, 13(4), 600–612.
