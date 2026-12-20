# Urban skyline inpainting

**HKBU COMP3057** · Hong Kong, Shanghai and Manhattan

How well can a model reconstruct a missing section of a skyline? We hide a 32 × 32 or 64 × 64 square in a 256 × 256 photograph. The model fills the square and preserves every visible pixel. The experiments compare OpenCV Telea, U-Net variants and models that blend several candidate fills at each pixel.

[Run the CPU demo in Colab](https://colab.research.google.com/github/Wilson-M-A/comp3057-skyline-inpainting/blob/main/demo_quickstart.ipynb) · [View the notebook](demo_quickstart.ipynb) · [Test scores](results/test_final/summary_all_models.csv) · [Validation scores](results/validation_analysis/summary_all_models.csv) · [Photo manifest](splits_v2/manifest.csv)

On **62 held-out photos and 620 fixed masks**, the seven-prior model (`#19`) with horizontal-flip test-time augmentation (TTA) reached **12.92 mean absolute error (MAE)**, 19.2% below Telea's 16.00. The smaller three-prior model (`#18`) with TTA had the lowest MAE on 64-pixel holes, 15.38.

![Selected 64-pixel test holes, predictions, original photos and learned gate maps](results/test_final/test_success_cases.png)

The first column shows what the model sees. Compare the predictions with the original in the second-to-last column. The last column shows how `#19` mixes candidate fills inside each hole. [See difficult examples](results/test_final/test_failure_cases.png).

## Try the project

The repository includes four [validation examples and photo credits](demo_samples/README.md), 12 frozen checkpoints, the split lists, masks and archived scores. The full photo collection and the training ZIP are separate.

### Check the published results offline

From the repository root, run the following with Python 3.12. This check uses only the standard library.

```bash
python verify_results.py
```

[The verifier](verify_results.py) checks the public manifest, fixed masks and checkpoint hashes, verifies group separation, and recomputes MAE, MSE, PSNR and SSIM from 19,680 saved per-hole records. This verifies the tables without loading a model or opening a photo.

### Run inference on CPU

In Colab, use a fresh CPU runtime and choose **Runtime → Run all**. The first cell downloads the public repository if needed. Locally, install the dependencies in a Python 3.12 environment and run this example from the repository root.

```bash
python -m pip install -r requirements.txt
python src/demo_inpaint.py --image demo_samples/hk_rooftop_val.png --x 164 --y 34 --side 64 --out demo_outputs/hk_demo.png
```

The [CLI](src/demo_inpaint.py) compares Telea, the U-Net control and `#19`. It checks that the visible pixels are identical and writes a six-panel comparison plus `demo_outputs/hk_demo_completed.png`. Use `--no-tta` for a single pass. To try another photo, replace the path and use `--center` in place of `--x` and `--y`.

The [demo notebook](demo_quickstart.ipynb) also loads all 12 checkpoints, checks all six input formats for leakage from hidden pixels, and runs four examples. Local Jupyter users should select the environment above as their kernel. For the project's locked environment, run `uv sync --frozen` and prefix Python commands with `uv run`.

> **Course archive** — If you have the complete course ZIP, extract the outer archive and use its README and `python verify_package.py`. Keep `colab/unet_train_val.zip` intact. That bundle includes 389 training and 61 validation images. The outer archive also supplies the matching validation and test JPEGs.

## What the experiments measure

The [fixed masks](splits_v2/fixed_masks.csv) specify five positions per size for each validation and test photo. Each run hides one square. We compute errors inside that square on 8-bit RGB values. For each size we average positions within a photo, photos within a city and then the three cities equally. The overall score gives both sizes equal weight.

### Results across all 16 configurations

Lower MAE is better. PSNR is in dB. The last column gives the time per image in the test run on an Apple M3 Pro CPU. Each neural model was timed over eight calls on a single 64-pixel hole, including input construction and excluding checkpoint loading. TTA averages the prediction with a second prediction made on a horizontal flip.

| Configuration | Parameters | Val MAE | Test MAE | 32 px | 64 px | PSNR | SSIM | CPU (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Telea | 0 | 17.99 | 16.00 | 13.60 | 18.39 | 23.00 | 0.6130 | 1.2 |
| U-Net, epoch 100 | 483,619 | 19.69 | 18.49 | 16.26 | 20.72 | 21.72 | 0.5822 | 22.6 |
| `#13` U-Net, epoch 200 | 483,619 | 18.28 | 17.19 | 14.82 | 19.55 | 22.39 | 0.5952 | 22.8 |
| `#09` M1 | 483,763 | 18.33 | 17.23 | 14.85 | 19.60 | 22.36 | 0.5854 | 23.4 |
| `#10` M2 | 491,910 | 18.26 | 17.10 | 14.77 | 19.42 | 22.41 | 0.5940 | 26.9 |
| `#11` M1 + M2 | 492,054 | 18.28 | 17.16 | 14.80 | 19.51 | 22.39 | 0.5858 | 26.3 |
| `#14` Telea residual | 483,619 | 15.28 | 13.70 | 11.50 | 15.91 | 24.63 | 0.6397 | 25.4 |
| `#15` Residual + edges + attention | 492,054 | 15.30 | 13.86 | 11.68 | 16.04 | 24.53 | 0.6375 | 28.0 |
| `#16` GAN, epoch 23 | 483,619 | 15.21 | 13.75 | 11.47 | 16.03 | 24.67 | 0.6393 | 24.0 |
| `#16` GAN, epoch 30 | 483,619 | 15.26 | 13.60 | 11.47 | 15.73 | 24.66 | 0.6415 | 22.8 |
| `#18` Three priors | 492,825 | 14.47 | 13.04 | 10.64 | 15.44 | 25.55 | 0.6742 | 30.2 |
| `#18` + TTA | 492,825 | 14.45 | 12.98 | 10.58 | **15.38** | 25.60 | 0.6758 | 67.2 |
| `#17` Three priors + FFC | 616,729 | 14.38 | 13.18 | 10.61 | 15.76 | 25.48 | 0.6731 | 32.5 |
| `#17` + TTA | 616,729 | 14.35 | 13.14 | 10.57 | 15.71 | 25.51 | 0.6746 | 89.2 |
| `#19` Seven priors + axial + FFC | 1,896,750 | 14.09 | 12.96 | 10.43 | 15.49 | 25.57 | 0.6731 | 51.2 |
| `#19` + TTA | 1,896,750 | 14.06 | **12.92** | **10.40** | 15.44 | 25.60 | 0.6742 | 91.5 |

**Speed and accuracy.** Adding TTA to `#19` lowered MAE by 0.036 and increased the measured time from 51.2 to 91.5 ms. The 47.4 ms figure in the validation table comes from a separate single-pass timing run. See [test scores by city](results/test_final/by_city.csv) and the [model comparison chart](results/test_final/fig_test_progression.svg).

### Two course modules and the follow-up experiments

- **Control and modules.** Four runs started from the same epoch-100 checkpoint. The control (`#13`) continued training a U-Net on masked RGB and a binary mask. M1 (`#09`) added visible Canny edges and a Sobel loss. M2 (`#10`) used the mask to gate three skip connections. `#11` combined both modules.
- **Trade-offs.** M2 lowered test MAE by 0.090 relative to the control. M1 raised the predicted-to-original Sobel gradient ratio from 0.400 to 0.527, with a 0.038 increase in MAE. The ratio measures edge strength. A strong edge can still be misplaced.
- **Residual models.** `#14` learned a correction to the Telea fill. `#15` added edges and attention. `#16` fine-tuned `#14` with a local adversarial loss. The table includes both the checkpoint selected by validation MAE and the last epoch.
- **Directional fills.** `#18` blended Telea with vertical and horizontal interpolation. `#17` added a Fast Fourier Convolution (FFC) block. It improved validation MAE but increased test MAE. `#19` added four one-sided fills, relative coordinates, a deeper network and axial convolutions. Its training budget also changed. This comparison cannot isolate the effect of the extra fills.

[Model definitions](src/models.py) · [Evaluation code](src/eval_common.py) · [Training curves](results/validation_analysis/fig1_training_curves.svg)

### How consistent are the differences?

The [paired bootstrap table](results/test_final/bootstrap_cis.csv) uses 5,000 resamples of photos within cities. Each comparison subtracts the reference MAE from the candidate MAE. A negative difference favours the candidate. The `p_b_better` field counts the fraction of resamples with a negative difference. These intervals describe variation across photos for fixed weights. Training used one seed.

| Candidate | Reference | MAE difference | 95% interval | Photos with lower MAE |
|---|---|---:|---:|---:|
| `#10` | `#13` | -0.090 | [-0.152, -0.032] | 36 / 62 |
| `#09` | `#13` | +0.038 | [-0.013, +0.090] | 28 / 62 |
| `#11` | `#09` | -0.070 | [-0.128, -0.013] | 39 / 62 |
| `#14` | Telea | -2.294 | [-2.639, -1.965] | 61 / 62 |
| `#18` | `#14` | -0.667 | [-0.871, -0.439] | 53 / 62 |
| `#17` | `#18` | +0.144 | [+0.013, +0.287] | 29 / 62 |
| `#19` | `#17` | -0.224 | [-0.355, -0.090] | 42 / 62 |
| `#19` + TTA | `#19` | -0.036 | [-0.063, -0.011] | 44 / 62 |
| `#19` + TTA | Telea | -3.077 | [-3.532, -2.642] | 61 / 62 |

### Where the models struggle

The [region breakdown](results/test_final/region_breakdown.csv) uses brightness and texture in the original patch to group holes **after prediction**. These approximate labels are used for analysis only. Region means pool individual holes, so the weighting differs from the main table.

| Region | Holes | Telea MAE | `#18` + TTA | `#19` + TTA | `#19` horizontal / vertical gate weights |
|---|---:|---:|---:|---:|---:|
| Sky or water | 125 | 3.20 | 1.83 | 1.79 | 69.8% / 20.8% |
| Roofline | 183 | 15.59 | 12.70 | 12.57 | 52.6% / 29.6% |
| Facades and surroundings | 312 | 21.30 | 17.71 | 17.77 | 41.6% / 37.1% |

The [single-pass gate weights](results/test_final/gate_weights_by_region.csv) show a larger vertical contribution on facades than on smooth patches. The horizontal weight still leads on average in all three groups. These weights describe the blend before the residual correction. They cannot establish how much each candidate improves the result.

Curved roofs, reflections and towers whose tops lie entirely inside a hole are difficult to reconstruct. The examples below show how straight edges can extend too far or end at the wrong height.

![Difficult test cases, including waterlines, curved roofs and hidden tower tops](results/test_final/test_failure_cases.png)

## Photos and split design

The 512 photos form 425 groups. Shots from the same sequence and near-duplicate views were grouped before splitting. The evaluation covers daytime skylines in three cities and square holes of two sizes. Shanghai contributes just ten test photos. [Split rules and curation notes](splits_v2/README.md) describe the sampling and later training-set changes.

| City | Train | Validation | Test | Total |
|---|---:|---:|---:|---:|
| Hong Kong | 99 | 21 | 21 | 141 |
| Shanghai | 92 | 9 | 10 | 111 |
| Manhattan | 198 | 31 | 31 | 260 |
| **Total** | **389** | **61** | **62** | **512** |

The [manifest](splits_v2/manifest.csv) records the source pages, authors, licence information, dates, split assignments and SHA-1 file fingerprints. Some photos were cropped during curation. Downloading an original from its source may yield different bytes. Consult the individual source records before reuse.

| Source | Photos | Download dates in 2026 |
|---|---:|---|
| Wikimedia Commons, including [Hong Kong Island skylines](https://commons.wikimedia.org/wiki/Category:Hong_Kong_skylines_%28Hong_Kong_Island%29) | 286 | Oct 23 – Nov 30 |
| Unsplash | 103 | Nov 14 – 15 |
| Flickr via Openverse | 72 | Nov 11 – 30 |
| Pexels | 46 | Nov 11 – 16 |
| Rawpixel via Openverse | 3 | Nov 30 |
| Public Domain Pictures | 1 | Nov 14 |
| U.S. National Park Service | 1 | Nov 14 |

## Reproducing the experiments with the original data

### Validation and test evaluation

Use a separate working copy for image-based evaluation. Put the JPEGs in `splits_v2/photos/<split>/<city>/<filename>` using the manifest's city and filename. The evaluator checks each file's SHA-1. The commands below require the validation photographs. The second regenerates the tables and figures in `results/validation_analysis/`.

```bash
python src/eval_test_once.py --dry-run-val
python src/analyze_validation.py
```

The dry run processes ten validation holes. The full validation analysis processes 610. For each of the 12 frozen checkpoints, `repro_diff` is the 8-bit `mae_overall` minus `run_json_mae`. The maximum absolute difference is below 0.00007. The public table corrects this diagnostic column, which previously used the floating-point prediction.

The [test evaluator](src/eval_test_once.py) is locked by default. The archived test run is complete. For an independent replication with all 62 matching test photos, rename `results/test_final/` in the separate copy to `results/test_final_archived/` before running `python src/eval_test_once.py --confirm-one-shot-test`. Keep the archived results for comparison.

The [evaluation receipt](results/test_final/test_eval_receipt.json) retains `manifest_sha256` for the original course manifest. The public copy omits the local `source_path` column and has its own `public_manifest_sha256`. The original Git revision is withheld in this copy. The split assignments, masks, checkpoint digests, evaluation time and scores are unchanged.

### Training in Colab

Use the [training notebooks](colab/) in separate GPU sessions. The recorded runs used a Tesla T4 and seed 42.

1. Use the supplied `colab/unet_train_val.zip` or run [the data packer](colab/prepare_unet_data.py) with `python colab/prepare_unet_data.py` if you have all 389 matching training and 61 validation JPEGs. Notebooks 08–19 check the bundle contents independently of ZIP timestamps.
2. For the four-way comparison, upload `unet_baseline_resume_result 100/best.pt` separately to notebooks [13](colab/13_unet256_baseline_continue.ipynb), [09](colab/09_unet256_edge.ipynb), [10](colab/10_unet256_attention.ipynb) and [11](colab/11_unet256_edge_attention.ipynb). Each starts from epoch 100 and trains for up to 100 additional epochs at `5e-5`.
3. To train the starting checkpoint yourself, run [02](colab/02_unet_baseline.ipynb) through epoch 30, then [08](colab/08_unet256_resume_to100.ipynb) through epoch 100. The notebooks save the best checkpoint. A fresh run can select a different epoch or stop early. Check the saved epoch before continuing. The included epoch-100 checkpoint lets you reproduce the comparison from the recorded starting point.
4. Run [14](colab/14_unet256_telea_residual.ipynb), [15](colab/15_unet256_telea_res_fusion.ipynb), [17](colab/17_unet256_multiprior_ffc.ipynb), [18](colab/18_unet256_multiprior_noffc.ipynb) and [19](colab/19_unet256_multiprior7_axial_ffc.ipynb) independently. [16](colab/16_unet256_telea_res_gan.ipynb) starts from the trained `#14` checkpoint. [12](colab/12_unet256_partial_conv.ipynb) is an exploratory partial-convolution experiment outside the four-way comparison.

<details>
<summary>Training bundle checksums</summary>

| SHA-256 input | Digest |
|---|---|
| Sorted member names and payload digests | `ba31a5bbf4908ae8e5574be5ce1a87e286ca0ea240137d80c2c027aed4b1d1c7` |
| Original ZIP file | `d08f14761b7433819891efdb5a98e65b987a906dc87851c965b163ddfb81975a` |

</details>

## References

1. **Telea, A.** (2004). An Image Inpainting Technique Based on the Fast Marching Method. *Journal of Graphics Tools*, 9(1), 23–34.
2. **Oktay, O., et al.** (2018). Attention U-Net: Learning Where to Look for the Pancreas. *MIDL 2018*.
3. **Liu, G., Reda, F. A., Shih, K. J., Wang, T.-C., Tao, A., & Catanzaro, B.** (2018). Image Inpainting for Irregular Holes Using Partial Convolutions. *ECCV 2018*.
4. **Nazeri, K., Ng, E., Joseph, T., Qureshi, F. Z., & Ebrahimi, M.** (2019). EdgeConnect: Structure Guided Image Inpainting using Edge Prediction. *ICCV Workshop 2019*.
5. **Suvorov, R., et al.** (2022). Resolution-robust Large Mask Inpainting with Fourier Convolutions (LaMa). *WACV 2022*.
6. **Wang, Z., Bovik, A. C., Sheikh, H. R., & Simoncelli, E. P.** (2004). Image Quality Assessment: From Error Visibility to Structural Similarity. *IEEE Transactions on Image Processing*, 13(4), 600–612.
