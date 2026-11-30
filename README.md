## Executed Experimental Notebooks

The following notebooks contain the implementation,
saved execution outputs, visualizations and experimental results.

| Notebook | View in Google Colab |
|---|---|
| 01 - Project Setup | [Open in Colab](https://colab.research.google.com/github/sameer260-debug/Raindrop-Rain-Streak-Removal/blob/main/01_Project_Setup.ipynb) |
| 02 - Restoration Evaluation | [Open in Colab](https://colab.research.google.com/github/sameer260-debug/Raindrop-Rain-Streak-Removal/blob/main/02_Dataset_and_Restoration_Evaluation.ipynb) |
| 03 - YOLO Object Detection | [Open in Colab](https://colab.research.google.com/github/sameer260-debug/Raindrop-Rain-Streak-Removal/blob/main/03_YOLO_Object_Detection_Evaluation.ipynb) |
| 04 - Extended Dataset Evaluation | [Open in Colab](https://colab.research.google.com/github/sameer260-debug/Raindrop-Rain-Streak-Removal/blob/main/04_Extended_Dataset_Evaluation.ipynb) |

**Note:** Due to embedded experimental images and saved
execution outputs, GitHub's notebook preview may fail to
render large notebooks. Please use the Google Colab links
above to view the notebooks and their saved results.



# P04. Raindrop and Rain-Streak Removal for Day and Night Outdoor Cameras
Computer Vision UCS532

## Problem and method
Rain obscures outdoor camera imagery and may impair detection. We evaluate pretrained Attentive GAN restoration followed by fixed YOLOv8n, compared with rainy inputs without restoration. No training is performed. Clean-image predictions are proxy references, not human labels. Night and rain-streak validation remain pending.

## Data and checkpoints
- Official paired raindrop dataset: [download folder](https://drive.google.com/drive/folders/1e7R76s6vwUJxILOcAsthgDLPSnOrQ49K). Test A: all 58 PNG pairs (IDs 0–57). Test B: 249 extracted pairs, 24 detected overlaps with A, 225 overlap-filtered pairs; evaluation unfinished. No random split.
- [DeRaindrop PyTorch implementation and gen.pkl](https://github.com/rui1996/DeRaindrop); original [paper, Qian et al., CVPR 2018](https://openaccess.thecvf.com/content_cvpr_2018/html/Qian_Attentive_Generative_Adversarial_CVPR_2018_paper.html). Credit the original dataset and model authors and the PyTorch implementation maintainer. The setup notebook also explored [Hugging Face mirror](https://huggingface.co/datasets/dronefreak/RainDrop) and [MaybeShewill-CV implementation](https://github.com/MaybeShewill-CV/DeRaindrop).
- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics), pretrained yolov8n.pt, COCO weights.

## Reproduce
Use Python 3.13 (original environment), Git and Bash. Install dependencies (CUDA-enabled PyTorch and matching torchvision for GPU).

```bash
pip install -r requirements.txt
bash run_all.sh
```

The command downloads assets into ignored `.work/`, runs inference and writes `results/reproduced/main_results.csv` and supporting tables. If Google Drive download fails, manually extract official test_a.zip and set `TEST_A_DIR=/absolute/path/to/test_a` before running. Set `DEVICE=cpu` for CPU fallback. Seed 42 is initialized and printed; logs are in `.work/experiment.log`. The reproduction script is adapted from notebooks 02 and 03; end-to-end execution has not yet been verified. Dependency versions not recorded in original logs remain unpinned; exact baseline revision and weight hashes from original runs were not recorded. Numerical variation is possible.

## Setup and runtime
Original Colab Tesla T4, PyTorch 2.14.1+cu130, Ultralytics 8.4.220. Test A restoration inference total 20.0499 s (0.3457 s/image); YOLO batch wall time 14.28 s for 174 images. These are separate measured stages, not full setup/download time. CPU Test B sample averaged 28.56 s/image. BGR input /255, top-left crop to multiples of four, full-color PSNR and Gaussian SSIM (sigma 1.5, population covariance). YOLO confidence 0.25, NMS IoU 0.45, size 640; class-aware Hungarian matching at IoU >= 0.50.

## Main results (original Test A notebook runs)
| Metric | Rainy | Restored |
|---|---:|---:|
| PSNR (dB) | 23.8171 | 30.9860 |
| SSIM | 0.8449 | 0.9108 |
| Proxy precision | 0.8033 | 0.8548 |
| Proxy recall | 0.8305 | 0.8983 |
| Proxy F1 | 0.8167 | 0.8760 |
| Mean matched IoU | 0.9464 | 0.9657 |

Detection errors 22 to 15; 10 improved, 44 unchanged, 4 degraded. Wilcoxon p=0.0896, sign test p=0.1796; not significant at 0.05. Proxy metrics are not ground-truth mAP. No internal GAN ablation; only restoration on/off. Test B overlap screening is not proof of independence. GPU quota interrupted extended evaluation.


## Extended Test B Evaluation — Completed

The extended evaluation was completed on 30 November 2026.

A total of 249 paired images were evaluated. After excluding
24 detected overlapping pairs with Test A, an overlap-filtered
subset of 225 image pairs was evaluated separately.

### Restoration Results

| Dataset | Images | Rainy PSNR | Restored PSNR | Rainy SSIM | Restored SSIM |
|---|---:|---:|---:|---:|---:|
| Test A | 58 | 23.8171 | 30.9860 | 0.8449 | 0.9108 |
| Full Test B | 249 | 21.4183 | 24.7537 | 0.7501 | 0.8009 |
| Filtered Test B | 225 | 21.1684 | 24.1728 | 0.7401 | 0.7895 |

### Downstream Object Detection

| Dataset | Rainy Proxy F1 | Restored Proxy F1 |
|---|---:|---:|
| Test A | 0.8167 | 0.8760 |
| Full Test B | 0.7191 | 0.7950 |
| Filtered Test B | 0.7098 | 0.7882 |

On filtered Test B, restoration reduced detection errors
from 148 to 108, representing a 27.03% reduction.

Statistical analysis of paired detection error reductions:

- Wilcoxon p-value: 0.000553
- Sign test p-value: 0.000535
- Bootstrap 95% CI: [0.084444, 0.275556]

### Experimental Figures

![PSNR Comparison](results/test_b/final/psnr_comparison.png)

![SSIM Comparison](results/test_b/final/ssim_comparison.png)

![Proxy F1 Comparison](results/test_b/final/proxy_f1_comparison.png)

### Detailed Results

- [Final tables and figures](results/test_b/final/)
- [Restoration success and failure cases](results/test_b/final/restoration_success_failure.png)
- [Detection success and failure cases](results/test_b/final/detection_success_failure.png)
- [YOLO predictions](results/yolo_test_b/)
- [Experiment log](results/test_b/final/experiment_log.json)

### Hardware and Reproducibility

- Random seed: 42
- GPU: NVIDIA Tesla T4
- Previously restored CPU images: 145
- Newly restored GPU images: 104
- GPU restoration runtime: 53 seconds for 104 images
- YOLO inference runtime: 34.66 seconds for 747 images
- Mean CPU-GPU consistency SSIM: 0.9999998321 (5 samples)

The extended experiment is documented in Notebook 04.

### Limitations

Detection metrics use clean-image YOLO predictions as proxy
references rather than human-annotated ground truth.
Overlap filtering does not guarantee complete dataset independence.
Nighttime and rain-streak performance remain unvalidated.
CPU-GPU consistency was verified on five sampled images.
Exact Test A and Test B YOLO preprocessing equivalence remains
unverified. The original reproduction script has not been
extended to reproduce the new Test B experiments.


## Brightness-Based Robustness Evaluation

The 225 overlap-filtered Test B images were divided into
three equal groups of 75 images based on mean grayscale
brightness of the clean reference images.

| Metric | Low | Medium | High |
|---|---:|---:|---:|
| Image pairs | 75 | 75 | 75 |
| Rainy PSNR | 21.4492 | 20.5392 | 21.5169 |
| Restored PSNR | 24.6915 | 24.9695 | 22.8575 |
| PSNR gain (dB) | 3.2423 | 4.4303 | 1.3406 |
| Rainy SSIM | 0.7376 | 0.7539 | 0.7287 |
| Restored SSIM | 0.7894 | 0.8298 | 0.7492 |
| Rainy Proxy F1 | 0.7640 | 0.6289 | 0.7536 |
| Restored Proxy F1 | 0.8229 | 0.7488 | 0.8030 |
| Detection error reduction | 26.19% | 29.17% | 23.53% |

Restoration improved average PSNR, SSIM and proxy F1
across all three brightness groups. Medium-brightness
images exhibited the largest improvements.

### Brightness Robustness Figures

![PSNR](results/test_b/final/brightness_psnr.png)

![SSIM](results/test_b/final/brightness_ssim.png)

![Proxy F1](results/test_b/final/brightness_proxy_f1.png)

### Detailed Results

- [Brightness evaluation results](results/test_b/final/brightness_robustness_results.csv)
- [Brightness group assignments](results/test_b/final/brightness_group_assignments.csv)
- [Scene brightness analysis](results/test_b/final/scene_brightness_analysis.csv)

### Scientific Limitations

This exploratory evaluation uses relative scene brightness,
not verified day/night labels. Genuine nighttime and
rain-streak removal performance remain unvalidated.
Detection metrics use clean-image YOLO predictions
rather than human-annotated ground truth.


## Reproducibility Verification

The main Test A results were successfully reproduced
in Google Colab using:

```bash
bash run_all.sh
```

All six reported metrics matched the original experimental
results to four decimal places.

The reproduction command covers the main Test A results.
Extended Test B and brightness robustness experiments
are documented separately in Notebook 04.

## AI declaration
OpenAI ChatGPT assisted with code development, debugging, experimental workflow, analysis, documentation and presentation/report preparation. Original experimental inference was executed by the author. The portable reproduction script was AI-assisted and is awaiting end-to-end validation.

