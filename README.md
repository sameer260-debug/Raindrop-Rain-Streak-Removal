# P04. Raindrop and Rain-Streak Removal for Day and Night Outdoor Cameras

**Course:** Computer Vision (UCS532)  
**Submitted by:** Sameer Mathur (1024170132)  
**Submitted to:** Dr. Shailendra Tiwari  
**Institution:** Thapar Institute of Engineering and Technology

---

## 1. Project Overview

Rain significantly degrades outdoor camera imagery through
adherent raindrops, rain streaks, reflections, blurring and
reduced visibility. These degradations can negatively affect
downstream computer vision applications such as object
detection and outdoor surveillance.

This project evaluates pretrained image restoration models
and investigates whether restoration improves downstream
object detection under different rain and illumination
conditions.

### Project Objectives

- Evaluate Attentive GAN for adherent raindrop removal.
- Investigate downstream object detection using YOLOv8n.
- Evaluate generalization across multiple paired datasets.
- Investigate robustness under different scene brightness levels.
- Validate performance on genuine nighttime raindrop imagery.
- Compare Attentive GAN and Restormer for rain-streak removal.
- Perform statistical analysis and qualitative failure analysis.
- Provide reproducible experimental code, results and documentation.

No model retraining or fine-tuning was performed.

---

## 2. Executed Experimental Notebooks

The following notebooks contain the implementation,
saved execution outputs, visualizations and experimental results.

| Notebook | View in Google Colab |
|---|---|
| 01 - Project Setup | [Open in Colab](https://colab.research.google.com/github/sameer260-debug/Raindrop-Rain-Streak-Removal/blob/main/01_Project_Setup.ipynb) |
| 02 - Dataset and Restoration Evaluation | [Open in Colab](https://colab.research.google.com/github/sameer260-debug/Raindrop-Rain-Streak-Removal/blob/main/02_Dataset_and_Restoration_Evaluation.ipynb) |
| 03 - YOLO Object Detection Evaluation | [Open in Colab](https://colab.research.google.com/github/sameer260-debug/Raindrop-Rain-Streak-Removal/blob/main/03_YOLO_Object_Detection_Evaluation.ipynb) |
| 04 - Extended Dataset Evaluation | [Open in Colab](https://colab.research.google.com/github/sameer260-debug/Raindrop-Rain-Streak-Removal/blob/main/04_Extended_Dataset_Evaluation.ipynb) |
| 05 - Nighttime Validation | [Open in Colab](https://colab.research.google.com/github/sameer260-debug/Raindrop-Rain-Streak-Removal/blob/main/05_Nighttime_Validation.ipynb) |
| 06 - Rain-Streak Validation | [Open in Colab](https://colab.research.google.com/github/sameer260-debug/Raindrop-Rain-Streak-Removal/blob/main/06_Rainstreak_Validation.ipynb) |

**Note:** Due to embedded experimental images and saved
execution outputs, GitHub's notebook preview may fail to
render large notebooks. Use the Google Colab links above
to access the notebooks and saved results.

---

## 3. Methodology

### Restoration Models

**Attentive GAN**

A pretrained attention-based generative adversarial network
designed for adherent raindrop removal.

**Restormer**

A pretrained transformer-based image restoration model.
The deraining checkpoint is used for rain-streak removal.

**YOLOv8n**

A fixed pretrained COCO object detector used to evaluate
downstream detection consistency before and after restoration.

### Experimental Pipeline

```text
Rainy input
    |
    +----> YOLOv8n ----> Rainy predictions
    |
    +----> Image restoration
              |
              +----> PSNR and SSIM evaluation
              |
              +----> YOLOv8n ----> Restored predictions

Clean reference
    |
    +----> YOLOv8n ----> Proxy reference predictions
                              |
                              v
                   Class-aware detection matching
                              |
                              v
                 Precision, Recall, F1 and IoU
```

Clean-image YOLO predictions are used as proxy references.
They are not human-annotated ground-truth bounding boxes.

---

## 4. Datasets and Evaluation Subsets

| Dataset | Evaluated pairs | Purpose |
|---|---:|---|
| Raindrop Test A | 58 | Main restoration and detection benchmark |
| Full Raindrop Test B | 249 | Extended evaluation |
| Filtered Raindrop Test B | 225 | Overlap-filtered evaluation |
| RaindropClarity Nighttime | 100 | Nighttime generalization |
| Rain100H | 100 | Synthetic heavy rain-streak validation |

Filtered Test B is a subset of Full Test B and must not
be counted as an additional independent dataset.

### 4.1 Raindrop Dataset

- [Official dataset download folder](https://drive.google.com/drive/folders/1e7R76s6vwUJxILOcAsthgDLPSnOrQ49K)
- [Original Attentive GAN paper](https://openaccess.thecvf.com/content_cvpr_2018/html/Qian_Attentive_Generative_Adversarial_CVPR_2018_paper.html)
- Test A: all 58 available PNG pairs, IDs 0–57.
- Test B: all 249 extracted image pairs.
- 24 detected overlapping pairs were excluded from Test B
  to create the filtered subset of 225 pairs.
- Overlap screening used perceptual similarity analysis.
- No random train/test split was performed.

### 4.2 RaindropClarity Nighttime Dataset

- [Dataset repository](https://huggingface.co/datasets/JacobLinCool/RaindropClarity)
- NightRainDrop_Train contains 8,655 images per condition:
  Drop, Clear and Blur.
- The public nighttime test directory contains 1,089
  rainy images without paired clean references in the
  inspected repository structure.
- A reproducible subset of 100 paired Drop/Clear images
  was selected from NightRainDrop_Train.
- One image pair was selected per scene across 100 scenes.
- Random seed: 42.
- No training was performed on this subset.

This is a paired nighttime generalization experiment,
not an evaluation on the official nighttime test split.

### 4.3 Rain100H Dataset

- [Restormer deraining dataset instructions](https://github.com/swz30/Restormer/tree/main/Deraining)
- Synthetic heavy rain-streak benchmark.
- 100 rainy images and 100 corresponding clean references.
- All 100 matched image pairs were evaluated.
- Rainy input, Attentive GAN and Restormer were compared.
- No retraining or fine-tuning was performed.

Datasets are not redistributed in this repository.

---

## 5. Installation and Reproducibility

### Requirements

- Python 3.13 (original experimental environment)
- Git
- Bash
- PyTorch
- torchvision
- Ultralytics
- OpenCV
- NumPy
- pandas
- SciPy
- scikit-image
- Matplotlib
- einops
- tqdm
- CUDA-compatible GPU recommended

Install the main reproduction dependencies:

```bash
pip install -r requirements.txt
```

Use CUDA-enabled PyTorch and a compatible torchvision
installation when running on GPU.

### One-Command Reproduction

```bash
bash run_all.sh
```

This command reproduces the main Test A restoration and
downstream object detection results.

The reproduction script downloads the required assets
into the ignored `.work/` directory, runs inference,
and generates:

```text
results/reproduced/main_results.csv
```

Supporting tables are also generated.

The experiment log is saved to:

```text
.work/experiment.log
```

If automatic Google Drive download fails, manually extract
the official Test A dataset and specify its location:

```bash
TEST_A_DIR=/absolute/path/to/test_a bash run_all.sh
```

For CPU execution:

```bash
DEVICE=cpu bash run_all.sh
```

### Reproducibility Verification

The main Test A experiment was successfully reproduced
in Google Colab using `bash run_all.sh`.

All six reported main metrics matched the original
experimental results to four decimal places.

Random seed 42 is initialized and printed.

The one-command reproduction covers Test A.
Extended Test B, brightness robustness, nighttime
validation and rain-streak validation are documented
in Notebooks 04, 05 and 06 respectively.

Exact baseline repository revisions and original checkpoint
hashes were not recorded for all experiments. Dependency
versions unavailable in the original logs remain unpinned.
Numerical variation across environments is possible.

---

## 6. Experimental Setup

### Hardware and Software

| Component | Configuration |
|---|---|
| Platform | Google Colab |
| GPU | NVIDIA Tesla T4 |
| CPU | Used for partial Test B restoration |
| Python | 3.13 in original environment |
| PyTorch | 2.14.1+cu130 in original environment |
| Ultralytics | 8.4.220 in original environment |
| Random seed | 42 |
| Training | None |
| Evaluation | Pretrained model inference |

Later notebook-specific software versions are recorded
in their experiment logs.

### Evaluation Configuration

| Parameter | Value |
|---|---|
| Object detector | YOLOv8n |
| Detector input size | 640 |
| Confidence threshold | 0.25 |
| NMS IoU threshold | 0.45 |
| Proxy matching IoU threshold | 0.50 |
| Matching method | Class-aware one-to-one Hungarian matching |
| Restoration metrics | PSNR and SSIM |
| Detection metrics | Proxy precision, recall, F1 and matched IoU |
| Statistical tests | Wilcoxon signed-rank and sign test |
| Bootstrap resamples | 10,000 in later statistical experiments |

Attentive GAN preprocessing uses BGR images normalized
to [0,1], with top-left cropping to multiples of four.

Restormer uses its model-specific preprocessing and
padding requirements, as documented in Notebook 06.

The original Test A evaluation uses full-color PSNR
and Gaussian SSIM with sigma 1.5 and population covariance.

---

## 7. Main Results — Test A

All 58 paired images were evaluated.

| Metric | Rainy | Restored |
|---|---:|---:|
| PSNR (dB) | 23.8171 | 30.9860 |
| SSIM | 0.8449 | 0.9108 |
| Proxy precision | 0.8033 | 0.8548 |
| Proxy recall | 0.8305 | 0.8983 |
| Proxy F1 | 0.8167 | 0.8760 |
| Mean matched IoU | 0.9464 | 0.9657 |

### Key Findings

- PSNR improvement: approximately 7.17 dB.
- SSIM improvement: 0.0659.
- Proxy F1 improvement: 0.0593.
- Detection errors decreased from 22 to 15.
- Relative detection error reduction: 31.82%.
- PSNR improved on all 58 images.

### Detection Error Analysis

| Outcome | Images |
|---|---:|
| Improved | 10 |
| Unchanged | 44 |
| Degraded | 4 |

| Statistical test | Result |
|---|---:|
| Wilcoxon p-value | 0.0896 |
| Sign test p-value | 0.1796 |

The detection error reduction was not statistically
significant at the 0.05 significance level.

The main ablation compares restoration ON versus OFF.
It is not an internal GAN architecture ablation.

---

## 8. Extended Test B Evaluation

Completed on 30 November 2026.

A total of 249 paired images were evaluated.
After excluding 24 detected overlapping pairs with Test A,
225 overlap-filtered image pairs were analyzed separately.

### Restoration and Detection Results

| Dataset | Images | Rainy PSNR | Restored PSNR | Rainy SSIM | Restored SSIM | Rainy F1 | Restored F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Test A | 58 | 23.8171 | 30.9860 | 0.8449 | 0.9108 | 0.8167 | 0.8760 |
| Full Test B | 249 | 21.4183 | 24.7537 | 0.7501 | 0.8009 | 0.7191 | 0.7950 |
| Filtered Test B | 225 | 21.1684 | 24.1728 | 0.7401 | 0.7895 | 0.7098 | 0.7882 |

On filtered Test B, detection errors decreased from
148 to 108, representing a 27.03% reduction.

### Statistical Analysis — Filtered Test B

| Metric | Result |
|---|---:|
| Wilcoxon p-value | 0.000553 |
| Sign test p-value | 0.000535 |
| Bootstrap 95% CI | [0.084444, 0.275556] |

The paired detection error reduction was statistically
significant at the 0.05 significance level.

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

### CPU-GPU Consistency

- CPU-restored images: 145.
- GPU-restored images: 104.
- CPU-GPU consistency evaluated on five sampled images.
- Mean CPU-GPU SSIM: 0.9999998321.

Overlap filtering does not guarantee complete dataset
independence. Exact Test A and Test B YOLO preprocessing
equivalence remains unverified.

---

## 9. Brightness-Based Robustness Evaluation

The 225 overlap-filtered Test B images were divided into
three equal groups of 75 images using mean grayscale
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
across all three brightness groups.

Medium-brightness images exhibited the largest improvements.

### Experimental Figures

![Brightness PSNR](results/test_b/final/brightness_psnr.png)

![Brightness SSIM](results/test_b/final/brightness_ssim.png)

![Brightness Proxy F1](results/test_b/final/brightness_proxy_f1.png)

### Detailed Results

- [Brightness evaluation results](results/test_b/final/brightness_robustness_results.csv)
- [Brightness group assignments](results/test_b/final/brightness_group_assignments.csv)
- [Scene brightness analysis](results/test_b/final/scene_brightness_analysis.csv)

Relative scene brightness is not equivalent to verified
daytime and nighttime labels. Genuine nighttime imagery
is evaluated separately in Notebook 05.

---

## 10. Nighttime Raindrop Validation

A reproducible subset of 100 paired nighttime images
from 100 scenes was evaluated using the pretrained
Attentive GAN model.

All 100 image pairs were processed successfully.

### Restoration Results

| Metric | Rainy | Restored |
|---|---:|---:|
| PSNR (dB) | 21.9344 | 21.5651 |
| SSIM | 0.6174 | 0.6198 |

- Mean PSNR gain: -0.3692 dB.
- Mean SSIM gain: +0.0024.
- PSNR improved on 30 images and degraded on 70.
- SSIM improved on 54 images and degraded on 46.

### Downstream Detection Results

| Metric | Rainy | Restored |
|---|---:|---:|
| Proxy precision | 0.2308 | 0.2105 |
| Proxy recall | 0.1277 | 0.1702 |
| Proxy F1 | 0.1644 | 0.1882 |
| Mean matched IoU | 0.9234 | 0.9272 |
| Detection errors | 61 | 69 |

### Statistical Analysis

| Metric | Result |
|---|---:|
| Improved images | 8 |
| Unchanged images | 76 |
| Degraded images | 16 |
| Mean error reduction | -0.08 |
| Wilcoxon p-value | 0.146471 |
| Sign test p-value | 0.151590 |
| Bootstrap 95% CI | [-0.19, 0.03] |

### Interpretation

Attentive GAN demonstrated limited nighttime generalization.

Although proxy recall and F1 increased slightly,
average PSNR and proxy precision decreased.
Total detection errors increased from 61 to 69.

The statistical tests do not establish a significant
improvement in nighttime detection error reduction.

Nighttime illumination, reflections, glare and complex
raindrop appearances remain challenging for the
pretrained restoration model.

### Experimental Figures

![Nighttime Restoration Cases](results/nighttime/final/nighttime_restoration_success_failure.png)

![Nighttime Detection Cases](results/nighttime/final/nighttime_detection_success_failure.png)

### Cross-Dataset Comparison

![Cross-Dataset PSNR](results/nighttime/final/cross_dataset_psnr.png)

![Cross-Dataset SSIM](results/nighttime/final/cross_dataset_ssim.png)

![Cross-Dataset Proxy F1](results/nighttime/final/cross_dataset_f1.png)

### Detailed Results

- [Nighttime final results](results/nighttime/final/)
- [Restoration metrics](results/nighttime/metrics/nighttime_restoration_metrics.csv)
- [Subset manifest](results/nighttime/metrics/nighttime_subset_manifest.csv)
- [Detection summary](results/nighttime/final/nighttime_detection_summary.csv)
- [Statistical results](results/nighttime/final/nighttime_statistical_results.csv)
- [Experiment log](results/nighttime/final/nighttime_experiment_log.json)

---

## 11. Rain-Streak Validation — Rain100H

The Rain100H benchmark was used to compare the
raindrop-specific Attentive GAN model against
the rain-streak restoration model Restormer.

All 100 paired images were successfully evaluated.

### Final Comparative Results

| Metric | Rainy input | Attentive GAN | Restormer |
|---|---:|---:|---:|
| PSNR (dB) | 12.1255 | 12.0135 | 29.5036 |
| SSIM | 0.3437 | 0.3326 | 0.8879 |
| Proxy precision | 0.4505 | 0.4330 | 0.8034 |
| Proxy recall | 0.2291 | 0.2346 | 0.7989 |
| Proxy F1 | 0.3037 | 0.3043 | 0.8011 |
| Mean matched IoU | 0.9014 | 0.8919 | 0.9355 |
| Detection errors | 188 | 192 | 71 |
| Mean GPU time/image (s) | N/A | 0.1562 | 0.5405 |

### Model Complexity

| Model | Parameters |
|---|---:|
| Attentive GAN | 6,244,362 |
| Restormer | 26,126,644 |

### Key Findings

- Restormer improved PSNR by approximately 17.378 dB.
- SSIM improved by 0.5442.
- Proxy F1 improved by 0.4974.
- Detection errors decreased from 188 to 71.
- Relative detection error reduction: 62.23%.
- Restormer improved PSNR on all 100 images.
- Attentive GAN improved PSNR on only 42 images.
- Restormer required approximately 3.46 times the
  mean GPU inference time of Attentive GAN.

### Statistical Analysis

| Comparison | Improved | Unchanged | Degraded | Mean error reduction | Wilcoxon p | Sign test p |
|---|---:|---:|---:|---:|---:|---:|
| Rainy vs GAN | 7 | 80 | 13 | -0.04 | 0.386107 | 0.263176 |
| Rainy vs Restormer | 57 | 32 | 11 | 1.17 | <0.000001 | <0.000001 |
| GAN vs Restormer | 60 | 30 | 10 | 1.21 | <0.000001 | <0.000001 |

Very small p-values were displayed as 0.000000
in the notebook's rounded statistical output.

### Bootstrap 95% Confidence Intervals

| Comparison | Confidence interval |
|---|---|
| Rainy vs GAN | [-0.15, 0.08] |
| Rainy vs Restormer | [0.76, 1.61] |
| GAN vs Restormer | [0.83975, 1.60] |

Restormer achieved statistically significant detection
error reductions compared with both rainy inputs and
Attentive GAN on Rain100H.

### Interpretation

Adherent raindrops and rain streaks represent different
image degradation mechanisms.

The raindrop-specific Attentive GAN did not provide
meaningful rain-streak restoration improvements.

Restormer achieved substantially better restoration
and downstream proxy detection results on Rain100H.

These findings support degradation-specific model selection.
They do not establish that one model is universally
superior across all weather conditions.

### Detailed Results

- [Final rain-streak tables and figures](results/rainstreak/final/)
- [Restoration metrics](results/rainstreak/metrics/)
- [YOLO predictions](results/rainstreak/yolo/)
- [Experimental figures](results/rainstreak/figures/)
- [Experiment log](results/rainstreak/final/rain100h_experiment_log.json)

---

## 12. Overall Cross-Dataset Results

| Dataset | Images | Model | Rainy PSNR | Restored PSNR | Rainy SSIM | Restored SSIM | Rainy F1 | Restored F1 |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| Test A | 58 | Attentive GAN | 23.8171 | 30.9860 | 0.8449 | 0.9108 | 0.8167 | 0.8760 |
| Full Test B | 249 | Attentive GAN | 21.4183 | 24.7537 | 0.7501 | 0.8009 | 0.7191 | 0.7950 |
| Filtered Test B | 225 | Attentive GAN | 21.1684 | 24.1728 | 0.7401 | 0.7895 | 0.7098 | 0.7882 |
| Nighttime | 100 | Attentive GAN | 21.9344 | 21.5651 | 0.6174 | 0.6198 | 0.1644 | 0.1882 |
| Rain100H | 100 | Attentive GAN | 12.1255 | 12.0135 | 0.3437 | 0.3326 | 0.3037 | 0.3043 |
| Rain100H | 100 | Restormer | 12.1255 | 29.5036 | 0.3437 | 0.8879 | 0.3037 | 0.8011 |

The results demonstrate that restoration effectiveness
depends strongly on the degradation type and illumination
conditions.

---

## 13. Hardware and Runtime Analysis

All GPU experiments were performed on NVIDIA Tesla T4.

| Experiment | Workload | Measured runtime |
|---|---|---:|
| Test A restoration inference | 58 images | 20.0499 s |
| Test A YOLO inference | 174 images | 14.28 s |
| Test B GPU restoration | 104 images | 53 s |
| Test B YOLO inference | 747 images | 34.66 s |
| Nighttime restoration and evaluation | 100 images | 64.86 s |
| Nighttime YOLO inference | 300 images | 8.08 s |
| Rain100H comparative restoration | 100 pairs, two models | 88.66 s |
| Rain100H YOLO inference | 400 images | 11.19 s |

### Mean Inference Time

| Experiment | Seconds/image |
|---|---:|
| Test A Attentive GAN | 0.3457 |
| Test B CPU restoration sample | 28.56 |
| Nighttime Attentive GAN | 0.3364 |
| Rain100H Attentive GAN | 0.1562 |
| Rain100H Restormer | 0.5405 |
| Nighttime YOLO | 0.0269 |
| Rain100H YOLO | 0.0280 |

These values represent measured experimental stages.
They exclude some setup, download and visualization costs.

Runtime comparisons across datasets should be interpreted
carefully because image resolutions and timing scopes differ.

Real-time video performance was not established.

---

## 14. Repository Structure

```text
Raindrop-Rain-Streak-Removal/
|
|-- 01_Project_Setup.ipynb
|-- 02_Dataset_and_Restoration_Evaluation.ipynb
|-- 03_YOLO_Object_Detection_Evaluation.ipynb
|-- 04_Extended_Dataset_Evaluation.ipynb
|-- 05_Nighttime_Validation.ipynb
|-- 06_Rainstreak_Validation.ipynb
|
|-- scripts/
|
|-- results/
|   |-- figures/
|   |-- logs/
|   |-- tables/
|   |-- test_b/
|   |-- yolo_test_b/
|   |-- nighttime/
|   |   |-- figures/
|   |   |-- final/
|   |   |-- logs/
|   |   |-- metrics/
|   |   |-- yolo/
|   |-- rainstreak/
|   |   |-- figures/
|   |   |-- final/
|   |   |-- metrics/
|   |   |-- logs/
|   |   |-- yolo/
|   |-- main_results.csv
|   |-- README.md
|
|-- requirements.txt
|-- run_all.sh
|-- .gitignore
|-- README.md
```

The results directory contains experimental figures,
quantitative tables, statistical analyses, prediction
records and experiment logs.

Raw datasets and pretrained checkpoints are excluded
from the repository.

---

## 15. Pretrained Model Checkpoints

Download links are provided instead of redistributing
model checkpoints.

| Model | Checkpoint | Source |
|---|---|---|
| Attentive GAN | gen.pkl | [DeRaindrop repository](https://github.com/rui1996/DeRaindrop/tree/master/weights) |
| Restormer | deraining.pth | [Official checkpoint](https://github.com/swz30/Restormer/releases/download/v1.0/deraining.pth) |
| YOLOv8n | yolov8n.pt | [Ultralytics checkpoint](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov8n.pt) |

Restormer checkpoint size: approximately 99.85 MB.

All pretrained model and dataset ownership remains
with the respective original authors.

---

## 16. Qualitative Analysis and Failure Cases

### Raindrop Restoration

Attentive GAN improved average image quality and
downstream detection consistency on Test A and Test B.

Some images exhibited residual raindrops, incomplete
restoration or degraded detection predictions.

### Nighttime Restoration

Nighttime scenes contain difficult illumination,
reflections, glare and low-contrast regions.

The pretrained Attentive GAN sometimes failed to remove
raindrops or introduced additional detection inconsistencies.

### Rain-Streak Restoration

Restormer substantially reduced synthetic rain streaks
in Rain100H.

However, difficult examples showed residual smoothing,
colour distortions and imperfect texture reconstruction.

Despite improving PSNR on all 100 Rain100H images,
Restormer increased proxy detection errors on 11 images
relative to rainy inputs.

Restoration quality improvements do not guarantee
improved detection performance on every image.

---

## 17. Limitations

- Detection metrics use clean-image YOLO predictions
  rather than human-annotated ground truth.
- Proxy F1 must not be interpreted as ground-truth mAP.
- No model training or fine-tuning was performed.
- The restoration ON/OFF comparison is a pipeline-level
  ablation, not an internal architecture ablation.
- Test B overlap filtering does not guarantee complete
  dataset independence.
- CPU-GPU consistency was verified on only five samples.
- Exact preprocessing equivalence across all original
  experiments has not been fully established.
- The nighttime subset was selected from the paired
  training directory of an external dataset, rather
  than its official unpaired test directory.
- Nighttime generalization remains limited.
- Rain100H contains synthetic rain streaks.
- Real nighttime rain-streak performance remains unverified.
- Combined raindrop and rain-streak degradation was
  not explicitly evaluated.
- Automatic degradation classification and model routing
  were not implemented.
- Real-time video and temporal consistency were not evaluated.
- The one-command reproduction currently covers Test A only.
- Exact checkpoint hashes and repository revisions were
  not recorded for all original runs.

---

## 18. Conclusion and Future Work

The experimental results establish that pretrained
restoration can improve image quality and downstream
proxy detection consistency under suitable conditions.

Attentive GAN performed effectively on the original
raindrop benchmarks, including the extended Test B
and brightness robustness experiments.

However, its nighttime generalization was limited,
and it was ineffective for synthetic heavy rain streaks.

Restormer demonstrated substantially stronger performance
on Rain100H, achieving a PSNR of 29.5036 dB and a
proxy F1 of 0.8011.

These results motivate degradation-aware restoration
rather than applying a single pretrained model
indiscriminately across all weather conditions.

### Future Work

- Nighttime-specific model fine-tuning.
- Automatic raindrop and rain-streak classification.
- Adaptive restoration model selection.
- Evaluation on combined rain degradations.
- Real nighttime rain-streak validation.
- Human-annotated object detection evaluation.
- Video restoration and temporal consistency.
- Lightweight deployment and runtime optimization.

---

## 19. References and Credits

### Attentive GAN

Rui Qian, Robby T. Tan, Wenhan Yang, Jiajun Su,
and Jiaying Liu.

**Attentive Generative Adversarial Network for Raindrop
Removal from a Single Image.**

CVPR, 2018.

- [Original paper](https://openaccess.thecvf.com/content_cvpr_2018/html/Qian_Attentive_Generative_Adversarial_CVPR_2018_paper.html)
- [Reused PyTorch implementation and checkpoint](https://github.com/rui1996/DeRaindrop)
- [Original paired raindrop dataset](https://drive.google.com/drive/folders/1e7R76s6vwUJxILOcAsthgDLPSnOrQ49K)

The project setup also explored:

- [MaybeShewill-CV DeRaindrop implementation](https://github.com/MaybeShewill-CV/DeRaindrop)
- [Hugging Face RainDrop dataset mirror](https://huggingface.co/datasets/dronefreak/RainDrop)

### Restormer

Syed Waqas Zamir, Aditya Arora, Salman Khan,
Munawar Hayat, Fahad Shahbaz Khan and Ming-Hsuan Yang.

**Restormer: Efficient Transformer for High-Resolution
Image Restoration.**

CVPR, 2022.

- [Paper](https://arxiv.org/abs/2111.09881)
- [Official implementation](https://github.com/swz30/Restormer)
- [Official deraining checkpoint](https://github.com/swz30/Restormer/releases/download/v1.0/deraining.pth)

### Rain100H

Wenhan Yang et al.

**Deep Joint Rain Detection and Removal from a Single Image.**

CVPR, 2017.

- [Paper](https://openaccess.thecvf.com/content_cvpr_2017/html/Yang_Deep_Joint_Rain_CVPR_2017_paper.html)
- [Benchmark download instructions](https://github.com/swz30/Restormer/tree/main/Deraining)

### RaindropClarity

Credit is given to the original RaindropClarity dataset
authors and the maintainers of its public dataset repository.

- [RaindropClarity dataset repository](https://huggingface.co/datasets/JacobLinCool/RaindropClarity)

### YOLOv8 and COCO

Credit is given to Ultralytics for the YOLOv8 implementation
and pretrained YOLOv8n checkpoint, and to the COCO dataset
authors for the detector's original training dataset.

- [Ultralytics repository](https://github.com/ultralytics/ultralytics)
- [YOLOv8n checkpoint](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov8n.pt)
- [COCO dataset](https://cocodataset.org/)

All reused models, datasets and checkpoints are credited
to their respective authors.

The project contribution consists of experimental integration,
comparative evaluation, downstream detection analysis,
statistical testing, robustness evaluation, failure analysis
and reproducibility documentation.

---

## 20. Generative AI Declaration

OpenAI ChatGPT was used to assist with code development,
debugging, experimental workflow design, statistical analysis,
documentation and preparation of the presentation and report.

The experimental code was executed by the author, and
the reported numerical results were obtained from actual
model inference and evaluation.

The AI-assisted portable reproduction script was successfully
executed in Google Colab and reproduced the six main Test A
metrics to four decimal places.

Reused models, datasets, checkpoints and baseline
implementations are acknowledged in the references
and repository documentation.

---

**Academic project — Computer Vision UCS532**

**Thapar Institute of Engineering and Technology**
