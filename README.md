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

## AI declaration
OpenAI ChatGPT assisted with code development, debugging, experimental workflow, analysis, documentation and presentation/report preparation. Original experimental inference was executed by the author. The portable reproduction script was AI-assisted and is awaiting end-to-end validation.

