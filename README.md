# sam2-lightweight-adaptation

A parameter-efficient approach to adapting SAM 2 for domain-specific image segmentation using lightweight trainable components while preserving pretrained weights.

CSE681 (Advanced Digital Image and Video Processing) team project: **SAM 2.1 Hiera Tiny + per-block residual bottleneck adapters, evaluated on ISIC 2018 Task 1 (skin-lesion segmentation)** against zero-shot SAM 2 with box and point prompts.

## Method in one paragraph

All pretrained SAM 2.1 Hiera Tiny weights are frozen. A residual bottleneck adapter
(`x + Up(GELU(Down(x)))`, hidden width `max(dim/16, 8)`, up-projection zero-initialized) is inserted after
each of the 12 Hiera blocks. Only the adapters are trained: **292,232 trainable parameters** vs. ~39.0 M frozen.

| Stage | Blocks | Width | Bottleneck | Adapter params |
|---|---|---|---|---|
| 1 | 1 | 96 | 8 | 1,640 |
| 2 | 2 | 192 | 12 | 9,624 |
| 3 | 7 | 384 | 24 | 131,880 |
| 4 | 2 | 768 | 48 | 149,088 |

## Current results (epoch-8 checkpoint, ISIC 2018 test set, 1,000 images)

| Prompt | Model | Mean IoU | Mean Dice | Thresholded Jaccard | Images improved | Wilcoxon p |
|---|---|---|---|---|---|---|
| Box | SAM 2.1-T (zero-shot) | 78.63 | 86.45 | 72.90 | | |
| Box | + Adapters | **89.25** | **94.11** | **88.73** | 86.8% | 4.5e-127 |
| Point | SAM 2.1-T (zero-shot) | 56.68 | 67.30 | 38.99 | | |
| Point | + Adapters | **73.31** | **81.34** | **64.51** | 82.3% | 1.3e-91 |

Prompts are derived from the ground-truth mask: the **box** is the tight GT bounding box (no padding);
the **point** prompt is one positive point inside the lesion plus one negative point outside it. Both models
receive identical prompt coordinates for every image. Metrics are per-image means; thresholded Jaccard is the
ISIC 2018 challenge metric (IoU < 0.65 counts as 0). Results are preliminary (training scheduled for 40
epochs; this is the epoch-8 checkpoint).

## Repository layout

```
dataset.py                       ISIC 2018 PyTorch dataset (expects the data/ layout below)
baseline_eval.py                 Zero-shot SAM 2 evaluation (box / point / box+point prompts)
analysis/paired_stats.py         Paired comparison of two runs: IoU/Dice, thresholded Jaccard, Wilcoxon test
results/isic_adapter_tiny_epoch8/
    <split>_original.csv         Per-image IoU/Dice + prompt coordinates, zero-shot SAM 2.1-T
    <split>_epoch8.csv           Same for SAM 2.1-T + adapters (epoch 8)
    summary.csv                  Mean IoU/Dice per split and prompt
    paired_stats.json            Output of analysis/paired_stats.py
    run_spec.json                Evaluation settings (checkpoints, prompt definitions, split sizes)
    qualitative_test_box_prompts.jpg   Six random test images, original vs. adapter (box prompts)
    training/                    Training config (config.yaml, config_resolved.yaml) and per-epoch losses
```

The adapter training code (a modified copy of the SAM 2 training pipeline, run on Colab) and the model
checkpoint are not in this repository yet; the checkpoint (~160 MB) exceeds GitHub's file-size limit.

## Setup

Python 3.10+.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
pip install "git+https://github.com/facebookresearch/sam2.git"   # SAM 2 itself
```

Download the SAM 2.1 Hiera Tiny checkpoint (`sam2.1_hiera_tiny.pt`) from the
[SAM 2 repository](https://github.com/facebookresearch/sam2#download-checkpoints).

`analysis/paired_stats.py` needs only `numpy`.

## Data

ISIC 2018 Task 1 (Lesion Boundary Segmentation): 2,594 train / 100 validation / 1,000 test images with
ground-truth masks, from the [ISIC 2018 challenge](https://challenge.isic-archive.com/data/#2018).
License: CC-BY-NC (non-commercial academic use). Attribution: HAM10000 dataset © ViDIR Group, Department of
Dermatology, Medical University of Vienna ([doi:10.1038/sdata.2018.161](https://doi.org/10.1038/sdata.2018.161));
MSK dataset © Anonymous ([arXiv:1710.05006](https://arxiv.org/abs/1710.05006),
[arXiv:1902.03368](https://arxiv.org/abs/1902.03368)).

Expected layout (`data/` is git-ignored):

```
data/<split>/images/ISIC_xxxxxxx.jpg
data/<split>/masks/ISIC_xxxxxxx_segmentation.png      # split = train | val | test
```

## Usage

Zero-shot baseline:

```bash
python baseline_eval.py --split val --limit 10        # smoke test
python baseline_eval.py --split val --checkpoint path/to/sam2.1_hiera_tiny.pt
```

Paired statistics from the stored per-image results:

```bash
python analysis/paired_stats.py --results_dir results/isic_adapter_tiny_epoch8 \
    --baseline original --model epoch8 --out results/isic_adapter_tiny_epoch8/paired_stats.json
```

## Team

Kareem Youssry (data & baseline) · Omar Gamal (adapter model & training) · Belal Bahr (evaluation & integration)
