# Lightweight SAM 2 Adaptation for Skin Lesion Segmentation

This project studies parameter-efficient adaptation of **SAM 2.1 Hiera Tiny** for ISIC 2018 Task 1 skin-lesion segmentation. Instead of updating the full pretrained model, the experiments insert small residual bottleneck adapters at different locations and with different bottleneck sizes.

The repository contains the ISIC dataset loader, a zero-shot SAM 2 evaluation script, paired-result analysis, and saved artifacts for **eight adapter design experiments**. It also contains a zero-shot baseline. The modified training implementation and trained model checkpoints are not included in this checkout.

## What was tested

Each adapter is a residual bottleneck module of the form `x + Up(GELU(Down(x)))`. The eight runs vary where adapters are inserted and their bottleneck reduction or depth:

1. Reduction 16, after each Hiera block, depth 1
2. Reduction 16, after each Hiera block, depth 2
3. Reduction 16, after each Hiera block, depth 3
4. Reduction 16, after each Hiera stage, depth 1
5. Reduction 16, before each Hiera block, depth 1
6. Reduction 32, after each Hiera block, depth 1
7. Reduction 4, after each Hiera block, depth 1
8. Reduction 8, after each Hiera block, depth 1

The folder names encode these settings. Each experiment directory includes an architecture image (`arch.jpeg` or `arch.png`), a parameter workbook, per-split evaluation CSVs, and prompt visualization samples. Reduction and depth are the labels used in the experiment artifacts; consult the corresponding workbook and architecture image for the exact module layout.

## Test-set results

The following values are means over the 1,000 images in the ISIC test split. IoU and Dice are shown as percentages. The prompt is either a tight ground-truth bounding box or the ground-truth-derived point prompt. The baseline and adapter runs use the saved per-image evaluation CSVs.

| Run | Adapter design | Box IoU | Box Dice | Point IoU | Point Dice |
| --- | --- | ---: | ---: | ---: | ---: |
| Zero-shot baseline | Original SAM 2.1 Hiera Tiny | 78.63 | 86.45 | 56.68 | 67.30 |
| 1 | Reduction 16, after block, depth 1 | 89.25 | 94.11 | 73.31 | 81.34 |
| 2 | Reduction 16, after block, depth 2 | 88.39 | 93.47 | 71.33 | 79.65 |
| 3 | Reduction 16, after block, depth 3 | 88.04 | 93.23 | 70.00 | 78.54 |
| 4 | Reduction 16, after stage, depth 1 | 83.87 | 90.28 | 61.47 | 71.83 |
| 5 | Reduction 16, before blocks, depth 1 | 89.11 | 94.02 | 73.56 | 81.51 |
| 6 | Reduction 32, after block, depth 1 | 86.19 | 91.93 | 65.96 | 75.37 |
| 7 | Reduction 4, after block, depth 1 | **89.91** | **94.52** | **77.11** | **84.90** |
| 8 | Reduction 8, after block, depth 1 | 89.52 | 94.28 | 75.37 | 83.24 |

In these saved runs, reduction 4 after each block has the highest mean test IoU and Dice for both prompt types. These are comparisons on the test split; treat them as reported project results, not as a validation-only model-selection result. Training code, checkpoints, and full run provenance are needed to reproduce them.

## Repository layout

```text
.
├── analysis/
│   └── paired_stats.py
├── results/
│   ├── isic_original/
│   │   └── evaluation/                 Zero-shot baseline CSVs
│   ├── isic_adapter_tiny_reduction16_after_block_depth1/
│   ├── isic_adapter_tiny_reduction16_after_block_depth2/
│   ├── isic_adapter_tiny_reduction16_after_block_depth3/
│   ├── isic_adapter_tiny_reduction16_after_stage_depth1/
│   ├── isic_adapter_tiny_reduction16_before_blocks_depth1/
│   ├── isic_adapter_tiny_reduction32_after_block_depth1/
│   ├── isic_adapter_tiny_reduction4_after_block_depth1/
│   └── isic_adapter_tiny_reduction8_after_block_depth1/
├── baseline_eval.py
├── dataset.py
├── requirements.txt
└── README.md
```

Each adapter experiment's `evaluation/` directory contains `train.csv`, `val.csv`, `test.csv`, and `summary.csv`. Its `samples/` directory contains box-prompt and point-prompt visualizations. The architecture and parameter workbooks are stored at the experiment directory's top level. The baseline stores its split CSVs under `results/isic_original/evaluation/`.

## Setup

Requirements are Python 3.10 or later, PyTorch, SAM 2, the packages in [`requirements.txt`](requirements.txt), and an available SAM 2.1 Hiera Tiny checkpoint. `requirements.txt` pins versions and includes Linux-specific CUDA packages, so review platform compatibility before installing.

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# Linux or macOS: source .venv/bin/activate

python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install "git+https://github.com/facebookresearch/sam2.git"
```

Download `sam2.1_hiera_tiny.pt` using the [official SAM 2 checkpoint instructions](https://github.com/facebookresearch/sam2#download-checkpoints). Checkpoints and datasets are excluded from Git by `.gitignore`.

## Dataset

The project uses ISIC 2018 Task 1 (Lesion Boundary Segmentation): 2,594 training, 100 validation, and 1,000 test images. Place the images and masks in this layout:

```text
data/
├── train/
│   ├── images/ISIC_xxxxxxx.jpg
│   └── masks/ISIC_xxxxxxx_segmentation.png
├── val/
│   ├── images/ISIC_xxxxxxx.jpg
│   └── masks/ISIC_xxxxxxx_segmentation.png
└── test/
    ├── images/ISIC_xxxxxxx.jpg
    └── masks/ISIC_xxxxxxx_segmentation.png
```

Download the dataset from the [ISIC 2018 challenge](https://challenge.isic-archive.com/data/#2018) and follow its license and attribution terms. The project documentation records CC BY-NC, non-commercial academic use, and credits the HAM10000 and MSK sources.

## Run the zero-shot baseline

From the repository root, run a small validation evaluation first:

```bash
python baseline_eval.py --split val --limit 10
```

To evaluate a split with the downloaded checkpoint:

```bash
python baseline_eval.py \
  --split val \
  --checkpoint path/to/sam2.1_hiera_tiny.pt
```

The evaluation script supports box, point, and box-plus-point prompts. See all options with:

```bash
python baseline_eval.py --help
```

## Analyze paired results

`analysis/paired_stats.py` compares two compatible per-image evaluation CSVs, including IoU, Dice, thresholded Jaccard, paired changes, and a Wilcoxon signed-rank test. It also checks prompt-coordinate agreement. NumPy is required.

```bash
python analysis/paired_stats.py \
  --results_dir path/to/evaluation-results \
  --baseline original \
  --model adapter \
  --out path/to/paired_stats.json
```

Use this command with result directories whose CSV naming and columns match the script's expected format. The eight experiment CSVs use `evaluation/test.csv`, `evaluation/val.csv`, and `evaluation/train.csv`; check the analysis script's expected filenames before applying it directly to those directories.

## Reproducibility and data availability

The dataset, pretrained SAM 2 checkpoint, adapter checkpoints, and modified adapter-training code are not included. As a result, this checkout supports inspecting the saved experiment artifacts and running the zero-shot baseline after supplying its dependencies, but it does not contain everything required to retrain the adapters or reproduce all eight adapter runs end to end.

## Team

Kareem Youssry (data and baseline) · Omar Gamal (adapter model and training) · Belal Bahr (evaluation and integration)
