# Lightweight SAM 2 Adaptation for Skin Lesion Segmentation

## Project Overview

This project investigates **parameter-efficient fine-tuning (PEFT)** of SAM 2.1 Hiera Tiny for skin lesion segmentation using the ISIC 2018 Task 1 dataset.

Rather than fine-tuning the entire pretrained model, we explore lightweight residual bottleneck adapters integrated at different locations within the Hiera image encoder. The experiments systematically investigate how adapter placement, bottleneck reduction, and module depth affect segmentation performance.

The primary objective is to improve zero-shot segmentation performance while introducing only a limited number of additional trainable parameters.

## Repository Contents

This repository includes:

- ISIC 2018 dataset loading and preprocessing utilities.
- A zero-shot SAM 2 evaluation pipeline.
- Eight adapter architecture experiment result sets.
- Per-split evaluation metrics and summary files.
- Visual comparisons of box-prompt and point-prompt predictions.
- Parameter analysis workbooks and architecture diagrams.
- Statistical analysis utilities for paired model comparisons.

**Important:** The modified adapter-training implementation and trained adapter checkpoints are not included in this repository. The original SAM 2 zero-shot baseline is provided for independent evaluation.

---

## Experimental Methodology

### Adapter Architecture

Each adapter follows a residual bottleneck design:

```text
Adapter(x) = x + Up(GELU(Down(x)))
```

The architecture consists of:

1. **Down-projection:** Reduces the input feature dimension to a smaller bottleneck representation.
2. **Non-linearity:** Applies GELU activation.
3. **Up-projection:** Projects the bottleneck features back to the original dimension.
4. **Residual connection:** Adds the adapter output to the original input features.

This design allows the model to learn task-specific representations while keeping the pretrained backbone unchanged.

### Experimental Configurations

Eight adapter configurations were evaluated, varying their insertion locations, bottleneck reduction factors, and depths.

| Run | Insertion Location | Reduction | Depth |
|---|---|---:|---:|
| 1 | After each Hiera block | 16 | 1 |
| 2 | After each Hiera block | 16 | 2 |
| 3 | After each Hiera block | 16 | 3 |
| 4 | After each Hiera stage | 16 | 1 |
| 5 | Before each Hiera block | 16 | 1 |
| 6 | After each Hiera block | 32 | 1 |
| 7 | After each Hiera block | 4 | 1 |
| 8 | After each Hiera block | 8 | 1 |

Each experiment directory contains its corresponding architecture diagram (`arch.jpeg` or `arch.png`), parameter workbook, evaluation CSV files, and prediction visualizations.

The experiment directory names encode the corresponding configuration. For implementation-specific details, refer to the architecture diagram and parameter workbook associated with each run.

---

## Experimental Results

### Test-Set Performance

All reported metrics represent the mean performance across the **1,000 images in the ISIC 2018 test split**.

Results are reported using two prompting strategies:

- **Box Prompt:** A tight ground-truth bounding box.
- **Point Prompt:** A point prompt derived from the ground-truth mask.

IoU and Dice scores are expressed as percentages.

| Configuration | Box IoU | Box Dice | Point IoU | Point Dice |
|---|---:|---:|---:|---:|
| Zero-shot Baseline | 78.63 | 86.45 | 56.68 | 67.30 |
| Reduction 16 – After Block – Depth 1 | 89.25 | 94.11 | 73.31 | 81.34 |
| Reduction 16 – After Block – Depth 2 | 88.39 | 93.47 | 71.33 | 79.65 |
| Reduction 16 – After Block – Depth 3 | 88.04 | 93.23 | 70.00 | 78.54 |
| Reduction 16 – After Stage – Depth 1 | 83.87 | 90.28 | 61.47 | 71.83 |
| Reduction 16 – Before Blocks – Depth 1 | 89.11 | 94.02 | 73.56 | 81.51 |
| Reduction 32 – After Block – Depth 1 | 86.19 | 91.93 | 65.96 | 75.37 |
| **Reduction 4 – After Block – Depth 1** | **89.91** | **94.52** | **77.11** | **84.90** |
| Reduction 8 – After Block – Depth 1 | 89.52 | 94.28 | 75.37 | 83.24 |

### Key Findings

The experimental results reveal several important observations:

- **Adapter integration substantially improves segmentation performance:** All eight adapter configurations outperform the original zero-shot baseline across both prompting strategies.
- **Bottleneck size matters:** Among the tested reduction factors, reduction 4 achieves the highest overall performance.
- **Adapter placement influences performance:** Inserting adapters after individual Hiera blocks generally performs better than inserting them after entire stages.
- **Increasing adapter depth does not necessarily improve performance:** For the reduction-16 configurations, increasing depth from 1 to 3 results in progressively lower scores.
- **Prompt sensitivity remains important:** Adapter-based adaptation produces particularly substantial improvements under point prompting.

### Best-Performing Configuration

The strongest results were obtained using **reduction-4 adapters inserted after every Hiera block with depth 1**.

| Metric | Zero-shot Baseline | Best Adapter | Improvement |
|---|---:|---:|---:|
| Box IoU | 78.63% | 89.91% | +11.28 pp |
| Box Dice | 86.45% | 94.52% | +8.07 pp |
| Point IoU | 56.68% | 77.11% | +20.43 pp |
| Point Dice | 67.30% | 84.90% | +17.60 pp |

These findings indicate that lightweight adapter integration can substantially improve SAM 2.1's segmentation performance without requiring full-model fine-tuning.

**Result interpretation:** These are comparisons based on the saved test-set evaluation results. They should be considered reported experimental findings rather than validation-only model-selection results. Independent reproduction requires the original training implementation, trained checkpoints, and complete experiment provenance.

---

## Repository Structure

```text
.
├── analysis/
│   └── paired_stats.py
│
├── results/
│   ├── isic_original/
│   │   └── evaluation/
│   │
│   ├── isic_adapter_tiny_reduction16_after_block_depth1/
│   ├── isic_adapter_tiny_reduction16_after_block_depth2/
│   ├── isic_adapter_tiny_reduction16_after_block_depth3/
│   ├── isic_adapter_tiny_reduction16_after_stage_depth1/
│   ├── isic_adapter_tiny_reduction16_before_blocks_depth1/
│   ├── isic_adapter_tiny_reduction32_after_block_depth1/
│   ├── isic_adapter_tiny_reduction4_after_block_depth1/
│   └── isic_adapter_tiny_reduction8_after_block_depth1/
│
├── baseline_eval.py
├── dataset.py
├── requirements.txt
└── README.md
```

Each adapter experiment directory contains:

- `evaluation/`: Training, validation, and test evaluation CSV files, along with a summary.
- `samples/`: Prediction visualizations generated using box and point prompts.
- `arch.jpeg` or `arch.png`: Adapter architecture diagram.
- Parameter workbook: Detailed parameter configuration and analysis.

The original zero-shot baseline stores its evaluation files under `results/isic_original/evaluation/`.

---

## Installation and Setup

### Prerequisites

- Python 3.10 or later.
- PyTorch.
- SAM 2.
- An available SAM 2.1 Hiera Tiny pretrained checkpoint.
- Additional dependencies listed in `requirements.txt`.

**Note:** The requirements file includes Linux-specific CUDA packages. Review platform compatibility before installation.

### Environment Setup

Create and activate a virtual environment:

```bash
python -m venv .venv
```

**Windows (PowerShell):**

```powershell
.venv\Scripts\Activate.ps1
```

**Linux / macOS:**

```bash
source .venv/bin/activate
```

Install the project dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install "git+https://github.com/facebookresearch/sam2.git"
```

### Pretrained Checkpoint

Download the `sam2.1_hiera_tiny.pt` checkpoint using the official SAM 2 installation and checkpoint instructions.

The pretrained checkpoint and dataset files are excluded from version control through `.gitignore`.

---

## Dataset

The project uses the **ISIC 2018 Task 1: Lesion Boundary Segmentation** dataset.

| Split | Number of Images |
|---|---:|
| Training | 2,594 |
| Validation | 100 |
| Test | 1,000 |
| **Total** | **3,694** |

### Expected Directory Structure

Organize the downloaded dataset as follows:

```text
data/
├── train/
│   ├── images/
│   │   └── ISIC_xxxxxxx.jpg
│   └── masks/
│       └── ISIC_xxxxxxx_segmentation.png
│
├── val/
│   ├── images/
│   └── masks/
│
└── test/
    ├── images/
    └── masks/
```

Download the dataset from the official ISIC 2018 Challenge resources.

The project documentation specifies CC BY-NC licensing and non-commercial academic use, with attribution to the HAM10000 and MSK data sources. Refer to the original dataset documentation for the applicable licensing and attribution requirements.

---

## Running the Zero-Shot Baseline

The repository includes an evaluation script for running the original SAM 2.1 Hiera Tiny model without adapter-based adaptation.

### Quick Validation

Run a limited evaluation on the validation split:

```bash
python baseline_eval.py --split val --limit 10
```

### Full Evaluation

Evaluate a dataset split using the downloaded checkpoint:

```bash
python baseline_eval.py \
    --split val \
    --checkpoint path/to/sam2.1_hiera_tiny.pt
```

The evaluation pipeline supports three prompting strategies:

- Bounding-box prompts.
- Point prompts.
- Combined box-and-point prompts.

For additional configuration options:

```bash
python baseline_eval.py --help
```

---

## Paired Statistical Analysis

The repository includes `analysis/paired_stats.py`, a utility for comparing two compatible per-image evaluation result sets.

The script supports:

- IoU and Dice comparisons.
- Thresholded Jaccard analysis.
- Per-image paired performance differences.
- Wilcoxon signed-rank statistical testing.
- Prompt-coordinate agreement checks.

NumPy is required.

### Example Usage

```bash
python analysis/paired_stats.py \
    --results_dir path/to/evaluation-results \
    --baseline original \
    --model adapter \
    --out path/to/paired_stats.json
```

**Compatibility note:** The analysis script expects a specific CSV naming convention and column structure. The eight adapter experiment directories store their split results under `evaluation/train.csv`, `evaluation/val.csv`, and `evaluation/test.csv`. Verify the expected filenames and column names in the analysis script before applying it directly to these directories.

---

## Reproducibility and Limitations

This repository is primarily intended to document the experimental configurations and preserve the corresponding evaluation artifacts.

The following components are not included:

- ISIC 2018 dataset files.
- Original SAM 2.1 pretrained checkpoint.
- Trained adapter checkpoints.
- Modified adapter-training implementation.
- Complete training logs and run provenance.

Consequently, the current repository supports inspection and analysis of the saved experimental results, as well as independent execution of the original zero-shot baseline after supplying the required dependencies and checkpoint.

**Reproducing the eight adapter experiments from scratch requires the original adapter-training implementation and trained experiment configurations.**

---

## Team

| Member | Contribution |
|---|---|
| Kareem Youssry | Dataset preparation and zero-shot baseline |
| Omar Gamal | Adapter architecture and training |
| Belal Bahr | Evaluation and system integration |

---

*This project was developed as part of the Advanced Digital Image and Video Processing course (CSE681), Ain Shams University.*