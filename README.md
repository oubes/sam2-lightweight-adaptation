<div align="center">

# SAM 2 Lightweight Adaptation

### Skin Lesion Segmentation with Residual Bottleneck Adapters

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![SAM 2.1](https://img.shields.io/badge/SAM_2.1-Hiera_Tiny-2563EB)
![Dataset](https://img.shields.io/badge/Dataset-ISIC_2018-0F766E)
![License](https://img.shields.io/badge/License-MIT-green)

**8 adapter configurations · 3 ablation axes · Box & Point prompts**

</div>

This project evaluates residual bottleneck adapters for SAM 2.1 Hiera Tiny on ISIC 2018 Task 1. The pretrained model weights are frozen during adapter training. Eight configurations vary bottleneck reduction, placement, and depth.

## Contents

- [Overview and experiments](#experiments)
- [IEEE paper](#ieee-paper)
- [Results](#test-results)
- [Failure cases](#failure-cases)
- [Visual examples](#visual-examples)
- [Setup](#setup)
- [Dataset](#dataset)
- [Training](#training)
- [Evaluation](#evaluation-and-samples)
- [Repository structure](#repository-structure)

## Repository structure

```text
.
├── SAM2_Hiera_Tiny_Adapter_Architectures/
│   └── <experiment>/hieradet.py
├── Training/
│   ├── Training_Sam2.ipynb
│   └── Training Config/sam2.1_hiera_b+_MOSE_finetune.yaml
├── eval/
│   ├── check_results.py
│   ├── eval_sam2.ipynb
│   ├── failure_analysis.py
│   ├── lesion_size_by_configuration.py
│   └── sam2_samples.ipynb
├── results/
│   ├── isic_original/evaluation/
│   ├── failure_analysis/
│   ├── <adapter experiment>/
│   │   ├── arch.jpeg or arch.png
│   │   ├── parameters.xlsx
│   │   ├── evaluation/
│   │   │   ├── train.csv
│   │   │   ├── val.csv
│   │   │   ├── test.csv
│   │   │   └── summary.csv
│   │   └── samples/{train,val,test}/
│   └── summary.csv
├── ieee_paper.pdf
├── requirements.txt
└── README.md
```

Each architecture folder contains a complete Hiera source file. The results folders contain the corresponding diagrams, parameter workbooks, evaluation summaries and qualitative examples.

## IEEE paper

The compiled IEEE-style paper summarizes the adapter method, dataset and evaluation protocol, quantitative results, ablation studies, qualitative examples, and failure-case analysis.

[Read the IEEE paper (PDF)](ieee_paper.pdf)

## Experiments

| Reduction | Placement | Depth |
|---:|---|---:|
| 4 | After block | 1 |
| 8 | After block | 1 |
| 16 | After block | 1 |
| 32 | After block | 1 |
| 16 | After block | 2 |
| 16 | After block | 3 |
| 16 | Before block | 1 |
| 16 | After stage | 1 |

The adapter projects features down to a bottleneck, applies GELU and any additional hidden layers, then projects back and adds the residual. The up-projection is initialized to zero. The bottleneck width is `max(dim // reduction, 8)`.

## Test results

Mean IoU and Dice across 1,000 test images, in percent. Values are rounded to two decimal places from the saved evaluation summaries.

| Configuration | Box IoU | Box Dice | Point IoU | Point Dice |
|---|---:|---:|---:|---:|
| Zero-shot SAM 2.1 Tiny | 78.63 | 86.45 | 56.68 | 67.30 |
| Reduction 4, after block, depth 1 | **89.91** | **94.52** | **77.11** | **84.90** |
| Reduction 8, after block, depth 1 | 89.52 | 94.28 | 75.37 | 83.24 |
| Reduction 16, after block, depth 1 | 89.25 | 94.11 | 73.31 | 81.34 |
| Reduction 32, after block, depth 1 | 86.19 | 91.93 | 65.96 | 75.37 |
| Reduction 16, after block, depth 2 | 88.39 | 93.47 | 71.33 | 79.65 |
| Reduction 16, after block, depth 3 | 88.04 | 93.23 | 70.00 | 78.54 |
| Reduction 16, before block, depth 1 | 89.11 | 94.02 | 73.56 | 81.51 |
| Reduction 16, after stage, depth 1 | 83.87 | 90.28 | 61.47 | 71.83 |

> **Best reported test configuration** — Reduction 4, after each block, depth 1: **89.91% box IoU** and **77.11% point IoU**.

Reduction 4 after each block, depth 1, has the highest reported test means. The test comparisons are descriptive. Configuration and checkpoint selection should use validation data.

## Failure cases

This compares reduction 4 with zero-shot on each of the 1,000 test images.

| | Box | Point |
|---|---:|---:|
| Images scoring below zero-shot | 134 | 170 |
| Images losing more than 10 IoU points | 3 | 68 |
| Images below 50% IoU (zero-shot) | 65 | 363 |
| Images below 50% IoU (reduction 4) | 3 | 120 |

Point prompts are least reliable on very large lesions. On the 38 images where the lesion covers at least 80% of the image, mean point IoU falls from 54.09% to 39.11%, while box IoU rises from 88.83% to 93.85%.

![Failure cases with prompts and ground-truth masks](results/failure_analysis/failure_cases.png)

These four images are extreme cases: the largest IoU loss and the lowest reduction-4 IoU for each prompt type. The figure shows the inputs, prompts and ground-truth masks, not the predictions.

The scores for every image are in [`per_image.csv`](results/failure_analysis/per_image.csv), and the results by lesion size are in [`summary.csv`](results/failure_analysis/summary.csv). To reproduce them from the saved scores, without a GPU, run

```bash
python eval/failure_analysis.py --masks ISIC2018_Task1_Test_GroundTruth.zip --images <test image folder>
```

### Very large lesions in every configuration

Mean IoU on the 38 test images where the lesion covers at least 80% of the image.

| Configuration | Box IoU | Point IoU | Worse than zero-shot (point) |
|---|---:|---:|---:|
| Zero-shot | 88.83 | 54.09 | |
| Reduction 4 | 93.85 | 39.11 | 22 of 38 |
| Reduction 8 | 93.55 | 36.50 | 24 of 38 |
| Reduction 16 | 93.37 | 33.71 | 25 of 38 |
| Reduction 32 | 90.09 | 39.57 | 26 of 38 |
| Depth 2 | 93.02 | 33.09 | 25 of 38 |
| Depth 3 | 92.94 | 33.00 | 25 of 38 |
| Before block | 93.26 | 33.60 | 25 of 38 |
| After stage | 88.17 | 44.61 | 24 of 38 |

All eight configurations score below zero-shot with point prompts on these images, so the problem is not specific to reduction 4. With box prompts, every configuration except after stage improves. This group is small, so differences between configurations should be read with care.

The full results by lesion size are in [`by_configuration.csv`](results/failure_analysis/by_configuration.csv). To reproduce them, run

```bash
python eval/lesion_size_by_configuration.py
```

## Visual examples

The figures below show the reduction-4, after-block, depth-1 configuration. Each row contains the input, ground truth, zero-shot prediction and adapted prediction.

### Adapter architecture

<p align="center">
  <img src="results/isic_adapter_tiny_reduction4_after_block_depth1/arch.jpeg" alt="SAM 2 Hiera Tiny with after-block adapters" width="85%">
</p>

### Test predictions

**Box prompts**

![Test box-prompt comparison](results/isic_adapter_tiny_reduction4_after_block_depth1/samples/test/test_samples_box_prompt.png)

**Point prompts**

![Test point-prompt comparison](results/isic_adapter_tiny_reduction4_after_block_depth1/samples/test/test_samples_point_prompt.png)

Green marks correct lesion pixels, red marks missed lesion pixels, and blue marks false positives.

<details>
<summary>Training and validation examples</summary>

#### Training

![Training box prompts](results/isic_adapter_tiny_reduction4_after_block_depth1/samples/train/train_samples_box_prompt.png)

![Training point prompts](results/isic_adapter_tiny_reduction4_after_block_depth1/samples/train/train_samples_point_prompt.png)

#### Validation

![Validation box prompts](results/isic_adapter_tiny_reduction4_after_block_depth1/samples/val/val_samples_box_prompt.png)

![Validation point prompts](results/isic_adapter_tiny_reduction4_after_block_depth1/samples/val/val_samples_point_prompt.png)

</details>

<details>
<summary>Browse other architecture diagrams</summary>

| Configuration | Diagram | Parameters |
|---|---|---|
| Reduction 8, after block, depth 1 | [Architecture](results/isic_adapter_tiny_reduction8_after_block_depth1/arch.jpeg) | [Workbook](results/isic_adapter_tiny_reduction8_after_block_depth1/parameters.xlsx) |
| Reduction 16, after block, depth 1 | [Architecture](results/isic_adapter_tiny_reduction16_after_block_depth1/arch.jpeg) | [Workbook](results/isic_adapter_tiny_reduction16_after_block_depth1/paramters.xlsx) |
| Reduction 32, after block, depth 1 | [Architecture](results/isic_adapter_tiny_reduction32_after_block_depth1/arch.jpeg) | [Workbook](results/isic_adapter_tiny_reduction32_after_block_depth1/paramters.xlsx) |
| Reduction 16, after block, depth 2 | [Architecture](results/isic_adapter_tiny_reduction16_after_block_depth2/arch.jpeg) | [Workbook](results/isic_adapter_tiny_reduction16_after_block_depth2/parameters.xlsx) |
| Reduction 16, after block, depth 3 | [Architecture](results/isic_adapter_tiny_reduction16_after_block_depth3/arch.jpeg) | [Workbook](results/isic_adapter_tiny_reduction16_after_block_depth3/parameters.xlsx) |
| Reduction 16, before block, depth 1 | [Architecture](results/isic_adapter_tiny_reduction16_before_blocks_depth1/arch.jpeg) | [Workbook](results/isic_adapter_tiny_reduction16_before_blocks_depth1/paramters.xlsx) |
| Reduction 16, after stage, depth 1 | [Architecture](results/isic_adapter_tiny_reduction16_after_stage_depth1/arch.png) | [Workbook](results/isic_adapter_tiny_reduction16_after_stage_depth1/paramters.xlsx) |

</details>

## Setup

Use Python and a compatible PyTorch/CUDA environment. The notebooks were written for Google Colab and Google Drive. Review the pinned dependencies in `requirements.txt` for your platform before installing them.

```bash
python -m venv .venv
```

Activate the environment on Windows with `.venv\Scripts\Activate.ps1` or on Linux/macOS with `source .venv/bin/activate`.

```bash
python -m pip install -r requirements.txt
```

Install the official [SAM 2 repository](https://github.com/facebookresearch/sam2) following its installation instructions. Obtain `sam2.1_hiera_tiny.pt` from the official checkpoint instructions. The dataset and model checkpoints must be supplied separately.

## Dataset

The experiments use the ISIC 2018 Task 1 lesion boundary segmentation splits: 2,594 training, 100 validation and 1,000 test images. Follow the original ISIC dataset terms and attribution requirements.

The expected raw dataset layout is

```text
data/
  train/{images,masks}/
  val/{images,masks}/
  test/{images,masks}/
```

Images use `ISIC_xxxxxxx.jpg` and masks use `ISIC_xxxxxxx_segmentation.png`. The training and evaluation notebooks also use a prepared single-frame SAM 2 dataset/cache. Check their path settings before running.

## Training

1. Open `Training/Training_Sam2.ipynb` in Colab and mount Drive.
2. Set the project, SAM 2 repository, dataset and checkpoint paths for your environment.
3. Select the matching `hieradet.py` from `SAM2_Hiera_Tiny_Adapter_Architectures/<experiment>/` and use it as `sam2/modeling/backbones/hieradet.py` in your SAM 2 checkout. Reload the module or restart the runtime after changing it.
4. Use the YAML in `Training/Training Config/` and check its paths and training settings in the notebook.
5. Run the training notebook and keep the checkpoint in the matching experiment run directory.

All reported checkpoints were evaluated after eight epochs. The reduction-16, after-block, depth-1 run was configured for 40 epochs, and its [training record](results/isic_adapter_tiny_reduction16_after_block_depth1/training/README.md) gives the settings. Verify the actual checkpoint and architecture match before evaluation.

## Evaluation and samples

- `eval/eval_sam2.ipynb` evaluates the adapted checkpoint with box and point prompts and records per-image metrics and split summaries.
- `eval/check_results.py` recomputes the summary tables from the per-image scores and reports any value that does not match.
- `eval/sam2_samples.ipynb` produces qualitative comparisons on selected images. The sample selection uses seed 42.

Set the run directory, checkpoint, model name, Hiera source and data cache consistently for each experiment. Notebook settings are editable examples and may need adjustment when switching runs.

Box prompts use the tight ground-truth bounding box. The notebook point policy uses one interior positive point and one background negative point derived from the ground truth. Predictions are evaluated with per-image IoU and Dice. For exact visual agreement, use the masks saved by the same evaluation run when available.

## Team

| Member | Contribution |
|---|---|
| Kareem Youssry | Dataset preparation and baseline |
| Omar Gamal | Adapter architecture and training |
| Belal Bahr | Evaluation and qualitative comparisons |

Developed for Advanced Digital Image and Video Processing (CSE681), Ain Shams University.


