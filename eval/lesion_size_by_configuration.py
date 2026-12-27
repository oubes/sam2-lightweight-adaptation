"""Compare every adapter configuration with zero-shot SAM 2.1 by lesion size.

Uses the saved test scores and the lesion areas written by failure_analysis.py,
so no GPU, checkpoint or dataset is needed.

    python eval/lesion_size_by_configuration.py
"""

import csv
import statistics
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "results"
OUT = RESULTS / "failure_analysis"
ZERO_SHOT = "isic_original"
CONFIGURATIONS = {
    "Reduction 4": "isic_adapter_tiny_reduction4_after_block_depth1",
    "Reduction 8": "isic_adapter_tiny_reduction8_after_block_depth1",
    "Reduction 16": "isic_adapter_tiny_reduction16_after_block_depth1",
    "Reduction 32": "isic_adapter_tiny_reduction32_after_block_depth1",
    "Depth 2": "isic_adapter_tiny_reduction16_after_block_depth2",
    "Depth 3": "isic_adapter_tiny_reduction16_after_block_depth3",
    "Before block": "isic_adapter_tiny_reduction16_before_blocks_depth1",
    "After stage": "isic_adapter_tiny_reduction16_after_stage_depth1",
}


def load_iou(run):
    with open(RESULTS / run / "evaluation" / "test.csv", newline="") as f:
        return {
            (r["sequence"], r["mode"]): 100 * float(r["iou"])
            for r in csv.DictReader(f)
        }


def main():
    with open(OUT / "per_image.csv", newline="") as f:
        area = {r["image"]: float(r["lesion_area_percent"]) for r in csv.DictReader(f)}
    zero = load_iou(ZERO_SHOT)
    if {name for name, _ in zero} != set(area):
        raise SystemExit("The scores and lesion areas do not cover the same images.")

    ranked = sorted(sorted(area), key=area.get)
    third = len(ranked) // 3
    groups = {
        "all": ranked,
        "small (lowest third)": ranked[:third],
        "medium (middle third)": ranked[third : 2 * third],
        "large (highest third)": ranked[2 * third :],
        "at least 60% of image": [i for i in ranked if area[i] >= 60],
        "at least 80% of image": [i for i in ranked if area[i] >= 80],
    }

    rows = []
    for label, run in CONFIGURATIONS.items():
        scores = load_iou(run)
        if scores.keys() != zero.keys():
            raise SystemExit(f"{run} does not cover the same images as zero-shot.")
        for mode in ("box", "point"):
            for group, images in groups.items():
                before = [zero[i, mode] for i in images]
                after = [scores[i, mode] for i in images]
                a, b = statistics.mean(before), statistics.mean(after)
                rows.append([
                    label, mode, group, len(images),
                    f"{a:.2f}", f"{b:.2f}", f"{b - a:.2f}",
                    sum(y < x for x, y in zip(before, after)),
                    sum(y < 50 for y in after),
                ])

    with open(OUT / "by_configuration.csv", "w", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows([
            ["configuration", "prompt", "lesion_group", "images", "zero_shot_mean_iou",
             "adapter_mean_iou", "change", "worse_than_zero_shot", "adapter_below_50"],
            *rows,
        ])
    for row in rows:
        print(*row, sep=" | ")


if __name__ == "__main__":
    main()
