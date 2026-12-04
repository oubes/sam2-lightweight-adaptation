"""
Paired comparison of two evaluation runs (e.g. original SAM 2 vs. SAM 2 + adapters).

Reads the per-image CSVs produced by the evaluation script
(<split>_<model>.csv with columns: sequence, mode, iou, dice, box_*, positive_*, negative_*)
and reports, per split and prompt mode:

  * mean / population SD / median IoU and Dice for each model
  * ISIC 2018 thresholded Jaccard (IoU < 0.65 counts as 0) and share of images below 0.65
  * paired statistics: mean per-image IoU difference, share of images improved / worse,
    two-sided Wilcoxon signed-rank test (normal approximation), and the largest drops

It also checks that both models received identical prompt coordinates for every image.

Only numpy is required.

Example:
    python analysis/paired_stats.py \
        --results_dir results/isic_adapter_tiny_epoch8 \
        --baseline original --model epoch8 \
        --out results/isic_adapter_tiny_epoch8/paired_stats.json
"""

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

PROMPT_COLS = ["box_x0", "box_y0", "box_x1", "box_y1",
               "positive_x", "positive_y", "negative_x", "negative_y"]
ISIC_THRESHOLD = 0.65


def load_run(results_dir, split, model):
    path = Path(results_dir) / f"{split}_{model}.csv"
    with open(path, newline="") as f:
        return {(r["sequence"], r["mode"]): r for r in csv.DictReader(f)}


def wilcoxon_signed_rank(d):
    """Two-sided Wilcoxon signed-rank test, normal approximation with tie-averaged ranks.

    Zero differences are dropped (Wilcoxon's original method). Returns (z, p, n_used).
    """
    d = np.asarray(d, dtype=float)
    d = d[d != 0]
    n = len(d)
    if n == 0:
        return 0.0, 1.0, 0
    absd = np.abs(d)
    order = np.argsort(absd, kind="mergesort")
    ranks = np.empty(n)
    ranks[order] = np.arange(1, n + 1)
    # average ranks over ties
    _, inverse, counts = np.unique(absd, return_inverse=True, return_counts=True)
    if np.any(counts > 1):
        sums = np.bincount(inverse, weights=ranks)
        ranks = sums[inverse] / counts[inverse]
    w_plus = ranks[d > 0].sum()
    mu = n * (n + 1) / 4
    tie_term = np.sum(counts**3 - counts) / 48
    sigma = math.sqrt(n * (n + 1) * (2 * n + 1) / 24 - tie_term)
    z = (w_plus - mu) / sigma
    p = math.erfc(abs(z) / math.sqrt(2))
    return float(z), float(p), n


def describe(values):
    v = np.asarray(values, dtype=float)
    return {"mean": float(v.mean()), "sd": float(v.std(ddof=0)), "median": float(np.median(v))}


def analyse(results_dir, split, baseline, model, n_worst):
    base, cand = load_run(results_dir, split, baseline), load_run(results_dir, split, model)
    if base.keys() != cand.keys():
        raise ValueError(f"{split}: the two runs cover different (image, mode) pairs")
    prompt_mismatches = sum(
        any(base[k][c] != cand[k][c] for c in PROMPT_COLS if c in base[k]) for k in base
    )

    out = {"prompt_mismatches": prompt_mismatches, "modes": {}}
    for mode in sorted({k[1] for k in base}):
        keys = sorted(k for k in base if k[1] == mode)
        names = [k[0] for k in keys]
        res = {"n_images": len(keys)}
        ious = {}
        for label, run in ((baseline, base), (model, cand)):
            iou = np.array([float(run[k]["iou"]) for k in keys])
            dice = np.array([float(run[k]["dice"]) for k in keys])
            ious[label] = iou
            res[label] = {
                "iou": describe(iou),
                "dice": describe(dice),
                "thresholded_jaccard": float(np.where(iou >= ISIC_THRESHOLD, iou, 0.0).mean()),
                "frac_iou_below_threshold": float((iou < ISIC_THRESHOLD).mean()),
            }
        delta = ious[model] - ious[baseline]
        z, p, n_used = wilcoxon_signed_rank(delta)
        worst = np.argsort(delta)[:n_worst]
        res["paired"] = {
            "mean_delta_iou": float(delta.mean()),
            "frac_improved": float((delta > 0).mean()),
            "frac_worse": float((delta < 0).mean()),
            "wilcoxon_z": z,
            "wilcoxon_p": p,
            "wilcoxon_n": n_used,
            "largest_drops": [{"image": names[i], "delta_iou": float(delta[i])} for i in worst],
        }
        out["modes"][mode] = res
    return out


def print_report(split, result, baseline, model):
    print(f"\n=== {split}  (prompt mismatches between runs: {result['prompt_mismatches']})")
    for mode, r in result["modes"].items():
        for label in (baseline, model):
            s = r[label]
            print(f"  {mode:5s} {label:9s} n={r['n_images']:4d}  "
                  f"IoU {s['iou']['mean']*100:6.2f} +- {s['iou']['sd']*100:5.2f} (median {s['iou']['median']*100:6.2f})  "
                  f"Dice {s['dice']['mean']*100:6.2f} +- {s['dice']['sd']*100:5.2f}  "
                  f"thrJacc {s['thresholded_jaccard']*100:6.2f}  IoU<{ISIC_THRESHOLD}: {s['frac_iou_below_threshold']*100:5.1f}%")
        pr = r["paired"]
        drops = ", ".join(f"{d['image']} {d['delta_iou']*100:+.1f}" for d in pr["largest_drops"])
        print(f"  {mode:5s} paired: mean dIoU {pr['mean_delta_iou']*100:+.2f} pts, "
              f"improved {pr['frac_improved']*100:.1f}%, worse {pr['frac_worse']*100:.1f}%, "
              f"Wilcoxon z={pr['wilcoxon_z']:.1f} p={pr['wilcoxon_p']:.2e}; largest drops: {drops}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results_dir", required=True, help="Folder with <split>_<model>.csv files")
    ap.add_argument("--baseline", default="original", help="Model name of the reference run")
    ap.add_argument("--model", default="epoch8", help="Model name of the run to compare")
    ap.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    ap.add_argument("--n_worst", type=int, default=3, help="How many largest drops to list")
    ap.add_argument("--out", default=None, help="Optional path for a JSON file with all statistics")
    args = ap.parse_args()

    results = {}
    for split in args.splits:
        results[split] = analyse(args.results_dir, split, args.baseline, args.model, args.n_worst)
        print_report(split, results[split], args.baseline, args.model)

    if args.out:
        payload = {"baseline": args.baseline, "model": args.model,
                   "isic_threshold": ISIC_THRESHOLD, "splits": results}
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(payload, f, indent=2)
        print(f"\nSaved {args.out}")


if __name__ == "__main__":
    main()
