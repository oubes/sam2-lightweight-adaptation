"""Recompute the summary tables from the per-image scores and report differences.

Checks each results/<run>/evaluation/summary.csv, the combined results/summary.csv
and the test table in README.md. No GPU, checkpoint or dataset is needed.

    python eval/check_results.py

Exits with status 1 if any value does not match. Values that are off only because
they were rounded twice (0.86446 to 0.8645 to 0.865) are listed but do not fail.
"""

import csv
import re
import statistics
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
IMAGES = {"train": 2594, "val": 100, "test": 1000}
README_ROWS = {
    "Zero-shot SAM 2.1 Tiny": "original",
    "Reduction 4, after block, depth 1": "after_block_reduction4_depth1",
    "Reduction 8, after block, depth 1": "after_block_reduction8_depth1",
    "Reduction 16, after block, depth 1": "after_block_reduction16_depth1",
    "Reduction 32, after block, depth 1": "after_block_reduction32_depth1",
    "Reduction 16, after block, depth 2": "after_block_reduction16_depth2",
    "Reduction 16, after block, depth 3": "after_block_reduction16_depth3",
    "Reduction 16, before block, depth 1": "before_block_reduction16_depth1",
    "Reduction 16, after stage, depth 1": "after_stage_reduction16_depth1",
}


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def places(written):
    return min(max(-Decimal(written).as_tuple().exponent, 0), 9)


def matches(written, value):
    """True if value agrees with written at the precision it was written with."""
    return abs(float(written) - value) <= 0.5 * 10 ** -places(written) + 1e-9


def rounded_twice(written, value):
    """True if rounding to one more decimal place first gives the written value."""
    return matches(written, round(value, places(written) + 1))


def main():
    problems, notes, computed, checked = [], [], {}, 0
    for folder in sorted(p.parent for p in RESULTS.glob("*/evaluation/summary.csv")):
        for split, count in IMAGES.items():
            rows = read_csv(folder / f"{split}.csv")
            for mode in ("box", "point"):
                group = [r for r in rows if r["mode"] == mode]
                where = f"{folder.parent.name} {split} {mode}"
                if len(group) != count or len({r["sequence"] for r in group}) != count:
                    problems.append(f"{where}: expected {count} different images")
                stats = {"samples": len(group)}
                for metric in ("iou", "dice"):
                    values = [float(r[metric]) for r in group]
                    if not all(0 <= v <= 1 for v in values):
                        problems.append(f"{where}: {metric} outside 0 to 1")
                    stats[f"mean_{metric}"] = statistics.fmean(values)
                    stats[f"median_{metric}"] = statistics.median(values)
                    stats[f"std_{metric}_population"] = statistics.pstdev(values)
                computed[group[0]["model"], split, mode] = stats

    tables = sorted(RESULTS.glob("*/evaluation/summary.csv")) + [RESULTS / "summary.csv"]
    seen = set()
    for path in tables:
        for row in read_csv(path):
            key = row["model"], row["split"], row["mode"]
            if key not in computed:
                problems.append(f"{path.relative_to(ROOT)}: no scores for {key}")
                continue
            if path == RESULTS / "summary.csv":
                seen.add(key)
            for name, value in computed[key].items():
                checked += 1
                if not matches(row[name], value):
                    target = notes if rounded_twice(row[name], value) else problems
                    target.append(
                        f"{path.relative_to(ROOT)} {' '.join(key)} {name}: "
                        f"{row[name]} but the scores give {value:.6f}"
                    )
    for key in computed.keys() - seen:
        problems.append(f"results/summary.csv: missing {' '.join(key)}")

    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for label, model in README_ROWS.items():
        line = re.search(rf"^\| {re.escape(label)} \|(.+)\|$", readme, re.M)
        if not line:
            problems.append(f"README.md: no row for {label}")
            continue
        cells = [c.strip(" *") for c in line.group(1).split("|")]
        wanted = [(m, s) for m in ("box", "point") for s in ("mean_iou", "mean_dice")]
        for cell, (mode, name) in zip(cells, wanted, strict=True):
            checked += 1
            value = 100 * computed[model, "test", mode][name]
            if not matches(cell, value):
                problems.append(f"README.md {label} {mode} {name}: {cell} but the scores give {value:.4f}")

    print(f"Checked {checked} values from {len(computed)} score groups.")
    if notes:
        print(f"{len(notes)} rounded twice, off by one in the last digit:")
        print("\n".join(notes))
    print("\n".join(["Mismatches:", *problems]) if problems else "No other differences.")
    raise SystemExit(bool(problems))


if __name__ == "__main__":
    main()
