"""Compare reduction 4 with zero-shot SAM 2.1 on each ISIC 2018 test image.

Uses the saved per-image scores, so no GPU or checkpoint is needed.

    python eval/failure_analysis.py --masks ISIC2018_Task1_Test_GroundTruth.zip
    python eval/failure_analysis.py --masks <zip or folder> --images <test image folder>

--images is only needed to draw the figure.
"""

import argparse
import csv
import io
import statistics
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

Image.MAX_IMAGE_PIXELS = None  # Some ISIC images are very large.

RESULTS = Path(__file__).resolve().parents[1] / "results"
ZERO_SHOT = "isic_original"
ADAPTED = "isic_adapter_tiny_reduction4_after_block_depth1"
SUFFIX = "_segmentation.png"

# The largest IoU loss and the lowest reduction-4 IoU for each prompt type.
# The last value crops the image around the lesion.
CASES = [
    ("ISIC_0022313", "point", False),
    ("ISIC_0015257", "point", False),
    ("ISIC_0021833", "box", False),
    ("ISIC_0015977", "box", True),
]


def load_scores(run):
    with open(RESULTS / run / "evaluation" / "test.csv", newline="") as f:
        return {(r["sequence"], r["mode"]): r for r in csv.DictReader(f)}


def iou(scores, name, mode):
    return 100 * float(scores[name, mode]["iou"])


def list_masks(source):
    if source.is_dir():
        names = [str(p) for p in source.rglob("*.png")]
    else:
        with zipfile.ZipFile(source) as z:
            names = [n for n in z.namelist() if "__MACOSX" not in n]
    return {
        Path(n).name[: -len(SUFFIX)]: n for n in names if n.lower().endswith(SUFFIX)
    }


def read_mask(source, name):
    if source.is_dir():
        image = Image.open(name)
    else:
        with zipfile.ZipFile(source) as z:
            image = Image.open(io.BytesIO(z.read(name)))
    return image.convert("L").point(lambda v: 255 if v > 127 else 0)


def lesion_area(job):
    source, image_id, name = job
    mask = read_mask(source, name)
    return image_id, 100 * mask.histogram()[255] / (mask.width * mask.height)


def write_csv(path, header, rows):
    with open(path, "w", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows([header, *rows])


def draw_figure(path, images, masks, source, zero, adapted):
    w, h, gap, top = 620, 450, 24, 118
    title, text = ImageFont.load_default(30), ImageFont.load_default(26)
    sheet = Image.new("RGB", (len(CASES) * (w + gap) - gap, top + 2 * h + gap), "white")
    draw = ImageDraw.Draw(sheet)
    for k, (name, mode, crop) in enumerate(CASES):
        image = Image.open(images / f"{name}.jpg").convert("RGB")
        mask = read_mask(source, masks[name])
        row = adapted[name, mode]
        x0, y0, x1, y1 = (float(row[f"box_{c}"]) for c in ("x0", "y0", "x1", "y1"))
        ox = oy = 0
        if crop:
            half_h = 1.3 * (y1 - y0)
            half_w = half_h * w / h
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            ox, oy = int(cx - half_w), int(cy - half_h)
            area = (ox, oy, int(cx + half_w), int(cy + half_h))
            image, mask = image.crop(area), mask.crop(area)
        s = min(w / image.width, h / image.height)
        size = round(image.width * s), round(image.height * s)
        image, mask = image.resize(size, Image.LANCZOS), mask.resize(size)
        marks = ImageDraw.Draw(image)
        if mode == "box":
            box = [(x0 - ox) * s, (y0 - oy) * s, (x1 - ox) * s, (y1 - oy) * s]
            marks.rectangle(box, outline=(0, 255, 255), width=5)
        else:
            for kind, color in (("positive", (0, 230, 0)), ("negative", (255, 0, 0))):
                x = min(max((float(row[f"{kind}_x"]) - ox) * s, 11), size[0] - 12)
                y = min(max((float(row[f"{kind}_y"]) - oy) * s, 11), size[1] - 12)
                marks.ellipse([x - 11, y - 11, x + 11, y + 11], color, "white", 3)
        left = k * (w + gap)
        px = left + (w - size[0]) // 2
        sheet.paste(image, (px, top + (h - size[1]) // 2))
        sheet.paste(mask.convert("RGB"), (px, top + h + gap + (h - size[1]) // 2))
        scores = f"Zero-shot {iou(zero, name, mode):.2f} | Reduction 4 {iou(adapted, name, mode):.2f}"
        lines = [
            (name + (" (cropped)" if crop else ""), 6, title),
            (f"{mode.capitalize()} prompt, IoU (%)", 44, text),
            (scores, 78, text),
        ]
        for line, y, font in lines:
            draw.text((left + w / 2, y), line, "black", font, anchor="ma")
    sheet.save(path, optimize=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--masks", type=Path, required=True)
    parser.add_argument("--images", type=Path)
    parser.add_argument("--out", type=Path, default=RESULTS / "failure_analysis")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    zero, adapted = load_scores(ZERO_SHOT), load_scores(ADAPTED)
    masks = list_masks(args.masks)
    ids = sorted({name for name, _ in zero})
    if zero.keys() != adapted.keys() or set(ids) != set(masks):
        raise SystemExit("The score files and masks do not cover the same images.")

    jobs = [(args.masks, i, masks[i]) for i in ids]
    with ProcessPoolExecutor(args.workers) as pool:
        area = dict(pool.map(lesion_area, jobs, chunksize=25))

    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(
        args.out / "per_image.csv",
        ["image", "lesion_area_percent", "box_zero_shot_iou", "box_reduction4_iou",
         "point_zero_shot_iou", "point_reduction4_iou"],
        [[i, f"{area[i]:.2f}"]
         + [f"{iou(s, i, m):.2f}" for m in ("box", "point") for s in (zero, adapted)]
         for i in ids],
    )

    ranked = sorted(ids, key=area.get)
    third = len(ranked) // 3
    groups = [
        ("all", ids),
        ("small (lowest third)", ranked[:third]),
        ("medium (middle third)", ranked[third : 2 * third]),
        ("large (highest third)", ranked[2 * third :]),
        ("at least 60% of image", [i for i in ids if area[i] >= 60]),
        ("at least 80% of image", [i for i in ids if area[i] >= 80]),
    ]
    rows = []
    for mode in ("box", "point"):
        for label, group in groups:
            a = [iou(zero, i, mode) for i in group]
            b = [iou(adapted, i, mode) for i in group]
            sizes = [area[i] for i in group]
            rows.append([
                mode, label, len(group), f"{min(sizes):.1f}", f"{max(sizes):.1f}",
                f"{statistics.mean(a):.2f}", f"{statistics.mean(b):.2f}",
                sum(y < x for x, y in zip(a, b)),
                sum(y - x < -10 for x, y in zip(a, b)),
                sum(x < 50 for x in a), sum(y < 50 for y in b),
            ])
    write_csv(
        args.out / "summary.csv",
        ["prompt", "lesion_group", "images", "min_area_percent", "max_area_percent",
         "zero_shot_mean_iou", "reduction4_mean_iou", "worse_than_zero_shot",
         "worse_by_over_10_points", "zero_shot_below_50", "reduction4_below_50"],
        rows,
    )
    for row in rows:
        print(*row, sep=" | ")
    if args.images:
        draw_figure(args.out / "failure_cases.png", args.images, masks, args.masks, zero, adapted)


if __name__ == "__main__":
    main()
