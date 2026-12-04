#!/home/kimo-cachy/src/sam2/bin/python
"""
Zero-shot SAM 2 baseline on ISIC 2018 Task 1 (lesion segmentation).

For every image:
  1. Load the ORIGINAL-resolution image and ground-truth (GT) mask.
  2. Run the SAM2 image encoder once (predictor.set_image).
  3. Derive prompts from the GT mask (box, point, box+point) and decode.
  4. Compute IoU / Dice / pixel accuracy at original resolution.
  5. Save the predicted masks (0/255 PNG), a per-image CSV, a summary JSON,
     and a few overlay visualizations.

Expected data layout (same as dataset.py):
    <data_root>/<split>/images/ISIC_xxxxxxx.jpg
    <data_root>/<split>/masks/ISIC_xxxxxxx_segmentation.png

Example:
    python eval_zero_shot_sam2.py --split val --model small
    python eval_zero_shot_sam2.py --split val --limit 10          # smoke test
    python eval_zero_shot_sam2.py --split test --model small      # final numbers, run once

Extra dependency (not in the SAM2 install output): scipy
    pip install scipy
"""

import argparse
import contextlib
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy import ndimage as ndi
from tqdm import tqdm

MODES = ("box", "point", "box_point")

# model key -> (hydra config, checkpoint file). Paths are relative to the
# sam2 repo layout; override with --sam2_config / --checkpoint if needed.
MODEL_ZOO = {
    "tiny": ("configs/sam2.1/sam2.1_hiera_t.yaml", "checkpoints/sam2.1_hiera_tiny.pt"),
}

CSV_FIELDS = ["name", "mode", "iou", "dice", "pixel_acc", "score", "gt_area_frac"]


# --------------------------------------------------------------------------
# Data helpers
# --------------------------------------------------------------------------
def list_images(data_root, split, limit=None):
    img_dir = Path(data_root) / split / "images"
    names = sorted(p.name for p in img_dir.iterdir() if p.suffix.lower() == ".jpg")
    if limit is not None:
        names = names[:limit]
    return names


def load_pair(data_root, split, name):
    """Return (RGB uint8 HxWx3 array, bool HxW GT mask) at original resolution."""
    stem = Path(name).stem
    img = Image.open(Path(data_root) / split / "images" / name).convert("RGB")
    gt = Image.open(Path(data_root) / split / "masks" / f"{stem}_segmentation.png").convert("L")
    if gt.size != img.size:  # should not happen for ISIC, but never silently misalign
        gt = gt.resize(img.size, Image.NEAREST)
    return np.array(img), np.array(gt) > 127


# --------------------------------------------------------------------------
# Prompt generation (all derived from the GT mask)
# --------------------------------------------------------------------------
def box_from_mask(gt, jitter=0.0, rng=None):
    """Tight XYXY box around the lesion. Optional relative jitter (fraction of w/h)."""
    ys, xs = np.nonzero(gt)
    x0, y0, x1, y1 = float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())
    if jitter > 0 and rng is not None:
        w, h = x1 - x0, y1 - y0
        noise = rng.uniform(-jitter, jitter, size=4) * np.array([w, h, w, h])
        x0, y0, x1, y1 = np.array([x0, y0, x1, y1]) + noise
        H, W = gt.shape
        x0, x1 = np.clip([x0, x1], 0, W - 1)
        y0, y1 = np.clip([y0, y1], 0, H - 1)
    return np.array([x0, y0, x1, y1], dtype=np.float32)


def point_from_mask(gt):
    """Most interior lesion pixel (max of the distance transform) as (x, y).

    The mask is zero-padded first so lesions touching the image border are
    treated as having background outside the frame. The result always lies
    inside the lesion, unlike the centroid for non-convex shapes.
    """
    padded = np.pad(gt, 1, mode="constant", constant_values=False)
    dist = ndi.distance_transform_edt(padded)[1:-1, 1:-1]
    y, x = np.unravel_index(np.argmax(dist), dist.shape)
    return np.array([[x, y]], dtype=np.float32)


def build_prompts(gt, jitter, rng):
    box = box_from_mask(gt, jitter, rng)
    pt = point_from_mask(gt)
    assert gt[int(pt[0, 1]), int(pt[0, 0])], "point prompt fell outside the GT mask"
    lbl = np.array([1], dtype=np.int32)
    return {
        "box": {"box": box},
        "point": {"point_coords": pt, "point_labels": lbl},
        "box_point": {"box": box, "point_coords": pt, "point_labels": lbl},
    }


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------
def compute_metrics(pred, gt):
    """IoU, Dice, pixel accuracy for two boolean masks. Returns None if both are empty."""
    pred, gt = pred.astype(bool), gt.astype(bool)
    inter = np.logical_and(pred, gt).sum()
    union = np.logical_or(pred, gt).sum()
    if union == 0:
        return None
    denom = pred.sum() + gt.sum()
    return {
        "iou": inter / union,
        "dice": 2 * inter / denom,
        "pixel_acc": (pred == gt).mean(),
    }


def self_test():
    """Cheap sanity checks run at start-up (plan: validate before the full run)."""
    gt = np.zeros((64, 64), bool)
    gt[10:40, 20:50] = True
    m = compute_metrics(gt, gt)
    assert abs(m["iou"] - 1) < 1e-9 and abs(m["dice"] - 1) < 1e-9, "GT-as-pred must give 1.0"
    m = compute_metrics(np.zeros_like(gt), gt)
    assert m["iou"] == 0 and m["dice"] == 0, "empty pred must give 0"
    assert compute_metrics(np.zeros_like(gt), np.zeros_like(gt)) is None
    pt = point_from_mask(gt)
    assert gt[int(pt[0, 1]), int(pt[0, 0])]
    print("Self-test passed (metrics + point prompt).")


# --------------------------------------------------------------------------
# Model wrapper: predict_fn(image, prompts) -> {mode: (bool_mask, score)}
# Swap this out for the adapter model in M2/M3; the rest of the script
# (prompts, metrics, saving, logging) stays identical.
# --------------------------------------------------------------------------
def make_sam2_predict_fn(args, device):
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    cfg, ckpt = MODEL_ZOO[args.model]
    cfg = args.sam2_config or cfg
    ckpt = args.checkpoint or ckpt
    if not Path(ckpt).exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {ckpt}. Run checkpoints/download_ckpts.sh in the sam2 repo "
            f"or pass --checkpoint."
        )

    model = build_sam2(cfg, ckpt, device=device)
    model.eval()
    predictor = SAM2ImagePredictor(model)

    if device.type == "cuda" and args.precision != "fp32":
        dtype = torch.float16 if args.precision == "fp16" else torch.bfloat16
        amp = lambda: torch.autocast("cuda", dtype=dtype)
    else:
        amp = contextlib.nullcontext

    def predict_fn(image, prompts):
        out = {}
        with torch.inference_mode(), amp():
            predictor.set_image(image)  # expensive encoder pass, once per image
            for mode, pr in prompts.items():
                # Policy: a single point is ambiguous -> request 3 masks and keep the
                # highest-scoring one. Box prompts are unambiguous -> single mask.
                multimask = mode == "point"
                masks, scores, _ = predictor.predict(
                    multimask_output=multimask, return_logits=False, **pr
                )
                best = int(np.argmax(scores))
                out[mode] = (masks[best] > 0.5, float(scores[best]))
        return out

    return predict_fn, {"sam2_config": cfg, "checkpoint": ckpt}


# --------------------------------------------------------------------------
# Visualization
# --------------------------------------------------------------------------
def outline(mask, width=2):
    return mask & ~ndi.binary_erosion(mask, iterations=width)


def make_overlay(image, gt, preds):
    """Panels: image+GT outline | image+pred fill (+GT outline) for each mode."""
    gt_edge = outline(gt)

    def panel(pred=None):
        p = image.astype(np.float32).copy()
        if pred is not None:
            p[pred] = 0.55 * p[pred] + 0.45 * np.array([255, 0, 0])
        p[gt_edge] = [0, 255, 0]
        return p.clip(0, 255).astype(np.uint8)

    panels = [panel()] + [panel(preds[m]) for m in MODES if m in preds]
    return np.concatenate(panels, axis=1)


# --------------------------------------------------------------------------
# Results bookkeeping
# --------------------------------------------------------------------------
def read_rows(csv_path):
    if not csv_path.exists():
        return []
    with open(csv_path, newline="") as f:
        return list(csv.DictReader(f))


def summarize(rows):
    summary = {}
    for mode in MODES:
        sel = [r for r in rows if r["mode"] == mode]
        if not sel:
            continue
        stats = {"n_images": len(sel)}
        for key in ("iou", "dice", "pixel_acc"):
            v = np.array([float(r[key]) for r in sel])
            stats[key] = {
                "mean": float(v.mean()),
                "std": float(v.std()),
                "median": float(np.median(v)),
            }
        summary[mode] = stats
    return summary


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(description="Zero-shot SAM2 evaluation on ISIC 2018")
    p.add_argument("--data_root", default="data/")
    p.add_argument("--split", default="val", choices=["train", "val", "test"])
    p.add_argument("--out_dir", default="results/zero_shot_sam2",
                   help="Outputs go to <out_dir>/<split>/")
    p.add_argument("--model", default="tiny", choices=list(MODEL_ZOO))
    p.add_argument("--sam2_config", default=None, help="Override hydra config path")
    p.add_argument("--checkpoint", default=None, help="Override checkpoint path")
    p.add_argument("--precision", default="fp32", choices=["fp32", "fp16", "bf16"],
                   help="Autocast dtype on CUDA. GTX 1660 Ti: use fp32 or fp16 (no native bf16).")
    p.add_argument("--box_jitter", type=float, default=0.0,
                   help="Relative box noise (e.g. 0.1). 0 = tight GT box.")
    p.add_argument("--limit", type=int, default=None, help="Only the first N images (smoke test)")
    p.add_argument("--n_overlays", type=int, default=10, help="How many overlay images to save")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--overwrite", action="store_true", help="Ignore existing results and redo all")
    return p.parse_args()


def main():
    args = parse_args()
    self_test()

    # Reproducibility
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    # if torch.cuda.is_available():
    #     device = torch.device("cuda")
    # elif torch.backends.mps.is_available():
    #     device = torch.device("mps")
    # else:
    #     device = torch.device("cpu")
    device = torch.device("cpu")
    print(f"Device: {device}")

    out_root = Path(args.out_dir) / args.split
    for mode in MODES:
        (out_root / mode / "masks").mkdir(parents=True, exist_ok=True)
    (out_root / "overlays").mkdir(parents=True, exist_ok=True)
    csv_path = out_root / "per_image_metrics.csv"

    names = list_images(args.data_root, args.split, args.limit)
    print(f"{len(names)} images in split '{args.split}'")

    # Resume: (name, mode) pairs already in the CSV are not recomputed.
    if args.overwrite and csv_path.exists():
        csv_path.unlink()
    done = {(r["name"], r["mode"]) for r in read_rows(csv_path)}
    todo = [n for n in names if not all((n, m) in done for m in MODES)]
    print(f"{len(names) - len(todo)} already done, {len(todo)} to run")

    predict_fn, model_info = make_sam2_predict_fn(args, device)

    new_file = not csv_path.exists()
    skipped_empty = []
    t0 = time.time()
    with open(csv_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        if new_file:
            writer.writeheader()

        for i, name in enumerate(tqdm(todo, desc="Evaluating")):
            image, gt = load_pair(args.data_root, args.split, name)
            if gt.sum() == 0:
                skipped_empty.append(name)
                continue

            # Per-image RNG keyed on name index -> jitter is deterministic and resume-safe
            rng = np.random.default_rng(args.seed + names.index(name))
            prompts = build_prompts(gt, args.box_jitter, rng)
            results = predict_fn(image, prompts)

            stem = Path(name).stem
            preds = {}
            for mode, (mask, score) in results.items():
                m = compute_metrics(mask, gt)
                if m is None:
                    continue
                preds[mode] = mask
                Image.fromarray((mask * 255).astype(np.uint8)).save(
                    out_root / mode / "masks" / f"{stem}_pred.png"
                )
                writer.writerow({
                    "name": name, "mode": mode,
                    "iou": f"{m['iou']:.6f}", "dice": f"{m['dice']:.6f}",
                    "pixel_acc": f"{m['pixel_acc']:.6f}",
                    "score": f"{score:.6f}", "gt_area_frac": f"{gt.mean():.6f}",
                })
            f.flush()  # keep the CSV valid if the run is interrupted

            if i < args.n_overlays:
                Image.fromarray(make_overlay(image, gt, preds)).save(
                    out_root / "overlays" / f"{stem}_overlay.jpg", quality=90
                )

    # Summary over every image in this run's list (including resumed ones)
    selected = set(names)
    rows = [r for r in read_rows(csv_path) if r["name"] in selected]
    summary = {
        "config": {
            "split": args.split,
            "n_images_requested": len(names),
            "n_empty_gt_skipped": len(skipped_empty),
            "model": args.model,
            **model_info,
            "precision": args.precision,
            "box_jitter": args.box_jitter,
            "seed": args.seed,
            "device": str(device),
            "prompt_policy": {
                "box": "tight GT bounding box, multimask_output=False",
                "point": "max distance-transform pixel inside GT, multimask_output=True, best score",
                "box_point": "box + point, multimask_output=False",
            },
            "torch": torch.__version__,
            "runtime_seconds": round(time.time() - t0, 1),
        },
        "results": summarize(rows),
    }
    with open(out_root / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\n=== Summary (mean +- std) ===")
    for mode, s in summary["results"].items():
        print(f"{mode:10s} n={s['n_images']:4d}  "
              f"IoU {s['iou']['mean']:.4f} +- {s['iou']['std']:.4f}  "
              f"Dice {s['dice']['mean']:.4f} +- {s['dice']['std']:.4f}")
    if skipped_empty:
        print(f"Skipped {len(skipped_empty)} images with empty GT: {skipped_empty[:5]}")
    print(f"\nSaved to {out_root}/")


if __name__ == "__main__":
    main()
