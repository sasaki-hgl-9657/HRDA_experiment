#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
UDA segmentation analysis for GTA->Cityscapes (Cityscapes 19 classes, trainId 0-18, ignore=255).

Subcommands:
  - eval:     compute confusion matrix, per-class IoU/Precision/Recall, per-image IoU for key classes
  - compare:  compare two eval outputs (delta table, key-class confusion rates, train error breakdown)
  - labelstats: compute presence rate / pixel share / component size / y-position / pole co-occurrence from a label directory

Assumptions:
  - GT and Pred are label images containing trainIds (0..18) or ignore=255.
  - Pred invalid ids are treated as "invalid" column, which counts as FN for the GT class.
  - Files matched by relative path under gt_dir; pred_dir must mirror structure.
"""

from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional

import numpy as np
from PIL import Image
import pandas as pd

import matplotlib
matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt

try:
    from scipy import ndimage as ndi
    _HAS_SCIPY = True
except Exception:
    _HAS_SCIPY = False


# -----------------------------
# Cityscapes 19 classes (trainId)
# -----------------------------
CLASS_NAMES = [
    "road", "sidewalk", "building", "wall", "fence", "pole",
    "traffic light", "traffic sign", "vegetation", "terrain", "sky",
    "person", "rider", "car", "truck", "bus", "train", "motorcycle", "bicycle"
]
NAME_TO_ID = {n: i for i, n in enumerate(CLASS_NAMES)}

DEFAULT_SMALL_CLASSES = ["traffic light", "traffic sign", "person", "rider", "motorcycle", "bicycle"]
DEFAULT_SIMILAR_PAIRS = [("person", "rider"), ("motorcycle", "bicycle")]
DEFAULT_FOCUS_CLASSES = ["train", "traffic sign", "traffic light"]


@dataclass
class EvalConfig:
    num_classes: int = 19
    ignore_label: int = 255
    recursive: bool = True


def read_label_png(path: Path) -> np.ndarray:
    """Read label image as int64 array."""
    with Image.open(path) as im:
        arr = np.array(im, dtype=np.int64)
    return arr


def collect_pairs(gt_dir: Path, pred_dir: Path, recursive: bool) -> List[Tuple[Path, Path, Path]]:
    """
    Return list of (gt_path, pred_path, rel_path) pairs.
    Uses relative path matching: pred_path = pred_dir / rel_path.
    """
    gt_dir = gt_dir.resolve()
    pred_dir = pred_dir.resolve()
    pattern = "**/*.png" if recursive else "*.png"
    gt_files = sorted(gt_dir.glob(pattern))
    pairs = []
    missing = 0
    for gt_path in gt_files:
        rel = gt_path.relative_to(gt_dir)
        pred_path = pred_dir / rel
        if pred_path.exists():
            pairs.append((gt_path, pred_path, rel))
        else:
            missing += 1
    if len(pairs) == 0:
        raise FileNotFoundError(
            f"No matched GT/Pred png pairs found.\n"
            f"GT dir: {gt_dir}\nPred dir: {pred_dir}\n"
            f"Tip: Ensure the prediction directory mirrors the GT directory structure."
        )
    if missing > 0:
        print(f"[WARN] Missing predictions for {missing} GT files (skipped).")
    return pairs


def update_confusion(cm: np.ndarray, gt: np.ndarray, pred: np.ndarray, num_classes: int, ignore_label: int) -> None:
    """
    cm shape: (num_classes, num_classes+1)
    - rows: GT class 0..18
    - cols: Pred class 0..18, plus last column = invalid/out-of-range
    """
    gt = gt.reshape(-1)
    pred = pred.reshape(-1)

    valid = (gt != ignore_label) & (gt >= 0) & (gt < num_classes)
    gt_v = gt[valid]
    pred_v = pred[valid]

    # map invalid predictions to last column
    pred_m = np.where((pred_v >= 0) & (pred_v < num_classes), pred_v, num_classes)

    K = num_classes + 1
    idx = gt_v * K + pred_m
    binc = np.bincount(idx, minlength=num_classes * K).astype(np.int64)
    cm += binc.reshape(num_classes, K)


def compute_metrics_from_cm(cm: np.ndarray, num_classes: int) -> pd.DataFrame:
    """
    cm shape: (num_classes, num_classes+1)
    For IoU/Prec/Rec, use:
      TP = diag(cm[:, :num_classes])
      row_sum includes invalid col (FN includes invalid predictions)
      col_sum excludes invalid col
    """
    cm19 = cm[:, :num_classes]
    tp = np.diag(cm19).astype(np.float64)
    row_sum = cm.sum(axis=1).astype(np.float64)          # includes invalid
    col_sum = cm19.sum(axis=0).astype(np.float64)        # excludes invalid

    fn = row_sum - tp
    fp = col_sum - tp

    eps = 1e-12
    iou = tp / (tp + fp + fn + eps)
    prec = tp / (tp + fp + eps)
    rec = tp / (tp + fn + eps)

    pred_area = col_sum
    gt_area = row_sum
    invalid_pred_for_gt = cm[:, num_classes].astype(np.float64)

    df = pd.DataFrame({
        "class_id": np.arange(num_classes, dtype=int),
        "class_name": CLASS_NAMES[:num_classes],
        "IoU": iou,
        "Precision": prec,
        "Recall": rec,
        "GT_pixels": gt_area,
        "Pred_pixels": pred_area,
        "InvalidPred_pixels_for_GT": invalid_pred_for_gt,
        "InvalidPred_rate_for_GT": invalid_pred_for_gt / (gt_area + eps),
    })
    df["GT_pixel_share"] = df["GT_pixels"] / (df["GT_pixels"].sum() + eps)
    df["Pred_pixel_share"] = df["Pred_pixels"] / (df["Pred_pixels"].sum() + eps)
    df["mIoU"] = df["IoU"].mean()
    return df


def per_image_iou(gt: np.ndarray, pred: np.ndarray, cls_id: int, ignore_label: int) -> float:
    mask = (gt != ignore_label)
    gt_c = (gt == cls_id) & mask
    pred_c = (pred == cls_id) & mask
    inter = np.logical_and(gt_c, pred_c).sum()
    union = np.logical_or(gt_c, pred_c).sum()
    if union == 0:
        return float("nan")  # class absent in both, ignore in distribution
    return float(inter / union)


def save_barplot(values: List[float], labels: List[str], out_path: Path, title: str) -> None:
    plt.figure()
    x = np.arange(len(values))
    plt.bar(x, values)
    plt.xticks(x, labels, rotation=60, ha="right")
    plt.title(title)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=200)
    plt.close()


def save_delta_iou_plot(df_delta: pd.DataFrame, out_path: Path, topk: int = 19) -> None:
    # sort by delta
    d = df_delta.sort_values("dIoU")
    if topk is not None and topk < len(d):
        d = pd.concat([d.head(topk // 2), d.tail(topk // 2)], axis=0)
    plt.figure(figsize=(10, 5))
    plt.bar(d["class_name"], d["dIoU"])
    plt.xticks(rotation=60, ha="right")
    plt.title("Delta IoU (B - A)")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=200)
    plt.close()


def eval_command(args: argparse.Namespace) -> None:
    cfg = EvalConfig(ignore_label=args.ignore_label, recursive=args.recursive)
    gt_dir = Path(args.gt_dir)
    pred_dir = Path(args.pred_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pairs = collect_pairs(gt_dir, pred_dir, recursive=cfg.recursive)
    num_classes = cfg.num_classes
    cm = np.zeros((num_classes, num_classes + 1), dtype=np.int64)

    # per-image IoU for focus classes
    focus_names = args.focus_classes
    focus_ids = [NAME_TO_ID[n] for n in focus_names]
    per_img_rows = []

    for gt_path, pred_path, rel in pairs:
        gt = read_label_png(gt_path)
        pred = read_label_png(pred_path)

        update_confusion(cm, gt, pred, num_classes=num_classes, ignore_label=cfg.ignore_label)

        row = {"rel_path": str(rel)}
        for cid, cname in zip(focus_ids, focus_names):
            row[f"IoU_{cname}"] = per_image_iou(gt, pred, cid, ignore_label=cfg.ignore_label)
        per_img_rows.append(row)

    # metrics
    df = compute_metrics_from_cm(cm, num_classes=num_classes)
    miou = float(df["IoU"].mean())

    # save
    np.save(out_dir / "confusion.npy", cm)
    df.to_csv(out_dir / "metrics.csv", index=False)
    pd.DataFrame(per_img_rows).to_csv(out_dir / "per_image_iou_focus.csv", index=False)

    # quick text summary
    summary = {
        "gt_dir": str(gt_dir),
        "pred_dir": str(pred_dir),
        "num_pairs": len(pairs),
        "ignore_label": cfg.ignore_label,
        "mIoU": miou,
        "focus_classes": focus_names
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # simple plot: IoU bar
    save_barplot(df["IoU"].tolist(), df["class_name"].tolist(), out_dir / "plots" / "iou_per_class.png", "IoU per class")
    print(f"[OK] eval done. mIoU={miou:.4f}  -> {out_dir}")


def load_eval_dir(eval_dir: Path) -> Tuple[pd.DataFrame, np.ndarray]:
    df = pd.read_csv(eval_dir / "metrics.csv")
    cm = np.load(eval_dir / "confusion.npy")
    return df, cm


def confusion_topk_for_gt(cm: np.ndarray, gt_id: int, k: int, include_invalid: bool = True) -> List[Tuple[str, float, int]]:
    """
    For a given GT class row, return top-k predicted classes with rates.
    cm shape: (19, 20). last col is invalid.
    """
    row = cm[gt_id].astype(np.float64)
    denom = row.sum() + 1e-12
    entries = []
    for pred_id in range(19):
        entries.append((CLASS_NAMES[pred_id], float(row[pred_id] / denom), int(row[pred_id])))
    if include_invalid:
        entries.append(("invalid", float(row[19] / denom), int(row[19])))
    entries.sort(key=lambda x: x[1], reverse=True)
    return entries[:k]


def pair_confusion_rates(cm: np.ndarray, a: int, b: int) -> Dict[str, float]:
    """
    confusion rate a->b and b->a (row-normalized), using cm (rows GT, cols Pred + invalid)
    """
    row_a = cm[a].sum() + 1e-12
    row_b = cm[b].sum() + 1e-12
    return {
        f"{CLASS_NAMES[a]}->${CLASS_NAMES[b]}": float(cm[a, b] / row_a),
        f"{CLASS_NAMES[b]}->${CLASS_NAMES[a]}": float(cm[b, a] / row_b),
    }


# def compare_command(args: argparse.Namespace) -> None:
#     a_dir = Path(args.a)
#     b_dir = Path(args.b)
#     out_dir = Path(args.out_dir)
#     out_dir.mkdir(parents=True, exist_ok=True)

#     df_a, cm_a = load_eval_dir(a_dir)
#     df_b, cm_b = load_eval_dir(b_dir)

#     # delta metrics
#     dfm_a = df_a[["class_id", "class_name", "IoU", "Precision", "Recall", "GT_pixels", "Pred_pixels"]].copy()
#     dfm_b = df_b[["class_id", "class_name", "IoU", "Precision", "Recall", "GT_pixels", "Pred_pixels"]].copy()

#     df_delta = dfm_a.merge(dfm_b, on=["class_id", "class_name"], suffixes=("_A", "_B"))
#     for col in ["IoU", "Precision", "Recall", "Pred_pixels"]:
#         df_delta[f"d{col}"] = df_delta[f"{col}_B"] - df_delta[f"{col}_A"]

#     df_delta.to_csv(out_dir / "delta_metrics.csv", index=False)
#     save_delta_iou_plot(df_delta, out_dir / "plots" / "delta_iou.png", topk=19)

#     # train breakdown
#     train_id = NAME_TO_ID["train"]
#     top_a = confusion_topk_for_gt(cm_a, train_id, k=args.topk, include_invalid=True)
#     top_b = confusion_topk_for_gt(cm_b, train_id, k=args.topk, include_invalid=True)
#     with (out_dir / "train_topk.txt").open("w", encoding="utf-8") as f:
#         f.write("=== GT=train top-k predicted (A) ===\n")
#         for name, rate, cnt in top_a:
#             f.write(f"{name:>14s}  rate={rate:.4f}  pixels={cnt}\n")
#         f.write("\n=== GT=train top-k predicted (B) ===\n")
#         for name, rate, cnt in top_b:
#             f.write(f"{name:>14s}  rate={rate:.4f}  pixels={cnt}\n")

#     # similar pairs confusion
#     pairs = args.pairs
#     pair_rows = []
#     for p in pairs:
#         a_name, b_name = p.split(",")
#         ia, ib = NAME_TO_ID[a_name], NAME_TO_ID[b_name]
#         ra = pair_confusion_rates(cm_a, ia, ib)
#         rb = pair_confusion_rates(cm_b, ia, ib)
#         pair_rows.append({
#             "pair": f"{a_name}<->{b_name}",
#             "A_a_to_b": list(ra.values())[0],
#             "A_b_to_a": list(ra.values())[1],
#             "B_a_to_b": list(rb.values())[0],
#             "B_b_to_a": list(rb.values())[1],
#             "d_a_to_b": list(rb.values())[0] - list(ra.values())[0],
#             "d_b_to_a": list(rb.values())[1] - list(ra.values())[1],
#         })
#     df_pairs = pd.DataFrame(pair_rows)
#     df_pairs.to_csv(out_dir / "similar_pairs_confusion.csv", index=False)

#     # small class summary
#     small_names = args.small_classes
#     small_ids = [NAME_TO_ID[n] for n in small_names]
#     df_small = df_delta[df_delta["class_id"].isin(small_ids)].copy()
#     df_small.to_csv(out_dir / "delta_small_classes.csv", index=False)

#     # quick print
#     miou_a = float(df_a["IoU"].mean())
#     miou_b = float(df_b["IoU"].mean())
#     print(f"[OK] compare done. mIoU A={miou_a:.4f}  B={miou_b:.4f}  d={miou_b-miou_a:+.4f}  -> {out_dir}")

def compare_command(args: argparse.Namespace) -> None:
    a_dir = Path(args.a)
    b_dir = Path(args.b)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df_a, cm_a = load_eval_dir(a_dir)
    df_b, cm_b = load_eval_dir(b_dir)

    # delta metrics
    dfm_a = df_a[["class_id", "class_name", "IoU", "Precision", "Recall", "GT_pixels", "Pred_pixels"]].copy()
    dfm_b = df_b[["class_id", "class_name", "IoU", "Precision", "Recall", "GT_pixels", "Pred_pixels"]].copy()

    df_delta = dfm_a.merge(dfm_b, on=["class_id", "class_name"], suffixes=("_A", "_B"))
    for col in ["IoU", "Precision", "Recall", "Pred_pixels"]:
        df_delta[f"d{col}"] = df_delta[f"{col}_B"] - df_delta[f"{col}_A"]

    df_delta.to_csv(out_dir / "delta_metrics.csv", index=False)
    save_delta_iou_plot(df_delta, out_dir / "plots" / "delta_iou.png", topk=19)

    # -------------------------
    # breakdown (GT row top-k) for multiple classes
    # -------------------------
    breakdown_names = args.breakdown_classes  # e.g., ["train","person","bicycle"]
    breakdown_ids = [NAME_TO_ID[n] for n in breakdown_names]

    out_txt = out_dir / "gtrow_topk.txt"
    with out_txt.open("w", encoding="utf-8") as f:
        for cname, cid in zip(breakdown_names, breakdown_ids):
            top_a = confusion_topk_for_gt(cm_a, cid, k=args.topk, include_invalid=True)
            top_b = confusion_topk_for_gt(cm_b, cid, k=args.topk, include_invalid=True)

            f.write(f"=== GT={cname} top-{args.topk} predicted (A) ===\n")
            for name, rate, cnt in top_a:
                f.write(f"{name:>14s}  rate={rate:.4f}  pixels={cnt}\n")

            f.write(f"\n=== GT={cname} top-{args.topk} predicted (B) ===\n")
            for name, rate, cnt in top_b:
                f.write(f"{name:>14s}  rate={rate:.4f}  pixels={cnt}\n")
            f.write("\n\n")

    # （任意）“出現量”サマリ：GT_pixels / Pred_pixels / ΔPred_pixels / ΔIoU など
    df_break = df_delta[df_delta["class_id"].isin(breakdown_ids)].copy()
    keep_cols = [
        "class_name",
        "GT_pixels_A", "Pred_pixels_A",
        "GT_pixels_B", "Pred_pixels_B",
        "dPred_pixels", "dIoU", "dPrecision", "dRecall"
    ]
    # 存在しない列があると落ちるので保険（将来の改造に強い）
    keep_cols = [c for c in keep_cols if c in df_break.columns]
    df_break[keep_cols].to_csv(out_dir / "breakdown_pixel_summary.csv", index=False)

    # -------------------------
    # similar pairs confusion
    # -------------------------
    pairs = args.pairs
    pair_rows = []
    for p in pairs:
        a_name, b_name = p.split(",")
        ia, ib = NAME_TO_ID[a_name], NAME_TO_ID[b_name]
        ra = pair_confusion_rates(cm_a, ia, ib)
        rb = pair_confusion_rates(cm_b, ia, ib)
        pair_rows.append({
            "pair": f"{a_name}<->{b_name}",
            "A_a_to_b": list(ra.values())[0],
            "A_b_to_a": list(ra.values())[1],
            "B_a_to_b": list(rb.values())[0],
            "B_b_to_a": list(rb.values())[1],
            "d_a_to_b": list(rb.values())[0] - list(ra.values())[0],
            "d_b_to_a": list(rb.values())[1] - list(ra.values())[1],
        })
    df_pairs = pd.DataFrame(pair_rows)
    df_pairs.to_csv(out_dir / "similar_pairs_confusion.csv", index=False)

    # small class summary
    small_names = args.small_classes
    small_ids = [NAME_TO_ID[n] for n in small_names]
    df_small = df_delta[df_delta["class_id"].isin(small_ids)].copy()
    df_small.to_csv(out_dir / "delta_small_classes.csv", index=False)

    # quick print
    miou_a = float(df_a["IoU"].mean())
    miou_b = float(df_b["IoU"].mean())
    print(f"[OK] compare done. mIoU A={miou_a:.4f}  B={miou_b:.4f}  d={miou_b-miou_a:+.4f}  -> {out_dir}")


# -----------------------------
# Label stats (presence, pixel share, component sizes, y-position, pole co-occurrence)
# -----------------------------
def list_label_files(label_dir: Path, recursive: bool) -> List[Path]:
    pattern = "**/*.png" if recursive else "*.png"
    files = sorted(label_dir.glob(pattern))
    if len(files) == 0:
        raise FileNotFoundError(f"No png files found in {label_dir}")
    return files


def _ensure_scipy():
    if not _HAS_SCIPY:
        raise RuntimeError("scipy is required for labelstats (connected components/dilation). Install: pip install scipy")


def labelstats_command(args: argparse.Namespace) -> None:
    _ensure_scipy()

    label_dir = Path(args.label_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    files = list_label_files(label_dir, recursive=args.recursive)
    num_classes = 19
    ignore = args.ignore_label
    thr = args.presence_threshold
    radius = args.radius

    # global accumulators
    total_pixels = 0
    class_pixels = np.zeros(num_classes, dtype=np.int64)
    presence_count = np.zeros(num_classes, dtype=np.int64)
    img_count = 0

    # component stats for selected classes
    comp_classes = args.component_classes
    comp_ids = [NAME_TO_ID[n] for n in comp_classes]
    pole_id = NAME_TO_ID["pole"]

    comp_sizes: Dict[int, List[int]] = {cid: [] for cid in comp_ids}
    comp_y: Dict[int, List[float]] = {cid: [] for cid in comp_ids}

    # pole co-occurrence: for sign/light components
    comp_pole_touch: Dict[int, int] = {cid: 0 for cid in comp_ids}
    comp_total: Dict[int, int] = {cid: 0 for cid in comp_ids}

    structure = np.ones((2 * radius + 1, 2 * radius + 1), dtype=bool)

    for p in files:
        lab = read_label_png(p)
        valid = (lab != ignore) & (lab >= 0) & (lab < num_classes)
        img_count += 1

        total_pixels += int(valid.sum())
        for c in range(num_classes):
            cnt = int(((lab == c) & valid).sum())
            class_pixels[c] += cnt
            if cnt >= thr:
                presence_count[c] += 1

        # component stats
        pole_mask = (lab == pole_id) & valid
        H, W = lab.shape[:2]

        for cid in comp_ids:
            mask = (lab == cid) & valid
            if mask.sum() == 0:
                continue

            labeled, n = ndi.label(mask)
            if n == 0:
                continue

            slices = ndi.find_objects(labeled)
            for k, sl in enumerate(slices, start=1):
                if sl is None:
                    continue
                region = (labeled[sl] == k)
                size = int(region.sum())
                if size <= 0:
                    continue

                # centroid y (normalized 0..1)
                ys, xs = np.nonzero(region)
                # ys are within slice coords
                y_abs = ys.mean() + sl[0].start
                y_norm = float(y_abs / max(H - 1, 1))

                comp_sizes[cid].append(size)
                comp_y[cid].append(y_norm)

                comp_total[cid] += 1

                # pole touch: dilate region and check overlap with pole_mask in same slice neighborhood
                # Build a full-size mask only for this component (cheap: use slice)
                reg_full = np.zeros_like(mask, dtype=bool)
                reg_full[sl] = region
                dil = ndi.binary_dilation(reg_full, structure=structure)
                if np.any(dil & pole_mask):
                    comp_pole_touch[cid] += 1

    # summarize
    eps = 1e-12
    pixel_share = class_pixels / (class_pixels.sum() + eps)
    presence_rate = presence_count / max(img_count, 1)

    df = pd.DataFrame({
        "class_id": np.arange(num_classes, dtype=int),
        "class_name": CLASS_NAMES,
        "pixels": class_pixels,
        "pixel_share": pixel_share,
        f"presence_rate@{thr}px": presence_rate,
        "num_images": img_count
    })
    df.to_csv(out_dir / "labelstats_overview.csv", index=False)

    # plots: presence + pixel share for small classes
    small_ids = [NAME_TO_ID[n] for n in DEFAULT_SMALL_CLASSES]
    df_small = df[df["class_id"].isin(small_ids)].copy()
    df_small.to_csv(out_dir / "labelstats_small.csv", index=False)

    save_barplot(
        df_small[f"presence_rate@{thr}px"].tolist(),
        df_small["class_name"].tolist(),
        out_dir / "plots" / f"presence_small_thr{thr}.png",
        f"Presence rate (>= {thr} px) - small classes"
    )
    save_barplot(
        df_small["pixel_share"].tolist(),
        df_small["class_name"].tolist(),
        out_dir / "plots" / "pixelshare_small.png",
        "Pixel share - small classes"
    )

    # component stats output
    comp_rows = []
    for cid in comp_ids:
        sizes = np.array(comp_sizes[cid], dtype=np.float64)
        ys = np.array(comp_y[cid], dtype=np.float64)
        n = len(sizes)
        touch = comp_pole_touch[cid]
        comp_rows.append({
            "class_name": CLASS_NAMES[cid],
            "num_components": n,
            "size_mean": float(np.mean(sizes)) if n else float("nan"),
            "size_median": float(np.median(sizes)) if n else float("nan"),
            "size_p90": float(np.quantile(sizes, 0.90)) if n else float("nan"),
            "y_mean": float(np.mean(ys)) if n else float("nan"),
            "y_median": float(np.median(ys)) if n else float("nan"),
            f"pole_touch_rate@r{radius}": float(touch / max(comp_total[cid], 1))
        })
        # hist plots
        if n > 0:
            plt.figure()
            plt.hist(sizes, bins=40)
            plt.title(f"Component size histogram: {CLASS_NAMES[cid]}")
            plt.tight_layout()
            plt.savefig(out_dir / "plots" / f"comp_size_{CLASS_NAMES[cid].replace(' ','_')}.png", dpi=200)
            plt.close()

            plt.figure()
            plt.hist(ys, bins=30, range=(0, 1))
            plt.title(f"Y-position histogram (normalized): {CLASS_NAMES[cid]}")
            plt.tight_layout()
            plt.savefig(out_dir / "plots" / f"comp_y_{CLASS_NAMES[cid].replace(' ','_')}.png", dpi=200)
            plt.close()

    pd.DataFrame(comp_rows).to_csv(out_dir / "component_stats.csv", index=False)
    print(f"[OK] labelstats done -> {out_dir}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="UDA Segmentation Analysis (Cityscapes 19 classes)")
    sub = p.add_subparsers(dest="cmd", required=True)

    # eval
    pe = sub.add_parser("eval", help="Evaluate predictions against GT and save confusion/metrics.")
    pe.add_argument("--gt_dir", type=str, required=True)
    pe.add_argument("--pred_dir", type=str, required=True)
    pe.add_argument("--out_dir", type=str, required=True)
    pe.add_argument("--ignore_label", type=int, default=255)
    pe.add_argument("--recursive", action="store_true")
    pe.add_argument(
        "--focus_classes", nargs="+",
        default=DEFAULT_FOCUS_CLASSES,
        help="Classes for per-image IoU distribution (names must match Cityscapes trainId class names)."
    )
    pe.set_defaults(func=eval_command)

    # compare
    pc = sub.add_parser("compare", help="Compare two eval outputs (A vs B).")
    pc.add_argument("--a", type=str, required=True, help="Eval output directory A (contains metrics.csv, confusion.npy)")
    pc.add_argument("--b", type=str, required=True, help="Eval output directory B")
    pc.add_argument("--out_dir", type=str, required=True)
    pc.add_argument("--topk", type=int, default=8)
    pc.add_argument(
        "--pairs", nargs="+",
        default=[f"{a},{b}" for (a, b) in DEFAULT_SIMILAR_PAIRS],
        help="Similar class pairs as 'name1,name2' (e.g., 'person,rider')."
    )
    pc.add_argument(
        "--small_classes", nargs="+",
        default=DEFAULT_SMALL_CLASSES,
        help="Small classes list for summary table."
    )
    pc.add_argument(
    "--breakdown_classes", nargs="+",
    default=["train", "person", "bicycle", "motorcycle"],
    help="Classes to output GT-row top-k predicted breakdown (e.g., train person bicycle)."
    )

    pc.set_defaults(func=compare_command)

    # labelstats
    ps = sub.add_parser("labelstats", help="Compute label statistics from a directory of label maps.")
    ps.add_argument("--label_dir", type=str, required=True)
    ps.add_argument("--out_dir", type=str, required=True)
    ps.add_argument("--ignore_label", type=int, default=255)
    ps.add_argument("--recursive", action="store_true")
    ps.add_argument("--presence_threshold", type=int, default=50, help="Pixels threshold for presence rate")
    ps.add_argument("--radius", type=int, default=7, help="Radius (px) for pole co-occurrence (dilation window)")
    ps.add_argument(
        "--component_classes", nargs="+",
        default=["traffic sign", "traffic light"],
        help="Classes to compute component size/y-position/pole-touch stats."
    )
    ps.set_defaults(func=labelstats_command)

    return p


def main():
    parser = build_parser()
    args = parser.parse_args()

    # sanity check: class names
    def _check_names(names: List[str], where: str):
        for n in names:
            if n not in NAME_TO_ID:
                raise ValueError(
                    f"Unknown class name '{n}' in {where}.\n"
                    f"Valid names: {list(NAME_TO_ID.keys())}"
                )
    if args.cmd == "eval":
        _check_names(args.focus_classes, "focus_classes")
    if args.cmd == "compare":
        _check_names(args.small_classes, "small_classes")
        for p in args.pairs:
            a, b = p.split(",")
            _check_names([a, b], "pairs")
    if args.cmd == "labelstats":
        _check_names(args.component_classes, "component_classes")

    args.func(args)


if __name__ == "__main__":
    main()


# # 1) それぞれ評価（Ave / 新条件）
# python analysisScript/matrixScript.py eval \
#   --gt_dir /root/data/DATUM/cityscapes/gtFine/val \
#   --pred_dir /root/data/hrda/work_dirs/local-exp40/251128_0735_gtaHR2csHR_1024x1024_dacs_a999_fdthings_rcs001-20_cpl2_hrda1-512-01_daformer_sepaspp_sl_mitb5_poly10warm_s0_09cd6/preds_trainid \
#   --out_dir /root/work/analysisScript/out/ave2 --recursive

# python analysisScript/matrixScript.py eval \
#   --gt_dir /root/data/DATUM/cityscapes/gtFine/val \
#   --pred_dir /root/data/hrda/work_dirs/local-exp40/260120_1048_gtaHR2csHR_1024x1024_dacs_a999_fdthings_rcs001-20_cpl2_hrda1-512-01_daformer_sepaspp_sl_mitb5_poly10warm_s0_56ac0/preds_trainid \
#   --out_dir /root/work/analysisScript/out/new2 --recursive

# #2) 比較（ΔIoU、主要落ち/上がり、trainの吸われ先TopK、類似ペア混同率など）
# python analysisScript/matrixScript.py compare \
#   --a /root/work/analysisScript/out/ave2 --b /root/work/analysisScript/out/new2 --out_dir /root/work/analysisScript/out/compare3

# # 3) （任意）生成データ/擬似ラベルなど “ラベル群” の出現率・画素比率・サイズ・位置・pole共起
# python analysisScript/matrixScript.py labelstats \
#   --label_dir /path/to/generated_label_trainIds \
#   --out_dir /root/work/analysisScript/out/genStats --recursive \
#   --presence_threshold 50 --radius 7