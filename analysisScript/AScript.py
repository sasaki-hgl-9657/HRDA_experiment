#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
AScript.py (revised)

A) Compute confusion matrices for two prediction folders vs Cityscapes GT.

This revised version supports:
- GT: *_gtFine_labelTrainIds.png (trainId) or *_gtFine_labelIds.png (labelId -> trainId)
- Pred: either
  (1) single-channel png with trainId/labelId, OR
  (2) RGB visualization colored with Cityscapes palette (19-class colors)
      even if the filename ends with *_leftImg8bit.png.

Key idea:
- We DO NOT assume preds are single-channel.
- For each key, we keep multiple candidate pngs and try decoding them into trainIds.
- If a candidate is a real RGB photo (leftImg8bit), palette decoding yields many unknown colors,
  so we reject it and try the next candidate.

Usage:
  python analysisScript/AScript.py \
    --pred1 /path/to/predsA \
    --pred2 /path/to/predsB \
    --gt /path/to/cityscapes/gtFine/val \
    --out /path/to/out

Optional:
  --pred-format auto|trainId|labelId|cityscapes_color
  --rgb-unknown-thresh 0.02
"""

from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
from PIL import Image
from tqdm import tqdm

CITYSCAPES_NUM_CLASSES = 19
IGNORE_INDEX = 255
DEFAULT_TARGET_IDS = [17, 18]  # 17=motorcycle, 18=bicycle (trainIds)

# Cityscapes trainId -> color (official palette for 19 classes)
TRAINID_TO_COLOR = {
    0: (128,  64, 128),  # road
    1: (244,  35, 232),  # sidewalk
    2: ( 70,  70,  70),  # building
    3: (102, 102, 156),  # wall
    4: (190, 153, 153),  # fence
    5: (153, 153, 153),  # pole
    6: (250, 170,  30),  # traffic light
    7: (220, 220,   0),  # traffic sign
    8: (107, 142,  35),  # vegetation
    9: (152, 251, 152),  # terrain
    10:( 70, 130, 180),  # sky
    11:(220,  20,  60),  # person
    12:(255,   0,   0),  # rider
    13:(  0,   0, 142),  # car
    14:(  0,   0,  70),  # truck
    15:(  0,  60, 100),  # bus
    16:(  0,  80, 100),  # train
    17:(  0,   0, 230),  # motorcycle
    18:(119,  11,  32),  # bicycle
}
COLORPACK_TO_TRAINID = {(r << 16) + (g << 8) + b: tid for tid, (r, g, b) in TRAINID_TO_COLOR.items()}


def build_labelid_to_trainid_lut() -> np.ndarray:
    """Cityscapes labelIds -> trainIds LUT. Others -> 255."""
    lut = np.full(256, IGNORE_INDEX, dtype=np.uint8)
    mapping = {
        7: 0, 8: 1, 11: 2, 12: 3, 13: 4, 17: 5,
        19: 6, 20: 7, 21: 8, 22: 9, 23: 10, 24: 11,
        25: 12, 26: 13, 27: 14, 28: 15, 31: 16, 32: 17, 33: 18
    }
    for k, v in mapping.items():
        lut[k] = v
    return lut


LABELID2TRAINID_LUT = build_labelid_to_trainid_lut()


def load_label_png_2d(p: Path) -> np.ndarray:
    """Load a 2D label image (single-channel)."""
    arr = np.array(Image.open(p))
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D label png, got shape {arr.shape} at {p}")
    return arr.astype(np.int32)


def maybe_convert_gt(arr_2d: np.ndarray, gt_format: str) -> np.ndarray:
    if gt_format == "trainId":
        return arr_2d
    if gt_format == "labelId":
        arr_u8 = arr_2d.astype(np.uint8)
        return LABELID2TRAINID_LUT[arr_u8].astype(np.int32)
    raise ValueError(f"Unknown gt_format: {gt_format}")


def normalize_cityscapes_key(stem: str) -> str:
    """
    Common key between:
      - GT:  xxx_gtFine_labelTrainIds / xxx_gtFine_labelIds
      - Pred: xxx_leftImg8bit / xxx_pred / etc
    """
    for suf in ["_gtFine_labelTrainIds", "_gtFine_labelIds", "_leftImg8bit"]:
        if stem.endswith(suf):
            return stem[: -len(suf)]
    return stem


def collect_gt_files(gt_root: Path) -> tuple[list[Path], str]:
    """
    Return (gt_files, detected_format) where detected_format is 'trainId' or 'labelId'
    depending on which files exist.
    """
    train = sorted(gt_root.rglob("*_labelTrainIds.png"))
    if train:
        return train, "trainId"
    lab = sorted(gt_root.rglob("*_labelIds.png"))
    if lab:
        return lab, "labelId"
    raise RuntimeError(
        f"Could not find *_labelTrainIds.png or *_labelIds.png under {gt_root}. "
        "Are you pointing to gtFine/val ?"
    )


def index_pred_candidates(root: Path) -> dict[str, list[Path]]:
    """
    For preds: keep all png candidates per key (avoid overwrite accidents).
    We'll try decoding each candidate later.
    """
    d: dict[str, list[Path]] = {}
    for p in root.rglob("*.png"):
        key = normalize_cityscapes_key(p.stem)
        d.setdefault(key, []).append(p)

    # Sort candidates so that "mask-like" names are tried earlier, but we still allow leftImg8bit (viz).
    def score(p: Path) -> int:
        n = p.name
        s = 0
        if "pred" in n or "prediction" in n:
            s += 50
        if "labelTrainIds" in n or "labelIds" in n:
            s += 30
        # leftImg8bit: in your case it's often viz; don't penalize too hard
        if "leftImg8bit" in n:
            s += 10
        return -s  # smaller is earlier

    for k in d:
        d[k] = sorted(d[k], key=score)
    return d


def rgb_to_trainid(arr_rgb: np.ndarray, unknown_thresh: float) -> np.ndarray:
    """
    Convert RGB visualization with Cityscapes palette into trainId map.
    Pixels with non-palette colors -> IGNORE_INDEX.
    Reject if too many unknown colors (likely a real photo).
    """
    # accept (H,W,3) or (H,W,4) -> use first 3 channels
    if arr_rgb.shape[2] >= 3:
        arr_rgb = arr_rgb[..., :3]
    r = arr_rgb[..., 0].astype(np.int32)
    g = arr_rgb[..., 1].astype(np.int32)
    b = arr_rgb[..., 2].astype(np.int32)
    packed = (r << 16) + (g << 8) + b

    uniq, inv = np.unique(packed, return_inverse=True)
    mapped = np.full(uniq.shape, IGNORE_INDEX, dtype=np.int32)
    for i, u in enumerate(uniq):
        u = int(u)
        if u in COLORPACK_TO_TRAINID:
            mapped[i] = COLORPACK_TO_TRAINID[u]
    out = mapped[inv].reshape(packed.shape)

    unk_ratio = float((out == IGNORE_INDEX).mean())
    if unk_ratio > unknown_thresh:
        raise ValueError(
            f"RGB candidate looks NOT like Cityscapes palette labels "
            f"(unknown_ratio={unk_ratio:.3f} > {unknown_thresh})."
        )
    return out


def load_pred_as_trainid(p: Path, pred_format: str, rgb_unknown_thresh: float) -> np.ndarray:
    """
    Load prediction and normalize to trainId (0..18) with IGNORE_INDEX.
    pred_format:
      - auto: 2D -> infer trainId/labelId; 3D -> cityscapes_color
      - trainId: 2D values already trainId
      - labelId: 2D values are labelIds (map to trainId)
      - cityscapes_color: RGB uses Cityscapes palette
    """
    img = Image.open(p)
    arr = np.array(img)

    # 2D
    if arr.ndim == 2:
        a2 = arr.astype(np.int32)
        if pred_format == "trainId":
            return a2
        if pred_format == "labelId":
            return maybe_convert_gt(a2, "labelId")
        if pred_format == "cityscapes_color":
            # user explicitly asked color, but got 2D -> treat as trainId if plausible
            mx = int(a2.max())
            if mx <= 18 or mx == 255:
                return a2
            return maybe_convert_gt(a2, "labelId")

        # auto
        mx = int(a2.max())
        # Heuristic: trainId is 0..18 (plus 255 ignore)
        if mx <= 18 or mx == 255:
            return a2
        # Otherwise try labelId->trainId (common: values like 7,8,11..33)
        return maybe_convert_gt(a2, "labelId")

    # 3D (RGB/RGBA)
    if arr.ndim == 3 and arr.shape[2] in (3, 4):
        if pred_format in ("auto", "cityscapes_color"):
            return rgb_to_trainid(arr, unknown_thresh=rgb_unknown_thresh)
        raise ValueError(f"Got RGB pred but pred_format={pred_format}; use cityscapes_color or auto.")

    raise ValueError(f"Unsupported pred image shape {arr.shape} at {p}")


def fast_confusion_update(conf: np.ndarray, gt: np.ndarray, pred: np.ndarray, num_classes: int) -> None:
    mask = (gt != IGNORE_INDEX) & (pred != IGNORE_INDEX)
    gt_v = gt[mask].astype(np.int64)
    pr_v = pred[mask].astype(np.int64)
    valid = (gt_v >= 0) & (gt_v < num_classes) & (pr_v >= 0) & (pr_v < num_classes)
    gt_v = gt_v[valid]
    pr_v = pr_v[valid]
    idx = gt_v * num_classes + pr_v
    binc = np.bincount(idx, minlength=num_classes * num_classes)
    conf += binc.reshape(num_classes, num_classes)


def iou_from_conf(conf: np.ndarray) -> tuple[np.ndarray, float]:
    tp = np.diag(conf).astype(np.float64)
    fp = conf.sum(axis=0).astype(np.float64) - tp
    fn = conf.sum(axis=1).astype(np.float64) - tp
    denom = tp + fp + fn
    iou = np.divide(tp, denom, out=np.zeros_like(tp), where=denom > 0)
    miou = float(np.mean(iou))
    return iou, miou


def prf_from_conf(conf: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    tp = np.diag(conf).astype(np.float64)
    fp = conf.sum(axis=0).astype(np.float64) - tp
    fn = conf.sum(axis=1).astype(np.float64) - tp
    prec = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
    rec  = np.divide(tp, tp + fn, out=np.zeros_like(tp), where=(tp + fn) > 0)
    f1   = np.divide(2 * prec * rec, prec + rec, out=np.zeros_like(tp), where=(prec + rec) > 0)
    return prec, rec, f1


def conditional_2x3(conf: np.ndarray, a_id: int, b_id: int) -> np.ndarray:
    row_a = conf[a_id, :]
    row_b = conf[b_id, :]

    def make_row(row: np.ndarray) -> np.ndarray:
        pa = row[a_id]
        pb = row[b_id]
        po = row.sum() - pa - pb
        return np.array([pa, pb, po], dtype=np.int64)

    return np.stack([make_row(row_a), make_row(row_b)], axis=0)


def to_rate_rows(mat: np.ndarray) -> np.ndarray:
    denom = mat.sum(axis=1, keepdims=True).astype(np.float64)
    return np.divide(mat, denom, out=np.zeros_like(mat, dtype=np.float64), where=denom > 0)


def try_load_pred(cands: list[Path], pred_format: str, rgb_unknown_thresh: float) -> tuple[np.ndarray, Path]:
    last_err = None
    for cp in cands:
        try:
            pred = load_pred_as_trainid(cp, pred_format=pred_format, rgb_unknown_thresh=rgb_unknown_thresh)
            return pred, cp
        except Exception as e:
            last_err = e
            continue
    raise RuntimeError(f"All pred candidates failed. Last error: {last_err}. Candidates: {[str(c) for c in cands[:5]]} ...")


def main():
    global IGNORE_INDEX

    ap = argparse.ArgumentParser()
    ap.add_argument("--pred1", type=str, required=True, help="Prediction folder A (png trainIds or RGB cityscapes-color)")
    ap.add_argument("--pred2", type=str, required=True, help="Prediction folder B (png trainIds or RGB cityscapes-color)")
    ap.add_argument("--gt", type=str, required=True, help="GT folder (Cityscapes gtFine/val)")
    ap.add_argument("--gt-format", type=str, default="auto", choices=["auto", "trainId", "labelId"])
    ap.add_argument("--pred-format", type=str, default="auto",
                    choices=["auto", "trainId", "labelId", "cityscapes_color"],
                    help="How to interpret pred images. auto handles 2D(trainId/labelId) and RGB(cityscapes palette).")
    ap.add_argument("--rgb-unknown-thresh", type=float, default=0.02,
                    help="Reject RGB pred candidate if unknown color ratio exceeds this (likely a real photo).")
    ap.add_argument("--num-classes", type=int, default=CITYSCAPES_NUM_CLASSES)
    ap.add_argument("--ignore-index", type=int, default=IGNORE_INDEX)
    ap.add_argument("--targets", type=int, nargs=2, default=DEFAULT_TARGET_IDS,
                    help="Two trainIds for conditional matrix (default: 17 18)")
    ap.add_argument("--out", type=str, default="out_confusion", help="Output dir")
    ap.add_argument("--debug-first", type=int, default=3,
                    help="Print which pred files were used for first N matched samples.")
    args = ap.parse_args()

    IGNORE_INDEX = int(args.ignore_index)

    pred1_root = Path(args.pred1)
    pred2_root = Path(args.pred2)
    gt_root = Path(args.gt)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    gt_files, detected_gt_fmt = collect_gt_files(gt_root)
    if args.gt_format == "auto":
        gt_format = detected_gt_fmt
    else:
        gt_format = args.gt_format

    pred1_map = index_pred_candidates(pred1_root)
    pred2_map = index_pred_candidates(pred2_root)

    conf1 = np.zeros((args.num_classes, args.num_classes), dtype=np.int64)
    conf2 = np.zeros((args.num_classes, args.num_classes), dtype=np.int64)

    missing1 = 0
    missing2 = 0
    used = 0
    dbg_left = args.debug_first

    for gt_path in tqdm(gt_files, desc="Accumulating confusion"):
        key = normalize_cityscapes_key(gt_path.stem)
        cands1 = pred1_map.get(key, [])
        cands2 = pred2_map.get(key, [])
        if not cands1:
            missing1 += 1
        if not cands2:
            missing2 += 1
        if not cands1 or not cands2:
            continue

        gt = maybe_convert_gt(load_label_png_2d(gt_path), gt_format)
        pr1, used_p1 = try_load_pred(cands1, pred_format=args.pred_format, rgb_unknown_thresh=args.rgb_unknown_thresh)
        pr2, used_p2 = try_load_pred(cands2, pred_format=args.pred_format, rgb_unknown_thresh=args.rgb_unknown_thresh)

        if gt.shape != pr1.shape or gt.shape != pr2.shape:
            raise ValueError(
                f"Shape mismatch at key={key}: gt{gt.shape} "
                f"pr1{pr1.shape} ({used_p1}) pr2{pr2.shape} ({used_p2})"
            )

        if dbg_left > 0:
            print(f"[debug] key={key}")
            print(f"        GT : {gt_path}")
            print(f"        P1 : {used_p1}")
            print(f"        P2 : {used_p2}")
            dbg_left -= 1

        fast_confusion_update(conf1, gt, pr1, args.num_classes)
        fast_confusion_update(conf2, gt, pr2, args.num_classes)
        used += 1

    if used == 0:
        raise RuntimeError(
            "No matched files between GT and predictions.\n"
            "Check that preds contain corresponding files for Cityscapes val keys.\n"
            "This script matches by base key: city_seq_frame (e.g., frankfurt_000000_000294)."
        )

    iou1, miou1 = iou_from_conf(conf1)
    iou2, miou2 = iou_from_conf(conf2)
    prec1, rec1, f11 = prf_from_conf(conf1)
    prec2, rec2, f12 = prf_from_conf(conf2)

    a_id, b_id = args.targets
    cond1 = conditional_2x3(conf1, a_id, b_id)
    cond2 = conditional_2x3(conf2, a_id, b_id)
    cond1_rate = to_rate_rows(cond1)
    cond2_rate = to_rate_rows(cond2)
    cond_diff_rate = cond2_rate - cond1_rate

    print("\n=== Summary ===")
    print(f"GT format used: {gt_format} (detected: {detected_gt_fmt})")
    print(f"Pred format used: {args.pred_format}")
    print(f"Matched images used: {used} / GT files: {len(gt_files)}")
    print(f"Missing pred1 matches: {missing1}, missing pred2 matches: {missing2}")
    print(f"mIoU pred1: {miou1:.4f}")
    print(f"mIoU pred2: {miou2:.4f}")
    print(f"ΔmIoU (pred2 - pred1): {miou2 - miou1:+.4f}")

    def cls_line(cid: int, tag: str):
        print(
            f"{tag} cid={cid}: IoU {iou2[cid]:.4f} (pred2) vs {iou1[cid]:.4f} (pred1), "
            f"Δ {iou2[cid]-iou1[cid]:+.4f} | "
            f"Prec {prec2[cid]:.4f} vs {prec1[cid]:.4f}, "
            f"Rec {rec2[cid]:.4f} vs {rec1[cid]:.4f}"
        )

    cls_line(a_id, "TargetA")
    cls_line(b_id, "TargetB")

    print("\n=== Conditional 2x3 (counts) ===")
    print("Rows: GT=[A, B], Cols: Pred=[A, B, other]")
    print("pred1:\n", cond1)
    print("pred2:\n", cond2)

    print("\n=== Conditional 2x3 (row-normalized rates) ===")
    print("pred1 rates:\n", np.round(cond1_rate, 4))
    print("pred2 rates:\n", np.round(cond2_rate, 4))
    print("Δ rates (pred2 - pred1):\n", np.round(cond_diff_rate, 4))

    np.savez_compressed(
        out_dir / "confusions.npz",
        conf1=conf1, conf2=conf2,
        iou1=iou1, iou2=iou2,
        prec1=prec1, rec1=rec1, f11=f11,
        prec2=prec2, rec2=rec2, f12=f12,
        cond1=cond1, cond2=cond2,
        cond1_rate=cond1_rate, cond2_rate=cond2_rate, cond_diff_rate=cond_diff_rate
    )
    print(f"\nSaved: {out_dir / 'confusions.npz'}")


if __name__ == "__main__":
    main()
