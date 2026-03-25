#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
hrda_presence_ratio.py

Run an mmseg model (e.g., HRDA GTA->Cityscapes checkpoint) on images in two folders
and compute per-class pixel ratios + presence rate.

Usage:
  python hrda_presence_ratio.py \
    --config /path/to/hrda_config.py \
    --checkpoint /path/to/hrda_gta2cs.pth \
    --dirA /path/to/gen_Ave \
    --dirB /path/to/gen_Embed \
    --out out_presence \
    --class-ids 11 12 17 18 \
    --scale 10000

Defaults:
- class-ids: [12(rider), 17(motorcycle), 18(bicycle)] if not provided
- scale: 10000 (i.e., per-10k pixels) to avoid tiny decimals
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
from PIL import Image
from tqdm import tqdm
import csv

def list_images(root: Path) -> list[Path]:
    exts = {".png", ".jpg", ".jpeg", ".webp"}
    return sorted([p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in exts])

def index_by_stem(paths: list[Path]) -> dict[str, Path]:
    return {p.stem: p for p in paths}

def load_rgb_path(p: Path) -> str:
    # mmseg APIs accept file path
    return str(p)

def init_mmseg_model(config_path: str, checkpoint_path: str, device: str):
    # Support both mmseg>=1.x (mmengine) and mmseg<=0.x
    try:
        from mmseg.apis import init_model  # type: ignore
        model = init_model(config_path, checkpoint_path, device=device)
        api = "new"
        return model, api
    except Exception:
        from mmseg.apis import init_segmentor  # type: ignore
        model = init_segmentor(config_path, checkpoint_path, device=device)
        api = "old"
        return model, api

def infer(model, api: str, img_path: str) -> np.ndarray:
    if api == "new":
        from mmseg.apis import inference_model  # type: ignore
        res = inference_model(model, img_path)
        # res is a SegDataSample; pred_sem_seg is PixelData
        pred = res.pred_sem_seg.data
        # shape: (1, H, W)
        pred = pred.squeeze(0).detach().cpu().numpy().astype(np.int32)
        return pred
    else:
        from mmseg.apis import inference_segmentor  # type: ignore
        res = inference_segmentor(model, img_path)
        # res is list with 1 element: HxW ndarray
        pred = res[0].astype(np.int32)
        return pred

def compute_ratios(pred: np.ndarray, class_ids: list[int], ignore_index: int = 255) -> dict[int, float]:
    h, w = pred.shape
    total = float(h * w)
    ratios = {}
    for cid in class_ids:
        ratios[cid] = float((pred == cid).sum()) / total
    return ratios

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--dirA", required=True)
    ap.add_argument("--dirB", required=True)
    ap.add_argument("--out", default="out_presence")
    ap.add_argument("--class-ids", type=int, nargs="*", default=[12, 17, 18],
                    help="Cityscapes trainIds to measure. Ex: 11(person) 12(rider) 17(motorcycle) 18(bicycle)")
    ap.add_argument("--scale", type=float, default=10000.0, help="Multiply ratios by this for readability (e.g., per-10k pixels)")
    ap.add_argument("--presence-thresh-px", type=int, default=50,
                    help="An image is 'present' if predicted pixels >= this threshold for that class")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    dirA = Path(args.dirA)
    dirB = Path(args.dirB)

    imgsA = list_images(dirA)
    imgsB = list_images(dirB)
    mapA = index_by_stem(imgsA)
    mapB = index_by_stem(imgsB)
    stems = sorted(set(mapA.keys()) & set(mapB.keys()))
    if not stems:
        raise RuntimeError("No paired images found between dirA and dirB (match by stem).")

    model, api = init_mmseg_model(args.config, args.checkpoint, args.device)
    class_ids = args.class_ids

    # outputs
    csv_path = out_dir / "presence_ratios.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        header = ["stem", "set", *[f"ratio_x{int(args.scale)}_cid{cid}" for cid in class_ids],
                  *[f"present_cid{cid}" for cid in class_ids]]
        writer.writerow(header)

        # aggregate
        agg = {"A": {cid: [] for cid in class_ids}, "B": {cid: [] for cid in class_ids}}
        pres = {"A": {cid: [] for cid in class_ids}, "B": {cid: [] for cid in class_ids}}

        for stem in tqdm(stems, desc="HRDA inference (paired)"):
            for set_name, p in [("A", mapA[stem]), ("B", mapB[stem])]:
                pred = infer(model, api, load_rgb_path(p))
                ratios = compute_ratios(pred, class_ids)
                row = [stem, set_name]
                present_flags = []
                for cid in class_ids:
                    r = ratios[cid]
                    row.append(r * args.scale)
                    agg[set_name][cid].append(r)
                    present_flags.append(int((pred == cid).sum() >= args.presence_thresh_px))
                    pres[set_name][cid].append(present_flags[-1])
                row.extend(present_flags)
                writer.writerow(row)

    # Print summary
    print(f"\nSaved per-image CSV: {csv_path}\n")
    for set_name in ["A", "B"]:
        print(f"=== Summary for set {set_name} ===")
        for cid in class_ids:
            arr = np.array(agg[set_name][cid], dtype=np.float64)
            pr = float(arr.mean())
            med = float(np.median(arr))
            p90 = float(np.percentile(arr, 90))
            presence_rate = float(np.mean(pres[set_name][cid]))
            print(
                f"cid{cid:2d}: mean={pr*args.scale:.3f} (x{int(args.scale)}), "
                f"median={med*args.scale:.3f}, p90={p90*args.scale:.3f}, "
                f"presence_rate@{args.presence_thresh_px}px={presence_rate*100:.2f}%"
            )

    print("\nInterpretation tip:")
    print("- mean/median ratio↑ and presence_rate↑ => 'より出やすく・安定に出る'傾向の根拠になります。")

if __name__ == "__main__":
    main()

# python hrda_presence_ratio.py \
#   --config /path/to/hrda_gta2cs_config.py \
#   --checkpoint /path/to/hrda_gta2cs.pth \
#   --dirA /path/to/gen_Ave \
#   --dirB /path/to/gen_Embed2 \
#   --class-ids 11 12 17 18 \
#   --scale 10000 \
#   --out out_presence
