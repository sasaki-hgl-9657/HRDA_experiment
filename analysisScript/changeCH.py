#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import argparse
from pathlib import Path
import numpy as np
from PIL import Image

# Cityscapes trainId(0..18) -> RGB
TRAINID_TO_COLOR = {
    0:(128, 64,128),  # road
    1:(244, 35,232),  # sidewalk
    2:( 70, 70, 70),  # building
    3:(102,102,156),  # wall
    4:(190,153,153),  # fence
    5:(153,153,153),  # pole
    6:(250,170, 30),  # traffic light
    7:(220,220,  0),  # traffic sign
    8:(107,142, 35),  # vegetation
    9:(152,251,152),  # terrain
   10:( 70,130,180),  # sky
   11:(220, 20, 60),  # person
   12:(255,  0,  0),  # rider
   13:(  0,  0,142),  # car
   14:(  0,  0, 70),  # truck
   15:(  0, 60,100),  # bus
   16:(  0, 80,100),  # train
   17:(  0,  0,230),  # motorcycle
   18:(119, 11, 32),  # bicycle
}

COLOR_TO_TRAINID = {v:k for k,v in TRAINID_TO_COLOR.items()}

def rgb_to_trainid(rgb: np.ndarray, unknown=255) -> np.ndarray:
    # rgb: (H,W,3) uint8
    r = rgb[:,:,0].astype(np.uint32)
    g = rgb[:,:,1].astype(np.uint32)
    b = rgb[:,:,2].astype(np.uint32)
    key = (r<<16) | (g<<8) | b  # 0xRRGGBB

    lut = {}
    for (cr,cg,cb), tid in COLOR_TO_TRAINID.items():
        lut[(cr<<16)|(cg<<8)|cb] = tid

    out = np.full(rgb.shape[:2], unknown, dtype=np.uint8)
    # vectorized mapping via mask for each known color (19色なので十分速い)
    for k, tid in lut.items():
        out[key == k] = np.uint8(tid)
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseDir", required=True)
    ap.add_argument("--recursive", action="store_true")
    ap.add_argument("--unknown", type=int, default=255)
    args = ap.parse_args()

    in_dir = Path(args.baseDir) / "preds"
    out_dir = Path(args.baseDir) / "preds_trainid"
    out_dir.mkdir(parents=True, exist_ok=True)

    pattern = "**/*.png" if args.recursive else "*.png"
    files = sorted(in_dir.glob(pattern))
    if not files:
        raise FileNotFoundError(f"No png under {in_dir}")

    bad_like_photo = 0
    converted = 0

    for p in files:
        rel = p.relative_to(in_dir)
        img = Image.open(p).convert("RGB")
        arr = np.array(img, dtype=np.uint8)

        # quick sanity: if too many unique colors (sample), probably photo
        flat = arr.reshape(-1,3)
        if flat.shape[0] > 200000:
            idx = np.random.choice(flat.shape[0], 200000, replace=False)
            flat = flat[idx]
        uniq = np.unique(flat, axis=0)
        if uniq.shape[0] > 512:
            bad_like_photo += 1
            continue

        lab = rgb_to_trainid(arr, unknown=args.unknown)
        out_path = out_dir / rel
        out_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(lab, mode="L").save(out_path)
        converted += 1

    print(f"[OK] converted={converted}  skipped_as_photo_like={bad_like_photo}  -> {out_dir}")

if __name__ == "__main__":
    main()

# python analysisScript/changeCH.py \
# --baseDir ../data/hrda/work_dirs/local-exp40/251122_0830_gtaHR2csHR_1024x1024_dacs_a999_fdthings_rcs001-20_cpl2_hrda1-512-01_daformer_sepaspp_sl_mitb5_poly10warm_s0_75baa \
# --recursive
