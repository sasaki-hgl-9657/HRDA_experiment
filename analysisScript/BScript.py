#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
diff_ring_proxy.py

Proxy "ring evaluation" without paste masks:
- For each paired image (A vs B), compute pixel difference magnitude D
- Define core mask M_hat as top (1 - top_pct) percentile of D (e.g., top 1%)
- Build ring bands around M_hat via dilation: [0-10], [10-20], [20-40] pixels
- Report mean(D) in core / rings / outside, and leakage ratios.

Usage:
  python diff_ring_proxy.py \
    --dirA /path/to/gen_Ave \
    --dirB /path/to/gen_Embed \
    --out out_ring_proxy \
    --top-pct 99.0 \
    --rings 10 20 40 \
    --save-viz 50

Notes:
- Requires paired filenames by stem (same basename without extension).
- Works with png/jpg/jpeg.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
from PIL import Image
from tqdm import tqdm

def index_by_stem(root: Path) -> dict[str, Path]:
    exts = {".png", ".jpg", ".jpeg", ".webp"}
    d = {}
    for p in root.rglob("*"):
        if p.is_file() and p.suffix.lower() in exts:
            d[p.stem] = p
    return d

def load_rgb(p: Path) -> np.ndarray:
    img = Image.open(p).convert("RGB")
    return np.asarray(img, dtype=np.float32)

def blur_box(img: np.ndarray, k: int = 3) -> np.ndarray:
    # simple box blur fallback (no cv2 dependency)
    if k <= 1:
        return img
    pad = k // 2
    x = np.pad(img, ((pad, pad), (pad, pad)), mode="reflect")
    out = np.zeros_like(img)
    # integral image trick per channel
    ii = np.cumsum(np.cumsum(x, axis=0), axis=1)
    h, w = img.shape
    for i in range(h):
        i0, i1 = i, i + k
        for j in range(w):
            j0, j1 = j, j + k
            s = ii[i1, j1] - ii[i0, j1] - ii[i1, j0] + ii[i0, j0]
            out[i, j] = s / (k * k)
    return out

def binary_dilate(mask: np.ndarray, radius: int) -> np.ndarray:
    """
    Radius-based dilation using max filter over square window (2r+1).
    No scipy/cv2 required (O(r^2) per pixel if naive), so we use repeated 3x3 dilations.
    For radius up to ~40, repeated 3x3 is fine for moderate image counts.
    """
    if radius <= 0:
        return mask
    m = mask.astype(np.uint8)
    for _ in range(radius):
        # 3x3 max filter using padding + neighbor OR
        p = np.pad(m, ((1,1),(1,1)), mode="constant", constant_values=0)
        neigh = (
            p[0:-2, 0:-2] | p[0:-2, 1:-1] | p[0:-2, 2:] |
            p[1:-1, 0:-2] | p[1:-1, 1:-1] | p[1:-1, 2:] |
            p[2:  , 0:-2] | p[2:  , 1:-1] | p[2:  , 2:]
        )
        m = neigh.astype(np.uint8)
    return m.astype(bool)

def make_rings(core: np.ndarray, radii: list[int]) -> list[np.ndarray]:
    """
    radii = [10,20,40] -> rings: [0-10], [10-20], [20-40]
    Returns list of boolean masks for each ring band, plus outside mask separately if needed.
    """
    radii = sorted(radii)
    dil = [binary_dilate(core, r) for r in radii]
    rings = []
    prev = core
    for d in dil:
        rings.append(d & (~prev))
        prev = d
    return rings, dil[-1]  # last dilated region

def save_viz(out_dir: Path, stem: str, imgA_u8: np.ndarray, imgB_u8: np.ndarray,
             diff_u8: np.ndarray, core: np.ndarray, rings: list[np.ndarray]) -> None:
    # Create a simple tiled visualization: A | B | diff | masks overlay
    h, w = imgA_u8.shape[:2]
    # overlay mask colors (fixed simple colors)
    overlay = imgB_u8.copy()
    # core = red
    overlay[core] = np.clip(0.6*overlay[core] + 0.4*np.array([255,0,0]), 0, 255)
    # rings = green-ish gradient
    for i, r in enumerate(rings):
        color = np.array([0, 255, 0]) if i == 0 else (np.array([0, 180, 255]) if i == 1 else np.array([255, 255, 0]))
        overlay[r] = np.clip(0.6*overlay[r] + 0.4*color, 0, 255)
    tile = np.concatenate([imgA_u8, imgB_u8, diff_u8, overlay], axis=1)
    Image.fromarray(tile.astype(np.uint8)).save(out_dir / f"{stem}_viz.png")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirA", required=True, help="Generated images folder A (e.g., Ave)")
    ap.add_argument("--dirB", required=True, help="Generated images folder B (e.g., Embed)")
    ap.add_argument("--out", default="out_ring_proxy", help="Output dir")
    ap.add_argument("--top-pct", type=float, default=99.0, help="Percentile for core mask (e.g., 99 => top 1% diffs)")
    ap.add_argument("--rings", type=int, nargs="+", default=[10, 20, 40], help="Ring radii in pixels")
    ap.add_argument("--blur-k", type=int, default=1, help="Optional box blur kernel size for diff (odd int, 1 disables)")
    ap.add_argument("--save-viz", type=int, default=0, help="Save visualization for N samples (0 disables)")
    args = ap.parse_args()

    dirA = Path(args.dirA)
    dirB = Path(args.dirB)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    mapA = index_by_stem(dirA)
    mapB = index_by_stem(dirB)
    stems = sorted(set(mapA.keys()) & set(mapB.keys()))
    if not stems:
        raise RuntimeError("No paired images found (match by stem).")

    stats = []  # per-image: [mean_core, mean_r1, mean_r2, mean_r3, mean_out, leak_r1, leak_r3]
    viz_left = args.save_viz

    for stem in tqdm(stems, desc="Ring-proxy"):
        pA = mapA[stem]
        pB = mapB[stem]
        A = load_rgb(pA)
        B = load_rgb(pB)
        if A.shape != B.shape:
            raise ValueError(f"Shape mismatch {stem}: {A.shape} vs {B.shape}")

        D = np.abs(B - A).sum(axis=2)  # HxW, L1 over RGB
        if args.blur_k and args.blur_k > 1:
            D = blur_box(D, k=args.blur_k)

        # core mask as top (100-top_pct)% pixels
        thr = np.percentile(D, args.top_pct)
        core = D >= thr

        # avoid degenerate core (if images identical)
        if core.sum() == 0:
            core = D > 0

        rings, dil_last = make_rings(core, args.rings)
        outside = ~dil_last

        def mean_in(mask: np.ndarray) -> float:
            if mask.sum() == 0:
                return 0.0
            return float(D[mask].mean())

        mean_core = mean_in(core)
        mean_r = [mean_in(r) for r in rings]
        mean_out = mean_in(outside)

        # leakage ratios: how much diff spills into rings compared to core
        leak_r1 = (mean_r[0] / (mean_core + 1e-9)) if len(mean_r) >= 1 else 0.0
        leak_r3 = (mean_r[-1] / (mean_core + 1e-9)) if len(mean_r) >= 1 else 0.0

        stats.append([mean_core, *mean_r, mean_out, leak_r1, leak_r3])

        if viz_left > 0:
            imgA_u8 = A.clip(0,255).astype(np.uint8)
            imgB_u8 = B.clip(0,255).astype(np.uint8)
            # visualize diff as grayscale heat (normalize by 99.5 percentile)
            m = np.percentile(D, 99.5) + 1e-6
            diff = (np.clip(D / m, 0, 1) * 255).astype(np.uint8)
            diff_u8 = np.stack([diff, diff, diff], axis=2)
            save_viz(out_dir, stem, imgA_u8, imgB_u8, diff_u8, core, rings)
            viz_left -= 1

    stats = np.array(stats, dtype=np.float64)
    # columns: core, ring1, ring2, ring3..., out, leak_r1, leak_r_last
    np.savez_compressed(out_dir / "ring_proxy_stats.npz", stats=stats, stems=np.array(stems))

    # Print summary
    col_names = ["core"] + [f"ring_{i+1}" for i in range(len(args.rings))] + ["outside", "leak_r1", "leak_rLast"]
    mean = stats.mean(axis=0)
    med = np.median(stats, axis=0)

    print("\n=== Ring-proxy summary (mean / median) ===")
    for i, name in enumerate(col_names):
        print(f"{name:10s} mean={mean[i]:.4f}  median={med[i]:.4f}")
    print(f"\nSaved: {out_dir / 'ring_proxy_stats.npz'}")
    if args.save_viz > 0:
        print(f"Saved some visualizations under: {out_dir}")

if __name__ == "__main__":
    main()


# python diff_ring_proxy.py \
#   --dirA /path/to/gen_Ave \
#   --dirB /path/to/gen_Embed2 \
#   --top-pct 99.0 \
#   --rings 10 20 40 \
#   --save-viz 30 \
#   --out out_ring
