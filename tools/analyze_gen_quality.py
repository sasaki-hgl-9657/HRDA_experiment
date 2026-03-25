import os
import argparse
import json

import cv2
import numpy as np
from tqdm import tqdm

from mmseg.apis import init_segmentor, inference_segmentor

IGNORE_LABEL = 255

# Cityscapes trainId ベース
# 必要に応じて調整してOK
SMALL_CLASS_IDS = [6, 7, 11, 12, 17, 18]          # tr.light, tr.sign, person, rider, m.bike, bike
LARGE_CLASS_IDS = [13, 14, 15, 16]  # car, truck, bus, train
ALL_CLASS_IDS = list(range(19))     # 0-18

CLASS_NAMES = {
    0: 'road',
    1: 'sidewalk',
    2: 'building',
    3: 'wall',
    4: 'fence',
    5: 'pole',
    6: 'traffic light',
    7: 'traffic sign',
    8: 'vegetation',
    9: 'terrain',
    10: 'sky',
    11: 'person',
    12: 'rider',
    13: 'car',
    14: 'truck',
    15: 'bus',
    16: 'train',
    17: 'motorcycle',
    18: 'bicycle',
}

############################################################
# ユーティリティ
############################################################

def list_image_stems(img_dir):
    exts = (".png", ".jpg", ".jpeg")
    stems = set()
    for f in os.listdir(img_dir):
        lf = f.lower()
        if lf.endswith(exts):
            stem, _ = os.path.splitext(f)
            stems.add(stem)
    return stems

def list_labeltrainids_stems(label_dir):
    """
    *_labelTrainIds.png / *_gtFine_labelTrainIds.png を対象に、
    suffix を除いた部分を stem として返す。
    """
    stems = set()
    for f in os.listdir(label_dir):
        if f.endswith("_gtFine_labelTrainIds.png"):
            base = f[:-len("_gtFine_labelTrainIds.png")]
            stems.add(base)
        elif f.endswith("_labelTrainIds.png"):
            base = f[:-len("_labelTrainIds.png")]
            stems.add(base)
    return stems

def load_label_trainids(path):
    lab = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if lab is None:
        raise FileNotFoundError(path)
    if lab.ndim != 2:
        raise ValueError(f"Expected single-channel trainId label at {path}, got shape {lab.shape}")
    return lab.astype(np.int32)

def find_label_path(label_dir, stem):
    """
    stem に対応する *_labelTrainIds 系のパスを探す。
    GTA用 (00001_labelTrainIds.png) / STC用 (xxx_gtFine_labelTrainIds.png) 両対応。
    """
    cands = [
        os.path.join(label_dir, f"{stem}_gtFine_labelTrainIds.png"),
        os.path.join(label_dir, f"{stem}_labelTrainIds.png"),
        os.path.join(label_dir, f"{stem}.png"),  # 既に trainId の場合
    ]
    for p in cands:
        if os.path.exists(p):
            return p
    return None

############################################################
# カウント系
############################################################

def accumulate_gt_counts(label_dir, stems, desc="GTA-GT"):
    """
    GTA GT (labelTrainIds) 上でクラスごとのピクセル数を集計。
    """
    counts = {c: 0 for c in ALL_CLASS_IDS}
    total_valid = 0
    used = 0

    for stem in tqdm(sorted(stems), desc=desc):
        lbl_path = find_label_path(label_dir, stem)
        if lbl_path is None:
            continue
        lab = load_label_trainids(lbl_path)
        valid = (lab != IGNORE_LABEL)
        if valid.sum() == 0:
            continue

        used += 1
        total_valid += valid.sum()
        for c in ALL_CLASS_IDS:
            counts[c] += np.sum(lab[valid] == c)

    return counts, total_valid, used

def accumulate_pred_counts(teacher, img_dir, stems, desc="pred"):
    """
    予測結果上でクラスごとのピクセル数を集計。
    """
    counts = {c: 0 for c in ALL_CLASS_IDS}
    total_pix = 0
    used = 0

    for stem in tqdm(sorted(stems), desc=desc):
        img_path = None
        for ext in (".png", ".jpg", ".jpeg"):
            cand = os.path.join(img_dir, stem + ext)
            if os.path.exists(cand):
                img_path = cand
                break
        if img_path is None:
            continue

        pred = inference_segmentor(teacher, img_path)[0].astype(np.int32)
        h, w = pred.shape
        total_pix += h * w
        used += 1

        for c in ALL_CLASS_IDS:
            counts[c] += np.sum(pred == c)

    return counts, total_pix, used

def compute_ratio(count_ref, count_tgt, eps=1e-8):
    """
    クラスごとの coverage ratio:
      ratio[c] = count_tgt[c] / count_ref[c]
    ref側が0のときは None。
    """
    ratio = {}
    for c in ALL_CLASS_IDS:
        if count_ref.get(c, 0) > 0:
            ratio[c] = count_tgt.get(c, 0) / (count_ref[c] + eps)
        else:
            ratio[c] = None
    return ratio

def summarize_group(ratio_dict, cls_group):
    vals = [ratio_dict.get(c) for c in cls_group if ratio_dict.get(c) is not None]
    if not vals:
        return None
    return float(np.mean(vals))

############################################################
# メイン解析
############################################################

def main():
    parser = argparse.ArgumentParser()

    # Teacher
    parser.add_argument("--teacher-config", type=str, required=True)
    parser.add_argument("--teacher-ckpt", type=str, required=True)
    parser.add_argument("--device", type=str, default="cuda:0")

    # データパス
    parser.add_argument("--gta-img-dir", type=str, required=True)
    parser.add_argument("--gta-label-dir", type=str, required=True)

    parser.add_argument("--st-img-dir", type=str, required=True)
    parser.add_argument("--stc-img-dir", type=str, required=True)

    # 共通で使うサンプル数制限（デバッグ用）
    parser.add_argument("--max-samples", type=int, default=None)

    parser.add_argument("--out-json", type=str, default="analysis_out/class_coverage.json")

    args = parser.parse_args()
    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)

    # Teacher初期化（Cityscapes想定）
    classes = (
        'road', 'sidewalk', 'building', 'wall', 'fence', 'pole',
        'traffic light', 'traffic sign', 'vegetation', 'terrain',
        'sky', 'person', 'rider', 'car', 'truck', 'bus',
        'train', 'motorcycle', 'bicycle'
    )
    palette = [
        [128, 64,128], [244, 35,232], [ 70, 70, 70], [102,102,156], [190,153,153],
        [153,153,153], [250,170, 30], [220,220,  0], [107,142, 35], [152,251,152],
        [ 70,130,180], [220, 20, 60], [255,  0,  0], [  0,  0,142], [  0,  0, 70],
        [  0, 60,100], [  0, 80,100], [  0,  0,230], [119, 11, 32]
    ]

    teacher = init_segmentor(
        args.teacher_config,
        args.teacher_ckpt,
        device=args.device,
        classes=classes,
        palette=palette,
    )

    # ===== stems 構築 =====
    gta_img_stems = list_image_stems(args.gta-img-dir) if False else list_image_stems(args.gta_img_dir)
    gta_label_stems = list_labeltrainids_stems(args.gta_label_dir)
    gta_stems = sorted(list(gta_img_stems & gta_label_stems))

    st_img_stems = list_image_stems(args.st_img_dir)
    stc_img_stems = list_image_stems(args.stc_img_dir)

    # GTAと対応するST, STCに限定したければここで ∩ を取る
    st_stems = sorted(list(st_img_stems & gta_img_stems))
    stc_stems = sorted(list(stc_img_stems & gta_img_stems))

    # GTA
    # gta_img_stems = list_image_stems(args.gta_img_dir)
    # gta_label_stems = list_labeltrainids_stems(args.gta_label_dir)
    # gta_stems = sorted(list(gta_img_stems & gta_label_stems))

    # # ST: GTA由来なら gta_stems と ∩、そうでなければ単に st_img_stems でもOK
    # st_img_stems = list_image_stems(args.st_img_dir)
    # st_stems = sorted(list(st_img_stems & gta_stems))

    # # STC: 独立に評価（既にリネームして stem 揃えたので全件OK）
    # stc_img_stems = list_image_stems(args.stc_img_dir)
    # stc_stems = sorted(list(stc_img_stems))


    if args.max_samples is not None:
        gta_stems = gta_stems[:args.max_samples]
        st_stems = st_stems[:args.max_samples]
        stc_stems = stc_stems[:args.max_samples]

    print(f"#GTA  images used: {len(gta_stems)}")
    print(f"#ST   images used: {len(st_stems)}")
    print(f"#STC  images used: {len(stc_stems)}")

    # ===== 1. GTA GT による基準 =====
    gta_gt_counts, gta_gt_valid, gta_gt_used = accumulate_gt_counts(
        args.gta_label_dir, gta_stems, desc="GTA-GT"
    )
    print(f"GTA-GT images used: {gta_gt_used}, valid pixels: {gta_gt_valid}")

    # ===== 2. 予測ピクセル数 =====
    gta_pred_counts, gta_pred_pix, gta_pred_used = accumulate_pred_counts(
        teacher, args.gta_img_dir, gta_stems, desc="GTA-pred"
    )
    st_pred_counts, st_pred_pix, st_pred_used = accumulate_pred_counts(
        teacher, args.st_img_dir, st_stems, desc="ST-pred"
    )
    stc_pred_counts, stc_pred_pix, stc_pred_used = accumulate_pred_counts(
        teacher, args.stc_img_dir, stc_stems, desc="STC-pred"
    )

    # ===== 3. Coverage Ratio 計算 =====
    def fmt(x):
        return "None" if x is None else f"{x:.3f}"

    # (A) GTA-GT を基準
    ratio_st_vs_gt  = compute_ratio(gta_gt_counts, st_pred_counts)
    ratio_stc_vs_gt = compute_ratio(gta_gt_counts, stc_pred_counts)

    # (B) GTA-pred を基準（全て予測ベースで公平）
    ratio_st_vs_pred  = compute_ratio(gta_pred_counts, st_pred_counts)
    ratio_stc_vs_pred = compute_ratio(gta_pred_counts, stc_pred_counts)

    # small / large グループ平均
    summary = {
        "small_ids": SMALL_CLASS_IDS,
        "large_ids": LARGE_CLASS_IDS,
        "ratio_vs_gt": {
            "st": {
                "per_class": ratio_st_vs_gt,
                "small_mean": summarize_group(ratio_st_vs_gt, SMALL_CLASS_IDS),
                "large_mean": summarize_group(ratio_st_vs_gt, LARGE_CLASS_IDS),
            },
            "stc": {
                "per_class": ratio_stc_vs_gt,
                "small_mean": summarize_group(ratio_stc_vs_gt, SMALL_CLASS_IDS),
                "large_mean": summarize_group(ratio_stc_vs_gt, LARGE_CLASS_IDS),
            },
        },
        "ratio_vs_pred": {
            "st": {
                "per_class": ratio_st_vs_pred,
                "small_mean": summarize_group(ratio_st_vs_pred, SMALL_CLASS_IDS),
                "large_mean": summarize_group(ratio_st_vs_pred, LARGE_CLASS_IDS),
            },
            "stc": {
                "per_class": ratio_stc_vs_pred,
                "small_mean": summarize_group(ratio_stc_vs_pred, SMALL_CLASS_IDS),
                "large_mean": summarize_group(ratio_stc_vs_pred, LARGE_CLASS_IDS),
            },
        },
        "meta": {
            "gta_stems": len(gta_stems),
            "st_stems": len(st_stems),
            "stc_stems": len(stc_stems),
            "gta_gt_used": gta_gt_used,
            "gta_pred_used": gta_pred_used,
            "st_pred_used": st_pred_used,
            "stc_pred_used": stc_pred_used,
        }
    }

    # コンソールにもざっくり表示
    print("\n=== Coverage ratio vs GTA-GT (group means) ===")
    print("ST : small={:.3f}, large={:.3f}".format(
        summary["ratio_vs_gt"]["st"]["small_mean"] or -1,
        summary["ratio_vs_gt"]["st"]["large_mean"] or -1))
    print("STC: small={:.3f}, large={:.3f}".format(
        summary["ratio_vs_gt"]["stc"]["small_mean"] or -1,
        summary["ratio_vs_gt"]["stc"]["large_mean"] or -1))

    print("\n=== Coverage ratio vs GTA-pred (group means, fairer) ===")
    print("ST : small={:.3f}, large={:.3f}".format(
        summary["ratio_vs_pred"]["st"]["small_mean"] or -1,
        summary["ratio_vs_pred"]["st"]["large_mean"] or -1))
    print("STC: small={:.3f}, large={:.3f}".format(
        summary["ratio_vs_pred"]["stc"]["small_mean"] or -1,
        summary["ratio_vs_pred"]["stc"]["large_mean"] or -1))
    
    print("\n=== Per-class coverage ratio vs GTA-pred (ST / STC) ===")
    print("cls_id, name,  ST_vs_pred,  STC_vs_pred")
    for c in ALL_CLASS_IDS:
        r_st  = summary["ratio_vs_pred"]["st"]["per_class"].get(c)
        r_stc = summary["ratio_vs_pred"]["stc"]["per_class"].get(c)
        print(f"{c:2d}, {CLASS_NAMES[c]:14s}, {fmt(r_st):>9}, {fmt(r_stc):>9}")

    print("\n(参考) Per-class coverage ratio vs GTA-GT (ST / STC)")
    print("cls_id, name,  ST_vs_gt,   STC_vs_gt")
    for c in ALL_CLASS_IDS:
        r_st  = summary["ratio_vs_gt"]["st"]["per_class"].get(c)
        r_stc = summary["ratio_vs_gt"]["stc"]["per_class"].get(c)
        print(f"{c:2d}, {CLASS_NAMES[c]:14s}, {fmt(r_st):>9}, {fmt(r_stc):>9}")


        with open(args.out_json, "w") as f:
            json.dump(summary, f, indent=2)
        print(f"\nSaved: {args.out_json}")


if __name__ == "__main__":
    main()
