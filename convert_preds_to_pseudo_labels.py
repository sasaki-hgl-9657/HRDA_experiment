"""
python convert_preds_to_pseudo_labels.py \
    --input_dir /root/data/hrda/work_dirs/makelabel/preds \
    --output_dir /root/data/daformer/experiment/prompt_mix2/gtFine/train/train_data
"""

import argparse
import json
from pathlib import Path
from PIL import Image
import numpy as np
from tqdm import tqdm

from cityscapesscripts.helpers.labels import labels  # ⬅ これがラベル定義

ignore_label = 255
num_classes = 19
output_suffix = "_gtFine_labelTrainIds.png"

# color (R, G, B) → trainId の辞書を自動生成
color_to_trainid = {
    tuple(label.color): label.trainId
    for label in labels if label.trainId != 255
}

def rgb_to_trainId(rgb_mask):
    """Convert Cityscapes-style RGB label to trainId."""
    color2trainid = {
        tuple(label.color): label.trainId for label in labels if label.trainId != 255
    }

    h, w, _ = rgb_mask.shape
    trainid_mask = np.full((h, w), ignore_label, dtype=np.uint8)
    for color, trainid in color2trainid.items():
        mask = np.all(rgb_mask == color, axis=-1)
        trainid_mask[mask] = trainid
    return trainid_mask


def rgb_to_trainid(rgb_img):
    h, w, _ = rgb_img.shape
    trainid_img = np.full((h, w), ignore_label, dtype=np.uint8)
    for color, trainid in color_to_trainid.items():
        mask = np.all(rgb_img == color, axis=2)
        trainid_img[mask] = trainid
    return trainid_img


def get_class_stats(label_np):
    stats = {}
    for i in range(num_classes):
        count = int(np.sum(label_np == i))
        if count > 0:
            stats[i] = count
    return stats


def process_file(img_path: Path, input_root: Path, output_root: Path):
    rel_path = img_path.relative_to(input_root)
    save_name = rel_path.stem + output_suffix
    save_path = output_root / rel_path.parent / save_name
    save_path.parent.mkdir(parents=True, exist_ok=True)

    mask = np.array(Image.open(img_path))
    if mask.ndim != 3 or mask.shape[2] != 3:
        raise ValueError(f"Expected RGB image with 3 channels, got {mask.shape}")

    label = rgb_to_trainid(mask)
    label_img = Image.fromarray(label, mode="L")
    label_img.save(save_path)

    stats = get_class_stats(label)
    stats["file"] = str(save_path)
    return stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", type=str, required=True,
                        help="Directory containing RGB pseudo-labels")
    parser.add_argument("--output_dir", type=str, required=True,
                        help="Directory to save trainId labels")
    parser.add_argument("--ext", type=str, default=".png",
                        help="File extension of input files (default: .png)")
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    files = list(input_dir.rglob(f"*{args.ext}"))
    print(f"Found {len(files)} files in {input_dir}")

    all_stats = []
    for f in tqdm(files, desc="Converting RGB to trainId"):
        try:
            stats = process_file(f, input_dir, output_dir)
            all_stats.append(stats)
        except Exception as e:
            print(f"❌ Error processing {f}: {e}")

    # Save stats
    with open(output_dir.parent / "sample_class_stats.json", "w") as f:
        json.dump(all_stats, f, indent=2)

    class_stats_dict = {entry.pop("file"): entry for entry in all_stats}
    with open(output_dir.parent / "sample_class_stats_dict.json", "w") as f:
        json.dump(class_stats_dict, f, indent=2)

    samples_with_class = {}
    for file, stats in class_stats_dict.items():
        for c, n in stats.items():
            samples_with_class.setdefault(str(c), []).append((file, n))
    with open(output_dir.parent / "samples_with_class.json", "w") as f:
        json.dump(samples_with_class, f, indent=2)

    print("✅ Done. Converted pseudo-labels and saved stats to", output_dir)


if __name__ == "__main__":
    main()
