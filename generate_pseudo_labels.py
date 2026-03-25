"""
python generate_pseudo_labels.py \
    --config /root/data/hrda/work_dirs/makelabel/makeLabel.py \
    --checkpoint /root/data/hrda/work_dirs/makelabel/iter_40000_relevant.pth \
    --img_dir /root/data/daformer/experiment/[prompt_mix2]/leftImg8bit/train \
    --save_dir /root/data/daformer/experiment/[prompt_mix2]/gtFine/train \
    --confidence_threshold 0.6
"""

"""
python generate_pseudo_labels.py \
    --config /root/data/hrda/work_dirs/synHR2csHR_hrda_26acf/makeLabel.py \
    --checkpoint /root/data/hrda/work_dirs/synHR2csHR_hrda_26acf/iter_40000_relevant.pth \
    --img_dir /root/data/daformer/experiment/[prompt_mix2]/leftImg8bit/train \
    --save_dir /root/data/daformer/experiment/[prompt_mix2]/gtFine/train \
    --confidence_threshold 0.6
"""

import os
import mmcv
import torch
import numpy as np
from tqdm import tqdm
from mmseg.apis import init_segmentor, inference_segmentor
from mmseg.datasets import CityscapesDataset
from PIL import Image
from pathlib import Path

def save_label(label, save_path, confidence_mask=None):
    """Save the label image, optionally masking with ignore_index=255."""
    if confidence_mask is not None:
        label[~confidence_mask] = 255  # mark low confidence as ignore
    label_img = Image.fromarray(label.astype(np.uint8), mode='L')
    label_img.save(save_path)

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', help='Config file')
    parser.add_argument('--checkpoint', help='Checkpoint file')
    parser.add_argument('--img_dir', help='Directory with target images (Cityscapes-style)')
    parser.add_argument('--save_dir', help='Directory to save pseudo labels')
    parser.add_argument('--confidence_threshold', type=float, default=0.6)
    args = parser.parse_args()

    # Load model
    model = init_segmentor(args.config, args.checkpoint, device='cuda:0')

    img_dir = Path(args.img_dir)
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    cities = os.listdir(img_dir)
    for city in tqdm(cities, desc="Processing cities"):
        city_dir = img_dir / city
        save_city_dir = save_dir / city
        save_city_dir.mkdir(exist_ok=True)

        for img_file in os.listdir(city_dir):
            img_path = city_dir / img_file
            result = inference_segmentor(model, str(img_path))

            if isinstance(result, tuple):  # for HRDA etc.
                seg_map = result[0]  # (1, H, W)
                seg_prob = result[1]  # (1, num_classes, H, W)
            else:
                seg_map = result  # (1, H, W)
                seg_prob = None  # not available

            label = seg_map[0]  # shape: (H, W)

            if seg_prob is not None:
                # Get softmax confidence per pixel
                probs = torch.softmax(torch.from_numpy(seg_prob[0]), dim=0)  # shape (C, H, W)
                conf_map, _ = torch.max(probs, dim=0)  # shape: (H, W)
                conf_mask = conf_map.numpy() > args.confidence_threshold
            else:
                conf_mask = None  # if no prob available, save all

            # Construct save filename
            stem = Path(img_file).stem
            save_path = save_city_dir / f"{stem}_gtFine_labelTrainIds.png"

            save_label(label, save_path, conf_mask)

if __name__ == '__main__':
    main()
