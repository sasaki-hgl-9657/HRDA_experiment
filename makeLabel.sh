OUT_DIR="/root/data/daformer/experiment/ste70str7sc10/gtFine/train/train_data"

bash test.sh /root/data/hrda/work_dirs/makelabel

python convert_preds_to_pseudo_labels.py \
    --input_dir /root/data/hrda/work_dirs/makelabel/preds \
    --output_dir "$OUT_DIR"

mv /root/data/hrda/work_dirs/makelabel/preds/* "$OUT_DIR"