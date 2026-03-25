python -m torch.distributed.launch \
  --nproc_per_node=2 \
  --master_port=29502 \
  run_experiments.py \
  --exp 40
