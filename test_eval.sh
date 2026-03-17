#!/bin/bash
# Evaluation script for robot motion generation
# Usage: bash test_eval.sh

python -u scripts/evaluation.py \
  --opt_path ./checkpoints/robot/robot_38d_310/opt.txt \
  --evaluator_dir tools/MoCLIP/checkpoints/robot_evaluator \
  --which_ckpt latest \
  --batch_size 32 \
  --num_inference_steps 10 \
  --gpu_id 7 \
  --replication_times 1 \
  --mm_num_samples 100 \
  --mm_num_repeats 30
