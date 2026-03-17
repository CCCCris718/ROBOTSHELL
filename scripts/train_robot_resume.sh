#!/bin/bash
# Resume training script for robot motion dataset
# This will continue from a previous checkpoint and train for additional steps.
# New checkpoints will be saved under a new name.

export NCCL_P2P_DISABLE="1"
export NCCL_IB_DISABLE="1"

# Resume UNet (robot_38d_212)
CUDA_VISIBLE_DEVICES=2 nohup accelerate launch --config_file 1gpu.yaml \
  -m scripts.train \
  --name robot_38d_212_resumed \
  --dataset_name robot \
  --num_train_steps 100000 \
  --is_continue \
  --opt_path ./checkpoints/robot/robot_38d_212/opt.txt \
  --continue_ckpt latest.tar

# Resume Transformer (robot_38d_transformer_212)
# CUDA_VISIBLE_DEVICES=1 nohup accelerate launch --config_file 1gpu.yaml \
#   -m scripts.train \
#   --name robot_38d_transformer_212_resumed \
#   --dataset_name robot \
#   --num_train_steps 100000 \
#   --is_continue \
#   --opt_path ./checkpoints/robot/robot_38d_transformer_212/opt.txt \
#   --continue_ckpt latest.tar

# Resume Transformer large (robot_38d_transformer_large213)
# CUDA_VISIBLE_DEVICES=0 nohup accelerate launch --config_file 1gpu.yaml \
#   -m scripts.train \
#   --name robot_38d_transformer_large213_resumed \
#   --dataset_name robot \
#   --num_train_steps 100000 \
#   --is_continue \
#   --opt_path ./checkpoints/robot/robot_38d_transformer_large213/opt.txt \
#   --continue_ckpt latest.tar

# Arguments:
# --name: New name so weights save to a different directory
# --num_train_steps: Total steps (e.g., 50k done + 50k more = 100k)
# --is_continue: Flag to resume training
# --opt_path: Path to the original training opt.txt
# --continue_ckpt: Checkpoint filename (e.g. latest.tar), path is inferred from opt_path
