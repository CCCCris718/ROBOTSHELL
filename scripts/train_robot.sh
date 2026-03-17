#!/bin/bash
# Training script for robot motion dataset

export NCCL_P2P_DISABLE="1"
export NCCL_IB_DISABLE="1"

# Default: UNet model
OUTPUT_FILE="310.out"

CUDA_VISIBLE_DEVICES=7 nohup accelerate launch --config_file 1gpu.yaml \
  -m scripts.train \
  --name robot_38d_310 \
  --dataset_name robot \
  --batch_size 64 \
  --num_train_steps 50000 \
  --model-ema \
  --model_type unet \
  --base_dim 512 \
  --dim_mults 2 2 2 2 \
  --log_every 200 \
  --save_interval 5000 \
  --lr 2e-4 \
  --seed 0 > "${OUTPUT_FILE}" 2>&1 &

echo "Training started. Output file: ${OUTPUT_FILE}"

# Transformer model (recommended for robot dataset with 285 samples)
# Key design choices:
#   - NO --causal_attn: diffusion denoising needs bidirectional attention
#   - --n_cond_layers 2: enable time-text interaction in condition encoder
#   - --n_layer 8 --n_head 8 --n_emb 512: smaller model to avoid overfitting on small dataset
#   - --batch_size 64: balance between memory and gradient quality
# CUDA_VISIBLE_DEVICES=7 nohup accelerate launch --config_file 1gpu.yaml \
#   -m scripts.train \
#   --name robot_38d_transformer_212 \
#   --dataset_name robot \
#   --batch_size 64 \
#   --num_train_steps 50000 \
#   --model-ema \
#   --model_type transformer \
#   --n_layer 8 \
#   --n_head 8 \
#   --n_emb 512 \
#   --n_cond_layers 2 \
#   --log_every 200 \
#   --save_interval 5000 \
#   --lr 2e-4 \
#   --seed 0

