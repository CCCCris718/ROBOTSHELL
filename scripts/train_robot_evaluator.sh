#!/bin/bash

# Training script for Robot MoCLIP evaluator

cd tools/MoCLIP

echo "Starting Robot MoCLIP Training..."
echo "================================"

# Train MoCLIP model
python train_robot_moclip.py \
    --config config_robot.yaml

echo ""
echo "Training completed!"
echo "Checkpoints saved to: ../../checkpoints/robot_evaluator"
echo ""
echo "To evaluate the trained model, run:"
echo "python train_robot_moclip.py --config config_robot.yaml --eval_only --checkpoint ../../checkpoints/robot_evaluator/moclip_best.pth"



