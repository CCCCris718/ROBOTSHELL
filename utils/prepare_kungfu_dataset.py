#!/usr/bin/env python3
"""
Prepare MotionMillion_kungfu dataset for training.

This script:
1. Scans all NPZ files in the kungfu dataset
2. Extracts 38D features using process_robot_npz
3. Computes Mean_38d.npy and Std_38d.npy for normalization
4. Generates train.txt and test.txt split files (80/20)
"""
import os
import sys
import numpy as np
from tqdm import tqdm
from pathlib import Path
import random

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.robot_process import process_robot_npz


def main():
    # Dataset paths
    data_root = './MotionMillion_kungfu'
    npz_dir = os.path.join(data_root, 'npz')
    txt_dir = os.path.join(data_root, 'txt')
    
    print("=" * 60)
    print("Preparing MotionMillion_kungfu Dataset")
    print("=" * 60)
    
    # Check directories exist
    if not os.path.exists(npz_dir):
        print(f"Error: NPZ directory not found: {npz_dir}")
        return
    if not os.path.exists(txt_dir):
        print(f"Error: Text directory not found: {txt_dir}")
        return
    
    # Get all NPZ files
    npz_files = sorted([f for f in os.listdir(npz_dir) if f.endswith('.npz')])
    print(f"\nFound {len(npz_files)} NPZ files")
    
    # Process all files and collect features
    feature_dict = {}
    valid_samples = []
    failed_samples = []
    
    min_motion_len = 100  # Minimum 2 seconds at 50fps
    max_motion_len = 1500  # Maximum 30 seconds at 50fps
    
    print("\nProcessing NPZ files to extract 38D features...")
    for npz_file in tqdm(npz_files):
        sample_name = npz_file[:-4]  # Remove .npz extension
        
        try:
            # Load NPZ
            npz_path = os.path.join(npz_dir, npz_file)
            npz_data = np.load(npz_path, allow_pickle=True)
            
            # Check if corresponding text file exists
            txt_path = os.path.join(txt_dir, sample_name + '.txt')
            if not os.path.exists(txt_path):
                failed_samples.append((sample_name, "Missing text file"))
                continue
            
            # Check text file has content
            with open(txt_path, 'r') as f:
                lines = [line.strip() for line in f.readlines() if line.strip()]
                if len(lines) == 0:
                    failed_samples.append((sample_name, "Empty text file"))
                    continue
            
            # Extract 38D features
            features = process_robot_npz(npz_data, root_idx=0)
            
            # Filter by length
            if len(features) < min_motion_len:
                failed_samples.append((sample_name, f"Too short: {len(features)} frames"))
                continue
            if len(features) > max_motion_len:
                failed_samples.append((sample_name, f"Too long: {len(features)} frames"))
                continue
            
            # Valid sample
            feature_dict[sample_name] = features
            valid_samples.append(sample_name)
            
        except Exception as e:
            failed_samples.append((sample_name, str(e)))
    
    print(f"\nValid samples: {len(valid_samples)}")
    print(f"Failed samples: {len(failed_samples)}")
    
    if len(failed_samples) > 0:
        print("\nFailed samples (first 10):")
        for name, reason in failed_samples[:10]:
            print(f"  {name}: {reason}")
    
    if len(valid_samples) == 0:
        print("\nError: No valid samples found!")
        return
    
    # Prepare train/test split.
    # If split files already exist, reuse them (do not overwrite user split).
    train_path = os.path.join(data_root, 'train.txt')
    test_path = os.path.join(data_root, 'test.txt')
    generated_new_split = False
    
    if os.path.exists(train_path) and os.path.exists(test_path):
        print("\nFound existing train/test split, reusing it...")
        with open(train_path, 'r') as f:
            train_samples = sorted([line.strip() for line in f if line.strip()])
        with open(test_path, 'r') as f:
            test_samples = sorted([line.strip() for line in f if line.strip()])
    else:
        print("\nGenerating train/test split (80/20)...")
        random.seed(42)
        shuffled_samples = valid_samples.copy()
        random.shuffle(shuffled_samples)
        
        num_train = int(len(shuffled_samples) * 0.8)
        train_samples = sorted(shuffled_samples[:num_train])
        test_samples = sorted(shuffled_samples[num_train:])
        generated_new_split = True
    
    # Keep only samples that are valid in current run
    train_samples = [name for name in train_samples if name in feature_dict]
    test_samples = [name for name in test_samples if name in feature_dict]
    
    print(f"Train samples: {len(train_samples)}")
    print(f"Test samples: {len(test_samples)}")
    
    if len(train_samples) == 0:
        print("\nError: No train samples found for stats computation!")
        return
    
    # Compute statistics on TRAIN split only (avoid test leakage)
    print("\nComputing normalization statistics from TRAIN split only...")
    train_features_concat = np.concatenate([feature_dict[name] for name in train_samples], axis=0)
    print(f"Total train frames: {train_features_concat.shape[0]}")
    
    # Compute mean and std
    mean_38d = np.mean(train_features_concat, axis=0)  # (38,)
    std_38d = np.std(train_features_concat, axis=0)    # (38,)
    
    # Avoid division by zero
    std_38d = np.where(std_38d < 1e-6, 1.0, std_38d)
    
    print(f"Mean shape: {mean_38d.shape}")
    print(f"Std shape: {std_38d.shape}")
    print(f"\nMean statistics:")
    print(f"  joint_pos (0-28): mean={mean_38d[:29].mean():.4f}, std={std_38d[:29].mean():.4f}")
    print(f"  root_vel_xy (29-30): mean={mean_38d[29:31].mean():.4f}, std={std_38d[29:31].mean():.4f}")
    print(f"  root_z (31): mean={mean_38d[31]:.4f}, std={std_38d[31]:.4f}")
    print(f"  root_rot_6d (32-37): mean={mean_38d[32:38].mean():.4f}, std={std_38d[32:38].mean():.4f}")
    
    # Save statistics
    mean_path = os.path.join(data_root, 'Mean_38d.npy')
    std_path = os.path.join(data_root, 'Std_38d.npy')
    
    np.save(mean_path, mean_38d)
    np.save(std_path, std_38d)
    
    print(f"\nSaved normalization statistics:")
    print(f"  {mean_path}")
    print(f"  {std_path}")
    
    # Save split files only when newly generated
    if generated_new_split:
        with open(train_path, 'w') as f:
            for name in train_samples:
                f.write(name + '\n')
        
        with open(test_path, 'w') as f:
            for name in test_samples:
                f.write(name + '\n')
        
        print(f"\nSaved split files:")
        print(f"  {train_path}")
        print(f"  {test_path}")
    else:
        print(f"\nKept existing split files:")
        print(f"  {train_path}")
        print(f"  {test_path}")
    
    # Summary
    print("\n" + "=" * 60)
    print("Dataset preparation completed!")
    print("=" * 60)
    print(f"Total valid samples: {len(valid_samples)}")
    print(f"Train samples: {len(train_samples)}")
    print(f"Test samples: {len(test_samples)}")
    print(f"Feature dimension: 38")
    print(f"Normalization stats: Mean_38d.npy, Std_38d.npy")
    print("=" * 60)


if __name__ == '__main__':
    main()
