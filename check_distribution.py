import argparse
import numpy as np
import sys
import os
sys.path.append(os.getcwd())
from src.data.dataset import DeepFashionDataset
from collections import Counter
import torch

def check_distribution(data_dir):
    print(f"Loading dataset from {data_dir}...")
    try:
        dataset = DeepFashionDataset(root_dir=data_dir, split='train')
    except Exception as e:
        print(f"Failed to load dataset: {e}")
        return

    print("Calculating distribution...")
    style_counts = Counter(dataset.style_labels)
    color_counts = Counter(dataset.color_labels)

    print("\nStyle Distribution:")
    total_styles = len(dataset.style_labels)
    for label_id in sorted(style_counts.keys()):
        count = style_counts[label_id]
        percentage = (count / total_styles) * 100
        label_name = "Other"
        # Find map name if possible
        for k, v in dataset.style_map.items():
            if k == label_id:
                label_name = str(v)
                break
        if label_id == 10: label_name = "Other"
        
        print(f"Label {label_id} ({label_name}): {count} ({percentage:.2f}%)")

    print("\nColor Distribution:")
    total_colors = len(dataset.color_labels)
    for label_id in sorted(color_counts.keys()):
        count = color_counts[label_id]
        percentage = (count / total_colors) * 100
        label_name = "Other"
        for k, v in dataset.color_map.items():
            if k == label_id:
                label_name = str(v)
                break
        if label_id == 15: label_name = "Other"
        
        print(f"Label {label_id} ({label_name}): {count} ({percentage:.2f}%)")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', type=str, default='data/DeepFashion')
    args = parser.parse_args()
    check_distribution(args.data_dir)
