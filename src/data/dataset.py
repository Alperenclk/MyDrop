import os
import torch
from torch.utils.data import Dataset
from PIL import Image
import pandas as pd
import numpy as np
import cv2

class DeepFashionDataset(Dataset):
    """
    Dataset class for DeepFashion Category and Attribute Prediction.
    Assumes the following directory structure for DeepFashion:
    root_dir/
        Img/
        Anno_coarse/
        Eval/
    """
    def __init__(self, root_dir, split='train', transform=None, target_transform=None):
        """
        Args:
            root_dir (string): Directory with all the images.
            split (string): 'train', 'val', or 'test'.
            transform (callable, optional): Optional transform to be applied on a sample.
        """
        self.root_dir = root_dir
        self.split = split
        self.transform = transform
        self.target_transform = target_transform

        # Load annotations
        # Note: Actual file names in DeepFashion might vary slightly, adjusting for standard download
        self.split_file = os.path.join(root_dir, 'Eval', 'list_eval_partition.txt')
        self.attr_file = os.path.join(root_dir, 'Anno_coarse', 'list_attr_img.txt')
        self.bbox_file = os.path.join(root_dir, 'Anno_coarse', 'list_bbox.txt')
        self.cat_file = os.path.join(root_dir, 'Anno_coarse', 'list_category_img.txt')

        # Check if files exist, if not, we might need to handle or warn
        if not os.path.exists(self.split_file):
            print(f"Warning: Split file not found at {self.split_file}. Dataset might not work correctly.")
            self.data = []
            return

        # Parse partition list
        # format: image_name status
        # Skip 2 rows: 1st is count, 2nd is header
        self.partition_df = pd.read_csv(self.split_file, sep=r'\s+', skiprows=2, names=['image_name', 'evaluation_status'])
        
        # Filter by split
        self.data_df = self.partition_df[self.partition_df['evaluation_status'] == split].copy()
        
        # Load categories
        # format: image_name category_label
        # Skip 2 rows: 1st is count, 2nd is header
        self.cat_df = pd.read_csv(self.cat_file, sep=r'\s+', skiprows=2, names=['image_name', 'category_label'])
        
        # Merge category info
        self.data_df = self.data_df.merge(self.cat_df, on='image_name')

        # Load attributes (for style/color/texture - simplified for this example)
        # DeepFashion attributes are 1000 classes. We might need to map them to our simplified Style/Color heads.
        # For this implementation, we will assume we have a mapping or just use the raw category for now
        # and placeholder for style/color if not explicitly available in this specific subset in a simple way.
        # In a real scenario, we would parse `list_attr_img.txt` which has -1/0/1 for 1000 attributes.
        
        # Placeholder for Style and Color mapping
        # In a real implementation, we would map the 1000 attributes to "Style" and "Color" buckets.
        # For now, we will generate dummy style/color labels to ensure the pipeline works 
        # until we implement the complex attribute mapping logic.
        
        self.image_paths = self.data_df['image_name'].tolist()
        self.categories = self.data_df['category_label'].tolist()
        
    def __len__(self):
        return len(self.data_df)

    def __getitem__(self, idx):
        img_name = self.image_paths[idx]
        # Fix path: DeepFashion text files include 'img/' prefix but the directory structure might not match exactly
        # or we need to join correctly.
        # The file has "img/Folder/Image.jpg".
        # If root_dir points to the folder containing "Img", "Anno_coarse", etc.
        # Then os.path.join(root_dir, 'Img', img_name) would be root/Img/img/Folder/Image.jpg
        # But the actual structure is root/Img/Folder/Image.jpg
        # So we need to strip the leading 'img/' from img_name.
        
        if img_name.startswith('img/'):
            clean_img_name = img_name[4:] # Remove 'img/'
        else:
            clean_img_name = img_name
            
        img_path = os.path.join(self.root_dir, 'Img', clean_img_name)
        
        try:
            # Load image
            image = cv2.imread(img_path)
            if image is None:
                raise ValueError(f"Image not found or could not be read: {img_path}")
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        except Exception as e:
            print(f"Error loading image {img_path}: {e}")
            # Return a dummy image or handle error
            image = np.zeros((224, 224, 3), dtype=np.uint8)

        # Get labels
        # Ensure category is int
        category_label = int(self.categories[idx]) - 1 # 1-indexed in file usually
        
        # Dummy labels for Style and Color (To be replaced with actual attribute parsing)
        # We assume 10 styles and 15 colors as per plan
        style_label = 0 
        color_label = 0

        if self.transform:
            augmented = self.transform(image=image)
            image = augmented['image']

        # Return dictionary
        return {
            'image': image,
            'category': torch.tensor(category_label, dtype=torch.long),
            'style': torch.tensor(style_label, dtype=torch.long),
            'color': torch.tensor(color_label, dtype=torch.long)
        }

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Test DeepFashion Dataset')
    parser.add_argument('--data_dir', type=str, required=True, help='Path to DeepFashion dataset root')
    args = parser.parse_args()
    
    if not os.path.exists(args.data_dir):
        print(f"Error: Directory {args.data_dir} does not exist.")
        print("Please download the DeepFashion dataset (Category and Attribute Prediction) and extract it.")
    else:
        print(f"Testing dataset at {args.data_dir}...")
        try:
            dataset = DeepFashionDataset(root_dir=args.data_dir, split='train')
            print(f"Successfully loaded dataset! Found {len(dataset)} images.")
            
            if len(dataset) > 0:
                sample = dataset[0]
                print("Sample loaded:")
                print(f" - Image shape: {sample['image'].shape}")
                print(f" - Category: {sample['category']}")
                print(f" - Style: {sample['style']}")
                print(f" - Color: {sample['color']}")
        except Exception as e:
            print(f"Error loading dataset: {e}")
            print("Make sure you have the following files in your data directory:")
            print(" - Eval/list_eval_partition.txt")
            print(" - Anno_coarse/list_category_img.txt")
            print(" - Img/ (directory with images)")
