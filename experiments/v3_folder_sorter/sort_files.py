import torch
import cv2
import os
import argparse
import glob
import numpy as np
from model_v3 import FolderSorterModel
import albumentations as A
from albumentations.pytorch import ToTensorV2
import shutil

def sort_files(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # --- Definition of Maps (Must match Dataset) ---
    super_cat_map = {0: 'Upper', 1: 'Lower', 2: 'Full', 3: 'Outer', 4: 'Other'}
    color_map = {0: 'Black', 1: 'White', 2: 'Blue', 3: 'Red', 4: 'Pink', 5: 'Green', 6: 'Yellow', 7: 'Beige', 8: 'Grey', 9: 'Multi', 10: 'Other'}
    style_map = {0: 'Casual', 1: 'Formal', 2: 'Party', 3: 'Vintage', 4: 'Other'}

    model = FolderSorterModel().to(device)
    checkpoint = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(checkpoint)
    model.eval()

    transform = A.Compose([
        A.Resize(224, 224),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ])

    image_paths = glob.glob(os.path.join(args.input_dir, '*'))
    valid_exts = ['.jpg', '.jpeg', '.png', '.bmp']
    image_paths = [p for p in image_paths if os.path.splitext(p)[1].lower() in valid_exts]
    
    print(f"Processing {len(image_paths)} images...")

    for img_path in image_paths:
        file_name = os.path.basename(img_path)
        
        original_image = cv2.imread(img_path)
        if original_image is None: continue
            
        image = cv2.cvtColor(original_image, cv2.COLOR_BGR2RGB)
        transformed = transform(image=image)['image']
        input_tensor = transformed.unsqueeze(0).to(device)

        with torch.no_grad():
            outputs = model(input_tensor)
            
            # Get Predictions
            cat_pred = torch.argmax(outputs['category'], 1).item()
            col_pred = torch.argmax(outputs['color'], 1).item()
            # sty_pred = torch.argmax(outputs['style'], 1).item() # Optional

            cat_name = super_cat_map[cat_pred]
            col_name = color_map[col_pred]
            
            # Determine Folder Structure: Category / Color
            dest_dir = os.path.join(args.output_dir, cat_name, col_name)
            os.makedirs(dest_dir, exist_ok=True)
            
            dest_path = os.path.join(dest_dir, file_name)
            
            # Copy file
            shutil.copy2(img_path, dest_path)
            print(f"Sorted: {file_name} -> {cat_name}/{col_name}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--input_dir', type=str, required=True)
    parser.add_argument('--output_dir', type=str, required=True)
    parser.add_argument('--checkpoint', type=str, required=True)
    args = parser.parse_args()
    sort_files(args)
