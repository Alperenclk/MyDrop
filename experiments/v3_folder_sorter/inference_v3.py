import torch
import cv2
import os
import argparse
import glob
import sys
import albumentations as A
from albumentations.pytorch import ToTensorV2
from model_v3 import FolderSorterModel

def run_inference_v3(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # --- MAPPINGS ---
    # These match the logic in dataset_v3.py
    
    # 1. Category (0-4)
    cat_map = {
        0: 'Upper Body',
        1: 'Lower Body',
        2: 'Full Body',
        3: 'Outerwear',
        4: 'Other'
    }

    # 2. Color (0-10)
    color_map = {
        0: 'Black/Dark',
        1: 'White/Ivory',
        2: 'Blue/Navy',
        3: 'Red/Burgundy',
        4: 'Pink/Coral',
        5: 'Green/Olive',
        6: 'Yellow/Gold',
        7: 'Beige/Brown',
        8: 'Grey/Silver',
        9: 'Multi/Pattern',
        10: 'Other Color'
    }

    # 3. Style (0-4)
    style_map = {
        0: 'Casual/Basic',
        1: 'Formal/Chic',
        2: 'Party/Glam',
        3: 'Vintage/Retro',
        4: 'Other Style'
    }

    # --- LOAD MODEL ---
    print("Initializing model...")
    model = FolderSorterModel().to(device)

    print(f"Loading checkpoint: {args.checkpoint}")
    checkpoint = torch.load(args.checkpoint, map_location=device)
    
    # Handle state dict (check if it's the full model or just state_dict)
    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict']) 
    elif isinstance(checkpoint, dict): 
        # Sometimes saved directly as model.state_dict() which is a dict of weights
        model.load_state_dict(checkpoint)
    else:
        # Fallback if saved as full object (not recommended but possible)
        print("Warning: Checkpoint might be a full model object.")
        model = checkpoint.to(device)

    model.eval()

    # --- TRANSFORMS ---
    # Same as training (validation transform)
    transform = A.Compose([
        A.Resize(224, 224),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ])

    # --- INFERENCE ---
    # Support both directory and single file
    if os.path.isdir(args.image_path):
        image_paths = glob.glob(os.path.join(args.image_path, '*'))
        valid_exts = ['.jpg', '.jpeg', '.png', '.bmp', '.webp']
        image_paths = [p for p in image_paths if os.path.splitext(p)[1].lower() in valid_exts]
    else:
        image_paths = [args.image_path]

    print(f"Found {len(image_paths)} images to process.")

    for img_path in image_paths:
        file_name = os.path.basename(img_path)
        
        try:
            original_image = cv2.imread(img_path)
            if original_image is None:
                print(f"Skipping {file_name}: Unreadable")
                continue
            
            image = cv2.cvtColor(original_image, cv2.COLOR_BGR2RGB)
            transformed = transform(image=image)['image']
            input_tensor = transformed.unsqueeze(0).to(device)

            with torch.no_grad():
                outputs = model(input_tensor)
                
                # Helper function
                def get_pred(logits, mapper):
                    probs = torch.softmax(logits, dim=1)
                    conf, pred = torch.max(probs, 1)
                    idx = pred.item()
                    label = mapper.get(idx, f"Unknown_{idx}")
                    return label, conf.item()

                cat_label, cat_conf = get_pred(outputs['category'], cat_map)
                col_label, col_conf = get_pred(outputs['color'], color_map)
                sty_label, sty_conf = get_pred(outputs['style'], style_map)

                print(f"\n--- {file_name} ---")
                print(f"  Category: {cat_label} ({cat_conf:.2%})")
                print(f"  Color:    {col_label} ({col_conf:.2%})")
                print(f"  Style:    {sty_label} ({sty_conf:.2%})")
                
        except Exception as e:
            print(f"Error processing {file_name}: {e}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Inference for Folder Sorter Model V3")
    parser.add_argument('--image_path', type=str, required=True, help='Path to image file or directory of images')
    parser.add_argument('--checkpoint', type=str, required=True, help='Path to .pth model checkpoint')
    
    args = parser.parse_args()
    run_inference_v3(args)
