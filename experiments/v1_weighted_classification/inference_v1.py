import torch
import cv2
import os
import argparse
import glob
import numpy as np
from classifier_v1 import MultiTaskClassifierV1
import albumentations as A
from albumentations.pytorch import ToTensorV2

def run_inference_v1(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # 1. Define Mappings (Copied from DeepFashionDatasetV1)
    # Style (10 classes + Other)
    style_map = {
        0: 'Chic/Simple',
        1: 'Boho/Ethnic',
        2: 'Sporty/Active',
        3: 'Classic/Preppy',
        4: 'Retro/Vintage',
        5: 'Party/Glam',
        6: 'Grunge/Edgy',
        7: 'Basic/Minimal',
        8: 'Cute/Sweet',
        9: 'Office/Formal',
        10: 'Other Style'
    }

    # Color (12 classes + Other)
    color_map = {
        0: 'Black/Dark',
        1: 'White/Cream',
        2: 'Blue/Teal',
        3: 'Red/Maroon',
        4: 'Pink/Coral',
        5: 'Green/Olive',
        6: 'Yellow/Gold',
        7: 'Orange/Rust',
        8: 'Purple/Violet',
        9: 'Brown/Beige',
        10: 'Grey/Silver',
        11: 'Multicolor',
        12: 'Other Color'
    }

    # Pattern (6 classes + Other)
    pattern_map = {
         0: 'Solid/Plain',
         1: 'Floral',
         2: 'Striped',
         3: 'Animal Print',
         4: 'Graphic/Logo',
         5: 'Check/Plaid',
         6: 'Dot/Spot',
         7: 'Other Pattern'
    }

    # 2. Load Model
    # num_categories=50, num_styles=11, num_colors=13, num_patterns=8
    model = MultiTaskClassifierV1(num_categories=50, num_styles=11, num_colors=13, num_patterns=8).to(device)
    
    print(f"Loading checkpoint: {args.checkpoint}")
    checkpoint = torch.load(args.checkpoint, map_location=device)
    # Handle state dict if wrapped or direct
    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict']) # Assuming standard save format
    else:
        model.load_state_dict(checkpoint) # Direct state dict save
    
    model.eval()

    # 3. Transforms
    transform = A.Compose([
        A.Resize(224, 224),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ])

    # 4. Run Inference
    image_paths = glob.glob(os.path.join(args.image_dir, '*'))
    valid_exts = ['.jpg', '.jpeg', '.png', '.bmp']
    image_paths = [p for p in image_paths if os.path.splitext(p)[1].lower() in valid_exts]
    
    print(f"Found {len(image_paths)} images.")

    for img_path in image_paths:
        file_name = os.path.basename(img_path)
        
        original_image = cv2.imread(img_path)
        if original_image is None:
            continue
            
        image = cv2.cvtColor(original_image, cv2.COLOR_BGR2RGB)
        transformed = transform(image=image)['image']
        input_tensor = transformed.unsqueeze(0).to(device)

        with torch.no_grad():
            outputs = model(input_tensor)
            
            # Helper to get class and conf
            def get_pred(logits, mapper):
                probs = torch.softmax(logits, dim=1)
                conf, pred = torch.max(probs, 1)
                idx = pred.item()
                label = mapper.get(idx, f"Class_{idx}")
                return label, conf.item()

            cat_label, cat_conf = get_pred(outputs['category'], {}) # Cat map is 0-49, we can skip text for now or load it
            style_label, style_conf = get_pred(outputs['style'], style_map)
            color_label, color_conf = get_pred(outputs['color'], color_map)
            pat_label, pat_conf = get_pred(outputs['pattern'], pattern_map)

            print(f"\n--- {file_name} ---")
            print(f"  Category ID: {cat_label} (Conf: {cat_conf:.2f})")
            print(f"  Style:       {style_label} (Conf: {style_conf:.2f})")
            print(f"  Color:       {color_label} (Conf: {color_conf:.2f})")
            print(f"  Pattern:     {pat_label} (Conf: {pat_conf:.2f})")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--image_dir', type=str, required=True, help='Directory containing images')
    parser.add_argument('--checkpoint', type=str, required=True, help='Path to .pth checkpoint')
    args = parser.parse_args()
    run_inference_v1(args)
