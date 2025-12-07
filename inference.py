import torch
import cv2
import argparse
import json
import numpy as np
import os
from glob import glob
from tqdm import tqdm
from src.utils.preprocessing import ClothingDetector
from src.models.classifier import MultiTaskClassifier
import albumentations as A
from albumentations.pytorch import ToTensorV2

# DeepFashion Category Mapping (0-indexed)
CATEGORY_MAP = {
    0: 'Anorak', 1: 'Blazer', 2: 'Blouse', 3: 'Bomber', 4: 'Button-Down',
    5: 'Cardigan', 6: 'Flannel', 7: 'Halter', 8: 'Henley', 9: 'Hoodie',
    10: 'Jacket', 11: 'Jersey', 12: 'Parka', 13: 'Peacoat', 14: 'Poncho',
    15: 'Sweater', 16: 'Tank', 17: 'Tee', 18: 'Top', 19: 'Turtleneck',
    20: 'Capris', 21: 'Chinos', 22: 'Culottes', 23: 'Cutoffs', 24: 'Gauchos',
    25: 'Jeans', 26: 'Jeggings', 27: 'Jodhpurs', 28: 'Joggers', 29: 'Leggings',
    30: 'Sarong', 31: 'Shorts', 32: 'Skirt', 33: 'Sweatpants', 34: 'Sweatshorts',
    35: 'Trunks', 36: 'Caftan', 37: 'Cape', 38: 'Coat', 39: 'Coverup',
    40: 'Dress', 41: 'Jumpsuit', 42: 'Kaftan', 43: 'Kimono', 44: 'Nightdress',
    45: 'Onesie', 46: 'Robe', 47: 'Romper', 48: 'Shirtdress', 49: 'Sundress'
}
STYLE_MAP = {
    0: 'Chic', 1: 'Boho', 2: 'Sporty', 3: 'Classic', 4: 'Retro',
    5: 'Party', 6: 'Grunge', 7: 'Basic', 8: 'Cute', 9: 'Flirty',
    10: 'Other'
}

COLOR_MAP = {
    0: 'Black', 1: 'White', 2: 'Blue', 3: 'Red', 4: 'Pink',
    5: 'Green', 6: 'Yellow', 7: 'Orange', 8: 'Purple', 9: 'Brown',
    10: 'Grey', 11: 'Floral', 12: 'Stripe', 13: 'Animal', 14: 'Graphic',
    15: 'Other'
}

def get_transforms():
    return A.Compose([
        A.Resize(224, 224),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ])

def process_single_image(image_path, detector, model, transform, device, output_dir='output'):
    try:
        # 1. Detection & Cropping
        crop, bbox = detector.detect_and_crop(image_path, save_crop=False)
        
        if crop is None:
            print(f"❌ No person/clothing detected in {os.path.basename(image_path)}")
            return None

        # Save crop for verification (optional)
        os.makedirs(output_dir, exist_ok=True)
        crop_filename = f"crop_{os.path.basename(image_path)}"
        cv2.imwrite(os.path.join(output_dir, crop_filename), cv2.cvtColor(crop, cv2.COLOR_RGB2BGR))

        # 2. Preprocessing for Classification
        augmented = transform(image=crop)
        image_tensor = augmented['image'].unsqueeze(0).to(device)

        # 3. Classification
        with torch.no_grad():
            outputs = model(image_tensor)
            
            # Get predictions
            cat_pred = torch.argmax(outputs['category'], dim=1).item()
            style_pred = torch.argmax(outputs['style'], dim=1).item()
            color_pred = torch.argmax(outputs['color'], dim=1).item()

        # 4. Result
        cat_label = CATEGORY_MAP.get(cat_pred, f"Category_{cat_pred}")
        style_label = STYLE_MAP.get(style_pred, f"Style_{style_pred}")
        color_label = COLOR_MAP.get(color_pred, f"Color_{color_pred}")

        return {
            "file_name": os.path.basename(image_path),
            "bbox": bbox,
            "predictions": {
                "Category": cat_label,
                "Style": style_label,
                "Color": color_label
            },
            "raw_ids": {
                "category_id": cat_pred,
                "style_id": style_pred,
                "color_id": color_pred
            }
        }
    except Exception as e:
        print(f"Error processing {image_path}: {str(e)}")
        return None

def main(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🔄 Using device: {device}")

    # Initialize Model
    print("\nLoading models...")
    detector = ClothingDetector()
    model = MultiTaskClassifier(num_categories=50, num_styles=11, num_colors=16).to(device)
    
    if args.model_path:
        if os.path.exists(args.model_path):
            checkpoint = torch.load(args.model_path, map_location=device)
            if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
                model.load_state_dict(checkpoint['model_state_dict'])
            else:
                model.load_state_dict(checkpoint)
            print(f"📂 Loaded trained model from {args.model_path}")
        else:
            print(f"❌ Model path not found: {args.model_path}")
            return
    else:
        print("⚠️  WARNING: No model path provided. Using random weights.")

    model.eval()
    transform = get_transforms()

    # Determine images to process
    image_paths = set()
    if args.image_dir:
        valid_extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp']
        for ext in valid_extensions:
            # glob is case-sensitive on some OS, but we want to be safe.
            # On Windows it's case-insensitive, so *.jpg might match .JPG.
            # Using a set handles duplicates automatically.
            found_files = glob(os.path.join(args.image_dir, ext)) + glob(os.path.join(args.image_dir, ext.upper()))
            for f in found_files:
                image_paths.add(os.path.abspath(f))
    elif args.image_path:
        image_paths.add(os.path.abspath(args.image_path))
    
    image_paths = list(image_paths)
    
    if not image_paths:
        print("❌ No images found to process.")
        return

    print(f"Found {len(image_paths)} unique images to process.")

    # Process images
    results = []
    for img_path in tqdm(image_paths, desc="Processing Images"):
        result = process_single_image(img_path, detector, model, transform, device, args.output_dir)
        if result:
            results.append(result)

    # Save results
    output_file = os.path.join(args.output_dir, 'inference_results.json')
    os.makedirs(args.output_dir, exist_ok=True)
    
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=4)
    
    print(f"\n✅ Processing complete. Results saved to {output_file}")
    print(f"📊 Processed {len(results)}/{len(image_paths)} images successfully.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Inference for Smart Wardrobe')
    parser.add_argument('--image_path', type=str, help='Path to single input image')
    parser.add_argument('--image_dir', type=str, help='Path to directory of images')
    parser.add_argument('--model_path', type=str, required=True, help='Path to trained model checkpoint')
    parser.add_argument('--output_dir', type=str, default='inference_output', help='Directory to save results')
    
    args = parser.parse_args()
    
    if not args.image_path and not args.image_dir:
        parser.error("Either --image_path or --image_dir must be provided")
        
    main(args)
