import torch
import cv2
import argparse
import json
import numpy as np
from src.utils.preprocessing import ClothingDetector
from src.models.classifier import MultiTaskClassifier
import albumentations as A
from albumentations.pytorch import ToTensorV2

    # ... (imports remain the same)

# Dummy mappings for demonstration purposes
# In a real scenario, these would be loaded from a file (e.g., categories.txt)
CATEGORY_MAP = {0: 'T-Shirt', 1: 'Trouser', 2: 'Dress', 3: 'Skirt', 4: 'Jacket'} # ... and so on
STYLE_MAP = {0: 'Casual', 1: 'Formal', 2: 'Sporty', 3: 'Vintage', 4: 'Chic'}
COLOR_MAP = {0: 'Black', 1: 'White', 2: 'Blue', 3: 'Red', 4: 'Green'}

def predict(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🔄 Using device: {device}")
    
    # 1. Detection & Cropping
    print("\n🔍 Step 1: Detecting clothing (YOLO11)...")
    detector = ClothingDetector()
    crop, bbox = detector.detect_and_crop(args.image_path, save_crop=True, output_path='crop_result.jpg')
    
    if crop is None:
        print("❌ No person/clothing detected in the image.")
        return

    print(f"✅ Detection successful! Bounding Box: {bbox}")
    print(f"📸 Cropped image saved to 'crop_result.jpg'.")

    # 2. Preprocessing for Classification
    print("\n🔄 Step 2: Preprocessing for Classification...")
    transform = A.Compose([
        A.Resize(224, 224),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ])
    
    augmented = transform(image=crop)
    image_tensor = augmented['image'].unsqueeze(0).to(device) # Add batch dim

    # 3. Classification
    print("\n🧠 Step 3: Classifying Attributes (EfficientNetV2)...")
    model = MultiTaskClassifier(num_categories=50, num_styles=10, num_colors=15).to(device)
    
    # Load weights if provided
    if args.model_path:
        model.load_state_dict(torch.load(args.model_path, map_location=device))
        print(f"📂 Loaded trained model from {args.model_path}")
    else:
        print("\n⚠️  WARNING: No trained model provided!")
        print("⚠️  Using RANDOM WEIGHTS. The predictions below are meaningless random guesses.")
        print("⚠️  Please train the model first using 'python train.py'.\n")

    model.eval()
    with torch.no_grad():
        outputs = model(image_tensor)
        
        # Get predictions
        cat_pred = torch.argmax(outputs['category'], dim=1).item()
        style_pred = torch.argmax(outputs['style'], dim=1).item()
        color_pred = torch.argmax(outputs['color'], dim=1).item()
        
    # 4. Result
    # Use the map if index exists, else generic label
    cat_label = CATEGORY_MAP.get(cat_pred, f"Category_{cat_pred}")
    style_label = STYLE_MAP.get(style_pred, f"Style_{style_pred}")
    color_label = COLOR_MAP.get(color_pred, f"Color_{color_pred}")

    result = {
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
    
    print("\n📊 Final Results:")
    print(json.dumps(result, indent=4))
    return result

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Inference for Smart Wardrobe')
    parser.add_argument('--image_path', type=str, required=True, help='Path to input image')
    parser.add_argument('--model_path', type=str, default=None, help='Path to trained model checkpoint')
    
    args = parser.parse_args()
    predict(args)
