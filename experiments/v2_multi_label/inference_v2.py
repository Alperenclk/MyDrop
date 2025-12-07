import torch
import cv2
import os
import json
import argparse
import glob
import numpy as np
from classifier_v2 import MultiLabelClassifier
import albumentations as A
from albumentations.pytorch import ToTensorV2

def run_inference(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # 1. Load Attribute Mapping
    with open(args.mapping_path, 'r') as f:
        # JSON keys are strings, convert to int for mapping
        idx_to_name = {int(k): v for k, v in json.load(f).items()}
    
    num_attributes = len(idx_to_name)
    print(f"Loaded {num_attributes} attribute labels.")

    # 2. Load Model
    # Note: We need to know num_categories. Assuming 50 as in training.
    model = MultiLabelClassifier(num_categories=50, num_attributes=num_attributes).to(device)
    
    print(f"Loading checkpoint: {args.checkpoint}")
    checkpoint = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(checkpoint)
    model.eval()

    # 3. Transforms (Must match training normalization)
    transform = A.Compose([
        A.Resize(224, 224),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ])

    # 4. Run Inference on Images
    image_paths = glob.glob(os.path.join(args.image_dir, '*'))
    valid_exts = ['.jpg', '.jpeg', '.png', '.bmp']
    image_paths = [p for p in image_paths if os.path.splitext(p)[1].lower() in valid_exts]
    
    print(f"Found {len(image_paths)} images.")

    for img_path in image_paths:
        file_name = os.path.basename(img_path)
        
        # Read and Preprocess
        original_image = cv2.imread(img_path)
        if original_image is None:
            print(f"Could not read {file_name}")
            continue
            
        image = cv2.cvtColor(original_image, cv2.COLOR_BGR2RGB)
        transformed = transform(image=image)['image']
        input_tensor = transformed.unsqueeze(0).to(device) # Batch size 1

        with torch.no_grad():
            outputs = model(input_tensor)
            
            # Categories (Single Label)
            cat_logits = outputs['category']
            cat_prob = torch.softmax(cat_logits, dim=1)
            cat_conf, cat_pred = torch.max(cat_prob, 1)
            cat_id = cat_pred.item()
            # We don't have category mapping loaded here easily unless we save it too, 
            # but we can print the ID or load standard DeepFashion map if critical.
            # For now let's focus on attributes.

            # Attributes (Multi Label)
            attr_logits = outputs['attributes']
            attr_probs = torch.sigmoid(attr_logits) # Convert inputs to [0,1]
            
            # Filter by threshold
            # Tensor to numpy
            probs_np = attr_probs.cpu().numpy()[0]
            
            active_attributes = []
            for idx, prob in enumerate(probs_np):
                if prob > args.threshold:
                    attr_name = idx_to_name.get(idx, f"Attr_{idx}")
                    active_attributes.append((attr_name, prob))
            
            # Sort by confidence
            active_attributes.sort(key=lambda x: x[1], reverse=True)

            print(f"\n--- {file_name} ---")
            print(f"Predicted Category ID: {cat_id} (Conf: {cat_conf.item():.2f})")
            print("Detected Attributes:")
            if not active_attributes:
                print("  (No attributes above threshold)")
            else:
                for name, prob in active_attributes:
                    print(f"  - {name}: {prob:.1%}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--image_dir', type=str, required=True, help='Directory containing images')
    parser.add_argument('--checkpoint', type=str, required=True, help='Path to .pth checkpoint')
    parser.add_argument('--mapping_path', type=str, required=True, help='Path to attr_mapping.json')
    parser.add_argument('--threshold', type=float, default=0.5, help='Confidence threshold (0.0 - 1.0)')
    args = parser.parse_args()
    run_inference(args)
