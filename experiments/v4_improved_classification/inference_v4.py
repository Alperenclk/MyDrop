"""
V4 Inference Script: Multi-Label Fashion Attribute Prediction
- Load trained model and predict on new images
- Visualize predictions with confidence scores
- Support for single image, directory, or batch inference
"""

import os
import sys
import argparse
import json

import torch
import torch.nn.functional as F
import numpy as np
import cv2
from PIL import Image

import albumentations as A
from albumentations.pytorch import ToTensorV2

from classifier_v4 import MultiTaskClassifierV4
from dataset_v4 import DeepFashionDatasetV4


def get_inference_transform():
    """Get inference transforms (same as validation)."""
    return A.Compose([
        A.Resize(256, 256),
        A.CenterCrop(224, 224),
        A.Normalize(
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225)
        ),
        ToTensorV2(),
    ])


def load_model(checkpoint_path, device):
    """Load trained model from checkpoint."""
    print(f"Loading checkpoint: {checkpoint_path}")
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    # Get model config from checkpoint
    args = checkpoint.get('args', {})
    
    model = MultiTaskClassifierV4(
        num_categories=50,
        num_styles=args.get('num_styles', 8),
        num_colors=args.get('num_colors', 10),
        num_patterns=args.get('num_patterns', 6),
        hidden_dim=args.get('hidden_dim', 512),
        dropout=0.0  # No dropout during inference
    )
    
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()
    
    print(f"Loaded model from epoch {checkpoint.get('epoch', 'unknown')}")
    
    return model


def predict_single(model, image_path, transform, device, threshold=0.5):
    """
    Predict attributes for a single image.
    
    Returns:
        dict with predictions for each task
    """
    # Load and preprocess image
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Could not load image: {image_path}")
    
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    augmented = transform(image=image)
    image_tensor = augmented['image'].unsqueeze(0).to(device)
    
    # Get class info
    class_info = DeepFashionDatasetV4.get_class_info()
    
    # Predict
    with torch.no_grad():
        outputs = model(image_tensor)
    
    results = {
        'image_path': image_path,
        'predictions': {}
    }
    
    # Category (single-label, top-5)
    cat_probs = F.softmax(outputs['category'], dim=1).squeeze()
    top5_probs, top5_indices = cat_probs.topk(5)
    results['predictions']['category'] = {
        'top5': [
            {'class_id': idx.item(), 'confidence': prob.item()}
            for prob, idx in zip(top5_probs, top5_indices)
        ]
    }
    
    # Style (multi-label)
    style_probs = torch.sigmoid(outputs['style']).squeeze()
    style_preds = []
    for i, (prob, name) in enumerate(zip(style_probs, class_info['style']['names'])):
        prob_val = prob.item()
        if prob_val >= threshold:
            style_preds.append({'name': name, 'confidence': prob_val})
    style_preds.sort(key=lambda x: x['confidence'], reverse=True)
    results['predictions']['style'] = style_preds
    
    # Color (multi-label)
    color_probs = torch.sigmoid(outputs['color']).squeeze()
    color_preds = []
    for i, (prob, name) in enumerate(zip(color_probs, class_info['color']['names'])):
        prob_val = prob.item()
        if prob_val >= threshold:
            color_preds.append({'name': name, 'confidence': prob_val})
    color_preds.sort(key=lambda x: x['confidence'], reverse=True)
    results['predictions']['color'] = color_preds
    
    # Pattern (multi-label)
    pattern_probs = torch.sigmoid(outputs['pattern']).squeeze()
    pattern_preds = []
    for i, (prob, name) in enumerate(zip(pattern_probs, class_info['pattern']['names'])):
        prob_val = prob.item()
        if prob_val >= threshold:
            pattern_preds.append({'name': name, 'confidence': prob_val})
    pattern_preds.sort(key=lambda x: x['confidence'], reverse=True)
    results['predictions']['pattern'] = pattern_preds
    
    return results


def predict_directory(model, image_dir, transform, device, threshold=0.5, extensions=('.jpg', '.jpeg', '.png')):
    """Predict attributes for all images in a directory."""
    results = []
    
    # Get all image files
    image_files = []
    for root, _, files in os.walk(image_dir):
        for f in files:
            if f.lower().endswith(extensions):
                image_files.append(os.path.join(root, f))
    
    print(f"Found {len(image_files)} images in {image_dir}")
    
    for i, image_path in enumerate(image_files):
        try:
            result = predict_single(model, image_path, transform, device, threshold)
            results.append(result)
            
            if (i + 1) % 10 == 0:
                print(f"Processed {i + 1}/{len(image_files)} images")
        except Exception as e:
            print(f"Error processing {image_path}: {e}")
            results.append({
                'image_path': image_path,
                'error': str(e)
            })
    
    return results


def format_prediction(result):
    """Format prediction result for printing."""
    lines = [f"\n{'='*60}"]
    lines.append(f"Image: {result['image_path']}")
    lines.append(f"{'='*60}")
    
    if 'error' in result:
        lines.append(f"Error: {result['error']}")
        return '\n'.join(lines)
    
    preds = result['predictions']
    
    # Style
    if preds['style']:
        styles = ', '.join([f"{p['name']} ({p['confidence']:.2f})" for p in preds['style']])
        lines.append(f"Style:   {styles}")
    else:
        lines.append("Style:   (none detected)")
    
    # Color
    if preds['color']:
        colors = ', '.join([f"{p['name']} ({p['confidence']:.2f})" for p in preds['color']])
        lines.append(f"Color:   {colors}")
    else:
        lines.append("Color:   (none detected)")
    
    # Pattern
    if preds['pattern']:
        patterns = ', '.join([f"{p['name']} ({p['confidence']:.2f})" for p in preds['pattern']])
        lines.append(f"Pattern: {patterns}")
    else:
        lines.append("Pattern: (none detected)")
    
    return '\n'.join(lines)


def create_visualization(image_path, result, output_path=None):
    """Create a visualization of the prediction on the image."""
    import cv2
    
    # Load image
    image = cv2.imread(image_path)
    if image is None:
        return None
    
    h, w = image.shape[:2]
    
    # Create a canvas with space for text
    canvas_h = h + 150
    canvas = np.zeros((canvas_h, w, 3), dtype=np.uint8)
    canvas[0:h, 0:w] = image
    canvas[h:, :] = (40, 40, 40)  # Dark gray background for text
    
    # Add text
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.5
    color = (255, 255, 255)
    thickness = 1
    
    preds = result['predictions']
    y_offset = h + 25
    
    # Style
    if preds['style']:
        text = "Style: " + ", ".join([p['name'] for p in preds['style'][:3]])
        cv2.putText(canvas, text, (10, y_offset), font, font_scale, color, thickness)
    y_offset += 30
    
    # Color
    if preds['color']:
        text = "Color: " + ", ".join([p['name'] for p in preds['color'][:3]])
        cv2.putText(canvas, text, (10, y_offset), font, font_scale, color, thickness)
    y_offset += 30
    
    # Pattern
    if preds['pattern']:
        text = "Pattern: " + ", ".join([p['name'] for p in preds['pattern'][:3]])
        cv2.putText(canvas, text, (10, y_offset), font, font_scale, color, thickness)
    
    if output_path:
        cv2.imwrite(output_path, canvas)
    
    return canvas


def main(args):
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load model
    model = load_model(args.checkpoint, device)
    
    # Transform
    transform = get_inference_transform()
    
    # Run inference
    if os.path.isfile(args.input):
        # Single image
        result = predict_single(model, args.input, transform, device, args.threshold)
        print(format_prediction(result))
        
        # Optionally save visualization
        if args.visualize:
            output_path = args.output or args.input.replace('.', '_pred.')
            create_visualization(args.input, result, output_path)
            print(f"\nVisualization saved to: {output_path}")
        
        # Save JSON
        if args.output and args.output.endswith('.json'):
            with open(args.output, 'w') as f:
                json.dump(result, f, indent=2)
            print(f"Results saved to: {args.output}")
    
    elif os.path.isdir(args.input):
        # Directory of images
        results = predict_directory(model, args.input, transform, device, args.threshold)
        
        # Print results
        for result in results:
            print(format_prediction(result))
        
        # Save JSON
        output_path = args.output or os.path.join(args.input, 'predictions.json')
        with open(output_path, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved to: {output_path}")
        
        # Create visualizations
        if args.visualize:
            vis_dir = os.path.join(args.input, 'visualizations')
            os.makedirs(vis_dir, exist_ok=True)
            for result in results:
                if 'error' not in result:
                    img_name = os.path.basename(result['image_path'])
                    vis_path = os.path.join(vis_dir, f"vis_{img_name}")
                    create_visualization(result['image_path'], result, vis_path)
            print(f"Visualizations saved to: {vis_dir}")
    
    else:
        print(f"Error: {args.input} is neither a file nor directory")
        sys.exit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="V4 Inference Script")
    
    parser.add_argument('--input', type=str, required=True,
                        help='Input image path or directory')
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to model checkpoint')
    parser.add_argument('--output', type=str, default=None,
                        help='Output path for results (JSON)')
    parser.add_argument('--threshold', type=float, default=0.5,
                        help='Confidence threshold for multi-label predictions')
    parser.add_argument('--visualize', action='store_true',
                        help='Create visualization images')
    
    args = parser.parse_args()
    main(args)
