"""
V4 Evaluation Script: Comprehensive Model Evaluation
- Detailed per-class metrics
- Confusion matrices
- Threshold analysis for multi-label
- Comparison with baselines
- Export results for paper/report
"""

import os
import sys
import argparse
import json
from collections import defaultdict

import torch
import torch.nn.functional as F
import numpy as np
import pandas as pd
from sklearn.metrics import (
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    average_precision_score
)
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns

import albumentations as A
from albumentations.pytorch import ToTensorV2
from torch.utils.data import DataLoader

from classifier_v4 import MultiTaskClassifierV4
from dataset_v4 import DeepFashionDatasetV4


def get_eval_transform():
    """Get evaluation transforms."""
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
    """Load model from checkpoint."""
    checkpoint = torch.load(checkpoint_path, map_location=device)
    args = checkpoint.get('args', {})
    
    model = MultiTaskClassifierV4(
        num_categories=50,
        num_styles=args.get('num_styles', 8),
        num_colors=args.get('num_colors', 10),
        num_patterns=args.get('num_patterns', 6),
        hidden_dim=args.get('hidden_dim', 512),
        dropout=0.0
    )
    
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()
    
    return model, checkpoint


def collect_predictions(model, loader, device):
    """Collect all predictions and targets from dataset."""
    all_outputs = {
        'category_logits': [],
        'category_targets': [],
        'style_logits': [],
        'style_targets': [],
        'color_logits': [],
        'color_targets': [],
        'pattern_logits': [],
        'pattern_targets': []
    }
    
    with torch.no_grad():
        for batch in tqdm(loader, desc="Evaluating"):
            images = batch['image'].to(device)
            outputs = model(images)
            
            all_outputs['category_logits'].append(outputs['category'].cpu())
            all_outputs['category_targets'].append(batch['category'])
            all_outputs['style_logits'].append(outputs['style'].cpu())
            all_outputs['style_targets'].append(batch['style'])
            all_outputs['color_logits'].append(outputs['color'].cpu())
            all_outputs['color_targets'].append(batch['color'])
            all_outputs['pattern_logits'].append(outputs['pattern'].cpu())
            all_outputs['pattern_targets'].append(batch['pattern'])
    
    # Concatenate
    for key in all_outputs:
        all_outputs[key] = torch.cat(all_outputs[key], dim=0)
    
    return all_outputs


def evaluate_category(logits, targets, class_names=None):
    """Evaluate single-label category classification."""
    probs = F.softmax(logits, dim=1).numpy()
    targets_np = targets.numpy()
    preds = logits.argmax(dim=1).numpy()
    
    # Top-1, Top-3, Top-5 accuracy
    top1_acc = (preds == targets_np).mean()
    
    top3_correct = 0
    top5_correct = 0
    for i in range(len(targets_np)):
        top3 = np.argsort(probs[i])[-3:]
        top5 = np.argsort(probs[i])[-5:]
        if targets_np[i] in top3:
            top3_correct += 1
        if targets_np[i] in top5:
            top5_correct += 1
    
    top3_acc = top3_correct / len(targets_np)
    top5_acc = top5_correct / len(targets_np)
    
    results = {
        'top1_accuracy': top1_acc,
        'top3_accuracy': top3_acc,
        'top5_accuracy': top5_acc,
    }
    
    # Per-class metrics
    precision, recall, f1, support = precision_recall_fscore_support(
        targets_np, preds, average=None, zero_division=0
    )
    
    results['per_class'] = {
        'precision': precision.tolist(),
        'recall': recall.tolist(),
        'f1': f1.tolist(),
        'support': support.tolist()
    }
    
    results['macro_precision'] = precision.mean()
    results['macro_recall'] = recall.mean()
    results['macro_f1'] = f1.mean()
    
    return results


def evaluate_multilabel(logits, targets, class_names, task_name=''):
    """Evaluate multi-label classification."""
    probs = torch.sigmoid(logits).numpy()
    targets_np = targets.numpy()
    
    results = {
        'thresholds': {},
        'per_class': {}
    }
    
    # Evaluate at different thresholds
    for threshold in [0.3, 0.4, 0.5, 0.6, 0.7]:
        preds = (probs >= threshold).astype(np.float32)
        
        # Overall metrics
        precision, recall, f1, _ = precision_recall_fscore_support(
            targets_np, preds, average='macro', zero_division=0
        )
        
        results['thresholds'][threshold] = {
            'precision': precision,
            'recall': recall,
            'f1': f1
        }
    
    # Best threshold based on F1
    best_threshold = max(results['thresholds'], key=lambda t: results['thresholds'][t]['f1'])
    results['best_threshold'] = best_threshold
    results['best_f1'] = results['thresholds'][best_threshold]['f1']
    
    # Per-class metrics at best threshold
    preds = (probs >= best_threshold).astype(np.float32)
    
    for i, name in enumerate(class_names):
        class_targets = targets_np[:, i]
        class_preds = preds[:, i]
        class_probs = probs[:, i]
        
        tp = ((class_preds == 1) & (class_targets == 1)).sum()
        fp = ((class_preds == 1) & (class_targets == 0)).sum()
        fn = ((class_preds == 0) & (class_targets == 1)).sum()
        tn = ((class_preds == 0) & (class_targets == 0)).sum()
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        
        # AUC-ROC and AP (if class has both positives and negatives)
        try:
            auc_roc = roc_auc_score(class_targets, class_probs) if class_targets.sum() > 0 and class_targets.sum() < len(class_targets) else 0
            ap = average_precision_score(class_targets, class_probs) if class_targets.sum() > 0 else 0
        except:
            auc_roc = 0
            ap = 0
        
        results['per_class'][name] = {
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'auc_roc': auc_roc,
            'average_precision': ap,
            'support': int(class_targets.sum()),
            'tp': int(tp),
            'fp': int(fp),
            'fn': int(fn),
            'tn': int(tn)
        }
    
    # Compute sample-averaged metrics
    sample_precision = []
    sample_recall = []
    sample_f1 = []
    
    for i in range(len(targets_np)):
        p_labels = set(np.where(preds[i] == 1)[0])
        t_labels = set(np.where(targets_np[i] == 1)[0])
        
        if len(p_labels) == 0 and len(t_labels) == 0:
            sample_precision.append(1.0)
            sample_recall.append(1.0)
            sample_f1.append(1.0)
        elif len(p_labels) == 0:
            sample_precision.append(0.0)
            sample_recall.append(0.0)
            sample_f1.append(0.0)
        elif len(t_labels) == 0:
            sample_precision.append(0.0)
            sample_recall.append(0.0)
            sample_f1.append(0.0)
        else:
            p = len(p_labels & t_labels) / len(p_labels)
            r = len(p_labels & t_labels) / len(t_labels)
            f = 2 * p * r / (p + r) if (p + r) > 0 else 0
            sample_precision.append(p)
            sample_recall.append(r)
            sample_f1.append(f)
    
    results['sample_avg_precision'] = np.mean(sample_precision)
    results['sample_avg_recall'] = np.mean(sample_recall)
    results['sample_avg_f1'] = np.mean(sample_f1)
    
    return results


def plot_confusion_matrix(targets, preds, class_names, title, output_path):
    """Plot and save confusion matrix."""
    cm = confusion_matrix(targets, preds)
    
    plt.figure(figsize=(12, 10))
    sns.heatmap(
        cm, 
        annot=True, 
        fmt='d', 
        cmap='Blues',
        xticklabels=class_names if class_names else range(cm.shape[1]),
        yticklabels=class_names if class_names else range(cm.shape[0])
    )
    plt.title(title)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def plot_per_class_metrics(results, class_names, task_name, output_path):
    """Plot per-class precision, recall, F1."""
    metrics = ['precision', 'recall', 'f1']
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    x = np.arange(len(class_names))
    width = 0.25
    
    for i, metric in enumerate(metrics):
        values = [results['per_class'][name][metric] for name in class_names]
        ax.bar(x + i * width, values, width, label=metric.capitalize())
    
    ax.set_xlabel('Class')
    ax.set_ylabel('Score')
    ax.set_title(f'{task_name} Per-Class Metrics')
    ax.set_xticks(x + width)
    ax.set_xticklabels(class_names, rotation=45, ha='right')
    ax.legend()
    ax.set_ylim(0, 1)
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def generate_latex_table(all_results):
    """Generate LaTeX table for paper."""
    lines = [
        r"\begin{table}[h]",
        r"\centering",
        r"\caption{V4 Model Evaluation Results}",
        r"\begin{tabular}{lccc}",
        r"\hline",
        r"\textbf{Task} & \textbf{Precision} & \textbf{Recall} & \textbf{F1} \\",
        r"\hline"
    ]
    
    # Category
    cat = all_results['category']
    lines.append(f"Category (Top-1) & - & - & {cat['top1_accuracy']:.3f} \\\\")
    lines.append(f"Category (Top-3) & - & - & {cat['top3_accuracy']:.3f} \\\\")
    
    # Multi-label tasks
    for task in ['style', 'color', 'pattern']:
        res = all_results[task]
        lines.append(
            f"{task.capitalize()} & {res['sample_avg_precision']:.3f} & "
            f"{res['sample_avg_recall']:.3f} & {res['sample_avg_f1']:.3f} \\\\"
        )
    
    lines.extend([
        r"\hline",
        r"\end{tabular}",
        r"\label{tab:v4_results}",
        r"\end{table}"
    ])
    
    return '\n'.join(lines)


def main(args):
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Output directory
    output_dir = args.output_dir or os.path.dirname(args.checkpoint)
    os.makedirs(output_dir, exist_ok=True)
    
    # Load model
    print("\nLoading model...")
    model, checkpoint = load_model(args.checkpoint, device)
    print(f"Loaded from epoch {checkpoint.get('epoch', 'unknown')}")
    
    # Load dataset
    print("\nLoading test dataset...")
    test_dataset = DeepFashionDatasetV4(
        root_dir=args.data_dir,
        split='test',
        transform=get_eval_transform()
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )
    
    # Get class info
    class_info = DeepFashionDatasetV4.get_class_info()
    
    # Collect predictions
    print("\nCollecting predictions...")
    outputs = collect_predictions(model, test_loader, device)
    
    # Evaluate each task
    print("\nEvaluating...")
    all_results = {}
    
    # Category
    print("  Category...")
    all_results['category'] = evaluate_category(
        outputs['category_logits'],
        outputs['category_targets']
    )
    print(f"    Top-1: {all_results['category']['top1_accuracy']:.4f}")
    print(f"    Top-3: {all_results['category']['top3_accuracy']:.4f}")
    print(f"    Top-5: {all_results['category']['top5_accuracy']:.4f}")
    
    # Style
    print("  Style...")
    all_results['style'] = evaluate_multilabel(
        outputs['style_logits'],
        outputs['style_targets'],
        class_info['style']['names'],
        'Style'
    )
    print(f"    Best threshold: {all_results['style']['best_threshold']}")
    print(f"    F1: {all_results['style']['best_f1']:.4f}")
    
    # Color
    print("  Color...")
    all_results['color'] = evaluate_multilabel(
        outputs['color_logits'],
        outputs['color_targets'],
        class_info['color']['names'],
        'Color'
    )
    print(f"    Best threshold: {all_results['color']['best_threshold']}")
    print(f"    F1: {all_results['color']['best_f1']:.4f}")
    
    # Pattern
    print("  Pattern...")
    all_results['pattern'] = evaluate_multilabel(
        outputs['pattern_logits'],
        outputs['pattern_targets'],
        class_info['pattern']['names'],
        'Pattern'
    )
    print(f"    Best threshold: {all_results['pattern']['best_threshold']}")
    print(f"    F1: {all_results['pattern']['best_f1']:.4f}")
    
    # Save results
    results_path = os.path.join(output_dir, 'evaluation_results.json')
    
    # Convert numpy types for JSON serialization
    def convert_to_serializable(obj):
        if isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, dict):
            return {k: convert_to_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert_to_serializable(v) for v in obj]
        return obj
    
    with open(results_path, 'w') as f:
        json.dump(convert_to_serializable(all_results), f, indent=2)
    print(f"\nResults saved to: {results_path}")
    
    # Generate plots
    print("\nGenerating plots...")
    
    for task in ['style', 'color', 'pattern']:
        plot_path = os.path.join(output_dir, f'{task}_metrics.png')
        plot_per_class_metrics(
            all_results[task],
            class_info[task]['names'],
            task.capitalize(),
            plot_path
        )
        print(f"  {task.capitalize()} metrics plot: {plot_path}")
    
    # Generate LaTeX table
    latex_table = generate_latex_table(all_results)
    latex_path = os.path.join(output_dir, 'results_table.tex')
    with open(latex_path, 'w') as f:
        f.write(latex_table)
    print(f"\nLaTeX table saved to: {latex_path}")
    
    # Print summary
    print("\n" + "="*60)
    print("EVALUATION SUMMARY")
    print("="*60)
    print(f"\nCategory Classification:")
    print(f"  Top-1 Accuracy: {all_results['category']['top1_accuracy']:.4f}")
    print(f"  Top-3 Accuracy: {all_results['category']['top3_accuracy']:.4f}")
    print(f"  Top-5 Accuracy: {all_results['category']['top5_accuracy']:.4f}")
    
    print(f"\nAttribute Prediction (Sample-Averaged):")
    print(f"  Style:   P={all_results['style']['sample_avg_precision']:.4f}, "
          f"R={all_results['style']['sample_avg_recall']:.4f}, "
          f"F1={all_results['style']['sample_avg_f1']:.4f}")
    print(f"  Color:   P={all_results['color']['sample_avg_precision']:.4f}, "
          f"R={all_results['color']['sample_avg_recall']:.4f}, "
          f"F1={all_results['color']['sample_avg_f1']:.4f}")
    print(f"  Pattern: P={all_results['pattern']['sample_avg_precision']:.4f}, "
          f"R={all_results['pattern']['sample_avg_recall']:.4f}, "
          f"F1={all_results['pattern']['sample_avg_f1']:.4f}")
    
    avg_f1 = (
        all_results['style']['sample_avg_f1'] +
        all_results['color']['sample_avg_f1'] +
        all_results['pattern']['sample_avg_f1']
    ) / 3
    print(f"\n  Average F1: {avg_f1:.4f}")
    print("="*60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="V4 Evaluation Script")
    
    parser.add_argument('--data_dir', type=str, required=True,
                        help='Path to DeepFashion dataset')
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to model checkpoint')
    parser.add_argument('--output_dir', type=str, default=None,
                        help='Output directory for results')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='Batch size for evaluation')
    
    args = parser.parse_args()
    main(args)
