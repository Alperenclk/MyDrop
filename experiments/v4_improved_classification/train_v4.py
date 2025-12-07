"""
V4 Training Script: Multi-Task Multi-Label Classification
- Proper train/validation loop
- Comprehensive metrics (Precision, Recall, F1, Top-K Accuracy)
- TensorBoard logging
- Early stopping
- Model checkpointing
- Gradient clipping
- Mixed precision training (AMP)
"""

import os
import sys
import argparse
import time
from datetime import datetime

import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.amp import GradScaler, autocast
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import numpy as np

import albumentations as A
from albumentations.pytorch import ToTensorV2

# Local imports
from dataset_v4 import DeepFashionDatasetV4
from classifier_v4 import MultiTaskClassifierV4, MultiTaskLoss

# Add parent directory for potential shared utilities
sys.path.append(os.path.join(os.getcwd(), '..', '..'))


class MetricTracker:
    """Track and compute metrics for multi-label and single-label tasks."""
    
    def __init__(self, num_categories, num_styles, num_colors, num_patterns, device):
        self.device = device
        self.num_categories = num_categories
        self.num_styles = num_styles
        self.num_colors = num_colors
        self.num_patterns = num_patterns
        self.reset()
    
    def reset(self):
        """Reset all accumulated values."""
        # Category (single-label)
        self.cat_correct = 0
        self.cat_correct_top3 = 0
        self.cat_correct_top5 = 0
        self.cat_total = 0
        
        # Multi-label metrics (TP, FP, FN for each class)
        self.style_tp = np.zeros(self.num_styles)
        self.style_fp = np.zeros(self.num_styles)
        self.style_fn = np.zeros(self.num_styles)
        
        self.color_tp = np.zeros(self.num_colors)
        self.color_fp = np.zeros(self.num_colors)
        self.color_fn = np.zeros(self.num_colors)
        
        self.pattern_tp = np.zeros(self.num_patterns)
        self.pattern_fp = np.zeros(self.num_patterns)
        self.pattern_fn = np.zeros(self.num_patterns)
    
    def update(self, outputs, targets):
        """Update metrics with a batch of predictions and targets."""
        
        # Category metrics (Top-1, Top-3, Top-5)
        cat_preds = outputs['category'].detach()
        cat_targets = targets['category'].detach()
        
        # Top-1
        _, predicted = cat_preds.max(1)
        self.cat_correct += (predicted == cat_targets).sum().item()
        
        # Top-3
        _, top3_pred = cat_preds.topk(3, dim=1)
        for i in range(cat_targets.size(0)):
            if cat_targets[i] in top3_pred[i]:
                self.cat_correct_top3 += 1
        
        # Top-5
        _, top5_pred = cat_preds.topk(5, dim=1)
        for i in range(cat_targets.size(0)):
            if cat_targets[i] in top5_pred[i]:
                self.cat_correct_top5 += 1
        
        self.cat_total += cat_targets.size(0)
        
        # Multi-label metrics (using threshold 0.5 on sigmoid)
        self._update_multilabel(outputs['style'], targets['style'], 
                                 self.style_tp, self.style_fp, self.style_fn)
        self._update_multilabel(outputs['color'], targets['color'],
                                 self.color_tp, self.color_fp, self.color_fn)
        self._update_multilabel(outputs['pattern'], targets['pattern'],
                                 self.pattern_tp, self.pattern_fp, self.pattern_fn)
    
    def _update_multilabel(self, logits, targets, tp, fp, fn, threshold=0.5):
        """Update TP, FP, FN for multi-label predictions."""
        probs = torch.sigmoid(logits).detach().cpu().numpy()
        targets_np = targets.detach().cpu().numpy()
        
        preds = (probs >= threshold).astype(np.float32)
        
        for c in range(preds.shape[1]):
            tp[c] += ((preds[:, c] == 1) & (targets_np[:, c] == 1)).sum()
            fp[c] += ((preds[:, c] == 1) & (targets_np[:, c] == 0)).sum()
            fn[c] += ((preds[:, c] == 0) & (targets_np[:, c] == 1)).sum()
    
    def compute(self):
        """Compute final metrics."""
        metrics = {}
        
        # Category metrics
        metrics['category_top1'] = self.cat_correct / max(self.cat_total, 1)
        metrics['category_top3'] = self.cat_correct_top3 / max(self.cat_total, 1)
        metrics['category_top5'] = self.cat_correct_top5 / max(self.cat_total, 1)
        
        # Multi-label metrics (macro-averaged)
        def compute_prf(tp, fp, fn):
            precision = tp / np.maximum(tp + fp, 1)
            recall = tp / np.maximum(tp + fn, 1)
            f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-8)
            return {
                'precision': np.mean(precision),
                'recall': np.mean(recall),
                'f1': np.mean(f1)
            }
        
        metrics['style'] = compute_prf(self.style_tp, self.style_fp, self.style_fn)
        metrics['color'] = compute_prf(self.color_tp, self.color_fp, self.color_fn)
        metrics['pattern'] = compute_prf(self.pattern_tp, self.pattern_fp, self.pattern_fn)
        
        return metrics


def get_transforms(split='train'):
    """Get data augmentation transforms."""
    if split == 'train':
        return A.Compose([
            A.Resize(256, 256),
            A.RandomCrop(224, 224),
            A.HorizontalFlip(p=0.5),
            A.ColorJitter(
                brightness=0.2, 
                contrast=0.2, 
                saturation=0.2, 
                hue=0.1, 
                p=0.5
            ),
            A.OneOf([
                A.GaussNoise(std_range=(0.1, 0.2)),
                A.GaussianBlur(blur_limit=(3, 5)),
                A.MotionBlur(blur_limit=(3, 5)),
            ], p=0.2),
            A.OneOf([
                A.OpticalDistortion(distort_limit=0.05),
                A.GridDistortion(distort_limit=0.05),
            ], p=0.1),
            A.Affine(
                translate_percent=0.1, 
                scale=(0.9, 1.1), 
                rotate=(-15, 15), 
                p=0.3
            ),
            A.CoarseDropout(
                num_holes_range=(1, 8), 
                hole_height_range=(8, 16), 
                hole_width_range=(8, 16), 
                p=0.2
            ),
            A.Normalize(
                mean=(0.485, 0.456, 0.406), 
                std=(0.229, 0.224, 0.225)
            ),
            ToTensorV2(),
        ])
    else:  # val/test
        return A.Compose([
            A.Resize(256, 256),
            A.CenterCrop(224, 224),
            A.Normalize(
                mean=(0.485, 0.456, 0.406),
                std=(0.229, 0.224, 0.225)
            ),
            ToTensorV2(),
        ])


def train_epoch(model, loader, criterion, optimizer, scaler, device, epoch):
    """Train for one epoch."""
    model.train()
    running_loss = 0.0
    loss_components = {'category': 0.0, 'style': 0.0, 'color': 0.0, 'pattern': 0.0}
    
    loop = tqdm(loader, desc=f"Train Epoch {epoch}")
    
    for batch in loop:
        images = batch['image'].to(device)
        targets = {
            'category': batch['category'].to(device),
            'style': batch['style'].to(device),
            'color': batch['color'].to(device),
            'pattern': batch['pattern'].to(device)
        }
        
        optimizer.zero_grad()
        
        # Mixed precision forward pass
        with autocast('cuda'):
            outputs = model(images)
            loss, loss_dict = criterion(outputs, targets)
        
        # Backward pass with gradient scaling
        scaler.scale(loss).backward()
        
        # Gradient clipping
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        scaler.step(optimizer)
        scaler.update()
        
        running_loss += loss.item()
        for k, v in loss_dict.items():
            if k != 'weights':
                loss_components[k] += v
        
        loop.set_postfix(loss=loss.item())
    
    n_batches = len(loader)
    return {
        'total': running_loss / n_batches,
        **{k: v / n_batches for k, v in loss_components.items()}
    }


def validate(model, loader, criterion, metric_tracker, device):
    """Validate the model."""
    model.eval()
    running_loss = 0.0
    metric_tracker.reset()
    
    with torch.no_grad():
        for batch in tqdm(loader, desc="Validation"):
            images = batch['image'].to(device)
            targets = {
                'category': batch['category'].to(device),
                'style': batch['style'].to(device),
                'color': batch['color'].to(device),
                'pattern': batch['pattern'].to(device)
            }
            
            with autocast('cuda'):
                outputs = model(images)
                loss, _ = criterion(outputs, targets)
            
            running_loss += loss.item()
            metric_tracker.update(outputs, targets)
    
    metrics = metric_tracker.compute()
    metrics['loss'] = running_loss / len(loader)
    
    return metrics


def main(args):
    # Device setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    if device.type == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    
    # Create output directories
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join('runs', f'v4_{timestamp}')
    os.makedirs(run_dir, exist_ok=True)
    os.makedirs(os.path.join(run_dir, 'checkpoints'), exist_ok=True)
    
    # TensorBoard
    writer = SummaryWriter(log_dir=run_dir)
    
    # Datasets
    print("\n" + "="*60)
    print("Loading datasets...")
    print("="*60)
    
    train_dataset = DeepFashionDatasetV4(
        root_dir=args.data_dir, 
        split='train', 
        transform=get_transforms('train')
    )
    val_dataset = DeepFashionDatasetV4(
        root_dir=args.data_dir, 
        split='val', 
        transform=get_transforms('val')
    )
    
    # Get class weights
    style_pw, color_pw, pattern_pw = train_dataset.get_pos_weights()
    style_pw = style_pw.to(device)
    color_pw = color_pw.to(device)
    pattern_pw = pattern_pw.to(device)
    
    print(f"\nClass pos_weights:")
    print(f"  Style: {style_pw.cpu().numpy().round(2)}")
    print(f"  Color: {color_pw.cpu().numpy().round(2)}")
    print(f"  Pattern: {pattern_pw.cpu().numpy().round(2)}")
    
    # DataLoaders
    train_loader = DataLoader(
        train_dataset, 
        batch_size=args.batch_size, 
        shuffle=True, 
        num_workers=args.num_workers, 
        pin_memory=True,
        drop_last=True
    )
    val_loader = DataLoader(
        val_dataset, 
        batch_size=args.batch_size, 
        shuffle=False, 
        num_workers=args.num_workers, 
        pin_memory=True
    )
    
    # Model
    print("\n" + "="*60)
    print("Building model...")
    print("="*60)
    
    model = MultiTaskClassifierV4(
        num_categories=50,
        num_styles=train_dataset.num_styles,
        num_colors=train_dataset.num_colors,
        num_patterns=train_dataset.num_patterns,
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
        freeze_backbone_stages=args.freeze_stages
    ).to(device)
    
    print(f"Total parameters: {model.get_total_params():,}")
    print(f"Trainable parameters: {model.get_trainable_params():,}")
    
    # Loss function
    criterion = MultiTaskLoss(
        num_categories=50,
        style_pos_weight=style_pw,
        color_pos_weight=color_pw,
        pattern_pos_weight=pattern_pw,
        label_smoothing=args.label_smoothing,
        use_uncertainty_weighting=args.uncertainty_weighting
    ).to(device)
    
    # Optimizer
    optimizer = optim.AdamW(
        list(model.parameters()) + list(criterion.parameters()),
        lr=args.lr,
        weight_decay=args.weight_decay
    )
    
    # Scheduler
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, 
        T_0=args.epochs // 3, 
        T_mult=2,
        eta_min=1e-6
    )
    
    # Mixed precision scaler
    scaler = GradScaler('cuda')
    
    # Metric tracker
    metric_tracker = MetricTracker(
        num_categories=50,
        num_styles=train_dataset.num_styles,
        num_colors=train_dataset.num_colors,
        num_patterns=train_dataset.num_patterns,
        device=device
    )
    
    # Training loop
    print("\n" + "="*60)
    print("Starting training...")
    print("="*60)
    
    best_val_f1 = 0.0
    patience_counter = 0
    
    for epoch in range(1, args.epochs + 1):
        start_time = time.time()
        
        # Train
        train_losses = train_epoch(
            model, train_loader, criterion, optimizer, scaler, device, epoch
        )
        
        # Validate
        val_metrics = validate(model, val_loader, criterion, metric_tracker, device)
        
        # Update scheduler
        scheduler.step()
        
        # Compute average F1 across attribute tasks
        avg_val_f1 = (
            val_metrics['style']['f1'] + 
            val_metrics['color']['f1'] + 
            val_metrics['pattern']['f1']
        ) / 3
        
        # Log to TensorBoard
        writer.add_scalar('Loss/train', train_losses['total'], epoch)
        writer.add_scalar('Loss/val', val_metrics['loss'], epoch)
        writer.add_scalar('Accuracy/category_top1', val_metrics['category_top1'], epoch)
        writer.add_scalar('Accuracy/category_top3', val_metrics['category_top3'], epoch)
        writer.add_scalar('F1/style', val_metrics['style']['f1'], epoch)
        writer.add_scalar('F1/color', val_metrics['color']['f1'], epoch)
        writer.add_scalar('F1/pattern', val_metrics['pattern']['f1'], epoch)
        writer.add_scalar('F1/average', avg_val_f1, epoch)
        writer.add_scalar('LR', optimizer.param_groups[0]['lr'], epoch)
        
        # Print epoch summary
        epoch_time = time.time() - start_time
        print(f"\nEpoch {epoch}/{args.epochs} ({epoch_time:.1f}s)")
        print(f"  Train Loss: {train_losses['total']:.4f}")
        print(f"  Val Loss:   {val_metrics['loss']:.4f}")
        print(f"  Category:   Top1={val_metrics['category_top1']:.4f}, Top3={val_metrics['category_top3']:.4f}")
        print(f"  Style:      P={val_metrics['style']['precision']:.4f}, R={val_metrics['style']['recall']:.4f}, F1={val_metrics['style']['f1']:.4f}")
        print(f"  Color:      P={val_metrics['color']['precision']:.4f}, R={val_metrics['color']['recall']:.4f}, F1={val_metrics['color']['f1']:.4f}")
        print(f"  Pattern:    P={val_metrics['pattern']['precision']:.4f}, R={val_metrics['pattern']['recall']:.4f}, F1={val_metrics['pattern']['f1']:.4f}")
        print(f"  Avg F1:     {avg_val_f1:.4f}")
        
        # Save checkpoint
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'criterion_state_dict': criterion.state_dict(),
            'val_metrics': val_metrics,
            'args': vars(args)
        }
        
        # Save latest
        torch.save(checkpoint, os.path.join(run_dir, 'checkpoints', 'latest.pth'))
        
        # Save best (based on average F1)
        if avg_val_f1 > best_val_f1:
            best_val_f1 = avg_val_f1
            torch.save(checkpoint, os.path.join(run_dir, 'checkpoints', 'best.pth'))
            print(f"  ★ New best model saved! (F1={avg_val_f1:.4f})")
            patience_counter = 0
        else:
            patience_counter += 1
        
        # Early stopping
        if patience_counter >= args.patience:
            print(f"\nEarly stopping triggered after {epoch} epochs")
            break
    
    writer.close()
    print(f"\n{'='*60}")
    print(f"Training complete! Best validation F1: {best_val_f1:.4f}")
    print(f"Run directory: {run_dir}")
    print(f"{'='*60}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="V4 Training Script")
    
    # Data
    parser.add_argument('--data_dir', type=str, required=True, help='Path to DeepFashion dataset')
    
    # Training
    parser.add_argument('--epochs', type=int, default=30, help='Number of epochs')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size')
    parser.add_argument('--lr', type=float, default=1e-4, help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-4, help='Weight decay')
    parser.add_argument('--num_workers', type=int, default=4, help='DataLoader workers')
    parser.add_argument('--patience', type=int, default=10, help='Early stopping patience')
    
    # Model
    parser.add_argument('--hidden_dim', type=int, default=512, help='Hidden dimension in heads')
    parser.add_argument('--dropout', type=float, default=0.3, help='Dropout rate')
    parser.add_argument('--freeze_stages', type=int, default=0, help='Freeze first N backbone stages')
    
    # Loss
    parser.add_argument('--label_smoothing', type=float, default=0.1, help='Label smoothing factor')
    parser.add_argument('--uncertainty_weighting', action='store_true', help='Use uncertainty-based loss weighting')
    
    args = parser.parse_args()
    main(args)
