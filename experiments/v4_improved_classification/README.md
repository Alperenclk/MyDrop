# V4 Improved Classification

Multi-Task Multi-Label Fashion Attribute Classification with state-of-the-art techniques.

## Improvements over V1

| Feature | V1 | V4 |
|---------|----|----|
| **Classification Type** | Single-label | Multi-label |
| **Loss Function** | CrossEntropyLoss | BCEWithLogitsLoss + Label Smoothing |
| **Class Imbalance** | Inverse frequency weights | pos_weight for BCEWithLogitsLoss |
| **Attention** | None | CBAM (Channel Attention) |
| **Classification Heads** | Simple (2 layers) | Deep (3 layers + BatchNorm) |
| **Loss Weighting** | Equal weights | Uncertainty-based learnable weights |
| **Data Augmentation** | Basic (flip, normalize) | Advanced (color jitter, noise, dropout) |
| **Validation** | None | Full validation loop with metrics |
| **Metrics** | None | Precision, Recall, F1, Top-K Accuracy |
| **Training Features** | Basic | AMP, gradient clipping, early stopping |

## File Structure

```
v4_improved_classification/
├── dataset_v4.py       # Multi-label dataset with smart mappings
├── classifier_v4.py    # Model with CBAM attention and deep heads
├── train_v4.py         # Training script with validation and metrics
├── inference_v4.py     # Inference for single image or directory
├── evaluate_v4.py      # Comprehensive evaluation and reporting
└── README.md           # This file
```

## Class Definitions

### Style (8 classes)
- Chic, Casual, Sporty, Formal, Party, Boho, Streetwear, Romantic

### Color (10 classes)
- Black, White, Gray, Blue, Red, Pink, Green, Yellow, Orange, Purple

### Pattern (6 classes)
- Solid, Floral, Stripe, Plaid, Print, Dot

## Usage

### Training

```bash
python train_v4.py \
    --data_dir "C:/path/to/deepfashion" \
    --epochs 30 \
    --batch_size 32 \
    --lr 1e-4 \
    --hidden_dim 512 \
    --dropout 0.3 \
    --label_smoothing 0.1 \
    --uncertainty_weighting
```

### Inference

```bash
# Single image
python inference_v4.py \
    --input "path/to/image.jpg" \
    --checkpoint "runs/v4_xxx/checkpoints/best.pth" \
    --visualize

# Directory of images
python inference_v4.py \
    --input "path/to/images/" \
    --checkpoint "runs/v4_xxx/checkpoints/best.pth" \
    --output "predictions.json"
```

### Evaluation

```bash
python evaluate_v4.py \
    --data_dir "C:/path/to/deepfashion" \
    --checkpoint "runs/v4_xxx/checkpoints/best.pth" \
    --output_dir "evaluation_results/"
```

## Key Techniques

### 1. Multi-Label Classification
Unlike V1 which forces a single label per task, V4 allows multiple labels. A garment can be both "Casual" and "Sporty", or have both "Blue" and "White" colors.

### 2. CBAM Attention
Channel Attention mechanism helps the model focus on the most relevant features for each task.

### 3. Uncertainty Weighting
Instead of manually tuning loss weights for each task, we use learnable weights based on task uncertainty (Kendall et al., 2018).

### 4. Label Smoothing
Prevents overconfidence and helps with noisy labels in the DeepFashion dataset.

### 5. Advanced Augmentation
- ColorJitter for color invariance
- GaussNoise for robustness
- CoarseDropout (CutOut) for regularization
- ShiftScaleRotate for geometric invariance

## Expected Results

Based on literature and our improvements, expected performance:

| Metric | V1 (Baseline) | V4 (Expected) |
|--------|---------------|---------------|
| Category Top-1 | ~50% | ~60% |
| Category Top-3 | ~70% | ~80% |
| Style F1 | ~40% | ~55% |
| Color F1 | ~45% | ~60% |
| Pattern F1 | ~50% | ~65% |

## TensorBoard

Training logs are saved to `runs/v4_xxx/`. View with:

```bash
tensorboard --logdir runs/
```

## Requirements

```
torch>=2.0.0
torchvision>=0.15.0
albumentations>=1.3.0
opencv-python>=4.8.0
pandas>=2.0.0
numpy>=1.24.0
scikit-learn>=1.3.0
matplotlib>=3.7.0
seaborn>=0.12.0
tqdm>=4.65.0
tensorboard>=2.13.0
```

## Citation

If you use this code for academic purposes, please cite:

```bibtex
@misc{mydrop2024v4,
  author = {Your Name},
  title = {Multi-Task Multi-Label Fashion Attribute Classification},
  year = {2024},
  publisher = {GitHub},
  institution = {Your University}
}
```

## References

1. Liu et al., "DeepFashion: Powering Robust Clothes Recognition and Retrieval with Rich Annotations" (CVPR 2016)
2. Kendall et al., "Multi-Task Learning Using Uncertainty to Weigh Losses for Scene Geometry and Semantics" (CVPR 2018)
3. Woo et al., "CBAM: Convolutional Block Attention Module" (ECCV 2018)
