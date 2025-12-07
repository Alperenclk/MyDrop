"""
V4 Dataset: Multi-Label Classification with Improved Mappings
- Multi-label approach for Style, Color, Pattern
- Smarter, consolidated attribute mappings
- Proper train/val/test split support
- Optimized for real-world wardrobe tagging
"""

import os
import torch
from torch.utils.data import Dataset
import pandas as pd
import numpy as np
import cv2


class DeepFashionDatasetV4(Dataset):
    """
    V4 Dataset: Multi-Label Classification
    - Uses BCEWithLogitsLoss compatible multi-hot encoding
    - Consolidated attribute mappings for practical use
    - Proper class weight computation for imbalanced data
    """
    
    # Consolidated Style Categories (8 classes - practical for wardrobe app)
    STYLE_MAP = {
        0: ['chic', 'sophisticated', 'smart', 'elegant', 'classy', 'refined'],
        1: ['casual', 'relaxed', 'everyday', 'basic', 'simple', 'minimal', 'clean'],
        2: ['sporty', 'athletic', 'workout', 'active', 'gym', 'running', 'fitness'],
        3: ['formal', 'business', 'office', 'professional', 'suit', 'classic', 'traditional'],
        4: ['party', 'evening', 'cocktail', 'club', 'sequin', 'glam', 'glamorous', 'sparkle'],
        5: ['boho', 'bohemian', 'folk', 'hippie', 'ethnic', 'peasant', 'vintage', 'retro'],
        6: ['streetwear', 'urban', 'edgy', 'grunge', 'punk', 'rock', 'distressed'],
        7: ['romantic', 'cute', 'sweet', 'lovely', 'feminine', 'girly', 'pretty']
    }
    
    # Consolidated Color Categories (10 classes - covers main color spectrum)
    COLOR_MAP = {
        0: ['black', 'noir', 'dark', 'jet'],
        1: ['white', 'ivory', 'cream', 'snow', 'off-white'],
        2: ['gray', 'grey', 'charcoal', 'silver', 'slate'],
        3: ['blue', 'navy', 'teal', 'cyan', 'denim', 'cobalt', 'azure', 'indigo'],
        4: ['red', 'maroon', 'burgundy', 'crimson', 'scarlet', 'wine'],
        5: ['pink', 'rose', 'magenta', 'fuchsia', 'coral', 'blush', 'salmon'],
        6: ['green', 'olive', 'lime', 'mint', 'emerald', 'forest', 'sage', 'khaki'],
        7: ['yellow', 'mustard', 'gold', 'golden', 'lemon', 'amber'],
        8: ['orange', 'rust', 'peach', 'tangerine', 'copper'],
        9: ['purple', 'violet', 'lavender', 'plum', 'lilac', 'mauve']
    }
    
    # Consolidated Pattern Categories (6 classes - main pattern types)
    PATTERN_MAP = {
        0: ['solid', 'plain', 'no pattern'],
        1: ['floral', 'flower', 'botanical', 'bloom', 'rose', 'daisy'],
        2: ['stripe', 'striped', 'pinstripe', 'horizontal', 'vertical'],
        3: ['plaid', 'check', 'checked', 'tartan', 'gingham', 'buffalo'],
        4: ['print', 'graphic', 'logo', 'letter', 'text', 'abstract', 'geometric'],
        5: ['dot', 'polka', 'spot', 'dotted']
    }
    
    # Class names for inference/visualization
    STYLE_NAMES = ['Chic', 'Casual', 'Sporty', 'Formal', 'Party', 'Boho', 'Streetwear', 'Romantic']
    COLOR_NAMES = ['Black', 'White', 'Gray', 'Blue', 'Red', 'Pink', 'Green', 'Yellow', 'Orange', 'Purple']
    PATTERN_NAMES = ['Solid', 'Floral', 'Stripe', 'Plaid', 'Print', 'Dot']
    
    def __init__(self, root_dir, split='train', transform=None):
        self.root_dir = root_dir
        self.split = split
        self.transform = transform
        
        self.num_styles = len(self.STYLE_MAP)
        self.num_colors = len(self.COLOR_MAP)
        self.num_patterns = len(self.PATTERN_MAP)
        
        # File paths
        self.split_file = os.path.join(root_dir, 'Eval', 'list_eval_partition.txt')
        self.attr_file = os.path.join(root_dir, 'Anno_coarse', 'list_attr_img.txt')
        self.cat_file = os.path.join(root_dir, 'Anno_coarse', 'list_category_img.txt')
        self.attr_cloth_file = os.path.join(root_dir, 'Anno_coarse', 'list_attr_cloth.txt')
        
        # Validate files exist
        for f in [self.split_file, self.attr_file, self.cat_file]:
            if not os.path.exists(f):
                raise FileNotFoundError(f"Required file not found: {f}")
        
        # Load metadata
        print(f"[V4] Loading {split} split...")
        self._load_data()
        print(f"[V4] Loaded {len(self)} samples for {split}")
        
    def _load_data(self):
        """Load and preprocess all data."""
        
        # 1. Load partition info
        partition_df = pd.read_csv(
            self.split_file, 
            sep=r'\s+', 
            skiprows=2, 
            names=['image_name', 'evaluation_status']
        )
        self.data_df = partition_df[partition_df['evaluation_status'] == self.split].copy()
        
        # 2. Load categories
        cat_df = pd.read_csv(
            self.cat_file, 
            sep=r'\s+', 
            skiprows=2, 
            names=['image_name', 'category_label']
        )
        self.data_df = self.data_df.merge(cat_df, on='image_name')
        
        # 3. Load attribute names
        self.attr_names = []
        if os.path.exists(self.attr_cloth_file):
            df_attrs = pd.read_csv(
                self.attr_cloth_file, 
                sep=r'\s{2,}', 
                skiprows=2, 
                names=['attribute_name', 'attribute_type'], 
                engine='python'
            )
            self.attr_names = df_attrs['attribute_name'].tolist()
        
        # 4. Build attribute index mappings
        self._build_attr_index_maps()
        
        # 5. Load attribute labels
        print("[V4] Loading attribute labels...")
        attr_df = pd.read_csv(self.attr_file, sep=r'\s+', skiprows=2, header=None)
        attr_df.rename(columns={0: 'image_name'}, inplace=True)
        self.data_df = self.data_df.merge(attr_df, on='image_name')
        
        # 6. Precompute multi-hot labels
        self._compute_multilabel_vectors()
        
        # 7. Store essential data and cleanup
        self.image_paths = self.data_df['image_name'].tolist()
        self.categories = self.data_df['category_label'].tolist()
        
        # Cleanup large dataframes
        del self.data_df
        
    def _build_attr_index_maps(self):
        """Map DeepFashion attribute indices to our consolidated classes."""
        self.attr_idx_to_style = {}
        self.attr_idx_to_color = {}
        self.attr_idx_to_pattern = {}
        
        if not self.attr_names:
            return
            
        for idx, name in enumerate(self.attr_names):
            name_lower = str(name).lower()
            
            # Map to Style
            for label_id, keywords in self.STYLE_MAP.items():
                if any(k in name_lower for k in keywords):
                    self.attr_idx_to_style[idx + 1] = label_id
                    break
            
            # Map to Color
            for label_id, keywords in self.COLOR_MAP.items():
                if any(k in name_lower for k in keywords):
                    self.attr_idx_to_color[idx + 1] = label_id
                    break
            
            # Map to Pattern
            for label_id, keywords in self.PATTERN_MAP.items():
                if any(k in name_lower for k in keywords):
                    self.attr_idx_to_pattern[idx + 1] = label_id
                    break
    
    def _compute_multilabel_vectors(self):
        """Compute multi-hot encoded label vectors for all samples."""
        n_samples = len(self.data_df)
        
        # Initialize multi-hot vectors
        self.style_labels = np.zeros((n_samples, self.num_styles), dtype=np.float32)
        self.color_labels = np.zeros((n_samples, self.num_colors), dtype=np.float32)
        self.pattern_labels = np.zeros((n_samples, self.num_patterns), dtype=np.float32)
        
        print("[V4] Computing multi-label vectors...")
        
        # Iterate through attribute columns
        for attr_idx in self.data_df.columns:
            if not isinstance(attr_idx, int) or attr_idx <= 0:
                continue
            
            # Get samples where this attribute is active
            active_mask = (self.data_df[attr_idx] == 1).to_numpy()
            
            # Style
            if attr_idx in self.attr_idx_to_style:
                label_id = self.attr_idx_to_style[attr_idx]
                self.style_labels[active_mask, label_id] = 1.0
            
            # Color
            if attr_idx in self.attr_idx_to_color:
                label_id = self.attr_idx_to_color[attr_idx]
                self.color_labels[active_mask, label_id] = 1.0
            
            # Pattern
            if attr_idx in self.attr_idx_to_pattern:
                label_id = self.attr_idx_to_pattern[attr_idx]
                self.pattern_labels[active_mask, label_id] = 1.0
        
        # For samples with no pattern detected, mark as "Solid" (index 0)
        no_pattern_mask = self.pattern_labels.sum(axis=1) == 0
        self.pattern_labels[no_pattern_mask, 0] = 1.0
        
        # Log statistics
        self._log_label_stats()
    
    def _log_label_stats(self):
        """Log label distribution statistics."""
        print("\n[V4] Label Distribution:")
        print("  Style:", {self.STYLE_NAMES[i]: int(self.style_labels[:, i].sum()) 
                          for i in range(self.num_styles)})
        print("  Color:", {self.COLOR_NAMES[i]: int(self.color_labels[:, i].sum()) 
                          for i in range(self.num_colors)})
        print("  Pattern:", {self.PATTERN_NAMES[i]: int(self.pattern_labels[:, i].sum()) 
                            for i in range(self.num_patterns)})
        print()
    
    def get_pos_weights(self):
        """
        Compute positive weights for BCEWithLogitsLoss to handle class imbalance.
        pos_weight = num_negatives / num_positives for each class
        """
        def compute_pos_weight(labels):
            n_samples = labels.shape[0]
            pos_counts = labels.sum(axis=0)
            neg_counts = n_samples - pos_counts
            # Avoid division by zero
            pos_counts = np.maximum(pos_counts, 1)
            weights = neg_counts / pos_counts
            # Clip extreme weights
            weights = np.clip(weights, 0.1, 10.0)
            return torch.tensor(weights, dtype=torch.float32)
        
        style_w = compute_pos_weight(self.style_labels)
        color_w = compute_pos_weight(self.color_labels)
        pattern_w = compute_pos_weight(self.pattern_labels)
        
        return style_w, color_w, pattern_w
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        # Load image
        img_name = self.image_paths[idx]
        if img_name.startswith('img/'):
            img_name = img_name[4:]
        
        img_path = os.path.join(self.root_dir, 'Img', img_name)
        
        try:
            image = cv2.imread(img_path)
            if image is None:
                raise ValueError(f"Failed to load image: {img_path}")
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        except Exception:
            # Fallback to blank image
            image = np.zeros((224, 224, 3), dtype=np.uint8)
        
        # Apply transforms
        if self.transform:
            augmented = self.transform(image=image)
            image = augmented['image']
        
        return {
            'image': image,
            'category': torch.tensor(int(self.categories[idx]) - 1, dtype=torch.long),
            'style': torch.tensor(self.style_labels[idx], dtype=torch.float32),
            'color': torch.tensor(self.color_labels[idx], dtype=torch.float32),
            'pattern': torch.tensor(self.pattern_labels[idx], dtype=torch.float32)
        }
    
    @classmethod
    def get_class_info(cls):
        """Return class names and counts for external use."""
        return {
            'style': {'names': cls.STYLE_NAMES, 'count': len(cls.STYLE_NAMES)},
            'color': {'names': cls.COLOR_NAMES, 'count': len(cls.COLOR_NAMES)},
            'pattern': {'names': cls.PATTERN_NAMES, 'count': len(cls.PATTERN_NAMES)}
        }
