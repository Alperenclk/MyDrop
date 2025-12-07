import os
import torch
from torch.utils.data import Dataset
import pandas as pd
import numpy as np
import cv2

class DeepFashionDatasetV1(Dataset):
    """
    V1 Dataset: Improved Single-Label Classification
    - Separates Color vs Pattern
    - Maintains Style
    - Uses Class Weighting
    """
    def __init__(self, root_dir, split='train', transform=None):
        self.root_dir = root_dir
        self.split = split
        self.transform = transform

        # --- File Paths ---
        self.split_file = os.path.join(root_dir, 'Eval', 'list_eval_partition.txt')
        self.attr_file = os.path.join(root_dir, 'Anno_coarse', 'list_attr_img.txt')
        self.cat_file = os.path.join(root_dir, 'Anno_coarse', 'list_category_img.txt')
        self.attr_cloth_file = os.path.join(root_dir, 'Anno_coarse', 'list_attr_cloth.txt')

        # --- Load Metadata ---
        if not os.path.exists(self.split_file):
            raise FileNotFoundError(f"Split file not found: {self.split_file}")
            
        # 1. Partition
        self.partition_df = pd.read_csv(self.split_file, sep=r'\s+', skiprows=2, names=['image_name', 'evaluation_status'])
        self.data_df = self.partition_df[self.partition_df['evaluation_status'] == split].copy()
        
        # 2. Categories
        self.cat_df = pd.read_csv(self.cat_file, sep=r'\s+', skiprows=2, names=['image_name', 'category_label'])
        self.data_df = self.data_df.merge(self.cat_df, on='image_name')

        # 3. Attributes (Names)
        self.attr_names = []
        if os.path.exists(self.attr_cloth_file):
             df_attrs = pd.read_csv(self.attr_cloth_file, sep=r'\s{2,}', skiprows=2, names=['attribute_name', 'attribute_type'], engine='python')
             self.attr_names = df_attrs['attribute_name'].tolist()

        # --- Define Mappings (Refined) ---
        
        # Style (10 classes + Other)
        self.style_map = {
            0: ['chic', 'sophisticated', 'smart', 'elegant'],
            1: ['boho', 'folk', 'peasant', 'ethnic', 'hippie'],
            2: ['sporty', 'athletic', 'workout', 'active', 'gym', 'running'],
            3: ['classic', 'traditional', 'timeless', 'preppy'],
            4: ['retro', 'vintage', '70s', '80s', '90s'],
            5: ['party', 'evening', 'cocktail', 'club', 'sequin', 'glam'],
            6: ['grunge', 'distressed', 'rock', 'punk', 'edgy'],
            7: ['basic', 'simple', 'minimal', 'clean'],
            8: ['cute', 'sweet', 'lovely', 'doll'],
            9: ['office', 'business', 'formal', 'suit'] 
        }

        # Color (12 classes + Other) - REMOVED Patterns from here
        self.color_map = {
            0: ['black', 'noir', 'dark'],
            1: ['white', 'ivory', 'cream', 'snow'],
            2: ['blue', 'navy', 'teal', 'cyan', 'denim'],
            3: ['red', 'maroon', 'burgundy', 'crimson'],
            4: ['pink', 'rose', 'magenta', 'fuchsia', 'coral'],
            5: ['green', 'olive', 'lime', 'mint', 'emerald'],
            6: ['yellow', 'mustard', 'gold'],
            7: ['orange', 'rust', 'peach'],
            8: ['purple', 'violet', 'lavender', 'plum'],
            9: ['brown', 'tan', 'beige', 'khaki', 'camel', 'nude'],
            10: ['grey', 'gray', 'charcoal', 'silver'],
            11: ['multicolor', 'colorful', 'rainbow', 'mixed']
        }

        # Pattern (6 classes + Other) - NEW HEAD
        self.pattern_map = {
             0: ['solid', 'plain', 'no pattern'], # Implicitly 'Other' usually, but valid to check
             1: ['floral', 'flower', 'botanical', 'bloom'],
             2: ['stripe', 'striped', 'pinstripe'],
             3: ['animal', 'leopard', 'zebra', 'snake', 'tiger'],
             4: ['graphic', 'print', 'logo', 'letter'],
             5: ['check', 'plaid', 'tartan', 'gingham'],
             6: ['dot', 'polka', 'spot']
        }

        # --- Pre-compute Attribute Indices ---
        self.attr_idx_to_style = {}
        self.attr_idx_to_color = {}
        self.attr_idx_to_pattern = {}

        if self.attr_names:
            for idx, name in enumerate(self.attr_names):
                name_lower = str(name).lower()
                
                # Style
                for label_id, keywords in self.style_map.items():
                    if any(k in name_lower for k in keywords):
                        self.attr_idx_to_style[idx + 1] = label_id
                        break
                
                # Color
                for label_id, keywords in self.color_map.items():
                    if any(k in name_lower for k in keywords):
                        self.attr_idx_to_color[idx + 1] = label_id
                        break
                        
                # Pattern
                for label_id, keywords in self.pattern_map.items():
                    if any(k in name_lower for k in keywords):
                        self.attr_idx_to_pattern[idx + 1] = label_id
                        break

        # --- Load Attribute Labels to Dataframe ---
        if os.path.exists(self.attr_file):
            print("Loading attribute labels (this may take a moment)...")
            self.attr_df = pd.read_csv(self.attr_file, sep=r'\s+', skiprows=2, header=None)
            self.attr_df.rename(columns={0: 'image_name'}, inplace=True)
            self.data_df = self.data_df.merge(self.attr_df, on='image_name')

        self.image_paths = self.data_df['image_name'].tolist()
        self.categories = self.data_df['category_label'].tolist()

        # --- Map Labels to Images ---
        # Initialize with 'Other'
        # Style: 10 is Other
        # Color: 12 is Other
        # Pattern: 7 is Other (since we have 0-6 defined, 7 is the 8th class)
        self.style_labels = np.full(len(self.data_df), 10, dtype=np.int64)
        self.color_labels = np.full(len(self.data_df), 12, dtype=np.int64)
        self.pattern_labels = np.full(len(self.data_df), 7, dtype=np.int64)

        print("Mapping attributes to labels...")
        for attr_idx in self.data_df.columns:
            if isinstance(attr_idx, int) and attr_idx > 0: # Attribute columns are ints
                # Style
                if attr_idx in self.attr_idx_to_style:
                    mask = (self.data_df[attr_idx] == 1).to_numpy()
                    self.style_labels[mask] = self.attr_idx_to_style[attr_idx]
                
                # Color
                if attr_idx in self.attr_idx_to_color:
                    mask = (self.data_df[attr_idx] == 1).to_numpy()
                    self.color_labels[mask] = self.attr_idx_to_color[attr_idx]

                # Pattern
                if attr_idx in self.attr_idx_to_pattern:
                    mask = (self.data_df[attr_idx] == 1).to_numpy()
                    self.pattern_labels[mask] = self.attr_idx_to_pattern[attr_idx]
        
        # Cleanup
        if hasattr(self, 'data_df'): del self.data_df
        if hasattr(self, 'partition_df'): del self.partition_df
        if hasattr(self, 'attr_df'): del self.attr_df
        
    def get_class_weights(self):
        """Computes inverse weights for Style, Color, and Pattern."""
        def compute_weights(labels, num_classes):
             counts = np.bincount(labels, minlength=num_classes)
             counts = np.maximum(counts, 1) # Avoid zero division
             total = np.sum(counts)
             weights = total / (len(counts) * counts)
             return torch.tensor(weights, dtype=torch.float32)

        s_w = compute_weights(self.style_labels, 11) # 10 + 1
        c_w = compute_weights(self.color_labels, 13) # 12 + 1
        p_w = compute_weights(self.pattern_labels, 8) # 7 + 1
        return s_w, c_w, p_w

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_name = self.image_paths[idx]
        if img_name.startswith('img/'): img_name = img_name[4:]
        
        img_path = os.path.join(self.root_dir, 'Img', img_name)
        
        try:
            image = cv2.imread(img_path)
            if image is None: raise ValueError
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        except:
             image = np.zeros((224, 224, 3), dtype=np.uint8)

        if self.transform:
            augmented = self.transform(image=image)
            image = augmented['image']

        return {
            'image': image,
            'category': torch.tensor(int(self.categories[idx]) - 1, dtype=torch.long),
            'style': torch.tensor(self.style_labels[idx], dtype=torch.long),
            'color': torch.tensor(self.color_labels[idx], dtype=torch.long),
            'pattern': torch.tensor(self.pattern_labels[idx], dtype=torch.long)
        }
