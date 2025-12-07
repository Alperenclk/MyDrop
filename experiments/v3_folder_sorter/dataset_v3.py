import os
import torch
from torch.utils.data import Dataset
import pandas as pd
import numpy as np
import cv2

class FolderSorterDataset(Dataset):
    """
    V3 Dataset: Optimized for File Sorting/Routing.
    - Simplified Categories (Upper/Lower/Full/Outer)
    - Balanced Color Palette
    - Broad Style Categories
    """
    def __init__(self, root_dir, split='train', transform=None):
        self.root_dir = root_dir
        self.split = split
        self.transform = transform

        # --- MAPPINGS (The Brain of the Helper) ---
        
        # 1. Broad Category Mapping
        # DeepFashion has 50 categories. We map them to efficient Folder Names.
        # This mapping needs to be derived from the list_category_img.txt ID structure
        # or we accept the 50 labels and just group them?
        # Let's group them into Super-Categories for sorting.
        # 0: Upper Body (T-shirt, Blouse, Shirt, Top...)
        # 1: Lower Body (Jeans, Skirt, Shorts, Pants...)
        # 2: Full Body (Dress, Jumpsuit, Romper...)
        # 3: Outerwear (Jacket, Coat, Blazer, Cardigan...)
        # 4: Accessories/Other (if any)
        
        # We need the class names to map.
        self.cat_file = os.path.join(root_dir, 'Anno_coarse', 'list_category_cloth.txt')
        self.cat_img_file = os.path.join(root_dir, 'Anno_coarse', 'list_category_img.txt')
        
        self.super_cat_map = {
            'upper': ['tee', 'tank', 'blouse', 'top', 'shirt', 'sweater', 'hoodie', 'jersey', 'cardigan', 'vest'],
            'lower': ['jeans', 'shorts', 'skirt', 'sweatpants', 'joggers', 'pants', 'leggings', 'trousers', 'cutoffs', 'gauchos', 'jodhpurs', 'capris'],
            'full': ['dress', 'jumpsuit', 'romper', 'onesie', 'kaftan', 'kimono', 'robe'],
            'outer': ['jacket', 'coat', 'blazer', 'parka', 'poncho', 'cape', 'cloak']
        }
        
        # 2. Balanced Color Map (10 Classes + Other)
        self.color_map = {
            0: ['black', 'dark', 'charcoal', 'noir'],
            1: ['white', 'ivory', 'cream', 'snow'],
            2: ['blue', 'navy', 'denim', 'teal', 'cyan'],
            3: ['red', 'maroon', 'burgundy', 'wine'],
            4: ['pink', 'rose', 'coral', 'fuchsia'],
            5: ['green', 'olive', 'khaki', 'mint'],
            6: ['yellow', 'gold', 'mustard'],
            7: ['beige', 'brown', 'tan', 'camel', 'nude', 'sand'],
            8: ['grey', 'silver', 'heather'],
            9: ['multi', 'colorful', 'print', 'pattern', 'floral', 'stripe'] # Grouping patterns into Multi for sorting
        }

        # 3. Simple Style Map (Folder Friendly)
        self.style_map = {
            0: ['casual', 'basic', 'simple', 'daily', 'street', 'grunge', 'sporty'],
            1: ['formal', 'office', 'chic', 'elegant', 'business', 'smart'],
            2: ['party', 'evening', 'glam', 'sexy', 'sparkle'],
            3: ['vintage', 'retro', 'boho', 'artistic']
        }

        # --- LOAD DATA ---
        
        # 1. Load Category Names
        self.cat_names = []
        if os.path.exists(self.cat_file):
            # Skip 2 rows
             df_cats = pd.read_csv(self.cat_file, sep=r'\s{2,}', skiprows=2, names=['category_name', 'category_type'], engine='python')
             self.cat_names = df_cats['category_name'].tolist()

        # 2. Load Split
        self.split_file = os.path.join(root_dir, 'Eval', 'list_eval_partition.txt')
        partition_df = pd.read_csv(self.split_file, sep=r'\s+', skiprows=2, names=['image_name', 'evaluation_status'])
        self.data_df = partition_df[partition_df['evaluation_status'] == split].copy()
        
        # 3. Load Image Categories
        cat_img_df = pd.read_csv(self.cat_img_file, sep=r'\s+', skiprows=2, names=['image_name', 'category_label'])
        self.data_df = self.data_df.merge(cat_img_df, on='image_name')

        # 4. Load Attributes for Color/Style
        self.attr_cloth_file = os.path.join(root_dir, 'Anno_coarse', 'list_attr_cloth.txt')
        self.attr_file = os.path.join(root_dir, 'Anno_coarse', 'list_attr_img.txt')
        
        self.attr_names = []
        if os.path.exists(self.attr_cloth_file):
             df_attrs = pd.read_csv(self.attr_cloth_file, sep=r'\s{2,}', skiprows=2, names=['attribute_name', 'attribute_type'], engine='python')
             self.attr_names = df_attrs['attribute_name'].tolist()

        # Build Inverted Maps
        self._build_inverted_maps()

        # Load Attributes
        print("Loading Attribute Data...")
        attr_df = pd.read_csv(self.attr_file, sep=r'\s+', skiprows=2, header=None)
        attr_df.rename(columns={0: 'image_name'}, inplace=True)
        self.data_df = self.data_df.merge(attr_df, on='image_name')

        self.image_paths = self.data_df['image_name'].tolist()
        
        # --- PRE-COMPUTE LABELS ---
        print("Pre-computing Labels for Sorting...")
        self.super_cat_labels = np.full(len(self.data_df), 4, dtype=np.int64) # Default 4 (Other)
        self.color_labels = np.full(len(self.data_df), 10, dtype=np.int64) # Default 10 (Other)
        self.style_labels = np.full(len(self.data_df), 4, dtype=np.int64) # Default 4 (Other)

        # 1. Super Category
        # self.data_df['category_label'] is 1-indexed ID.
        # self.cat_names is 0-indexed list of names.
        # ID 1 corresponds to self.cat_names[0]
        cat_labels = self.data_df['category_label'].values
        for idx, cat_id in enumerate(cat_labels):
            cat_name = self.cat_names[cat_id - 1].lower()
            
            found = False
            for super_idx, (key, keywords) in enumerate(self.super_cat_map.items()):
                # super_idx 0=upper, 1=lower, etc.
                if any(k in cat_name for k in keywords):
                    self.super_cat_labels[idx] = super_idx
                    found = True
                    break
            if not found:
                self.super_cat_labels[idx] = 4 # Other

        # 2. Color & Style
        # Iterate over attribute columns
        # Filter only columns that are in our map to save time
        relevant_color_cols = []
        relevant_style_cols = []
        
        for attr_idx, label_id in self.attr_idx_to_color.items():
            if attr_idx in self.data_df.columns:
                 mask = (self.data_df[attr_idx] == 1).to_numpy()
                 self.color_labels[mask] = label_id
                 
        for attr_idx, label_id in self.attr_idx_to_style.items():
            if attr_idx in self.data_df.columns:
                 mask = (self.data_df[attr_idx] == 1).to_numpy()
                 self.style_labels[mask] = label_id

        # Cleanup
        del self.data_df
        del attr_df
        
    def _build_inverted_maps(self):
        self.attr_idx_to_color = {}
        self.attr_idx_to_style = {}
        
        for idx, name in enumerate(self.attr_names):
            name_lower = str(name).lower()
            
            # Color
            for label_id, keywords in self.color_map.items():
                if any(k in name_lower for k in keywords):
                    self.attr_idx_to_color[idx + 1] = label_id
                    break
            
            # Style
            for label_id, keywords in self.style_map.items():
                if any(k in name_lower for k in keywords):
                    self.attr_idx_to_style[idx + 1] = label_id
                    break

    def get_class_weights(self):
        def compute(labels, n):
            c = np.bincount(labels, minlength=n)
            c = np.maximum(c, 1)
            t = np.sum(c)
            w = t / (len(c) * c)
            return torch.tensor(w, dtype=torch.float32)
            
        return (compute(self.super_cat_labels, 5), 
                compute(self.color_labels, 11),
                compute(self.style_labels, 5))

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
            'category': torch.tensor(self.super_cat_labels[idx], dtype=torch.long),
            'color': torch.tensor(self.color_labels[idx], dtype=torch.long),
            'style': torch.tensor(self.style_labels[idx], dtype=torch.long)
        }
