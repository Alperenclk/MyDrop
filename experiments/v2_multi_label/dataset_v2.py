import os
import torch
from torch.utils.data import Dataset
import pandas as pd
import numpy as np
import cv2
from sklearn.preprocessing import MultiLabelBinarizer

class DeepFashionDatasetV2(Dataset):
    """
    V2 Dataset: Multi-Label Learning (SOTA Approach)
    - Selects Top-N most frequent attributes.
    - Creates Multi-Hot encoded vectors.
    - No artificial grouping (color/style/pattern separated by model, not human).
    """
    def __init__(self, root_dir, split='train', transform=None, top_k=50):
        self.root_dir = root_dir
        self.split = split
        self.transform = transform
        self.top_k = top_k

        self.split_file = os.path.join(root_dir, 'Eval', 'list_eval_partition.txt')
        self.attr_file = os.path.join(root_dir, 'Anno_coarse', 'list_attr_img.txt')
        self.cat_file = os.path.join(root_dir, 'Anno_coarse', 'list_category_img.txt')
        self.attr_cloth_file = os.path.join(root_dir, 'Anno_coarse', 'list_attr_cloth.txt')

        # 1. Load Attribute Names
        # Index in list_attr_img.txt corresponds to line number in list_attr_cloth.txt
        # But list_attr_img.txt generally has -1s or 1s.
        self.attr_names = []
        if os.path.exists(self.attr_cloth_file):
             df_attrs = pd.read_csv(self.attr_cloth_file, sep=r'\s{2,}', skiprows=2, names=['attribute_name', 'attribute_type'], engine='python')
             self.attr_names = df_attrs['attribute_name'].tolist()

        # 2. Load Split and Filter
        self.partition_df = pd.read_csv(self.split_file, sep=r'\s+', skiprows=2, names=['image_name', 'evaluation_status'])
        self.data_df = self.partition_df[self.partition_df['evaluation_status'] == split].copy()

        # 3. Load Categories
        self.cat_df = pd.read_csv(self.cat_file, sep=r'\s+', skiprows=2, names=['image_name', 'category_label'])
        self.data_df = self.data_df.merge(self.cat_df, on='image_name')

        # 4. Load Attribute Labels
        print("Loading attribute annotations...")
        # Skip 2 header rows. Columns: image_name, attr1, attr2, ... attr1000
        # Values are -1 (not present) or 1 (present). Sometimes 0.
        self.attr_df = pd.read_csv(self.attr_file, sep=r'\s+', skiprows=2, header=None)
        self.attr_df.rename(columns={0: 'image_name'}, inplace=True)
        
        # Merge partition to filter only relevant split images for stats calculation
        # Note: We should calculate top_k based on TRAIN split only to avoid leakage,
        # but for simplicity here we can use the whole dataset or just what's loaded.
        # Let's verify standard practice: usually vocabulary is built on Train.
        
        train_imgs = self.partition_df[self.partition_df['evaluation_status'] == 'train']['image_name']
        train_attr_df = self.attr_df[self.attr_df['image_name'].isin(train_imgs)]

        # Calculate Attribute Frequencies to select Top K
        print(f"Calculating Top {top_k} attributes from training set...")
        # Attributes start from column 1
        attr_cols = train_attr_df.columns[1:]
        # Replace -1 with 0 for counting
        attr_matrix = train_attr_df[attr_cols].replace(-1, 0).to_numpy()
        counts = np.sum(attr_matrix, axis=0)
        
        # Get indices of top k
        # argsort is ascending, so take last k and reverse
        top_indices = np.argsort(counts)[-top_k:][::-1]
        
        self.selected_attr_indices = top_indices # 0-based relative to matrix
        self.selected_attr_names = [self.attr_names[i] for i in top_indices]
        
        # Save mapping for inference
        self.idx_to_name = {i: name for i, name in enumerate(self.selected_attr_names)}
        print("Top 5 attributes:", self.selected_attr_names[:5])

        # Filter data_df to current split
        self.data_df = self.data_df.merge(self.attr_df, on='image_name')
        
        self.image_paths = self.data_df['image_name'].tolist()
        self.categories = self.data_df['category_label'].tolist()
        
        # Pre-compute targets
        # We only want the columns corresponding to selected_attr_indices
        # Column '1' in df corresponds to index 0 in attr_names/counts
        # So we need column (idx + 1)
        selected_cols = [idx + 1 for idx in self.selected_attr_indices]
        self.targets = self.data_df[selected_cols].replace(-1, 0).to_numpy(dtype=np.float32)

        # Cleanup
        del self.attr_df
        del self.partition_df
        del self.cat_df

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
            'attributes': torch.tensor(self.targets[idx], dtype=torch.float32) # Multi-hot vector
        }
