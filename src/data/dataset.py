import os
import torch
from torch.utils.data import Dataset
from PIL import Image
import pandas as pd
import numpy as np
import cv2

class DeepFashionDataset(Dataset):
    """
    Dataset class for DeepFashion Category and Attribute Prediction.
    Assumes the following directory structure for DeepFashion:
    root_dir/
        Img/
        Anno_coarse/
        Eval/
    """
    def __init__(self, root_dir, split='train', transform=None, target_transform=None):
        """
        Args:
            root_dir (string): Directory with all the images.
            split (string): 'train', 'val', or 'test'.
            transform (callable, optional): Optional transform to be applied on a sample.
        """
        self.root_dir = root_dir
        self.split = split
        self.transform = transform
        self.target_transform = target_transform

        # Load annotations
        # Note: Actual file names in DeepFashion might vary slightly, adjusting for standard download
        self.split_file = os.path.join(root_dir, 'Eval', 'list_eval_partition.txt')
        self.attr_file = os.path.join(root_dir, 'Anno_coarse', 'list_attr_img.txt')
        self.bbox_file = os.path.join(root_dir, 'Anno_coarse', 'list_bbox.txt')
        self.cat_file = os.path.join(root_dir, 'Anno_coarse', 'list_category_img.txt')

        # Check if files exist, if not, we might need to handle or warn
        # Check if files exist, if not, we might need to handle or warn
        if not os.path.exists(self.split_file):
            print(f"Warning: Split file not found at {self.split_file}.")
            print(f"Contents of {root_dir}:")
            try:
                if os.path.exists(root_dir):
                    print(os.listdir(root_dir))
                    # Check for common nested structure
                    possible_nested = os.path.join(root_dir, 'DeepFashion')
                    if os.path.exists(possible_nested):
                        print(f"Found 'DeepFashion' subdirectory. Maybe root_dir should be {possible_nested}?")
                        print(os.listdir(possible_nested))
                else:
                    print(f"Directory {root_dir} does not exist.")
            except Exception as e:
                print(f"Could not list directory contents: {e}")
            
            self.data_df = pd.DataFrame()
            self.image_paths = []
            self.categories = []
            return

        # Parse partition list
        # format: image_name status
        # Skip 2 rows: 1st is count, 2nd is header
        self.partition_df = pd.read_csv(self.split_file, sep=r'\s+', skiprows=2, names=['image_name', 'evaluation_status'])
        
        # Filter by split
        self.data_df = self.partition_df[self.partition_df['evaluation_status'] == split].copy()
        
        # Load categories
        # format: image_name category_label
        # Skip 2 rows: 1st is count, 2nd is header
        self.cat_df = pd.read_csv(self.cat_file, sep=r'\s+', skiprows=2, names=['image_name', 'category_label'])
        
        # Merge category info
        self.data_df = self.data_df.merge(self.cat_df, on='image_name')

        # Load attributes (for style/color/texture)
        self.attr_cloth_file = os.path.join(root_dir, 'Anno_coarse', 'list_attr_cloth.txt')
        self.attr_names = []
        if os.path.exists(self.attr_cloth_file):
            # Read attribute names to map indices to names
            # Skip 2 rows: 1st is count, 2nd is header
            try:
                # Use regex separator for 2 or more spaces to handle attribute names with spaces
                df_attrs = pd.read_csv(self.attr_cloth_file, sep=r'\s{2,}', skiprows=2, names=['attribute_name', 'attribute_type'], engine='python')
                self.attr_names = df_attrs['attribute_name'].tolist()
            except Exception as e:
                print(f"Error reading attribute definitions: {e}")
        else:
            print(f"Warning: Attribute definition file not found at {self.attr_cloth_file}")

        # Define Mappings
        # Style Mapping (10 classes)
        # We map various keywords to these 10 distinct styles.
        self.style_map = {
            0: ['chic', 'sophisticated', 'smart', 'elegant'],
            1: ['boho', 'folk', 'peasant', 'ethnic', 'hippie'],
            2: ['sporty', 'athletic', 'workout', 'active', 'gym', 'running', 'jogger', 'track'],
            3: ['classic', 'traditional', 'timeless', 'preppy'],
            4: ['retro', 'vintage', '70s', '80s', '90s', 'old school'],
            5: ['party', 'evening', 'cocktail', 'club', 'sparkle', 'sequin', 'glitter', 'glam'],
            6: ['grunge', 'distressed', 'ripped', 'torn', 'rock', 'punk', 'edgy'],
            7: ['basic', 'simple', 'essential', 'minimal', 'clean'],
            8: ['cute', 'sweet', 'darling', 'lovely', 'girl', 'doll'],
            9: ['flirty', 'romantic', 'ruffle', 'frill', 'sexy', 'hot']
        }
        
        # Color/Pattern Mapping (15 classes)
        # We prioritize specific colors, then patterns.
        self.color_map = {
            0: ['black', 'noir', 'dark'],
            1: ['white', 'ivory', 'cream', 'snow', 'bleach'],
            2: ['blue', 'navy', 'teal', 'cyan', 'indigo', 'denim', 'chambray', 'azure'],
            3: ['red', 'maroon', 'burgundy', 'crimson', 'cherry', 'wine'],
            4: ['pink', 'rose', 'magenta', 'fuchsia', 'blush', 'coral', 'salmon'],
            5: ['green', 'olive', 'lime', 'mint', 'emerald', 'sage', 'forest'],
            6: ['yellow', 'mustard', 'gold', 'lemon', 'amber'],
            7: ['orange', 'rust', 'apricot', 'peach', 'bronze', 'copper'],
            8: ['purple', 'violet', 'lavender', 'plum', 'lilac', 'grape'],
            9: ['brown', 'tan', 'beige', 'khaki', 'taupe', 'chocolate', 'camel', 'sand', 'nude'],
            10: ['grey', 'gray', 'charcoal', 'silver', 'slate', 'heather'],
            11: ['floral', 'flower', 'botanical', 'bloom'],
            12: ['stripe', 'striped', 'pinstripe'],
            13: ['animal', 'leopard', 'zebra', 'cheetah', 'snake', 'tiger'],
            14: ['graphic', 'print', 'pattern', 'logo', 'check', 'plaid', 'dot', 'spot']
        }
        
        # Pre-compute attribute index to label mapping
        self.attr_idx_to_style = {}
        self.attr_idx_to_color = {}
        
        if self.attr_names:
            for idx, name in enumerate(self.attr_names):
                name_lower = str(name).lower()
                
                # Style
                for label_id, keywords in self.style_map.items():
                    for key in keywords:
                        if key in name_lower:
                            self.attr_idx_to_style[idx + 1] = label_id
                            break
                    if (idx + 1) in self.attr_idx_to_style:
                        break
                
                # Color
                for label_id, keywords in self.color_map.items():
                    for key in keywords:
                        # Exact match or word boundary check is better but 'in' is okay for now
                        if key in name_lower:
                            self.attr_idx_to_color[idx + 1] = label_id
                            break
                    if (idx + 1) in self.attr_idx_to_color:
                        break

        # Load attribute labels for images
        if os.path.exists(self.attr_file):
            print("Loading attribute labels...")
            try:
                # Skip 2 rows
                # We read all columns. 0 is image_name, 1..1000 are attributes.
                self.attr_df = pd.read_csv(self.attr_file, sep=r'\s+', skiprows=2, header=None)
                self.attr_df.rename(columns={0: 'image_name'}, inplace=True)
                
                # Merge attributes into data_df
                # This adds columns 1, 2, ... 1000 to data_df
                self.data_df = self.data_df.merge(self.attr_df, on='image_name')
                self.has_attributes = True
                
                # Free up memory: attr_df is no longer needed after merge
                del self.attr_df
            except Exception as e:
                print(f"Error loading attribute labels: {e}")
                self.has_attributes = False
        else: 
            print(f"Warning: Attribute labels file not found at {self.attr_file}")
            self.has_attributes = False

        self.image_paths = self.data_df['image_name'].tolist()
        self.categories = self.data_df['category_label'].tolist()
        
    def __len__(self):
        return len(self.data_df)

    def __getitem__(self, idx):
        img_name = self.image_paths[idx]
        # Fix path: DeepFashion text files include 'img/' prefix but the directory structure might not match exactly
        # or we need to join correctly.
        # The file has "img/Folder/Image.jpg".
        # If root_dir points to the folder containing "Img", "Anno_coarse", etc.
        # Then os.path.join(root_dir, 'Img', img_name) would be root/Img/img/Folder/Image.jpg
        # But the actual structure is root/Img/Folder/Image.jpg
        # So we need to strip the leading 'img/' from img_name.
        
        if img_name.startswith('img/'):
            clean_img_name = img_name[4:] # Remove 'img/'
        else:
            clean_img_name = img_name
            
        img_path = os.path.join(self.root_dir, 'Img', clean_img_name)
        
        try:
            # Load image
            image = cv2.imread(img_path)
            if image is None:
                raise ValueError(f"Image not found or could not be read: {img_path}")
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        except Exception as e:
            print(f"Error loading image {img_path}: {e}")
            # Return a dummy image or handle error
            image = np.zeros((224, 224, 3), dtype=np.uint8)

        # Get labels
        # Ensure category is int
        category_label = int(self.categories[idx]) - 1 # 1-indexed in file usually
        
        # Get Style and Color labels
        # Default to "Other" class if no attributes match
        # Style: 0-9 mapped, 10 is Other
        # Color: 0-14 mapped, 15 is Other
        style_label = 10 
        color_label = 15
        
        if self.has_attributes:
            # We need to find which attributes are active (value 1)
            # Since accessing row by row in DataFrame is slow in loop, we rely on the fact that
            # we merged the attributes. The columns 1..1000 contain the values.
            # However, accessing them efficiently is key.
            # self.data_df is a DataFrame.
            # We can access the row as a Series.
            
            # Optimization: Pre-convert relevant columns to a numpy array or list in __init__ if memory allows.
            # But for now, let's try direct access.
            # Note: The columns are integers 1 to 1000.
            
            try:
                row = self.data_df.iloc[idx]
                
                # Check Style
                # We iterate over our mapped style attributes
                # This is faster than iterating over all 1000 columns
                for attr_idx, label in self.attr_idx_to_style.items():
                    # attr_idx is the column name (integer)
                    if attr_idx in row and row[attr_idx] == 1:
                        style_label = label
                        break
                
                # Check Color
                for attr_idx, label in self.attr_idx_to_color.items():
                    if attr_idx in row and row[attr_idx] == 1:
                        color_label = label
                        break
            except Exception as e:
                # Fallback if something goes wrong with indexing
                pass

        if self.transform:
            augmented = self.transform(image=image)
            image = augmented['image']

        # Return dictionary
        return {
            'image': image,
            'category': torch.tensor(category_label, dtype=torch.long),
            'style': torch.tensor(style_label, dtype=torch.long),
            'color': torch.tensor(color_label, dtype=torch.long)
        }

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Test DeepFashion Dataset')
    parser.add_argument('--data_dir', type=str, required=True, help='Path to DeepFashion dataset root')
    args = parser.parse_args()
    
    if not os.path.exists(args.data_dir):
        print(f"Error: Directory {args.data_dir} does not exist.")
        print("Please download the DeepFashion dataset (Category and Attribute Prediction) and extract it.")
    else:
        print(f"Testing dataset at {args.data_dir}...")
        try:
            dataset = DeepFashionDataset(root_dir=args.data_dir, split='train')
            print(f"Successfully loaded dataset! Found {len(dataset)} images.")
            
            if len(dataset) > 0:
                sample = dataset[0]
                print("Sample loaded:")
                print(f" - Image shape: {sample['image'].shape}")
                print(f" - Category: {sample['category']}")
                print(f" - Style: {sample['style']}")
                print(f" - Color: {sample['color']}")
        except Exception as e:
            print(f"Error loading dataset: {e}")
            print("Make sure you have the following files in your data directory:")
            print(" - Eval/list_eval_partition.txt")
            print(" - Anno_coarse/list_category_img.txt")
            print(" - Img/ (directory with images)")
