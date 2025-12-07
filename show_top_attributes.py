import argparse
import os
import pandas as pd
import numpy as np

def show_top_k(data_dir, k_values=[200, 1000]):
    attr_file = os.path.join(data_dir, 'Anno_coarse', 'list_attr_img.txt')
    attr_cloth_file = os.path.join(data_dir, 'Anno_coarse', 'list_attr_cloth.txt')
    split_file = os.path.join(data_dir, 'Eval', 'list_eval_partition.txt')

    print(f"Reading attributes from {data_dir}...")
    
    # 1. Load Attribute Names
    if os.path.exists(attr_cloth_file):
            try:
                df_attrs = pd.read_csv(attr_cloth_file, sep=r'\s{2,}', skiprows=2, names=['attribute_name', 'attribute_type'], engine='python')
                attr_names = df_attrs['attribute_name'].tolist()
            except:
                 # Fallback for simpler parsing if spaces vary
                 df_attrs = pd.read_csv(attr_cloth_file, sep=r'\s+', skiprows=2, header=None, engine='python')
                 # Usually last column is type, rest is name. But simpler to use fixed logic if possible.
                 # Let's try to assume names are valid.
                 pass

    # 2. Load Split to use only Train data for stats
    partition_df = pd.read_csv(split_file, sep=r'\s+', skiprows=2, names=['image_name', 'evaluation_status'])
    train_imgs = partition_df[partition_df['evaluation_status'] == 'train']['image_name']

    # 3. Load Counts
    # We can read the whole file, but calculating sum takes time.
    # Optimization: Chunk reading or just read normally (file is not HUGE huge).
    print("Loading annotation file...")
    attr_df = pd.read_csv(attr_file, sep=r'\s+', skiprows=2, header=None)
    attr_df.rename(columns={0: 'image_name'}, inplace=True)
    
    # Filter for training set
    train_attr_df = attr_df[attr_df['image_name'].isin(train_imgs)]
    
    # Calculate counts
    print("Calculating frequencies...")
    # Cols 1 to 1000
    attr_data = train_attr_df.iloc[:, 1:].replace(-1, 0).to_numpy()
    counts = np.sum(attr_data, axis=0)
    
    # Sort
    sorted_indices = np.argsort(counts)[::-1]
    
    for k in k_values:
        print(f"\n--- TOP {k} ATTRIBUTES ---")
        top_indices = sorted_indices[:k]
        
        for rank, idx in enumerate(top_indices):
            name = attr_names[idx] if idx < len(attr_names) else f"Attr_{idx}"
            count = counts[idx]
            print(f"{rank+1}. {name} (Count: {count})")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', type=str, required=True)
    args = parser.parse_args()
    show_top_k(args.data_dir)
