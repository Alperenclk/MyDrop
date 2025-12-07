import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from dataset_v2 import DeepFashionDatasetV2
from classifier_v2 import MultiLabelClassifier
from tqdm import tqdm
import os
import argparse
import albumentations as A
from albumentations.pytorch import ToTensorV2
import sys

sys.path.append(os.path.join(os.getcwd(), '..', '..')) 

def train(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Transforms
    transform = A.Compose([
        A.Resize(224, 224),
        A.HorizontalFlip(p=0.5),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ])

    # Dataset
    print(f"Loading dataset from {args.data_dir}")
    train_dataset = DeepFashionDatasetV2(root_dir=args.data_dir, split='train', transform=transform, top_k=args.top_k)
    print(f"Dataset Size: {len(train_dataset)}")
    
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=0, pin_memory=True)

    # Model
    model = MultiLabelClassifier(num_categories=50, num_attributes=args.top_k).to(device)

    # Loss
    crit_cat = nn.CrossEntropyLoss()
    crit_attr = nn.BCEWithLogitsLoss() # For multi-label
    
    optimizer = optim.AdamW(model.parameters(), lr=args.lr)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

    # Training
    for epoch in range(args.epochs):
        model.train()
        running_loss = 0.0
        loop = tqdm(train_loader, desc=f"Epoch [{epoch+1}/{args.epochs}]")
        
        for batch in loop:
            images = batch['image'].to(device)
            cats = batch['category'].to(device)
            attrs = batch['attributes'].to(device)

            outputs = model(images)
            
            # Category Loss
            l_cat = crit_cat(outputs['category'], cats)
            
            # Attribute Loss
            l_attr = crit_attr(outputs['attributes'], attrs)
            
            # Combine
            # We might want to weight them. Attributes are harder.
            loss = l_cat + (l_attr * 5.0) 

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            loop.set_postfix(loss=loss.item(), attr_loss=l_attr.item())
        
        scheduler.step()
        print(f"Avg Loss: {running_loss/len(train_loader):.4f}")
        
        # Save
        os.makedirs('checkpoints_v2', exist_ok=True)
        torch.save(model.state_dict(), f'checkpoints_v2/model_epoch_{epoch+1}.pth')
        
        # Save Attribute Mapping for inference
        if epoch == 0:
             import json
             with open('checkpoints_v2/attr_mapping.json', 'w') as f:
                 json.dump(train_dataset.idx_to_name, f)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', type=str, required=True)
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--top_k', type=int, default=50, help='Number of top attributes to predict')
    args = parser.parse_args()
    train(args)
