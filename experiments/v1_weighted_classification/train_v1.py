import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from dataset_v1 import DeepFashionDatasetV1
from classifier_v1 import MultiTaskClassifierV1
from tqdm import tqdm
import os
import argparse
import albumentations as A
from albumentations.pytorch import ToTensorV2
import sys

# Ensure src can be imported if needed but here we use local files mostly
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
    train_dataset = DeepFashionDatasetV1(root_dir=args.data_dir, split='train', transform=transform)
    
    # Weights
    s_w, c_w, p_w = train_dataset.get_class_weights()
    s_w, c_w, p_w = s_w.to(device), c_w.to(device), p_w.to(device)
    print(f"Weights Loaded. Style: {len(s_w)}, Color: {len(c_w)}, Pattern: {len(p_w)}")

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True)

    # Model
    model = MultiTaskClassifierV1(num_categories=50, num_styles=11, num_colors=13, num_patterns=8).to(device)

    # Loss
    crit_cat = nn.CrossEntropyLoss()
    crit_style = nn.CrossEntropyLoss(weight=s_w)
    crit_color = nn.CrossEntropyLoss(weight=c_w)
    crit_pattern = nn.CrossEntropyLoss(weight=p_w)
    
    optimizer = optim.AdamW(model.parameters(), lr=args.lr)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)

    # Training
    for epoch in range(args.epochs):
        model.train()
        running_loss = 0.0
        loop = tqdm(train_loader, desc=f"Epoch [{epoch+1}/{args.epochs}]")
        
        for batch in loop:
            images = batch['image'].to(device)
            cats = batch['category'].to(device)
            styles = batch['style'].to(device)
            colors = batch['color'].to(device)
            patterns = batch['pattern'].to(device)

            outputs = model(images)
            
            l_cat = crit_cat(outputs['category'], cats)
            l_style = crit_style(outputs['style'], styles)
            l_color = crit_color(outputs['color'], colors)
            l_pat = crit_pattern(outputs['pattern'], patterns)
            
            loss = l_cat + l_style + l_color + l_pat

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            loop.set_postfix(loss=loss.item())
        
        scheduler.step()
        print(f"Avg Loss: {running_loss/len(train_loader):.4f}")
        
        # Save
        os.makedirs('checkpoints_v1', exist_ok=True)
        torch.save(model.state_dict(), f'checkpoints_v1/model_epoch_{epoch+1}.pth')

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', type=str, required=True)
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=1e-4)
    args = parser.parse_args()
    train(args)
