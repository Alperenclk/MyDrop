import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from dataset_v3 import FolderSorterDataset
from model_v3 import FolderSorterModel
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

    transform = A.Compose([
        A.Resize(224, 224),
        A.HorizontalFlip(p=0.5),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ])

    print(f"Loading dataset from {args.data_dir}")
    train_dataset = FolderSorterDataset(root_dir=args.data_dir, split='train', transform=transform)
    
    # Calculate Weights
    cat_w, col_w, sty_w = train_dataset.get_class_weights()
    cat_w, col_w, sty_w = cat_w.to(device), col_w.to(device), sty_w.to(device)
    print("Class Weights Calculated.")

    # Use 0 workers on Windows to avoid IPC overhead/errors during heavy load
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=0, pin_memory=True)

    model = FolderSorterModel().to(device)

    crit_cat = nn.CrossEntropyLoss(weight=cat_w)
    crit_col = nn.CrossEntropyLoss(weight=col_w)
    crit_sty = nn.CrossEntropyLoss(weight=sty_w)
    
    optimizer = optim.AdamW(model.parameters(), lr=args.lr)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)

    for epoch in range(args.epochs):
        model.train()
        running_loss = 0.0
        loop = tqdm(train_loader, desc=f"Epoch [{epoch+1}/{args.epochs}]")
        
        for batch in loop:
            images = batch['image'].to(device)
            cats = batch['category'].to(device)
            cols = batch['color'].to(device)
            styles = batch['style'].to(device)

            outputs = model(images)
            
            loss = crit_cat(outputs['category'], cats) + \
                   crit_col(outputs['color'], cols) + \
                   crit_sty(outputs['style'], styles)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            loop.set_postfix(loss=loss.item())
        
        scheduler.step()
        print(f"Avg Loss: {running_loss/len(train_loader):.4f}")
        
        os.makedirs('checkpoints_v3', exist_ok=True)
        torch.save(model.state_dict(), f'checkpoints_v3/model_epoch_{epoch+1}.pth')

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', type=str, required=True)
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=1e-4)
    args = parser.parse_args()
    train(args)
