import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from src.data.dataset import DeepFashionDataset
from src.models.classifier import MultiTaskClassifier
from tqdm import tqdm
import os
import argparse
import albumentations as A
from albumentations.pytorch import ToTensorV2

def train(args):
    # Device configuration
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Transforms
    transform = A.Compose([
        A.Resize(224, 224),
        A.HorizontalFlip(p=0.5),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ])

    # Dataset and DataLoader
    # Note: We assume the user will provide the correct root_dir
    train_dataset = DeepFashionDataset(root_dir=args.data_dir, split='train', transform=transform)
    
    if len(train_dataset) == 0:
        print("Error: Dataset is empty. Please check the data directory.")
        return

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=0)

    # Model
    # num_styles=11 (10 mapped + 1 Other)
    # num_colors=16 (15 mapped + 1 Other)
    model = MultiTaskClassifier(num_categories=50, num_styles=11, num_colors=16).to(device)

    # Loss and Optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=args.lr)

    # Training Loop
    for epoch in range(args.epochs):
        model.train()
        running_loss = 0.0
        
        loop = tqdm(train_loader, desc=f"Epoch [{epoch+1}/{args.epochs}]")
        
        for batch in loop:
            images = batch['image'].to(device)
            categories = batch['category'].to(device)
            styles = batch['style'].to(device)
            colors = batch['color'].to(device)

            # Forward pass
            outputs = model(images)
            
            loss_cat = criterion(outputs['category'], categories)
            loss_style = criterion(outputs['style'], styles)
            loss_color = criterion(outputs['color'], colors)
            
            # Weighted sum of losses (can be tuned)
            loss = loss_cat + loss_style + loss_color

            # Backward and optimize
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            loop.set_postfix(loss=loss.item())

        print(f"Epoch [{epoch+1}/{args.epochs}], Average Loss: {running_loss/len(train_loader):.4f}")

        # Save Checkpoint
        os.makedirs('checkpoints', exist_ok=True)
        torch.save(model.state_dict(), f'checkpoints/model_epoch_{epoch+1}.pth')

    print("Training finished.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Train Fashion Classifier')
    parser.add_argument('--data_dir', type=str, default='data/DeepFashion', help='Path to DeepFashion dataset')
    parser.add_argument('--epochs', type=int, default=10, help='Number of epochs')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size')
    parser.add_argument('--lr', type=float, default=1e-4, help='Learning rate')
    
    args = parser.parse_args()
    train(args)
