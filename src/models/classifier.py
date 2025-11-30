import torch
import torch.nn as nn
from torchvision.models import efficientnet_v2_s, EfficientNet_V2_S_Weights

class MultiTaskClassifier(nn.Module):
    def __init__(self, num_categories=50, num_styles=10, num_colors=15):
        """
        Multi-Task Learning Model for Fashion Attributes.
        Backbone: EfficientNetV2-S
        Heads: Category, Style, Color
        """
        super(MultiTaskClassifier, self).__init__()
        
        # Load Pre-trained Backbone
        weights = EfficientNet_V2_S_Weights.DEFAULT
        self.backbone = efficientnet_v2_s(weights=weights)
        
        # Remove the original classifier head
        # EfficientNetV2-S classifier is a Sequential(Dropout, Linear)
        # We want the features before the classifier.
        # The features output size for EfficientNetV2-S is 1280.
        self.feature_dim = self.backbone.classifier[1].in_features
        self.backbone.classifier = nn.Identity() # Pass through raw features
        
        # Define Heads
        # We can add a small intermediate layer or go directly to output
        
        # 1. Category Head
        self.category_head = nn.Sequential(
            nn.Dropout(p=0.2),
            nn.Linear(self.feature_dim, 512),
            nn.ReLU(),
            nn.Dropout(p=0.2),
            nn.Linear(512, num_categories)
        )
        
        # 2. Style Head
        self.style_head = nn.Sequential(
            nn.Dropout(p=0.2),
            nn.Linear(self.feature_dim, 256),
            nn.ReLU(),
            nn.Dropout(p=0.2),
            nn.Linear(256, num_styles)
        )
        
        # 3. Color Head
        self.color_head = nn.Sequential(
            nn.Dropout(p=0.2),
            nn.Linear(self.feature_dim, 256),
            nn.ReLU(),
            nn.Dropout(p=0.2),
            nn.Linear(256, num_colors)
        )
        
    def forward(self, x):
        # Extract features
        # Note: torchvision EfficientNet forward passes through classifier, 
        # but we replaced classifier with Identity, so we get the pooled features.
        features = self.backbone(x)
        
        # Forward through heads
        category_logits = self.category_head(features)
        style_logits = self.style_head(features)
        color_logits = self.color_head(features)
        
        return {
            'category': category_logits,
            'style': style_logits,
            'color': color_logits
        }
