import torch
import torch.nn as nn
from torchvision.models import efficientnet_v2_s, EfficientNet_V2_S_Weights

class FolderSorterModel(nn.Module):
    def __init__(self):
        super(FolderSorterModel, self).__init__()
        
        # Backbone (Small and Fast)
        weights = EfficientNet_V2_S_Weights.DEFAULT
        self.backbone = efficientnet_v2_s(weights=weights)
        self.feature_dim = self.backbone.classifier[1].in_features
        self.backbone.classifier = nn.Identity() 
        
        # Heads
        # 1. Broad Category (5 classes: Upper, Lower, Full, Outer, Other)
        self.cat_head = self._make_head(5)
        
        # 2. Color (11 classes: 10 colors + Other)
        self.color_head = self._make_head(11)
        
        # 3. Simple Style (5 classes: Casual, Formal, Party, Vintage, Other)
        self.style_head = self._make_head(5)
        
    def _make_head(self, num_classes):
        return nn.Sequential(
            nn.Dropout(p=0.2),
            nn.Linear(self.feature_dim, 256),
            nn.ReLU(),
            nn.Dropout(p=0.2),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        features = self.backbone(x)
        return {
            'category': self.cat_head(features),
            'color': self.color_head(features),
            'style': self.style_head(features)
        }
