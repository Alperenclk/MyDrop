import torch
import torch.nn as nn
from torchvision.models import efficientnet_v2_s, EfficientNet_V2_S_Weights

class MultiTaskClassifierV1(nn.Module):
    def __init__(self, num_categories=50, num_styles=11, num_colors=13, num_patterns=8):
        super(MultiTaskClassifierV1, self).__init__()
        
        # Backbone
        weights = EfficientNet_V2_S_Weights.DEFAULT
        self.backbone = efficientnet_v2_s(weights=weights)
        self.feature_dim = self.backbone.classifier[1].in_features
        self.backbone.classifier = nn.Identity() 
        
        # Heads
        self.category_head = self._make_head(50)
        self.style_head = self._make_head(num_styles)
        self.color_head = self._make_head(num_colors)
        self.pattern_head = self._make_head(num_patterns)
        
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
            'category': self.category_head(features),
            'style': self.style_head(features),
            'color': self.color_head(features),
            'pattern': self.pattern_head(features)
        }
