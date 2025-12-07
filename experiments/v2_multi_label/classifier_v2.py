import torch
import torch.nn as nn
from torchvision.models import efficientnet_v2_s, EfficientNet_V2_S_Weights

class MultiLabelClassifier(nn.Module):
    def __init__(self, num_categories=50, num_attributes=50):
        super(MultiLabelClassifier, self).__init__()
        
        # Backbone
        weights = EfficientNet_V2_S_Weights.DEFAULT
        self.backbone = efficientnet_v2_s(weights=weights)
        self.feature_dim = self.backbone.classifier[1].in_features
        self.backbone.classifier = nn.Identity() 
        
        # Category Head (Single Label - Multi Class)
        self.category_head = nn.Sequential(
            nn.Dropout(p=0.2),
            nn.Linear(self.feature_dim, 256),
            nn.ReLU(),
            nn.Dropout(p=0.2),
            nn.Linear(256, num_categories)
        )
        
        # Attribute Head (Multi Label - Binary Classification per node)
        self.attribute_head = nn.Sequential(
            nn.Dropout(p=0.2),
            nn.Linear(self.feature_dim, 512),
            nn.ReLU(),
            nn.Dropout(p=0.2),
            nn.Linear(512, num_attributes) 
            # Output is raw logits. BCEWithLogitsLoss will handle sigmoid.
        )
        
    def forward(self, x):
        features = self.backbone(x)
        return {
            'category': self.category_head(features),
            'attributes': self.attribute_head(features)
        }
