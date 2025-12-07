"""
V4 Classifier: Multi-Task Multi-Label Classification with Attention
- EfficientNet-V2-S backbone with CBAM attention
- Deeper classification heads with BatchNorm
- Multi-label compatible output (no softmax)
- Proper dropout regularization
"""

import torch
import torch.nn as nn
from torchvision.models import efficientnet_v2_s, EfficientNet_V2_S_Weights


class ChannelAttention(nn.Module):
    """Channel Attention Module from CBAM."""
    
    def __init__(self, in_channels, reduction_ratio=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.max_pool = nn.AdaptiveMaxPool1d(1)
        
        self.fc = nn.Sequential(
            nn.Linear(in_channels, in_channels // reduction_ratio, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(in_channels // reduction_ratio, in_channels, bias=False)
        )
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        # x shape: (batch, channels)
        batch_size, channels = x.size()
        
        # Reshape for pooling: (batch, channels, 1)
        x_reshaped = x.unsqueeze(-1)
        
        # Average and max pool
        avg_out = self.avg_pool(x_reshaped).squeeze(-1)  # (batch, channels)
        max_out = self.max_pool(x_reshaped).squeeze(-1)  # (batch, channels)
        
        # FC layers
        avg_out = self.fc(avg_out)
        max_out = self.fc(max_out)
        
        # Combine and apply attention
        attention = self.sigmoid(avg_out + max_out)
        
        return x * attention


class AttentionHead(nn.Module):
    """
    Deep classification head with attention and BatchNorm.
    Designed for multi-label classification.
    """
    
    def __init__(self, in_features, hidden_dim, num_classes, dropout=0.3):
        super().__init__()
        
        self.attention = ChannelAttention(in_features, reduction_ratio=16)
        
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.BatchNorm1d(hidden_dim // 2),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim // 2, num_classes)
        )
    
    def forward(self, x):
        x = self.attention(x)
        return self.classifier(x)


class MultiTaskClassifierV4(nn.Module):
    """
    V4 Multi-Task Classifier:
    - EfficientNet-V2-S backbone (pretrained on ImageNet)
    - Channel Attention for feature refinement
    - Deep heads with BatchNorm for stability
    - Multi-label outputs for style, color, pattern
    - Single-label for category
    """
    
    def __init__(
        self, 
        num_categories=50, 
        num_styles=8, 
        num_colors=10, 
        num_patterns=6,
        hidden_dim=512,
        dropout=0.3,
        freeze_backbone_stages=0  # 0 = no freezing, 1-7 = freeze first N stages
    ):
        super().__init__()
        
        self.num_categories = num_categories
        self.num_styles = num_styles
        self.num_colors = num_colors
        self.num_patterns = num_patterns
        
        # Load pretrained backbone
        weights = EfficientNet_V2_S_Weights.DEFAULT
        self.backbone = efficientnet_v2_s(weights=weights)
        
        # Get feature dimension
        self.feature_dim = self.backbone.classifier[1].in_features
        
        # Remove original classifier
        self.backbone.classifier = nn.Identity()
        
        # Optional: Freeze early stages for fine-tuning
        if freeze_backbone_stages > 0:
            self._freeze_backbone_stages(freeze_backbone_stages)
        
        # Shared attention module
        self.shared_attention = ChannelAttention(self.feature_dim, reduction_ratio=16)
        
        # Task-specific heads
        # Category uses standard head (single-label)
        self.category_head = self._make_simple_head(hidden_dim, num_categories, dropout)
        
        # Attribute heads use attention (multi-label)
        self.style_head = AttentionHead(self.feature_dim, hidden_dim, num_styles, dropout)
        self.color_head = AttentionHead(self.feature_dim, hidden_dim, num_colors, dropout)
        self.pattern_head = AttentionHead(self.feature_dim, hidden_dim, num_patterns, dropout)
        
        # Initialize weights
        self._init_weights()
    
    def _make_simple_head(self, hidden_dim, num_classes, dropout):
        """Simple classification head without attention (for single-label tasks)."""
        return nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(self.feature_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.BatchNorm1d(hidden_dim // 2),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim // 2, num_classes)
        )
    
    def _freeze_backbone_stages(self, num_stages):
        """Freeze first N stages of the backbone."""
        # EfficientNet-V2-S has features[0-7] stages
        for i, block in enumerate(self.backbone.features):
            if i < num_stages:
                for param in block.parameters():
                    param.requires_grad = False
        print(f"[V4] Frozen first {num_stages} backbone stages")
    
    def _init_weights(self):
        """Initialize weights for custom layers."""
        for module in [self.category_head, self.style_head, self.color_head, self.pattern_head]:
            for m in module.modules():
                if isinstance(m, nn.Linear):
                    nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                    if m.bias is not None:
                        nn.init.constant_(m.bias, 0)
                elif isinstance(m, nn.BatchNorm1d):
                    nn.init.constant_(m.weight, 1)
                    nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        # Extract features from backbone
        features = self.backbone(x)
        
        # Apply shared attention
        attended_features = self.shared_attention(features)
        
        # Task-specific outputs
        return {
            'category': self.category_head(attended_features),  # (B, num_categories)
            'style': self.style_head(features),       # (B, num_styles) - raw logits
            'color': self.color_head(features),       # (B, num_colors) - raw logits
            'pattern': self.pattern_head(features)    # (B, num_patterns) - raw logits
        }
    
    def get_trainable_params(self):
        """Return count of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
    
    def get_total_params(self):
        """Return count of total parameters."""
        return sum(p.numel() for p in self.parameters())


class MultiTaskLoss(nn.Module):
    """
    Multi-task loss with learnable task weights (Uncertainty Weighting).
    Reference: Kendall et al., "Multi-Task Learning Using Uncertainty to Weigh Losses"
    """
    
    def __init__(
        self, 
        num_categories=50,
        style_pos_weight=None,
        color_pos_weight=None,
        pattern_pos_weight=None,
        label_smoothing=0.1,
        use_uncertainty_weighting=True
    ):
        super().__init__()
        
        # Category loss (single-label with label smoothing)
        self.category_loss = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
        
        # Attribute losses (multi-label with pos_weight for class imbalance)
        self.style_loss = nn.BCEWithLogitsLoss(pos_weight=style_pos_weight)
        self.color_loss = nn.BCEWithLogitsLoss(pos_weight=color_pos_weight)
        self.pattern_loss = nn.BCEWithLogitsLoss(pos_weight=pattern_pos_weight)
        
        # Learnable log-variance for uncertainty weighting
        self.use_uncertainty_weighting = use_uncertainty_weighting
        if use_uncertainty_weighting:
            # log(sigma^2) for each task
            self.log_var_cat = nn.Parameter(torch.zeros(1))
            self.log_var_style = nn.Parameter(torch.zeros(1))
            self.log_var_color = nn.Parameter(torch.zeros(1))
            self.log_var_pattern = nn.Parameter(torch.zeros(1))
    
    def forward(self, outputs, targets):
        """
        Compute multi-task loss.
        
        Args:
            outputs: dict with 'category', 'style', 'color', 'pattern' logits
            targets: dict with same keys as targets
        
        Returns:
            total_loss, loss_dict
        """
        # Compute individual losses
        l_cat = self.category_loss(outputs['category'], targets['category'])
        l_style = self.style_loss(outputs['style'], targets['style'])
        l_color = self.color_loss(outputs['color'], targets['color'])
        l_pattern = self.pattern_loss(outputs['pattern'], targets['pattern'])
        
        loss_dict = {
            'category': l_cat.item(),
            'style': l_style.item(),
            'color': l_color.item(),
            'pattern': l_pattern.item()
        }
        
        if self.use_uncertainty_weighting:
            # Uncertainty weighting: loss = 1/(2*sigma^2) * L + log(sigma)
            # Using log_var = log(sigma^2), this becomes: loss = exp(-log_var) * L + 0.5 * log_var
            precision_cat = torch.exp(-self.log_var_cat)
            precision_style = torch.exp(-self.log_var_style)
            precision_color = torch.exp(-self.log_var_color)
            precision_pattern = torch.exp(-self.log_var_pattern)
            
            total_loss = (
                precision_cat * l_cat + 0.5 * self.log_var_cat +
                precision_style * l_style + 0.5 * self.log_var_style +
                precision_color * l_color + 0.5 * self.log_var_color +
                precision_pattern * l_pattern + 0.5 * self.log_var_pattern
            )
            
            # Log learned weights
            loss_dict['weights'] = {
                'category': precision_cat.item(),
                'style': precision_style.item(),
                'color': precision_color.item(),
                'pattern': precision_pattern.item()
            }
        else:
            # Simple sum
            total_loss = l_cat + l_style + l_color + l_pattern
        
        return total_loss, loss_dict


def build_model(
    num_categories=50,
    num_styles=8,
    num_colors=10,
    num_patterns=6,
    hidden_dim=512,
    dropout=0.3,
    freeze_backbone_stages=0
):
    """Factory function to build the model."""
    return MultiTaskClassifierV4(
        num_categories=num_categories,
        num_styles=num_styles,
        num_colors=num_colors,
        num_patterns=num_patterns,
        hidden_dim=hidden_dim,
        dropout=dropout,
        freeze_backbone_stages=freeze_backbone_stages
    )
