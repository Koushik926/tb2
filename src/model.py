"""Model definitions for TB classification."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torchvision import models


@dataclass
class ModelConfig:
    architecture: str = "densenet121"
    pretrained: bool = True
    dropout: float = 0.2


class TBClassifier(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.backbone, self.feature_dim, self.target_layer = self._create_backbone(config)
        self.classifier = nn.Sequential(
            nn.Dropout(config.dropout),
            nn.Linear(self.feature_dim, 1),
        )

    def _create_backbone(self, config: ModelConfig):
        name = config.architecture.lower()

        if name == "densenet121":
            weights = models.DenseNet121_Weights.IMAGENET1K_V1 if config.pretrained else None
            model = models.densenet121(weights=weights)
            feature_dim = model.classifier.in_features
            target_layer = model.features[-1]
            model.classifier = nn.Identity()
            return model, feature_dim, target_layer

        if name == "resnet50":
            weights = models.ResNet50_Weights.IMAGENET1K_V2 if config.pretrained else None
            model = models.resnet50(weights=weights)
            feature_dim = model.fc.in_features
            target_layer = model.layer4[-1].conv3
            model.fc = nn.Identity()
            return model, feature_dim, target_layer

        if name == "efficientnet_b0":
            weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if config.pretrained else None
            model = models.efficientnet_b0(weights=weights)
            feature_dim = model.classifier[1].in_features
            target_layer = model.features[-1]
            model.classifier = nn.Identity()
            return model, feature_dim, target_layer

        raise ValueError(f"Unsupported architecture: {config.architecture}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.config.architecture.lower() == "densenet121":
            # Avoid torchvision DenseNet forward's in-place ReLU for Grad-CAM compatibility.
            features = self.backbone.features(x)
            features = torch.relu(features)
            features = features.mean(dim=(2, 3))
        else:
            features = self.backbone(x)
            if features.ndim == 4:
                features = features.mean(dim=(2, 3))
        logits = self.classifier(features)
        return logits


def build_model(architecture: str = "densenet121", pretrained: bool = True, dropout: float = 0.2) -> TBClassifier:
    config = ModelConfig(architecture=architecture, pretrained=pretrained, dropout=dropout)
    return TBClassifier(config)
