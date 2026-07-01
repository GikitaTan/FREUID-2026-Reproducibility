"""Classification-only EdgeDoc model.

This keeps the EdgeNeXt-XX-Small encoder and image-level classification head
from EdgeDoc while deliberately omitting the U-Net decoder and mask head.
"""

from __future__ import annotations

import timm
import torch
import torch.nn as nn


class EdgeDocClassifier(nn.Module):
    """EdgeDoc encoder with a single binary-classification logit."""

    def __init__(
        self,
        backbone: str = "edgenext_xx_small",
        in_channels: int = 2,
        pretrained: bool = True,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.encoder = timm.create_model(
            backbone,
            pretrained=pretrained,
            features_only=True,
            in_chans=in_channels,
        )
        bottleneck_channels = self.encoder.feature_info.channels()[-1]
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(bottleneck_channels, 1),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Return raw logits for BCEWithLogitsLoss."""

        bottleneck = self.encoder(inputs)[-1]
        return self.classifier(bottleneck).squeeze(1)

