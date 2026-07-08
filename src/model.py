"""Model builders for FREUID baselines and high-resolution patch MIL."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn


def build_convnext_tiny(
    model_name: str = "convnext_tiny.fb_in1k",
    pretrained: bool = True,
    in_chans: int = 3,
    num_classes: int = 1,
    drop_rate: float = 0.0,
    prefer_url_weights: bool = True,
    weights_cache_dir: str | Path | None = "outputs/shared/model_cache",
) -> nn.Module:
    """Build a ConvNeXt-Tiny binary-classification baseline with timm.

    ``num_classes=1`` returns one logit per image and is intended for use with
    ``BCEWithLogitsLoss``. Apply ``sigmoid`` only for metrics and inference.
    """

    try:
        import timm
    except ImportError as exc:
        raise ImportError(
            "timm is required. Install dependencies with "
            "`pip install -r requirements.txt`."
        ) from exc

    if weights_cache_dir is not None:
        cache_directory = Path(weights_cache_dir)
        cache_directory.mkdir(parents=True, exist_ok=True)
        torch.hub.set_dir(str(cache_directory))

    model_options = {
        "pretrained": pretrained,
        "in_chans": in_chans,
        "num_classes": num_classes,
        "drop_rate": drop_rate,
    }
    if pretrained and prefer_url_weights:
        pretrained_config = timm.get_pretrained_cfg(model_name)
        if pretrained_config.url:
            # timm otherwise prefers hf_hub_id when both sources exist.
            model_options["pretrained_cfg_overlay"] = {"hf_hub_id": None}

    return timm.create_model(model_name, **model_options)


def _build_timm_model(
    model_name: str,
    pretrained: bool,
    in_chans: int,
    num_classes: int,
    drop_rate: float,
    prefer_url_weights: bool,
    weights_cache_dir: str | Path | None,
    extra_options: dict[str, Any] | None = None,
) -> nn.Module:
    """Create a timm model using the project's URL-preferred cache policy."""

    try:
        import timm
    except ImportError as exc:
        raise ImportError(
            "timm is required. Install dependencies with "
            "`pip install -r requirements.txt`."
        ) from exc

    if weights_cache_dir is not None:
        cache_directory = Path(weights_cache_dir)
        cache_directory.mkdir(parents=True, exist_ok=True)
        torch.hub.set_dir(str(cache_directory))

    model_options: dict[str, Any] = {
        "pretrained": pretrained,
        "in_chans": in_chans,
        "num_classes": num_classes,
        "drop_rate": drop_rate,
    }
    if extra_options:
        model_options.update(extra_options)
    if pretrained and prefer_url_weights:
        pretrained_config = timm.get_pretrained_cfg(model_name)
        if pretrained_config.url:
            model_options["pretrained_cfg_overlay"] = {"hf_hub_id": None}

    return timm.create_model(model_name, **model_options)


def _as_feature_map(features: Any) -> torch.Tensor:
    """Normalize common backbone feature outputs to ``[B, C, H, W]``."""

    if isinstance(features, dict):
        features = next(reversed(features.values()))
    if isinstance(features, (list, tuple)):
        features = features[-1]
    if not isinstance(features, torch.Tensor):
        raise TypeError(f"Unsupported feature output type: {type(features)!r}")

    if features.ndim == 4:
        # Some timm backbones return ConvNeXt-style NHWC features.
        if features.shape[1] <= 16 and features.shape[-1] > features.shape[1]:
            features = features.permute(0, 3, 1, 2).contiguous()
        return features
    if features.ndim == 2:
        return features[:, :, None, None]
    if features.ndim == 3:
        batch_size, token_count, channels = features.shape
        side = int(token_count**0.5)
        if side * side == token_count:
            return (
                features.transpose(1, 2)
                .contiguous()
                .view(batch_size, channels, side, side)
            )
        return features.transpose(1, 2).contiguous().unsqueeze(-1)
    raise ValueError(f"Unsupported feature shape: {tuple(features.shape)}")


class TimmFeatureBackbone(nn.Module):
    """Small adapter that exposes timm backbones as feature-map encoders."""

    def __init__(
        self,
        model_name: str,
        pretrained: bool = True,
        in_chans: int = 3,
        drop_rate: float = 0.0,
        prefer_url_weights: bool = True,
        weights_cache_dir: str | Path | None = "outputs/shared/model_cache",
    ) -> None:
        super().__init__()
        try:
            self.model = _build_timm_model(
                model_name=model_name,
                pretrained=pretrained,
                in_chans=in_chans,
                num_classes=0,
                drop_rate=drop_rate,
                prefer_url_weights=prefer_url_weights,
                weights_cache_dir=weights_cache_dir,
                extra_options={"global_pool": ""},
            )
        except TypeError:
            self.model = _build_timm_model(
                model_name=model_name,
                pretrained=pretrained,
                in_chans=in_chans,
                num_classes=0,
                drop_rate=drop_rate,
                prefer_url_weights=prefer_url_weights,
                weights_cache_dir=weights_cache_dir,
            )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        if hasattr(self.model, "forward_features"):
            features = self.model.forward_features(images)
        else:
            features = self.model(images)
        return _as_feature_map(features)


def _resize_patch_batch(
    images: torch.Tensor,
    size: tuple[int, int] | None,
) -> torch.Tensor:
    """Resize a flat patch batch when a backbone expects a square input."""

    if size is None or tuple(images.shape[-2:]) == size:
        return images
    return F.interpolate(
        images,
        size=size,
        mode="bilinear",
        align_corners=False,
    )


def _optional_size(value: Any) -> tuple[int, int] | None:
    """Parse optional ``[height, width]`` style model config values."""

    if value is None:
        return None
    if isinstance(value, int):
        return (value, value)
    if isinstance(value, (list, tuple)) and len(value) == 2:
        return (int(value[0]), int(value[1]))
    raise ValueError(f"Expected optional size as int or pair, got {value!r}")


class GapLogitHead(nn.Module):
    """Global-average-pooling binary logit head for one region."""

    def __init__(self, feature_dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.classifier = nn.Linear(feature_dim, 1)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        pooled = self.pool(features).flatten(1)
        return self.classifier(self.dropout(pooled)).squeeze(1)


class StripeTextHead(nn.Module):
    """Text-region head that classifies horizontal stripes in a text patch."""

    def __init__(
        self,
        feature_dim: int,
        stripes: int = 4,
        top_k: int = 2,
        aggregation: str = "topk_mean",
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if aggregation not in {"topk_mean", "noisy_or", "max"}:
            raise ValueError(f"Unknown stripe aggregation: {aggregation}")
        self.stripes = max(1, int(stripes))
        self.top_k = max(1, int(top_k))
        self.aggregation = aggregation
        self.pool = nn.AdaptiveAvgPool2d((self.stripes, 1))
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.classifier = nn.Linear(feature_dim, 1)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        pooled = self.pool(features).squeeze(-1).transpose(1, 2)
        pooled = self.dropout(pooled)
        stripe_logits = self.classifier(pooled).squeeze(-1)
        if self.aggregation == "noisy_or":
            return noisy_or_logits(stripe_logits, dim=1)
        if self.aggregation == "max":
            return stripe_logits.max(dim=1).values
        top_k = min(self.top_k, stripe_logits.shape[1])
        return stripe_logits.topk(top_k, dim=1).values.mean(dim=1)


class MultiScaleStripeTextHead(nn.Module):
    """Text head that combines full-patch and horizontal stripe evidence."""

    def __init__(
        self,
        feature_dim: int,
        stripes: int = 8,
        top_k: int = 2,
        aggregation: str = "noisy_or",
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if aggregation not in {"noisy_or", "topk_mean", "max"}:
            raise ValueError(f"Unknown multiscale text aggregation: {aggregation}")
        self.stripes = max(1, int(stripes))
        self.top_k = max(1, int(top_k))
        self.aggregation = aggregation
        self.coarse_pool = nn.AdaptiveAvgPool2d(1)
        self.stripe_pool = nn.AdaptiveAvgPool2d((self.stripes, 1))
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.coarse_classifier = nn.Linear(feature_dim, 1)
        self.stripe_classifier = nn.Linear(feature_dim, 1)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        coarse = self.coarse_pool(features).flatten(1)
        coarse_logits = self.coarse_classifier(self.dropout(coarse)).squeeze(1)
        stripes = self.stripe_pool(features).squeeze(-1).transpose(1, 2)
        stripe_logits = self.stripe_classifier(self.dropout(stripes)).squeeze(-1)
        candidate_logits = torch.cat(
            [coarse_logits[:, None], stripe_logits],
            dim=1,
        )
        if self.aggregation == "noisy_or":
            return noisy_or_logits(candidate_logits, dim=1)
        if self.aggregation == "max":
            return candidate_logits.max(dim=1).values
        top_k = min(self.top_k, candidate_logits.shape[1])
        return candidate_logits.topk(top_k, dim=1).values.mean(dim=1)


class SpatialGridHead(nn.Module):
    """Classify local spatial grid cells inside one patch."""

    def __init__(
        self,
        feature_dim: int,
        grid: tuple[int, int] = (2, 2),
        top_k: int = 2,
        aggregation: str = "topk_mean",
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if aggregation not in {"topk_mean", "noisy_or", "max"}:
            raise ValueError(f"Unknown grid aggregation: {aggregation}")
        self.grid = (max(1, int(grid[0])), max(1, int(grid[1])))
        self.top_k = max(1, int(top_k))
        self.aggregation = aggregation
        self.pool = nn.AdaptiveAvgPool2d(self.grid)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.classifier = nn.Linear(feature_dim, 1)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        pooled = self.pool(features).flatten(2).transpose(1, 2)
        cell_logits = self.classifier(self.dropout(pooled)).squeeze(-1)
        if self.aggregation == "noisy_or":
            return noisy_or_logits(cell_logits, dim=1)
        if self.aggregation == "max":
            return cell_logits.max(dim=1).values
        top_k = min(self.top_k, cell_logits.shape[1])
        return cell_logits.topk(top_k, dim=1).values.mean(dim=1)


class ResidualLocalHead(nn.Module):
    """Combine coarse GAP evidence with a lightly weighted local residual."""

    def __init__(
        self,
        coarse_head: nn.Module,
        local_head: nn.Module,
        initial_alpha: float = 0.25,
    ) -> None:
        super().__init__()
        if initial_alpha <= 0.0:
            raise ValueError("initial_alpha must be positive")
        self.coarse_head = coarse_head
        self.local_head = local_head
        self.log_alpha = nn.Parameter(torch.tensor(float(initial_alpha)).log())

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.coarse_head(features) + self.log_alpha.exp() * self.local_head(
            features
        )


def noisy_or_logits(logits: torch.Tensor, dim: int = 1) -> torch.Tensor:
    """Pool logits with noisy-or while staying in logit space."""

    log_not_attack = F.logsigmoid(-logits.float()).sum(dim=dim)
    log_not_attack = torch.minimum(
        log_not_attack,
        torch.full_like(log_not_attack, -1e-6),
    )
    log_attack = torch.log(-torch.expm1(log_not_attack))
    return log_attack - log_not_attack


def _optional_grid(value: Any) -> tuple[int, int]:
    """Parse grid config values as ``[rows, columns]``."""

    if value is None:
        return (2, 2)
    if isinstance(value, int):
        return (value, value)
    if isinstance(value, (list, tuple)) and len(value) == 2:
        return (int(value[0]), int(value[1]))
    raise ValueError(f"Expected grid as int or pair, got {value!r}")


class RegionMILModel(nn.Module):
    """Shared-backbone MIL model over six high-resolution document patches."""

    def __init__(
        self,
        backbone_name: str = "convnext_tiny.fb_in1k",
        pretrained: bool = True,
        in_chans: int = 3,
        pooling: str = "noisy_or",
        top_k: int = 2,
        head_dropout: float = 0.0,
        portrait_head_type: str = "gap",
        portrait_grid: tuple[int, int] = (2, 2),
        portrait_top_k: int = 2,
        portrait_aggregation: str = "topk_mean",
        text_head_type: str = "stripe",
        text_stripes: int = 4,
        text_top_k: int = 2,
        text_aggregation: str = "topk_mean",
        residual_alpha: float = 0.25,
        patch_resize: tuple[int, int] | None = None,
        group_pooling: str = "none",
        patch_count: int = 6,
        portrait_indices: tuple[int, ...] = (0, 3),
        prefer_url_weights: bool = True,
        weights_cache_dir: str | Path | None = "outputs/shared/model_cache",
    ) -> None:
        super().__init__()
        if patch_count != 6:
            raise ValueError("RegionMILModel currently expects exactly 6 patches")
        if pooling not in {"noisy_or", "topk_mean", "max"}:
            raise ValueError(f"Unknown MIL pooling: {pooling}")
        if group_pooling not in {"none", "two_branch_affine_noisy_or"}:
            raise ValueError(f"Unknown group pooling: {group_pooling}")

        self.patch_count = patch_count
        self.pooling = pooling
        self.top_k = max(1, int(top_k))
        self.patch_resize = patch_resize
        self.group_pooling = group_pooling
        self.portrait_indices = tuple(int(index) for index in portrait_indices)
        self.text_indices = tuple(
            index for index in range(patch_count) if index not in self.portrait_indices
        )
        self.backbone = TimmFeatureBackbone(
            model_name=backbone_name,
            pretrained=pretrained,
            in_chans=in_chans,
            prefer_url_weights=prefer_url_weights,
            weights_cache_dir=weights_cache_dir,
        )
        feature_dim = self._infer_feature_dim(in_chans)
        self.common_head = GapLogitHead(feature_dim, dropout=head_dropout)
        if portrait_head_type == "gap":
            self.portrait_head = GapLogitHead(feature_dim, dropout=head_dropout)
        elif portrait_head_type == "grid":
            self.portrait_head = SpatialGridHead(
                feature_dim,
                grid=portrait_grid,
                top_k=portrait_top_k,
                aggregation=portrait_aggregation,
                dropout=head_dropout,
            )
        elif portrait_head_type == "residual_grid":
            self.portrait_head = ResidualLocalHead(
                coarse_head=GapLogitHead(feature_dim, dropout=head_dropout),
                local_head=SpatialGridHead(
                    feature_dim,
                    grid=portrait_grid,
                    top_k=portrait_top_k,
                    aggregation=portrait_aggregation,
                    dropout=head_dropout,
                ),
                initial_alpha=residual_alpha,
            )
        else:
            raise ValueError(f"Unknown portrait head type: {portrait_head_type}")
        self.text_head_replaces_common = False
        if text_head_type == "stripe":
            self.text_head = StripeTextHead(
                feature_dim,
                stripes=text_stripes,
                top_k=text_top_k,
                aggregation=text_aggregation,
                dropout=head_dropout,
            )
        elif text_head_type in {"multiscale_stripe", "multi_scale_stripe"}:
            self.text_head = MultiScaleStripeTextHead(
                feature_dim,
                stripes=text_stripes,
                top_k=text_top_k,
                aggregation=text_aggregation,
                dropout=head_dropout,
            )
            self.text_head_replaces_common = True
        elif text_head_type == "gap":
            self.text_head = GapLogitHead(feature_dim, dropout=head_dropout)
            self.text_head_replaces_common = True
        elif text_head_type == "residual_stripe":
            self.text_head = ResidualLocalHead(
                coarse_head=GapLogitHead(feature_dim, dropout=head_dropout),
                local_head=StripeTextHead(
                    feature_dim,
                    stripes=text_stripes,
                    top_k=text_top_k,
                    aggregation=text_aggregation,
                    dropout=head_dropout,
                ),
                initial_alpha=residual_alpha,
            )
            self.text_head_replaces_common = True
        else:
            raise ValueError(f"Unknown text head type: {text_head_type}")
        if self.group_pooling == "two_branch_affine_noisy_or":
            self.group_logit_log_scale = nn.Parameter(torch.zeros(2))
            self.group_logit_bias = nn.Parameter(torch.zeros(2))

    def _infer_feature_dim(self, in_chans: int) -> int:
        was_training = self.backbone.training
        self.backbone.eval()
        height, width = self.patch_resize or (480, 512)
        with torch.inference_mode():
            dummy = torch.zeros(1, in_chans, height, width)
            features = self.backbone(dummy)
        self.backbone.train(was_training)
        return int(features.shape[1])

    def _pool_region_probs(self, region_probs: torch.Tensor) -> torch.Tensor:
        if self.pooling == "noisy_or":
            keep_prob = (1.0 - region_probs).clamp(min=1e-6, max=1.0)
            return 1.0 - keep_prob.prod(dim=1)
        if self.pooling == "topk_mean":
            top_k = min(self.top_k, region_probs.shape[1])
            return region_probs.topk(top_k, dim=1).values.mean(dim=1)
        return region_probs.max(dim=1).values

    def _pool_region_logits(self, region_logits: torch.Tensor) -> torch.Tensor:
        """Pool region logits into image logits without probability saturation."""

        if self.pooling == "noisy_or":
            return noisy_or_logits(region_logits, dim=1)
        region_probs = torch.sigmoid(region_logits.float())
        if self.pooling == "topk_mean":
            top_k = min(self.top_k, region_probs.shape[1])
            image_probs = region_probs.topk(top_k, dim=1).values.mean(dim=1)
        else:
            image_probs = region_probs.max(dim=1).values
        return torch.logit(image_probs.clamp(1e-6, 1.0 - 1e-6))

    def _pool_image_logits(self, region_logits: torch.Tensor) -> torch.Tensor:
        if self.group_pooling == "none":
            return self._pool_region_logits(region_logits)
        portrait_logits = self._pool_region_logits(
            region_logits[:, self.portrait_indices]
        )
        text_logits = self._pool_region_logits(region_logits[:, self.text_indices])
        group_logits = torch.stack([portrait_logits, text_logits], dim=1)
        if self.group_pooling == "two_branch_affine_noisy_or":
            group_logits = (
                group_logits * self.group_logit_log_scale.exp()[None, :]
                + self.group_logit_bias[None, :]
            )
            return noisy_or_logits(group_logits, dim=1)
        raise ValueError(f"Unknown group pooling: {self.group_pooling}")

    def forward(self, images: torch.Tensor) -> dict[str, torch.Tensor]:
        if images.ndim != 5:
            raise ValueError(
                "RegionMILModel expects [B, 6, C, H, W] input, "
                f"got {tuple(images.shape)}"
            )
        batch_size, region_count, channels, height, width = images.shape
        if region_count != self.patch_count:
            raise ValueError(f"Expected {self.patch_count} patches, got {region_count}")

        flat_images = images.reshape(batch_size * region_count, channels, height, width)
        flat_images = _resize_patch_batch(flat_images, self.patch_resize)
        features = self.backbone(flat_images)
        region_features = features.reshape(batch_size, region_count, *features.shape[1:])
        flat_features = region_features.reshape(
            batch_size * region_count,
            *features.shape[1:],
        )

        common_region_logits = self.common_head(flat_features).view(
            batch_size,
            region_count,
        )
        region_logits = common_region_logits.clone()
        portrait_features = region_features[:, self.portrait_indices].reshape(
            batch_size * len(self.portrait_indices),
            *features.shape[1:],
        )
        text_features = region_features[:, self.text_indices].reshape(
            batch_size * len(self.text_indices),
            *features.shape[1:],
        )
        region_logits[:, self.portrait_indices] += self.portrait_head(
            portrait_features
        ).view(batch_size, len(self.portrait_indices))
        text_logits = self.text_head(text_features).view(
            batch_size,
            len(self.text_indices),
        ).to(region_logits.dtype)
        if self.text_head_replaces_common:
            region_logits[:, self.text_indices] = text_logits
        else:
            region_logits[:, self.text_indices] += text_logits

        region_probs = torch.sigmoid(region_logits.float())
        image_logits = self._pool_image_logits(region_logits)
        image_probs = torch.sigmoid(image_logits.float())
        return {
            "image_logits": image_logits,
            "logits": image_logits,
            "image_probs": image_probs,
            "local_mil_probs": image_probs,
            "global_probs": image_probs,
            "region_logits": region_logits,
            "region_probs": region_probs,
        }


class DualBackboneRegionMILModel(nn.Module):
    """Region MIL with EdgeNeXt portrait/head patches and ConvNeXt text patches."""

    def __init__(
        self,
        text_backbone_name: str = "convnext_tiny.fb_in1k",
        portrait_backbone_name: str = "edgenext_base",
        pretrained: bool = True,
        in_chans: int = 3,
        pooling: str = "noisy_or",
        top_k: int = 2,
        head_dropout: float = 0.0,
        text_head_type: str = "stripe",
        text_stripes: int = 4,
        text_top_k: int = 2,
        text_aggregation: str = "topk_mean",
        text_resize: tuple[int, int] | None = None,
        portrait_resize: tuple[int, int] | None = (512, 512),
        patch_count: int = 6,
        portrait_indices: tuple[int, ...] = (0, 3),
        prefer_url_weights: bool = True,
        weights_cache_dir: str | Path | None = "outputs/shared/model_cache",
    ) -> None:
        super().__init__()
        if patch_count != 6:
            raise ValueError("DualBackboneRegionMILModel currently expects 6 patches")
        if pooling not in {"noisy_or", "topk_mean", "max"}:
            raise ValueError(f"Unknown MIL pooling: {pooling}")
        self.patch_count = patch_count
        self.pooling = pooling
        self.top_k = max(1, int(top_k))
        self.text_resize = text_resize
        self.portrait_resize = portrait_resize
        self.portrait_indices = tuple(int(index) for index in portrait_indices)
        self.text_indices = tuple(
            index for index in range(patch_count) if index not in self.portrait_indices
        )
        self.text_backbone = TimmFeatureBackbone(
            model_name=text_backbone_name,
            pretrained=pretrained,
            in_chans=in_chans,
            prefer_url_weights=prefer_url_weights,
            weights_cache_dir=weights_cache_dir,
        )
        self.portrait_backbone = TimmFeatureBackbone(
            model_name=portrait_backbone_name,
            pretrained=pretrained,
            in_chans=in_chans,
            prefer_url_weights=prefer_url_weights,
            weights_cache_dir=weights_cache_dir,
        )
        text_dim = self._infer_feature_dim(
            self.text_backbone,
            in_chans,
            self.text_resize or (480, 512),
        )
        portrait_dim = self._infer_feature_dim(
            self.portrait_backbone,
            in_chans,
            self.portrait_resize or (480, 512),
        )
        self.text_common_head = GapLogitHead(text_dim, dropout=head_dropout)
        if text_head_type == "stripe":
            self.text_head = StripeTextHead(
                text_dim,
                stripes=text_stripes,
                top_k=text_top_k,
                aggregation=text_aggregation,
                dropout=head_dropout,
            )
        elif text_head_type == "gap":
            self.text_head = GapLogitHead(text_dim, dropout=head_dropout)
        else:
            raise ValueError(f"Unknown text head type: {text_head_type}")
        self.portrait_head = GapLogitHead(portrait_dim, dropout=head_dropout)

    @staticmethod
    def _infer_feature_dim(
        backbone: TimmFeatureBackbone,
        in_chans: int,
        input_size: tuple[int, int],
    ) -> int:
        was_training = backbone.training
        backbone.eval()
        with torch.inference_mode():
            dummy = torch.zeros(1, in_chans, *input_size)
            features = backbone(dummy)
        backbone.train(was_training)
        return int(features.shape[1])

    def _pool_region_logits(self, region_logits: torch.Tensor) -> torch.Tensor:
        if self.pooling == "noisy_or":
            log_not_attack = F.logsigmoid(-region_logits.float()).sum(dim=1)
            log_not_attack = torch.minimum(
                log_not_attack,
                torch.full_like(log_not_attack, -1e-6),
            )
            log_attack = torch.log(-torch.expm1(log_not_attack))
            return log_attack - log_not_attack
        region_probs = torch.sigmoid(region_logits.float())
        if self.pooling == "topk_mean":
            top_k = min(self.top_k, region_probs.shape[1])
            image_probs = region_probs.topk(top_k, dim=1).values.mean(dim=1)
        else:
            image_probs = region_probs.max(dim=1).values
        return torch.logit(image_probs.clamp(1e-6, 1.0 - 1e-6))

    def forward(self, images: torch.Tensor) -> dict[str, torch.Tensor]:
        if images.ndim != 5:
            raise ValueError(
                "DualBackboneRegionMILModel expects [B, 6, C, H, W] input, "
                f"got {tuple(images.shape)}"
            )
        batch_size, region_count, channels, height, width = images.shape
        if region_count != self.patch_count:
            raise ValueError(f"Expected {self.patch_count} patches, got {region_count}")

        portrait_images = images[:, self.portrait_indices].reshape(
            batch_size * len(self.portrait_indices),
            channels,
            height,
            width,
        )
        text_images = images[:, self.text_indices].reshape(
            batch_size * len(self.text_indices),
            channels,
            height,
            width,
        )
        portrait_features = self.portrait_backbone(
            _resize_patch_batch(portrait_images, self.portrait_resize)
        )
        text_features = self.text_backbone(
            _resize_patch_batch(text_images, self.text_resize)
        )

        portrait_logits = self.portrait_head(portrait_features).view(
            batch_size,
            len(self.portrait_indices),
        )
        text_logits = (
            self.text_common_head(text_features) + self.text_head(text_features)
        ).view(batch_size, len(self.text_indices))
        region_logits = torch.zeros(
            batch_size,
            region_count,
            device=images.device,
            dtype=portrait_logits.dtype,
        )
        region_logits[:, self.portrait_indices] = portrait_logits
        region_logits[:, self.text_indices] = text_logits.to(region_logits.dtype)

        region_probs = torch.sigmoid(region_logits.float())
        image_logits = self._pool_region_logits(region_logits)
        image_probs = torch.sigmoid(image_logits.float())
        return {
            "image_logits": image_logits,
            "logits": image_logits,
            "image_probs": image_probs,
            "local_mil_probs": image_probs,
            "global_probs": image_probs,
            "region_logits": region_logits,
            "region_probs": region_probs,
        }


def build_model_from_config(
    model_config: dict[str, Any],
    pretrained_override: bool | None = None,
) -> nn.Module:
    """Build either the legacy image classifier or the highres MIL model."""

    model_type = str(model_config.get("type", "convnext")).lower()
    pretrained = bool(model_config.get("pretrained", True))
    if pretrained_override is not None:
        pretrained = pretrained_override

    if model_type in {"convnext", "image_classifier"}:
        return build_convnext_tiny(
            model_name=str(model_config.get("name", "convnext_tiny.fb_in1k")),
            pretrained=pretrained,
            in_chans=int(model_config.get("in_chans", 3)),
            num_classes=int(model_config.get("num_classes", 1)),
            drop_rate=float(model_config.get("drop_rate", 0.0)),
            weights_cache_dir=model_config.get(
                "weights_cache_dir",
                "outputs/shared/model_cache",
            ),
        )
    if model_type in {"region_mil", "highres_patch_mil"}:
        mil_config = model_config.get("mil", {})
        portrait_config = mil_config.get("portrait_head", {})
        text_config = mil_config.get("text_head", {})
        return RegionMILModel(
            backbone_name=str(model_config.get("name", "convnext_tiny.fb_in1k")),
            pretrained=pretrained,
            in_chans=int(model_config.get("in_chans", 3)),
            pooling=str(mil_config.get("pooling", "noisy_or")),
            top_k=int(mil_config.get("top_k", 2)),
            head_dropout=float(mil_config.get("head_dropout", 0.0)),
            portrait_head_type=str(portrait_config.get("type", "gap")),
            portrait_grid=_optional_grid(portrait_config.get("grid")),
            portrait_top_k=int(portrait_config.get("top_k", 2)),
            portrait_aggregation=str(
                portrait_config.get("aggregation", "topk_mean")
            ),
            text_head_type=str(text_config.get("type", "stripe")),
            text_stripes=int(text_config.get("stripes", 4)),
            text_top_k=int(text_config.get("top_k", 2)),
            text_aggregation=str(text_config.get("aggregation", "topk_mean")),
            residual_alpha=float(mil_config.get("residual_alpha", 0.25)),
            patch_resize=_optional_size(mil_config.get("patch_resize")),
            group_pooling=str(mil_config.get("group_pooling", "none")),
            weights_cache_dir=model_config.get(
                "weights_cache_dir",
                "outputs/shared/model_cache",
            ),
        )
    if model_type in {"region_mil_dual_backbone", "dual_backbone_region_mil"}:
        mil_config = model_config.get("mil", {})
        text_config = mil_config.get("text_head", {})
        return DualBackboneRegionMILModel(
            text_backbone_name=str(
                model_config.get("text_backbone", "convnext_tiny.fb_in1k")
            ),
            portrait_backbone_name=str(
                model_config.get("portrait_backbone", "edgenext_base")
            ),
            pretrained=pretrained,
            in_chans=int(model_config.get("in_chans", 3)),
            pooling=str(mil_config.get("pooling", "noisy_or")),
            top_k=int(mil_config.get("top_k", 2)),
            head_dropout=float(mil_config.get("head_dropout", 0.0)),
            text_head_type=str(text_config.get("type", "stripe")),
            text_stripes=int(text_config.get("stripes", 4)),
            text_top_k=int(text_config.get("top_k", 2)),
            text_aggregation=str(text_config.get("aggregation", "topk_mean")),
            text_resize=_optional_size(mil_config.get("text_resize")),
            portrait_resize=_optional_size(
                mil_config.get("portrait_resize", (512, 512))
            ),
            weights_cache_dir=model_config.get(
                "weights_cache_dir",
                "outputs/shared/model_cache",
            ),
        )
    raise ValueError(f"Unknown model type: {model_type}")
