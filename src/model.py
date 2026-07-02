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
    """Text-region head with horizontal stripe top-k pooling."""

    def __init__(
        self,
        feature_dim: int,
        stripes: int = 4,
        top_k: int = 2,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.stripes = max(1, int(stripes))
        self.top_k = max(1, int(top_k))
        self.pool = nn.AdaptiveAvgPool2d((self.stripes, 1))
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.classifier = nn.Linear(feature_dim, 1)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        pooled = self.pool(features).squeeze(-1).transpose(1, 2)
        pooled = self.dropout(pooled)
        stripe_logits = self.classifier(pooled).squeeze(-1)
        top_k = min(self.top_k, stripe_logits.shape[1])
        return stripe_logits.topk(top_k, dim=1).values.mean(dim=1)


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
        text_head_type: str = "stripe",
        text_stripes: int = 4,
        text_top_k: int = 2,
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

        self.patch_count = patch_count
        self.pooling = pooling
        self.top_k = max(1, int(top_k))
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
        self.portrait_head = GapLogitHead(feature_dim, dropout=head_dropout)
        if text_head_type == "stripe":
            self.text_head = StripeTextHead(
                feature_dim,
                stripes=text_stripes,
                top_k=text_top_k,
                dropout=head_dropout,
            )
        elif text_head_type == "gap":
            self.text_head = GapLogitHead(feature_dim, dropout=head_dropout)
        else:
            raise ValueError(f"Unknown text head type: {text_head_type}")

    def _infer_feature_dim(self, in_chans: int) -> int:
        was_training = self.backbone.training
        self.backbone.eval()
        with torch.inference_mode():
            dummy = torch.zeros(1, in_chans, 480, 512)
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
                "RegionMILModel expects [B, 6, C, H, W] input, "
                f"got {tuple(images.shape)}"
            )
        batch_size, region_count, channels, height, width = images.shape
        if region_count != self.patch_count:
            raise ValueError(f"Expected {self.patch_count} patches, got {region_count}")

        flat_images = images.reshape(batch_size * region_count, channels, height, width)
        features = self.backbone(flat_images)
        region_features = features.reshape(batch_size, region_count, *features.shape[1:])
        flat_features = region_features.reshape(
            batch_size * region_count,
            *features.shape[1:],
        )

        region_logits = self.common_head(flat_features).view(batch_size, region_count)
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
        region_logits[:, self.text_indices] += self.text_head(text_features).view(
            batch_size,
            len(self.text_indices),
        )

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
        text_config = mil_config.get("text_head", {})
        return RegionMILModel(
            backbone_name=str(model_config.get("name", "convnext_tiny.fb_in1k")),
            pretrained=pretrained,
            in_chans=int(model_config.get("in_chans", 3)),
            pooling=str(mil_config.get("pooling", "noisy_or")),
            top_k=int(mil_config.get("top_k", 2)),
            head_dropout=float(mil_config.get("head_dropout", 0.0)),
            text_head_type=str(text_config.get("type", "stripe")),
            text_stripes=int(text_config.get("stripes", 4)),
            text_top_k=int(text_config.get("top_k", 2)),
            weights_cache_dir=model_config.get(
                "weights_cache_dir",
                "outputs/shared/model_cache",
            ),
        )
    raise ValueError(f"Unknown model type: {model_type}")
