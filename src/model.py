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

    return _build_timm_model(
        model_name=model_name,
        pretrained=pretrained,
        in_chans=in_chans,
        num_classes=num_classes,
        drop_rate=drop_rate,
        prefer_url_weights=prefer_url_weights,
        weights_cache_dir=weights_cache_dir,
    )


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
        # Some timm backbones return ConvNeXt-style NHWC features. Channel
        # width is normally larger than both spatial dimensions, even when a
        # high-resolution input makes H or W greater than 16.
        if features.shape[-1] > max(features.shape[1], features.shape[2]):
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
        size = (value, value)
    if isinstance(value, (list, tuple)) and len(value) == 2:
        size = (int(value[0]), int(value[1]))
    elif not isinstance(value, int):
        raise ValueError(f"Expected optional size as int or pair, got {value!r}")
    if min(size) <= 0:
        raise ValueError(f"Size values must be positive, got {size!r}")
    return size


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
        return aggregate_logits(stripe_logits, self.aggregation, self.top_k)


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
        return aggregate_logits(candidate_logits, self.aggregation, self.top_k)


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
        return aggregate_logits(cell_logits, self.aggregation, self.top_k)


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


def aggregate_logits(
    logits: torch.Tensor,
    aggregation: str,
    top_k: int,
    dim: int = 1,
) -> torch.Tensor:
    """Aggregate candidate logits with the shared local-head policy."""

    if aggregation == "noisy_or":
        return noisy_or_logits(logits, dim=dim)
    if aggregation == "max":
        return logits.max(dim=dim).values
    count = min(max(1, int(top_k)), logits.shape[dim])
    return logits.topk(count, dim=dim).values.mean(dim=dim)


def _partition_patch_indices(
    patch_count: int,
    portrait_indices: tuple[int, ...],
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Validate and partition portrait/text patch indices."""

    portrait = tuple(int(index) for index in portrait_indices)
    if len(set(portrait)) != len(portrait):
        raise ValueError("portrait_indices must not contain duplicates")
    if not portrait or any(index < 0 or index >= patch_count for index in portrait):
        raise ValueError(
            f"portrait_indices must be non-empty and within [0, {patch_count})"
        )
    text = tuple(index for index in range(patch_count) if index not in portrait)
    if not text:
        raise ValueError("At least one text patch is required")
    return portrait, text


def _optional_grid(value: Any) -> tuple[int, int]:
    """Parse grid config values as ``[rows, columns]``."""

    if value is None:
        return (2, 2)
    if isinstance(value, int):
        return (value, value)
    if isinstance(value, (list, tuple)) and len(value) == 2:
        return (int(value[0]), int(value[1]))
    raise ValueError(f"Expected grid as int or pair, got {value!r}")


def _optional_indices(value: Any, default: tuple[int, ...]) -> tuple[int, ...]:
    """Parse an optional sequence of patch indices."""

    if value is None:
        return default
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"Expected patch indices as a sequence, got {value!r}")
    return tuple(int(index) for index in value)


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
        type_conditioned_affine: bool = False,
        type_count: int = 0,
        default_type_id: int = 0,
        patch_count: int = 6,
        portrait_indices: tuple[int, ...] = (0, 3),
        region_dropout_p: float = 0.0,
        head_residual_dropout_p: float = 0.0,
        portrait_head_residual_dropout_p: float | None = None,
        text_head_residual_dropout_p: float | None = None,
        head_residual_dropout_granularity: str = "patch",
        head_residual_inference_scale: float = 1.0,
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
        self.type_conditioned_affine = bool(type_conditioned_affine)
        self.type_count = int(type_count)
        self.default_type_id = int(default_type_id)
        self.region_dropout_p = float(region_dropout_p)
        if not 0.0 <= self.region_dropout_p < 1.0:
            raise ValueError("region_dropout_p must be in [0, 1)")
        self.head_residual_dropout_p = float(head_residual_dropout_p)
        if not 0.0 <= self.head_residual_dropout_p < 1.0:
            raise ValueError("head_residual_dropout_p must be in [0, 1)")
        self.portrait_head_residual_dropout_p = float(
            self.head_residual_dropout_p
            if portrait_head_residual_dropout_p is None
            else portrait_head_residual_dropout_p
        )
        self.text_head_residual_dropout_p = float(
            self.head_residual_dropout_p
            if text_head_residual_dropout_p is None
            else text_head_residual_dropout_p
        )
        for name, probability in (
            ("portrait_head_residual_dropout_p", self.portrait_head_residual_dropout_p),
            ("text_head_residual_dropout_p", self.text_head_residual_dropout_p),
        ):
            if not 0.0 <= probability < 1.0:
                raise ValueError(f"{name} must be in [0, 1)")
        self.head_residual_dropout_granularity = str(
            head_residual_dropout_granularity
        )
        if self.head_residual_dropout_granularity not in {"patch", "group"}:
            raise ValueError(
                "head_residual_dropout_granularity must be 'patch' or 'group'"
            )
        self.head_residual_inference_scale = float(head_residual_inference_scale)
        if not 0.0 <= self.head_residual_inference_scale <= 1.0:
            raise ValueError("head_residual_inference_scale must be in [0, 1]")
        if self.type_conditioned_affine and self.type_count <= 0:
            raise ValueError("type_count must be positive with type-conditioned affine")
        if self.type_conditioned_affine and not 0 <= self.default_type_id < self.type_count:
            raise ValueError("default_type_id must be in [0, type_count)")
        self.portrait_indices, self.text_indices = _partition_patch_indices(
            patch_count,
            portrait_indices,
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
        if self.type_conditioned_affine:
            self.type_portrait_log_scale = nn.Parameter(torch.zeros(self.type_count))
            self.type_portrait_bias = nn.Parameter(torch.zeros(self.type_count))
            self.type_text_log_scale = nn.Parameter(torch.zeros(self.type_count))
            self.type_text_bias = nn.Parameter(torch.zeros(self.type_count))

    def _infer_feature_dim(self, in_chans: int) -> int:
        was_training = self.backbone.training
        self.backbone.eval()
        height, width = self.patch_resize or (480, 512)
        with torch.inference_mode():
            dummy = torch.zeros(1, in_chans, height, width)
            features = self.backbone(dummy)
        self.backbone.train(was_training)
        return int(features.shape[1])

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

    def _apply_region_dropout(self, region_logits: torch.Tensor) -> torch.Tensor:
        """Drop local evidence during training while retaining each semantic group."""

        if not self.training or self.region_dropout_p <= 0.0:
            return region_logits
        mask = torch.rand_like(region_logits.float()) < self.region_dropout_p
        for indices in (self.portrait_indices, self.text_indices):
            group_mask = mask[:, indices]
            fully_dropped = group_mask.all(dim=1)
            if bool(fully_dropped.any()):
                rows = fully_dropped.nonzero(as_tuple=False).flatten()
                keep_offsets = torch.randint(
                    len(indices),
                    (rows.numel(),),
                    device=region_logits.device,
                )
                keep_columns = torch.tensor(
                    indices,
                    device=region_logits.device,
                    dtype=torch.long,
                )[keep_offsets]
                mask[rows, keep_columns] = False
        return region_logits.masked_fill(mask, -20.0)

    def _combine_common_and_specialized_logits(
        self,
        common_logits: torch.Tensor,
        specialized_logits: torch.Tensor,
        *,
        replaces_common: bool = False,
        dropout_p: float | None = None,
    ) -> torch.Tensor:
        """Combine heads while optionally retaining only the shared evidence."""

        if common_logits.shape != specialized_logits.shape:
            raise ValueError("common and specialized logits must have matching shapes")
        combined = (
            specialized_logits
            if replaces_common
            else common_logits + specialized_logits
        )
        if not self.training:
            inference_scale = float(
                getattr(self, "head_residual_inference_scale", 1.0)
            )
            # Preserve the pre-scaling inference arithmetic exactly at the
            # default scale.  Rewriting ``combined`` as
            # ``common + (combined - common)`` is mathematically identical,
            # but changes fp16 rounding and therefore alters legacy E050
            # predictions slightly.
            if inference_scale == 1.0:
                return combined
            return common_logits + inference_scale * (combined - common_logits)
        probability = float(
            getattr(self, "head_residual_dropout_p", 0.0)
            if dropout_p is None
            else dropout_p
        )
        if probability <= 0.0:
            return combined
        granularity = getattr(self, "head_residual_dropout_granularity", "patch")
        mask_shape = (
            (specialized_logits.shape[0], 1)
            if granularity == "group"
            else specialized_logits.shape
        )
        drop_mask = torch.rand(
            mask_shape,
            device=specialized_logits.device,
            dtype=torch.float32,
        ) < probability
        drop_mask = drop_mask.expand_as(specialized_logits)
        return torch.where(drop_mask, common_logits, combined)

    def _compute_group_logits(self, region_logits: torch.Tensor) -> torch.Tensor:
        """Return calibrated portrait/text group logits for two-branch pooling."""

        portrait_logits = self._pool_region_logits(
            region_logits[:, self.portrait_indices]
        )
        text_logits = self._pool_region_logits(region_logits[:, self.text_indices])
        group_logits = torch.stack([portrait_logits, text_logits], dim=1)
        if self.group_pooling == "two_branch_affine_noisy_or":
            return (
                group_logits * self.group_logit_log_scale.exp()[None, :]
                + self.group_logit_bias[None, :]
            )
        return group_logits

    def type_regularization(self) -> torch.Tensor:
        """Return the small identity-preserving regularizer for type affine terms."""

        if not self.type_conditioned_affine:
            return next(self.parameters()).sum() * 0.0
        return (
            self.type_portrait_log_scale.square().mean()
            + self.type_portrait_bias.square().mean()
            + self.type_text_log_scale.square().mean()
            + self.type_text_bias.square().mean()
        )

    def _resolve_type_ids(
        self,
        type_ids: torch.Tensor | None,
        batch_size: int,
        device: torch.device,
    ) -> torch.Tensor:
        if type_ids is None:
            return torch.full(
                (batch_size,), self.default_type_id, dtype=torch.long, device=device
            )
        resolved = type_ids.to(device=device, dtype=torch.long).reshape(-1)
        if resolved.numel() != batch_size:
            raise ValueError("type_ids must have one value per input image")
        valid = (resolved >= 0) & (resolved < self.type_count)
        return torch.where(valid, resolved, torch.full_like(resolved, self.default_type_id))

    def forward(
        self,
        images: torch.Tensor,
        type_ids: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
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
        portrait_features = region_features[:, self.portrait_indices].reshape(
            batch_size * len(self.portrait_indices),
            *features.shape[1:],
        )
        text_features = region_features[:, self.text_indices].reshape(
            batch_size * len(self.text_indices),
            *features.shape[1:],
        )
        portrait_logits = self.portrait_head(
            portrait_features
        ).view(batch_size, len(self.portrait_indices))
        region_logits = common_region_logits.clone()
        region_logits[:, self.portrait_indices] = (
            self._combine_common_and_specialized_logits(
                common_region_logits[:, self.portrait_indices],
                portrait_logits,
                dropout_p=self.portrait_head_residual_dropout_p,
            )
        )
        text_logits = self.text_head(text_features).view(
            batch_size,
            len(self.text_indices),
        ).to(region_logits.dtype)
        region_logits[:, self.text_indices] = (
            self._combine_common_and_specialized_logits(
                common_region_logits[:, self.text_indices],
                text_logits,
                replaces_common=self.text_head_replaces_common,
                dropout_p=self.text_head_residual_dropout_p,
            )
        )

        region_logits = self._apply_region_dropout(region_logits)

        region_probs = torch.sigmoid(region_logits.float())
        type_affine: dict[str, torch.Tensor] = {}
        if self.group_pooling == "none":
            group_logits = None
            image_logits = self._pool_region_logits(region_logits)
        else:
            group_logits = self._compute_group_logits(region_logits)
            calibrated_group_logits = group_logits
            if self.type_conditioned_affine:
                resolved_type_ids = self._resolve_type_ids(
                    type_ids, batch_size, group_logits.device
                )
                portrait_log_scale = self.type_portrait_log_scale[resolved_type_ids]
                portrait_bias = self.type_portrait_bias[resolved_type_ids]
                text_log_scale = self.type_text_log_scale[resolved_type_ids]
                text_bias = self.type_text_bias[resolved_type_ids]
                calibrated_group_logits = torch.stack(
                    [
                        portrait_log_scale.exp() * group_logits[:, 0] + portrait_bias,
                        text_log_scale.exp() * group_logits[:, 1] + text_bias,
                    ],
                    dim=1,
                )
                type_affine = {
                    "type_ids": resolved_type_ids,
                    "portrait_group_calibrated_logits": calibrated_group_logits[:, 0],
                    "text_group_calibrated_logits": calibrated_group_logits[:, 1],
                    "type_portrait_log_scale": portrait_log_scale,
                    "type_portrait_bias": portrait_bias,
                    "type_text_log_scale": text_log_scale,
                    "type_text_bias": text_bias,
                }
            image_logits = noisy_or_logits(calibrated_group_logits, dim=1)
        image_probs = torch.sigmoid(image_logits.float())
        output = {
            "image_logits": image_logits,
            "logits": image_logits,
            "image_probs": image_probs,
            "local_mil_probs": image_probs,
            "global_probs": image_probs,
            "region_logits": region_logits,
            "region_probs": region_probs,
        }
        if group_logits is not None:
            output.update(
                {
                    "group_logits": group_logits,
                    "portrait_group_logits": group_logits[:, 0],
                    "text_group_logits": group_logits[:, 1],
                }
            )
        output.update(type_affine)
        return output


class PortraitTextStripMILModel(nn.Module):
    """E035: two E034 portrait patches plus six right-side text strips."""

    def __init__(
        self,
        backbone_name: str = "convnext_tiny.fb_in1k",
        pretrained: bool = True,
        in_chans: int = 3,
        head_dropout: float = 0.0,
        group_pooling: str = "two_branch_affine_noisy_or",
        type_conditioned_affine: bool = False,
        type_count: int = 0,
        default_type_id: int = 0,
        prefer_url_weights: bool = True,
        weights_cache_dir: str | Path | None = "outputs/shared/model_cache",
    ) -> None:
        super().__init__()
        if group_pooling != "two_branch_affine_noisy_or":
            raise ValueError("PortraitTextStripMILModel requires two-branch noisy-or")
        self.group_pooling = group_pooling
        self.type_conditioned_affine = bool(type_conditioned_affine)
        self.type_count = int(type_count)
        self.default_type_id = int(default_type_id)
        if self.type_conditioned_affine and self.type_count <= 0:
            raise ValueError("type_count must be positive with type-conditioned affine")
        if self.type_conditioned_affine and not 0 <= self.default_type_id < self.type_count:
            raise ValueError("default_type_id must be in [0, type_count)")
        self.backbone = TimmFeatureBackbone(
            model_name=backbone_name,
            pretrained=pretrained,
            in_chans=in_chans,
            prefer_url_weights=prefer_url_weights,
            weights_cache_dir=weights_cache_dir,
        )
        feature_dim = self._infer_feature_dim(in_chans)
        # This is the requested text GAP -> Linear head. It is shared with the
        # E034 portrait common branch so all compatible E034 weights transfer.
        self.common_head = GapLogitHead(feature_dim, dropout=head_dropout)
        self.portrait_head = GapLogitHead(feature_dim, dropout=head_dropout)
        self.group_logit_log_scale = nn.Parameter(torch.zeros(2))
        self.group_logit_bias = nn.Parameter(torch.zeros(2))
        if self.type_conditioned_affine:
            self.type_portrait_log_scale = nn.Parameter(torch.zeros(self.type_count))
            self.type_portrait_bias = nn.Parameter(torch.zeros(self.type_count))
            self.type_text_log_scale = nn.Parameter(torch.zeros(self.type_count))
            self.type_text_bias = nn.Parameter(torch.zeros(self.type_count))

    def _infer_feature_dim(self, in_chans: int) -> int:
        was_training = self.backbone.training
        self.backbone.eval()
        with torch.inference_mode():
            features = self.backbone(torch.zeros(1, in_chans, 480, 512))
        self.backbone.train(was_training)
        return int(features.shape[1])

    def type_regularization(self) -> torch.Tensor:
        if not self.type_conditioned_affine:
            return next(self.parameters()).sum() * 0.0
        return (
            self.type_portrait_log_scale.square().mean()
            + self.type_portrait_bias.square().mean()
            + self.type_text_log_scale.square().mean()
            + self.type_text_bias.square().mean()
        )

    def _resolve_type_ids(
        self,
        type_ids: torch.Tensor | None,
        batch_size: int,
        device: torch.device,
    ) -> torch.Tensor:
        if type_ids is None:
            return torch.full(
                (batch_size,), self.default_type_id, dtype=torch.long, device=device
            )
        resolved = type_ids.to(device=device, dtype=torch.long).reshape(-1)
        if resolved.numel() != batch_size:
            raise ValueError("type_ids must have one value per input image")
        valid = (resolved >= 0) & (resolved < self.type_count)
        return torch.where(valid, resolved, torch.full_like(resolved, self.default_type_id))

    @staticmethod
    def _validate_inputs(images: Any) -> tuple[torch.Tensor, torch.Tensor]:
        if not isinstance(images, dict):
            raise TypeError("PortraitTextStripMILModel expects a portrait/text image dict")
        portraits = images.get("portrait")
        text = images.get("text")
        if not isinstance(portraits, torch.Tensor) or not isinstance(text, torch.Tensor):
            raise TypeError("Portrait/text inputs must be tensors")
        if portraits.ndim != 5 or text.ndim != 5:
            raise ValueError("Portrait/text inputs must have shape [B, N, C, H, W]")
        if portraits.shape[1] != 2 or text.shape[1] != 6 or portraits.shape[0] != text.shape[0]:
            raise ValueError("E035 expects two portrait patches and six text strips")
        return portraits, text

    def forward(
        self,
        images: dict[str, torch.Tensor],
        type_ids: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        portraits, text = self._validate_inputs(images)
        batch_size, _, channels, portrait_height, portrait_width = portraits.shape
        _, _, _, text_height, text_width = text.shape
        portrait_features = self.backbone(
            portraits.reshape(batch_size * 2, channels, portrait_height, portrait_width)
        )
        text_features = self.backbone(
            text.reshape(batch_size * 6, channels, text_height, text_width)
        )
        portrait_logits = (
            self.common_head(portrait_features) + self.portrait_head(portrait_features)
        ).view(batch_size, 2)
        text_logits = self.common_head(text_features).view(batch_size, 6)
        region_logits = torch.cat([portrait_logits, text_logits], dim=1)
        group_logits = torch.stack(
            [
                noisy_or_logits(portrait_logits, dim=1),
                noisy_or_logits(text_logits, dim=1),
            ],
            dim=1,
        )
        group_logits = (
            group_logits * self.group_logit_log_scale.exp()[None, :]
            + self.group_logit_bias[None, :]
        )
        calibrated_group_logits = group_logits
        type_affine: dict[str, torch.Tensor] = {}
        if self.type_conditioned_affine:
            resolved_type_ids = self._resolve_type_ids(
                type_ids, batch_size, group_logits.device
            )
            portrait_log_scale = self.type_portrait_log_scale[resolved_type_ids]
            portrait_bias = self.type_portrait_bias[resolved_type_ids]
            text_log_scale = self.type_text_log_scale[resolved_type_ids]
            text_bias = self.type_text_bias[resolved_type_ids]
            calibrated_group_logits = torch.stack(
                [
                    portrait_log_scale.exp() * group_logits[:, 0] + portrait_bias,
                    text_log_scale.exp() * group_logits[:, 1] + text_bias,
                ],
                dim=1,
            )
            type_affine = {
                "type_ids": resolved_type_ids,
                "portrait_group_calibrated_logits": calibrated_group_logits[:, 0],
                "text_group_calibrated_logits": calibrated_group_logits[:, 1],
                "type_portrait_log_scale": portrait_log_scale,
                "type_portrait_bias": portrait_bias,
                "type_text_log_scale": text_log_scale,
                "type_text_bias": text_bias,
            }
        image_logits = noisy_or_logits(calibrated_group_logits, dim=1)
        image_probs = torch.sigmoid(image_logits.float())
        output = {
            "image_logits": image_logits,
            "logits": image_logits,
            "image_probs": image_probs,
            "local_mil_probs": image_probs,
            "global_probs": image_probs,
            "region_logits": region_logits,
            "region_probs": torch.sigmoid(region_logits.float()),
            "group_logits": group_logits,
            "portrait_group_logits": group_logits[:, 0],
            "text_group_logits": group_logits[:, 1],
        }
        output.update(type_affine)
        return output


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
        self.portrait_indices, self.text_indices = _partition_patch_indices(
            patch_count,
            portrait_indices,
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
            return noisy_or_logits(region_logits, dim=1)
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
            prefer_url_weights=bool(
                model_config.get("prefer_url_weights", True)
            ),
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
            type_conditioned_affine=bool(
                mil_config.get("type_conditioned_affine", False)
            ),
            type_count=int(mil_config.get("type_count", 0)),
            default_type_id=int(mil_config.get("default_type_id", 0)),
            patch_count=int(mil_config.get("patch_count", 6)),
            portrait_indices=_optional_indices(
                mil_config.get("portrait_indices"),
                (0, 3),
            ),
            region_dropout_p=float(mil_config.get("region_dropout_p", 0.0)),
            head_residual_dropout_p=float(
                mil_config.get("head_residual_dropout_p", 0.0)
            ),
            portrait_head_residual_dropout_p=(
                float(mil_config["portrait_head_residual_dropout_p"])
                if "portrait_head_residual_dropout_p" in mil_config
                else None
            ),
            text_head_residual_dropout_p=(
                float(mil_config["text_head_residual_dropout_p"])
                if "text_head_residual_dropout_p" in mil_config
                else None
            ),
            head_residual_dropout_granularity=str(
                mil_config.get("head_residual_dropout_granularity", "patch")
            ),
            head_residual_inference_scale=float(
                mil_config.get("head_residual_inference_scale", 1.0)
            ),
            prefer_url_weights=bool(
                model_config.get("prefer_url_weights", True)
            ),
            weights_cache_dir=model_config.get(
                "weights_cache_dir",
                "outputs/shared/model_cache",
            ),
        )
    if model_type in {"portrait_text_strip_mil", "e035_portrait_text_strip_mil"}:
        mil_config = model_config.get("mil", {})
        return PortraitTextStripMILModel(
            backbone_name=str(model_config.get("name", "convnext_tiny.fb_in1k")),
            pretrained=pretrained,
            in_chans=int(model_config.get("in_chans", 3)),
            head_dropout=float(mil_config.get("head_dropout", 0.0)),
            group_pooling=str(mil_config.get("group_pooling", "two_branch_affine_noisy_or")),
            type_conditioned_affine=bool(mil_config.get("type_conditioned_affine", False)),
            type_count=int(mil_config.get("type_count", 0)),
            default_type_id=int(mil_config.get("default_type_id", 0)),
            prefer_url_weights=bool(model_config.get("prefer_url_weights", True)),
            weights_cache_dir=model_config.get("weights_cache_dir", "outputs/shared/model_cache"),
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
            patch_count=int(mil_config.get("patch_count", 6)),
            portrait_indices=_optional_indices(
                mil_config.get("portrait_indices"),
                (0, 3),
            ),
            prefer_url_weights=bool(
                model_config.get("prefer_url_weights", True)
            ),
            weights_cache_dir=model_config.get(
                "weights_cache_dir",
                "outputs/shared/model_cache",
            ),
        )
    raise ValueError(f"Unknown model type: {model_type}")
