"""Model builders for FREUID baselines."""

from __future__ import annotations

from pathlib import Path

import torch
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
