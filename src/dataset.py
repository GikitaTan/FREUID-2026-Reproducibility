"""Dataset definitions and image path handling for FREUID.

The extracted competition files currently use duplicated directory names, for
example ``data/train/train/<id>.jpeg`` while the CSV stores
``train/<id>.jpeg``. Keep path resolution in this module so the rest of the
training code does not depend on the extraction layout.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset


ImageTransform = Callable[[Image.Image], Any]


@dataclass(frozen=True)
class DatasetSplit:
    """Train and validation metadata produced by a reproducible split."""

    train: pd.DataFrame
    validation: pd.DataFrame


def resolve_image_path(data_root: Path, csv_image_path: str) -> Path:
    """Resolve a CSV image path without changing the original data layout.

    The first candidate is the conventional ``data_root / csv_image_path``.
    The second candidate supports the currently observed nested extraction:
    ``data/train/train/file.jpeg``.
    """

    relative_path = Path(csv_image_path)
    candidates = [
        data_root / relative_path,
        data_root / relative_path.parent / relative_path,
    ]

    for candidate in candidates:
        if candidate.is_file():
            return candidate

    tried = ", ".join(str(path) for path in candidates)
    raise FileNotFoundError(f"Could not resolve image path. Tried: {tried}")


class FREUIDDataset(Dataset):
    """CSV-backed image dataset for training or validation.

    Args:
        csv_path: Metadata CSV containing at least an ``image_path`` column.
        data_root: Root directory that contains the extracted competition data.
        transform: Optional image transform. It may return a Tensor or another
            object expected by the caller.
        label_column: Label column name. Set to ``None`` for unlabeled data.

    Label semantics are deliberately not encoded here until the competition
    documentation confirms which value represents an attack.
    """

    def __init__(
        self,
        csv_path: str | Path | None = None,
        data_root: str | Path = "data",
        transform: Optional[ImageTransform] = None,
        label_column: Optional[str] = "label",
        frame: Optional[pd.DataFrame] = None,
    ) -> None:
        if (csv_path is None) == (frame is None):
            raise ValueError("Provide exactly one of csv_path or frame")

        self.csv_path = Path(csv_path) if csv_path is not None else None
        self.data_root = Path(data_root)
        self.transform = transform
        self.label_column = label_column
        self.frame = (
            pd.read_csv(self.csv_path)
            if self.csv_path is not None
            else frame.copy().reset_index(drop=True)
        )

        if "image_path" not in self.frame.columns:
            raise ValueError(f"{self.csv_path} has no 'image_path' column")
        if label_column is not None and label_column not in self.frame.columns:
            raise ValueError(
                f"{self.csv_path} has no requested label column "
                f"'{label_column}'"
            )

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.frame.iloc[index]
        image_path = resolve_image_path(
            self.data_root,
            str(row["image_path"]),
        )

        with Image.open(image_path) as image_file:
            image = image_file.convert("RGB")

        if self.transform is not None:
            image = self.transform(image)

        item: dict[str, Any] = {
            "id": str(row["id"]),
            "image": image,
            "image_path": str(image_path),
        }
        if self.label_column is not None:
            item["label"] = torch.tensor(
                float(row[self.label_column]),
                dtype=torch.float32,
            )
        for metadata_column in ("type", "is_digital"):
            if metadata_column in row.index:
                item[metadata_column] = row[metadata_column]

        return item


class CachedGreenNoiseDataset(Dataset):
    """Dataset backed by EdgeDoc [green, Noiseprint++] NPZ cache files."""

    def __init__(
        self,
        frame: pd.DataFrame,
        cache_dir: str | Path,
        image_size: int,
        label_column: Optional[str] = "label",
        mean: tuple[float, float] = (0.5, 0.0),
        std: tuple[float, float] = (0.25, 1.0),
    ) -> None:
        self.frame = frame.copy().reset_index(drop=True)
        self.cache_dir = Path(cache_dir)
        self.image_size = int(image_size)
        self.label_column = label_column
        self.mean = torch.tensor(mean, dtype=torch.float32).view(2, 1, 1)
        self.std = torch.tensor(std, dtype=torch.float32).view(2, 1, 1)

        if "id" not in self.frame.columns:
            raise ValueError("frame has no 'id' column")
        if label_column is not None and label_column not in self.frame.columns:
            raise ValueError(f"frame has no requested label column '{label_column}'")

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.frame.iloc[index]
        image_id = str(row["id"])
        cache_path = self.cache_dir / f"{image_id}.npz"
        if not cache_path.is_file():
            raise FileNotFoundError(f"Cached input not found: {cache_path}")

        with np.load(cache_path, allow_pickle=False) as archive:
            array = archive["input"].astype(np.float32)
        image = torch.from_numpy(array)
        if image.ndim != 3 or image.shape[0] != 2:
            raise ValueError(f"Expected [2,H,W] cache in {cache_path}, got {tuple(image.shape)}")

        if self.image_size > 0:
            image = F.interpolate(
                image.unsqueeze(0),
                size=(self.image_size, self.image_size),
                mode="bilinear",
                align_corners=False,
            ).squeeze(0)
        image = (image - self.mean) / self.std

        item: dict[str, Any] = {
            "id": image_id,
            "image": image,
            "image_path": str(cache_path),
        }
        if self.label_column is not None:
            item["label"] = torch.tensor(
                float(row[self.label_column]),
                dtype=torch.float32,
            )
        for metadata_column in ("type", "is_digital"):
            if metadata_column in row.index:
                item[metadata_column] = row[metadata_column]
        return item


def letterbox_image(
    image: Image.Image,
    size: tuple[int, int],
    fill: tuple[int, int, int] = (255, 255, 255),
) -> Image.Image:
    """Resize an image into a fixed canvas while preserving aspect ratio."""

    target_width, target_height = size
    resized = ImageOps.contain(
        image,
        (target_width, target_height),
        method=Image.Resampling.BILINEAR,
    )
    canvas = Image.new("RGB", (target_width, target_height), fill)
    offset = (
        (target_width - resized.width) // 2,
        (target_height - resized.height) // 2,
    )
    canvas.paste(resized, offset)
    return canvas


class HighresPatchTransform:
    """Transform an identity image into six fixed high-resolution patches."""

    def __init__(
        self,
        training: bool,
        augmentation: str = "weak",
        canvas_size: tuple[int, int] = (1536, 960),
        patch_grid: tuple[int, int] = (2, 3),
    ) -> None:
        from torchvision import transforms
        from torchvision.transforms import InterpolationMode

        if augmentation not in {"none", "weak", "strong", "color_strong"}:
            raise ValueError(f"Unknown augmentation level: {augmentation}")

        operations: list[Callable[..., Any]] = []
        if training and augmentation == "strong":
            operations.extend(
                [
                    transforms.RandomApply(
                        [
                            transforms.RandomAffine(
                                degrees=3,
                                translate=(0.02, 0.02),
                                scale=(0.96, 1.04),
                                shear=1.5,
                                interpolation=InterpolationMode.BILINEAR,
                                fill=255,
                            )
                        ],
                        p=0.30,
                    ),
                    transforms.RandomPerspective(
                        distortion_scale=0.05,
                        p=0.20,
                        interpolation=InterpolationMode.BILINEAR,
                        fill=255,
                    ),
                    transforms.RandomApply(
                        [
                            transforms.ColorJitter(
                                brightness=0.30,
                                contrast=0.30,
                                saturation=0.18,
                                hue=0.035,
                            )
                        ],
                        p=0.75,
                    ),
                    transforms.RandomApply([transforms.RandomAutocontrast()], p=0.20),
                    transforms.RandomApply(
                        [transforms.RandomAdjustSharpness(1.7)],
                        p=0.20,
                    ),
                    transforms.RandomApply(
                        [transforms.GaussianBlur(kernel_size=3)],
                        p=0.12,
                    ),
                    transforms.RandomGrayscale(p=0.05),
                ]
            )
        elif training and augmentation == "weak":
            operations.append(
                transforms.ColorJitter(
                    brightness=0.1,
                    contrast=0.1,
                    saturation=0.05,
                    hue=0.02,
                )
            )
        elif training and augmentation == "color_strong":
            operations.extend(
                [
                    transforms.RandomApply(
                        [
                            transforms.ColorJitter(
                                brightness=0.45,
                                contrast=0.45,
                                saturation=0.30,
                                hue=0.06,
                            )
                        ],
                        p=0.90,
                    ),
                    transforms.RandomApply([transforms.RandomAutocontrast()], p=0.35),
                    transforms.RandomApply([transforms.RandomEqualize()], p=0.15),
                ]
            )

        self.preprocess = transforms.Compose(operations) if operations else None
        self.canvas_size = canvas_size
        self.patch_grid = patch_grid
        self.to_tensor = transforms.ToTensor()
        self.normalize = transforms.Normalize(
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225),
        )

    def __call__(self, image: Image.Image) -> torch.Tensor:
        if self.preprocess is not None:
            image = self.preprocess(image)
        image = letterbox_image(image, self.canvas_size)

        rows, columns = self.patch_grid
        patch_width = self.canvas_size[0] // columns
        patch_height = self.canvas_size[1] // rows
        patches: list[torch.Tensor] = []
        for row in range(rows):
            for column in range(columns):
                left = column * patch_width
                upper = row * patch_height
                patch = image.crop(
                    (
                        left,
                        upper,
                        left + patch_width,
                        upper + patch_height,
                    )
                )
                patches.append(self.normalize(self.to_tensor(patch)))
        return torch.stack(patches, dim=0)


def build_transforms(
    image_size: int,
    training: bool,
    augmentation: str = "weak",
) -> ImageTransform:
    """Build conservative baseline transforms for identity documents.

    Horizontal flips and random crops are intentionally excluded because they
    can mirror text or remove small fraud cues. Stronger augmentation should
    be evaluated as a separate experiment.
    """

    from torchvision import transforms
    from torchvision.transforms import InterpolationMode

    operations: list[Callable[..., Any]]
    if training and augmentation == "strong":
        operations = [
            transforms.RandomResizedCrop(
                (image_size, image_size),
                scale=(0.78, 1.0),
                ratio=(0.9, 1.1),
                interpolation=InterpolationMode.BILINEAR,
            ),
            transforms.RandomApply(
                [
                    transforms.RandomAffine(
                        degrees=3,
                        translate=(0.025, 0.025),
                        scale=(0.95, 1.05),
                        shear=2,
                        interpolation=InterpolationMode.BILINEAR,
                        fill=255,
                    )
                ],
                p=0.35,
            ),
            transforms.RandomPerspective(
                distortion_scale=0.08,
                p=0.25,
                interpolation=InterpolationMode.BILINEAR,
                fill=255,
            ),
            transforms.RandomApply(
                [
                    transforms.ColorJitter(
                        brightness=0.35,
                        contrast=0.35,
                        saturation=0.2,
                        hue=0.04,
                    )
                ],
                p=0.8,
            ),
            transforms.RandomApply([transforms.RandomAutocontrast()], p=0.25),
            transforms.RandomApply([transforms.RandomAdjustSharpness(1.8)], p=0.25),
            transforms.RandomApply([transforms.GaussianBlur(kernel_size=3)], p=0.15),
            transforms.RandomGrayscale(p=0.08),
        ]
    else:
        operations = [
            transforms.Resize(
                (image_size, image_size),
                interpolation=InterpolationMode.BILINEAR,
            ),
        ]

    if training and augmentation == "weak":
        operations.append(
            transforms.ColorJitter(
                brightness=0.1,
                contrast=0.1,
                saturation=0.05,
                hue=0.02,
            )
        )
    elif training and augmentation == "color_strong":
        operations.extend(
            [
                transforms.RandomApply(
                    [
                        transforms.ColorJitter(
                            brightness=0.45,
                            contrast=0.45,
                            saturation=0.30,
                            hue=0.06,
                        )
                    ],
                    p=0.90,
                ),
                transforms.RandomApply([transforms.RandomAutocontrast()], p=0.35),
                transforms.RandomApply([transforms.RandomEqualize()], p=0.15),
            ]
        )
    elif training and augmentation not in {"none", "weak", "strong", "color_strong"}:
        raise ValueError(f"Unknown augmentation level: {augmentation}")
    operations.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize(
                mean=(0.485, 0.456, 0.406),
                std=(0.229, 0.224, 0.225),
            ),
        ]
    )
    return transforms.Compose(operations)


def build_highres_patch_transforms(
    training: bool,
    augmentation: str = "weak",
    canvas_size: tuple[int, int] = (1536, 960),
    patch_grid: tuple[int, int] = (2, 3),
) -> ImageTransform:
    """Build transforms for the 1536x960 -> 6 patch MIL input mode."""

    return HighresPatchTransform(
        training=training,
        augmentation=augmentation,
        canvas_size=canvas_size,
        patch_grid=patch_grid,
    )


def stratified_train_validation_split(
    frame: pd.DataFrame,
    validation_fraction: float = 0.2,
    seed: int = 42,
    stratify_columns: tuple[str, ...] = ("type", "label"),
) -> DatasetSplit:
    """Split metadata while preserving document-type and label proportions."""

    from sklearn.model_selection import train_test_split

    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be between 0 and 1")

    missing_columns = [
        column for column in stratify_columns if column not in frame.columns
    ]
    if missing_columns:
        raise ValueError(
            f"Missing stratification columns: {', '.join(missing_columns)}"
        )

    strata = (
        frame.loc[:, list(stratify_columns)]
        .astype(str)
        .agg("|".join, axis=1)
    )
    small_strata = strata.value_counts()[lambda counts: counts < 2]
    if not small_strata.empty:
        raise ValueError(
            "Each stratum needs at least two rows. Small strata: "
            f"{small_strata.to_dict()}"
        )

    train_frame, validation_frame = train_test_split(
        frame,
        test_size=validation_fraction,
        random_state=seed,
        shuffle=True,
        stratify=strata,
    )
    return DatasetSplit(
        train=train_frame.reset_index(drop=True),
        validation=validation_frame.reset_index(drop=True),
    )


def stratified_group_train_validation_split(
    frame: pd.DataFrame,
    groups: pd.Series,
    n_splits: int = 5,
    fold: int = 0,
    seed: int = 42,
    stratify_columns: tuple[str, ...] = ("type", "label"),
) -> DatasetSplit:
    """Split by group while preserving document-type and label proportions."""

    from sklearn.model_selection import StratifiedGroupKFold

    if len(groups) != len(frame):
        raise ValueError("groups must have the same length as frame")
    if not 0 <= fold < n_splits:
        raise ValueError("fold must be between 0 and n_splits - 1")

    missing_columns = [
        column for column in stratify_columns if column not in frame.columns
    ]
    if missing_columns:
        raise ValueError(
            f"Missing stratification columns: {', '.join(missing_columns)}"
        )

    strata = (
        frame.loc[:, list(stratify_columns)]
        .astype(str)
        .agg("|".join, axis=1)
    )
    splitter = StratifiedGroupKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=seed,
    )
    selected_train_indices: Any = None
    selected_validation_indices: Any = None
    for fold_index, (train_indices, validation_indices) in enumerate(
        splitter.split(frame, strata, groups=groups)
    ):
        if fold_index == fold:
            selected_train_indices = train_indices
            selected_validation_indices = validation_indices
            break

    if selected_train_indices is None or selected_validation_indices is None:
        raise RuntimeError("Requested group fold was not produced")

    return DatasetSplit(
        train=frame.iloc[selected_train_indices].reset_index(drop=True),
        validation=frame.iloc[selected_validation_indices].reset_index(
            drop=True
        ),
    )


def leave_one_type_out_split(
    frame: pd.DataFrame,
    validation_type: str,
    type_column: str = "type",
) -> DatasetSplit:
    """Hold out one complete document type for cross-domain validation."""

    if type_column not in frame.columns:
        raise ValueError(f"Missing type column: {type_column}")

    available_types = sorted(frame[type_column].astype(str).unique())
    if validation_type not in available_types:
        raise ValueError(
            f"Unknown validation type '{validation_type}'. "
            f"Available types: {available_types}"
        )

    validation_mask = frame[type_column].astype(str) == validation_type
    train_frame = frame.loc[~validation_mask]
    validation_frame = frame.loc[validation_mask]
    if train_frame.empty or validation_frame.empty:
        raise ValueError("Both train and validation splits must be non-empty")
    if validation_frame["label"].nunique() < 2:
        raise ValueError(
            f"Validation type '{validation_type}' does not contain both labels"
        )

    return DatasetSplit(
        train=train_frame.reset_index(drop=True),
        validation=validation_frame.reset_index(drop=True),
    )


def build_train_validation_loaders(
    csv_path: str | Path,
    data_root: str | Path,
    image_size: int,
    batch_size: int,
    validation_fraction: float,
    seed: int,
    num_workers: int = 0,
    split_method: str = "stratified",
    group_csv: str | Path | None = None,
    group_column: str = "group",
    group_n_splits: int = 5,
    group_fold: int = 0,
    validation_type: str | None = None,
    type_column: str = "type",
    persistent_workers: bool | None = None,
    prefetch_factor: int | None = None,
    input_mode: str = "rgb",
    train_cache: str | Path | None = None,
    green_noise_mean: tuple[float, float] = (0.5, 0.0),
    green_noise_std: tuple[float, float] = (0.25, 1.0),
    augmentation: str = "weak",
    highres_canvas_width: int = 1536,
    highres_canvas_height: int = 960,
    patch_rows: int = 2,
    patch_columns: int = 3,
) -> tuple[torch.utils.data.DataLoader, torch.utils.data.DataLoader]:
    """Build the first reproducible train and validation DataLoaders."""

    frame = pd.read_csv(csv_path)
    if split_method == "stratified":
        split = stratified_train_validation_split(
            frame,
            validation_fraction=validation_fraction,
            seed=seed,
        )
    elif split_method == "stratified_group":
        if group_csv is None:
            raise ValueError(
                "group_csv is required for stratified_group splitting"
            )
        group_frame = pd.read_csv(group_csv, usecols=["id", group_column])
        if group_frame["id"].duplicated().any():
            raise ValueError("group_csv contains duplicate IDs")
        group_by_id = group_frame.set_index("id")[group_column]
        groups = frame["id"].map(group_by_id)
        if groups.isna().any():
            raise ValueError(
                f"group_csv is missing {int(groups.isna().sum())} IDs"
            )
        split = stratified_group_train_validation_split(
            frame,
            groups=groups,
            n_splits=group_n_splits,
            fold=group_fold,
            seed=seed,
        )
    elif split_method == "leave_one_type_out":
        if validation_type is None:
            raise ValueError(
                "validation_type is required for leave_one_type_out splitting"
            )
        split = leave_one_type_out_split(
            frame,
            validation_type=validation_type,
            type_column=type_column,
        )
    else:
        raise ValueError(f"Unknown split_method: {split_method}")
    if input_mode == "rgb":
        train_dataset = FREUIDDataset(
            frame=split.train,
            data_root=data_root,
            transform=build_transforms(
                image_size,
                training=True,
                augmentation=augmentation,
            ),
        )
        validation_dataset = FREUIDDataset(
            frame=split.validation,
            data_root=data_root,
            transform=build_transforms(
                image_size,
                training=False,
                augmentation="none",
            ),
        )
    elif input_mode == "highres_patch":
        train_dataset = FREUIDDataset(
            frame=split.train,
            data_root=data_root,
            transform=build_highres_patch_transforms(
                training=True,
                augmentation=augmentation,
                canvas_size=(highres_canvas_width, highres_canvas_height),
                patch_grid=(patch_rows, patch_columns),
            ),
        )
        validation_dataset = FREUIDDataset(
            frame=split.validation,
            data_root=data_root,
            transform=build_highres_patch_transforms(
                training=False,
                augmentation="none",
                canvas_size=(highres_canvas_width, highres_canvas_height),
                patch_grid=(patch_rows, patch_columns),
            ),
        )
    elif input_mode == "green_noise_cache":
        if train_cache is None:
            raise ValueError("train_cache is required for green_noise_cache input")
        train_dataset = CachedGreenNoiseDataset(
            frame=split.train,
            cache_dir=train_cache,
            image_size=image_size,
            mean=green_noise_mean,
            std=green_noise_std,
        )
        validation_dataset = CachedGreenNoiseDataset(
            frame=split.validation,
            cache_dir=train_cache,
            image_size=image_size,
            mean=green_noise_mean,
            std=green_noise_std,
        )
    else:
        raise ValueError(f"Unknown input_mode: {input_mode}")

    if persistent_workers is None:
        persistent_workers = num_workers > 0
    common_loader_options: dict[str, Any] = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": torch.cuda.is_available(),
        "persistent_workers": persistent_workers and num_workers > 0,
    }
    if num_workers > 0 and prefetch_factor is not None:
        common_loader_options["prefetch_factor"] = prefetch_factor
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        shuffle=True,
        **common_loader_options,
    )
    validation_loader = torch.utils.data.DataLoader(
        validation_dataset,
        shuffle=False,
        **common_loader_options,
    )
    return train_loader, validation_loader
