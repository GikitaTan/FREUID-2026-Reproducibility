"""Dataset definitions and image path handling for FREUID.

The extracted competition files currently use duplicated directory names, for
example ``data/train/train/<id>.jpeg`` while the CSV stores
``train/<id>.jpeg``. Keep path resolution in this module so the rest of the
training code does not depend on the extraction layout.
"""

from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass
from io import BytesIO
import math
from pathlib import Path
import random
from typing import Any, Callable, Optional

import numpy as np
import pandas as pd
from PIL import Image, ImageFilter, ImageOps
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset


ImageTransform = Callable[[Image.Image], Any]
ALLOWED_AUGMENTATIONS = {
    "none",
    "weak",
    "strong",
    "color_strong",
    "weak_degrade",
    "weak_layout",
}
GLOBAL_DEFAULT_TYPE = "__GLOBAL_DEFAULT__"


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

    The optional same-type splice augmentation follows the confirmed training
    labels: ``0`` is bona fide and ``1`` is attack. It is disabled by default.
    """

    def __init__(
        self,
        csv_path: str | Path | None = None,
        data_root: str | Path = "data",
        transform: Optional[ImageTransform] = None,
        label_column: Optional[str] = "label",
        frame: Optional[pd.DataFrame] = None,
        same_type_splice_probability: float = 0.0,
        same_type_splice_area_range: tuple[float, float] = (0.10, 0.25),
        splice_type_column: str = "type",
    ) -> None:
        if (csv_path is None) == (frame is None):
            raise ValueError("Provide exactly one of csv_path or frame")

        self.csv_path = Path(csv_path) if csv_path is not None else None
        self.data_root = Path(data_root)
        self.transform = transform
        self.label_column = label_column
        self.same_type_splice_probability = float(same_type_splice_probability)
        self.same_type_splice_area_range = tuple(
            float(value) for value in same_type_splice_area_range
        )
        self.splice_type_column = splice_type_column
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
        self._validate_same_type_splice()
        self._splice_donors_by_type = self._build_splice_donor_index()

    def __len__(self) -> int:
        return len(self.frame)

    def _validate_same_type_splice(self) -> None:
        if not 0.0 <= self.same_type_splice_probability <= 1.0:
            raise ValueError("same_type_splice_probability must be in [0, 1]")
        if len(self.same_type_splice_area_range) != 2:
            raise ValueError("same_type_splice_area_range must contain two values")
        minimum_area, maximum_area = self.same_type_splice_area_range
        if not 0.0 < minimum_area <= maximum_area < 1.0:
            raise ValueError(
                "same_type_splice_area_range must satisfy 0 < min <= max < 1"
            )
        if self.same_type_splice_probability == 0.0:
            return
        if self.label_column is None:
            raise ValueError("Same-type splice requires labeled training data")
        if self.splice_type_column not in self.frame.columns:
            raise ValueError(
                "Same-type splice requires type column "
                f"'{self.splice_type_column}'"
            )
        labels = pd.to_numeric(self.frame[self.label_column], errors="coerce")
        if labels.isna().any() or not labels.isin([0.0, 1.0]).all():
            raise ValueError("Same-type splice requires binary labels 0/1")

    @staticmethod
    def _type_key(value: Any) -> str:
        return GLOBAL_DEFAULT_TYPE if pd.isna(value) else str(value)

    def _build_splice_donor_index(self) -> dict[str, tuple[int, ...]]:
        """Index only bona-fide rows from this dataset's own frame by type."""

        if self.same_type_splice_probability == 0.0:
            return {}
        assert self.label_column is not None
        donors: dict[str, list[int]] = {}
        for index, row in self.frame.iterrows():
            if float(row[self.label_column]) != 0.0:
                continue
            key = self._type_key(row[self.splice_type_column])
            donors.setdefault(key, []).append(int(index))
        return {key: tuple(indices) for key, indices in donors.items()}

    def _select_splice_donor(self, index: int, type_value: Any) -> int | None:
        candidates = self._splice_donors_by_type.get(self._type_key(type_value), ())
        if len(candidates) < 2:
            return None
        current_position = bisect_left(candidates, index)
        if (
            current_position >= len(candidates)
            or candidates[current_position] != index
        ):
            return None
        selected_position = random.randrange(len(candidates) - 1)
        if selected_position >= current_position:
            selected_position += 1
        return candidates[selected_position]

    def _load_rgb_image(self, index: int) -> tuple[Image.Image, Path]:
        row = self.frame.iloc[index]
        image_path = resolve_image_path(
            self.data_root,
            str(row["image_path"]),
        )
        with Image.open(image_path) as image_file:
            image = image_file.convert("RGB")
        return image, image_path

    def _apply_same_type_splice(
        self,
        image: Image.Image,
        donor: Image.Image,
    ) -> Image.Image:
        """Paste one aligned donor rectangle covering 10--25% by default."""

        width, height = image.size
        if donor.size != image.size:
            donor = donor.resize(image.size, Image.Resampling.BILINEAR)
        area_fraction = random.uniform(*self.same_type_splice_area_range)

        # Sample aspect in normalized image coordinates. Bounds guarantee that
        # both dimensions fit while avoiding extremely thin rectangles.
        minimum_aspect = max(area_fraction, 0.5)
        maximum_aspect = min(1.0 / area_fraction, 2.0)
        aspect = math.exp(
            random.uniform(math.log(minimum_aspect), math.log(maximum_aspect))
        )
        splice_width = max(
            1,
            min(width, int(round(width * math.sqrt(area_fraction * aspect)))),
        )
        splice_height = max(
            1,
            min(height, int(round(height * math.sqrt(area_fraction / aspect)))),
        )
        left = random.randint(0, width - splice_width)
        top = random.randint(0, height - splice_height)
        bounds = (left, top, left + splice_width, top + splice_height)
        spliced = image.copy()
        spliced.paste(donor.crop(bounds), (left, top))
        return spliced

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.frame.iloc[index]
        image, image_path = self._load_rgb_image(index)
        synthetic_attack = False
        if (
            self.same_type_splice_probability > 0.0
            and self.label_column is not None
            and float(row[self.label_column]) == 0.0
            and random.random() < self.same_type_splice_probability
        ):
            donor_index = self._select_splice_donor(
                index,
                row[self.splice_type_column],
            )
            if donor_index is not None:
                donor, _ = self._load_rgb_image(donor_index)
                image = self._apply_same_type_splice(image, donor)
                synthetic_attack = True

        if self.transform is not None:
            image = self.transform(image)

        item: dict[str, Any] = {
            "id": str(row["id"]),
            "image": image,
            "image_path": str(image_path),
        }
        if self.label_column is not None:
            item["label"] = torch.tensor(
                1.0 if synthetic_attack else float(row[self.label_column]),
                dtype=torch.float32,
            )
        for metadata_column in ("type", "type_id", "is_digital"):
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
        if len(mean) != 2 or len(std) != 2 or any(value == 0 for value in std):
            raise ValueError("mean/std must contain two values and std must be non-zero")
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

        if augmentation not in ALLOWED_AUGMENTATIONS:
            raise ValueError(f"Unknown augmentation level: {augmentation}")
        if min(canvas_size) <= 0:
            raise ValueError("canvas_size values must be positive")
        if min(patch_grid) <= 0:
            raise ValueError("patch_grid values must be positive")
        rows, columns = patch_grid
        if canvas_size[0] % columns or canvas_size[1] % rows:
            raise ValueError("canvas_size must be evenly divisible by patch_grid")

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
        elif training and augmentation in {"weak", "weak_degrade", "weak_layout"}:
            operations.append(
                transforms.ColorJitter(
                    brightness=0.1,
                    contrast=0.1,
                    saturation=0.05,
                    hue=0.02,
                )
            )
            if augmentation == "weak_degrade":
                operations.append(RandomSingleDegradation(p=0.25))
            elif augmentation == "weak_layout":
                operations.append(
                    transforms.RandomApply(
                        [
                            transforms.RandomAffine(
                                degrees=1.0,
                                translate=(0.03, 0.03),
                                scale=(0.97, 1.03),
                                interpolation=InterpolationMode.BILINEAR,
                                fill=255,
                            )
                        ],
                        p=0.8,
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


class PortraitTextStripTransform(HighresPatchTransform):
    """Return E035's two portrait patches and six overlapping right-side strips."""

    def __init__(
        self,
        training: bool,
        augmentation: str = "weak",
        canvas_size: tuple[int, int] = (1536, 960),
        portrait_width: int = 512,
        portrait_height: int = 480,
        text_left: int = 512,
        strip_height: int = 240,
        strip_stride: int = 144,
        strip_count: int = 6,
        text_resize: tuple[int, int] = (768, 192),
    ) -> None:
        super().__init__(
            training=training,
            augmentation=augmentation,
            canvas_size=canvas_size,
            patch_grid=(2, 3),
        )
        canvas_width, canvas_height = canvas_size
        if portrait_width != text_left or portrait_height * 2 != canvas_height:
            raise ValueError("Portrait patches must be the E034 left-column halves")
        if not 0 < text_left < canvas_width or strip_count <= 0:
            raise ValueError("Invalid text-strip horizontal bounds or count")
        if strip_height <= 0 or strip_stride <= 0 or text_resize[0] <= 0 or text_resize[1] <= 0:
            raise ValueError("Text-strip dimensions must be positive")
        if (strip_count - 1) * strip_stride + strip_height != canvas_height:
            raise ValueError("Text strips must cover the canvas height exactly")
        self.portrait_width = portrait_width
        self.portrait_height = portrait_height
        self.text_left = text_left
        self.strip_height = strip_height
        self.strip_stride = strip_stride
        self.strip_count = strip_count
        self.text_resize = text_resize

    def __call__(self, image: Image.Image) -> dict[str, torch.Tensor]:
        if self.preprocess is not None:
            image = self.preprocess(image)
        image = letterbox_image(image, self.canvas_size)
        portraits = [
            image.crop((0, top, self.portrait_width, top + self.portrait_height))
            for top in (0, self.portrait_height)
        ]
        text_strips = []
        for index in range(self.strip_count):
            top = index * self.strip_stride
            strip = image.crop(
                (self.text_left, top, self.canvas_size[0], top + self.strip_height)
            )
            text_strips.append(
                strip.resize(self.text_resize, Image.Resampling.BILINEAR)
            )
        return {
            "portrait": torch.stack(
                [self.normalize(self.to_tensor(patch)) for patch in portraits], dim=0
            ),
            "text": torch.stack(
                [self.normalize(self.to_tensor(strip)) for strip in text_strips], dim=0
            ),
        }


class RandomSingleDegradation:
    """Apply one light capture/post-process degradation with probability p."""

    def __init__(
        self,
        p: float = 0.25,
        jpeg_quality: tuple[int, int] = (70, 100),
        downscale: tuple[float, float] = (0.7, 0.95),
        blur_sigma: tuple[float, float] = (0.2, 0.5),
        gamma: tuple[float, float] = (0.9, 1.1),
    ) -> None:
        if not 0.0 <= p <= 1.0:
            raise ValueError("p must be between 0 and 1")
        for name, bounds in (
            ("jpeg_quality", jpeg_quality),
            ("downscale", downscale),
            ("blur_sigma", blur_sigma),
            ("gamma", gamma),
        ):
            if bounds[0] > bounds[1]:
                raise ValueError(f"{name} lower bound must not exceed upper bound")
        if not 1 <= jpeg_quality[0] <= jpeg_quality[1] <= 100:
            raise ValueError("jpeg_quality values must be between 1 and 100")
        if downscale[0] <= 0 or blur_sigma[0] < 0 or gamma[0] <= 0:
            raise ValueError("downscale/gamma must be positive and blur_sigma non-negative")
        self.p = p
        self.jpeg_quality = jpeg_quality
        self.downscale = downscale
        self.blur_sigma = blur_sigma
        self.gamma = gamma

    def __call__(self, image: Image.Image) -> Image.Image:
        if random.random() >= self.p:
            return image
        choice = random.randrange(4)
        if choice == 0:
            buffer = BytesIO()
            image.save(
                buffer,
                format="JPEG",
                quality=random.randint(*self.jpeg_quality),
            )
            buffer.seek(0)
            with Image.open(buffer) as jpeg_image:
                return jpeg_image.convert("RGB")
        if choice == 1:
            scale = random.uniform(*self.downscale)
            width = max(1, int(round(image.width * scale)))
            height = max(1, int(round(image.height * scale)))
            return image.resize(
                (width, height),
                Image.Resampling.BILINEAR,
            ).resize(
                image.size,
                Image.Resampling.BILINEAR,
            )
        if choice == 2:
            sigma = random.uniform(*self.blur_sigma)
            return image.filter(ImageFilter.GaussianBlur(radius=sigma))

        gamma = random.uniform(*self.gamma)
        inverse_gamma = 1.0 / max(gamma, 1e-6)
        table = [
            int(round(((value / 255.0) ** inverse_gamma) * 255.0))
            for value in range(256)
        ]
        return image.point(table * len(image.getbands()))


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

    if image_size <= 0:
        raise ValueError("image_size must be positive")
    if augmentation not in ALLOWED_AUGMENTATIONS:
        raise ValueError(f"Unknown augmentation level: {augmentation}")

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
    elif training and augmentation == "weak_degrade":
        operations.extend(
            [
                transforms.ColorJitter(
                    brightness=0.1,
                    contrast=0.1,
                    saturation=0.05,
                    hue=0.02,
                ),
                RandomSingleDegradation(p=0.25),
            ]
        )
    elif training and augmentation == "weak_layout":
        operations.extend(
            [
                transforms.ColorJitter(
                    brightness=0.1,
                    contrast=0.1,
                    saturation=0.05,
                    hue=0.02,
                ),
                transforms.RandomApply(
                    [
                        transforms.RandomAffine(
                            degrees=1.0,
                            translate=(0.03, 0.03),
                            scale=(0.97, 1.03),
                            interpolation=InterpolationMode.BILINEAR,
                            fill=255,
                        )
                    ],
                    p=0.8,
                ),
            ]
        )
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


def build_portrait_text_strip_transforms(
    training: bool,
    augmentation: str = "weak",
    canvas_size: tuple[int, int] = (1536, 960),
    text_resize: tuple[int, int] = (768, 192),
) -> ImageTransform:
    """Build E035's asymmetric portrait/text-strip transform."""

    return PortraitTextStripTransform(
        training=training,
        augmentation=augmentation,
        canvas_size=canvas_size,
        text_resize=text_resize,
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
    if n_splits < 2:
        raise ValueError("n_splits must be at least 2")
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

    missing_columns = [
        column for column in (type_column, "label") if column not in frame.columns
    ]
    if missing_columns:
        raise ValueError(f"Missing required columns: {', '.join(missing_columns)}")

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


def attach_document_type_ids(
    frame: pd.DataFrame,
    type_to_id: dict[str, int] | None,
    default_type_id: int | None,
    type_column: str = "type",
) -> pd.DataFrame:
    """Attach stable type IDs, falling back to the global/default identity ID."""

    if not type_to_id:
        return frame
    if default_type_id is None:
        default_type_id = type_to_id.get(GLOBAL_DEFAULT_TYPE)
    if default_type_id is None:
        raise ValueError(
            "data.type_to_id requires data.default_type_id or "
            f"a {GLOBAL_DEFAULT_TYPE!r} entry"
        )
    mapping = {str(name): int(type_id) for name, type_id in type_to_id.items()}
    result = frame.copy()
    if type_column in result.columns:
        values = result[type_column].where(result[type_column].notna(), GLOBAL_DEFAULT_TYPE)
        values = values.astype(str)
    else:
        values = pd.Series(GLOBAL_DEFAULT_TYPE, index=result.index, dtype="object")
    result["type"] = values.where(values.isin(mapping), GLOBAL_DEFAULT_TYPE)
    result["type_id"] = result["type"].map(mapping).fillna(default_type_id).astype(int)
    return result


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
    type_to_id: dict[str, int] | None = None,
    default_type_id: int | None = None,
    include_validation_in_training: bool = False,
    same_type_splice_probability: float = 0.0,
    same_type_splice_area_range: tuple[float, float] = (0.10, 0.25),
) -> tuple[torch.utils.data.DataLoader, torch.utils.data.DataLoader]:
    """Build the first reproducible train and validation DataLoaders."""

    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if num_workers < 0:
        raise ValueError("num_workers must be non-negative")
    if prefetch_factor is not None and prefetch_factor <= 0:
        raise ValueError("prefetch_factor must be positive")
    if same_type_splice_probability > 0.0 and input_mode == "green_noise_cache":
        raise ValueError(
            "Same-type splice requires raw RGB input, not green_noise_cache"
        )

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
    if include_validation_in_training:
        # Keep the deterministic validation view for diagnostics, but expose
        # every labeled image to the optimizer. This is intended only for
        # final leaderboard-oriented continuation runs where checkpoint
        # selection does not rely on the overlapping validation metrics.
        split = DatasetSplit(
            train=frame.copy().reset_index(drop=True),
            validation=split.validation,
        )
    split = DatasetSplit(
        train=attach_document_type_ids(
            split.train,
            type_to_id=type_to_id,
            default_type_id=default_type_id,
            type_column=type_column,
        ),
        validation=attach_document_type_ids(
            split.validation,
            type_to_id=type_to_id,
            default_type_id=default_type_id,
            type_column=type_column,
        ),
    )
    if input_mode == "rgb":
        train_dataset = FREUIDDataset(
            frame=split.train,
            data_root=data_root,
            transform=build_transforms(
                image_size,
                training=True,
                augmentation=augmentation,
            ),
            same_type_splice_probability=same_type_splice_probability,
            same_type_splice_area_range=same_type_splice_area_range,
            splice_type_column=type_column,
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
            same_type_splice_probability=same_type_splice_probability,
            same_type_splice_area_range=same_type_splice_area_range,
            splice_type_column=type_column,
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
    elif input_mode == "portrait_text_strips":
        train_dataset = FREUIDDataset(
            frame=split.train,
            data_root=data_root,
            transform=build_portrait_text_strip_transforms(
                training=True,
                augmentation=augmentation,
                canvas_size=(highres_canvas_width, highres_canvas_height),
            ),
            same_type_splice_probability=same_type_splice_probability,
            same_type_splice_area_range=same_type_splice_area_range,
            splice_type_column=type_column,
        )
        validation_dataset = FREUIDDataset(
            frame=split.validation,
            data_root=data_root,
            transform=build_portrait_text_strip_transforms(
                training=False,
                augmentation="none",
                canvas_size=(highres_canvas_width, highres_canvas_height),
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
