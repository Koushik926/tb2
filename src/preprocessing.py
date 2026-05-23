"""Preprocessing and dataloader utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class TBXrayDataset(Dataset):
    def __init__(self, dataframe: pd.DataFrame, transform: A.Compose | None = None) -> None:
        self.df = dataframe.reset_index(drop=True)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.df)

    def _read_image(self, image_path: str) -> np.ndarray:
        image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise FileNotFoundError(f"Unable to read image: {image_path}")

        # Convert grayscale to 3-channel RGB
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        return image

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        image_path = str(row["image_path"])
        label = float(row["label"])

        image = self._read_image(image_path)
        if self.transform is not None:
            augmented = self.transform(image=image)
            image = augmented["image"]

        label_tensor = torch.tensor([label], dtype=torch.float32)
        return image, label_tensor, image_path


def get_train_transforms(image_size: int = 224) -> A.Compose:
    return A.Compose(
        [
            A.Resize(image_size, image_size),
            A.Rotate(limit=15, p=0.5),
            A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.6),
            A.HorizontalFlip(p=0.5),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ToTensorV2(),
        ]
    )


def get_eval_transforms(image_size: int = 224) -> A.Compose:
    return A.Compose(
        [
            A.Resize(image_size, image_size),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ToTensorV2(),
        ]
    )


def _load_csv(csv_path: str | Path) -> pd.DataFrame:
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"CSV not found: {csv_path}")
    return pd.read_csv(path)


def _build_weighted_sampler(df: pd.DataFrame) -> WeightedRandomSampler:
    labels = df["label"].values.astype(int)
    class_counts = np.bincount(labels)
    class_weights = 1.0 / np.maximum(class_counts, 1)
    sample_weights = class_weights[labels]

    sampler = WeightedRandomSampler(
        weights=torch.DoubleTensor(sample_weights),
        num_samples=len(sample_weights),
        replacement=True,
    )
    return sampler


def create_dataloaders(
    train_csv: str | Path,
    val_csv: str | Path,
    test_csv: str | Path,
    batch_size: int = 16,
    num_workers: int = 2,
    image_size: int = 224,
    use_weighted_sampler: bool = True,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    # pin_memory is only useful/supported on CUDA, not MPS or CPU
    _pin = torch.cuda.is_available()

    train_df = _load_csv(train_csv)
    val_df = _load_csv(val_csv)
    test_df = _load_csv(test_csv)

    train_ds = TBXrayDataset(train_df, transform=get_train_transforms(image_size=image_size))
    val_ds = TBXrayDataset(val_df, transform=get_eval_transforms(image_size=image_size))
    test_ds = TBXrayDataset(test_df, transform=get_eval_transforms(image_size=image_size))

    sampler = _build_weighted_sampler(train_df) if use_weighted_sampler else None

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=sampler is None,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=_pin,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=_pin,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=_pin,
    )

    return train_loader, val_loader, test_loader
