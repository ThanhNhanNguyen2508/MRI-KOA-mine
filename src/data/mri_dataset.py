from __future__ import annotations

import random
from pathlib import Path
from typing import Iterable, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


def _resolve_csv_path(data_root: Path, split_csv: Union[str, Path]) -> Path:
    split_path = Path(split_csv)
    if not split_path.is_absolute():
        split_path = data_root / split_path
    return split_path


def _normalize_volume(volume: np.ndarray, mode: str) -> np.ndarray:
    volume = volume.astype(np.float32, copy=False)

    if mode == "none":
        return volume

    if mode == "minmax": # default
        v_min = float(volume.min())
        v_max = float(volume.max())
        return (volume - v_min) / (v_max - v_min + 1e-6)

    if mode == "zscore":
        mean = float(volume.mean())
        std = float(volume.std())
        return (volume - mean) / (std + 1e-6)

    if mode == "percentile": # default
        low, high = np.percentile(volume, (0.5, 99.5))
        volume = np.clip(volume, low, high)
        return (volume - low) / (high - low + 1e-6)

    raise ValueError(f"Unknown normalization mode: {mode}")


def _resize_or_pad(volume: torch.Tensor, target_shape: Optional[Tuple[int, int, int]]) -> torch.Tensor:
    if target_shape is None or tuple(volume.shape[-3:]) == target_shape:
        return volume

    # Interpolate is simple and stable for smoke runs or alternate datasets.
    volume = volume.unsqueeze(0)
    volume = F.interpolate(volume, size=target_shape, mode="trilinear", align_corners=False)
    return volume.squeeze(0)


def _augment_volume(volume: torch.Tensor, mode: str) -> torch.Tensor:
    if mode == "none":
        return volume

    if mode != "light":
        raise ValueError(f"Unknown augmentation mode: {mode}")

    # Conservative supervised augmentations for KL classification.
    if random.random() < 0.5:
        volume = torch.flip(volume, dims=(1,))

    if random.random() < 0.8:
        scale = 0.9 + 0.2 * random.random()
        shift = 0.05 * (2.0 * random.random() - 1.0)
        volume = volume * scale + shift

    if random.random() < 0.3:
        volume = volume + torch.randn_like(volume) * 0.02

    return torch.clamp(volume, 0.0, 1.0)


class MRINumpyDataset(Dataset):
    """Dataset for 3D DESS MRI volumes stored as .npz files with key ``data``."""

    def __init__(
        self,
        data_root: Union[str, Path],
        split_csv: Union[str, Path] = "train.csv", # chọn file csv để chạy
        npz_dir: Union[str, Path] = "MRI_Numpy", # load để lấy .npz
        *,
        volume_key: str = "data", # key để lấy volume từ file .npz
        path_column: str = "mri_path", #  cột trong csv chứa đường dẫn đến file .npz (tương đối so với npz_dir)
        label_column: str = "kl_grade", # cột label trong file csv
        target_shape: Optional[Iterable[int]] = None,
        normalization: str = "minmax",
        augment: str = "none",
        return_label: bool = False,
        limit_samples: Optional[int] = None,
    ) -> None:
        try:
            import pandas as pd
        except ImportError as exc:
            raise ImportError(
                "MRINumpyDataset requires pandas. Install: pip install pandas"
            ) from exc
        self.pd = pd
        self.data_root = Path(data_root)
        self.split_csv = _resolve_csv_path(self.data_root, split_csv)
        self.npz_dir = self.data_root / npz_dir
        self.volume_key = volume_key
        self.path_column = path_column
        self.label_column = label_column
        self.target_shape = tuple(target_shape) if target_shape is not None else None
        self.normalization = normalization
        self.augment = augment
        self.return_label = return_label

        if not self.split_csv.exists():
            raise FileNotFoundError(f"CSV split not found: {self.split_csv}")
        if not self.npz_dir.exists():
            raise FileNotFoundError(f"MRI_Numpy directory not found: {self.npz_dir}")

        self.df = self.pd.read_csv(self.split_csv)
        if limit_samples is not None:
            self.df = self.df.iloc[:limit_samples].reset_index(drop=True)

        if self.path_column not in self.df.columns:
            raise ValueError(f"Missing path column '{self.path_column}' in {self.split_csv}")
        if self.return_label and self.label_column not in self.df.columns:
            raise ValueError(f"Missing label column '{self.label_column}' in {self.split_csv}")

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, index: int):
        row = self.df.iloc[index]
        volume_path = self.npz_dir / str(row[self.path_column])

        if not volume_path.exists():
            raise FileNotFoundError(f"MRI volume not found: {volume_path}")

        with np.load(volume_path) as npz:
            if self.volume_key not in npz:
                raise KeyError(f"Key '{self.volume_key}' not found in {volume_path}; keys={list(npz.keys())}")
            volume = npz[self.volume_key]

        volume = _normalize_volume(volume, self.normalization)
        volume_tensor = torch.from_numpy(volume).unsqueeze(0).float()
        volume_tensor = _resize_or_pad(volume_tensor, self.target_shape)
        volume_tensor = _augment_volume(volume_tensor, self.augment)

        if self.return_label:
            return volume_tensor, int(row[self.label_column])
        return volume_tensor


class SyntheticMRIDataset(Dataset):
    """Random synthetic MRI volumes for CPU smoke tests.

    Generates (volume, kl_label) pairs entirely in memory - no CSV or .npz files
    required.  Labels cycle through [0, num_classes-1].

    DO NOT use for real experiments; results have no scientific validity.
    """

    def __init__(
        self,
        num_samples: int = 16,
        volume_size: Tuple[int, int, int] = (120, 160, 160),
        num_classes: int = 5,
        seed: int = 0,
    ) -> None:
        self.num_samples = num_samples
        self.volume_size = tuple(volume_size)
        self.num_classes = num_classes
        self.seed = seed

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, int]:
        gen = torch.Generator()
        gen.manual_seed(self.seed + index)
        volume = torch.rand(1, *self.volume_size, generator=gen)
        label = index % self.num_classes
        return volume, label


def build_mri_dataloader(
    data_root: Union[str, Path],
    split_csv: Union[str, Path],
    *,
    batch_size: int,
    num_workers: int,
    shuffle: bool,
    target_shape: Optional[Iterable[int]] = None,
    normalization: str = "minmax",
    augment: str = "none",
    limit_samples: Optional[int] = None,
) -> DataLoader:
    dataset = MRINumpyDataset(
        data_root=data_root,
        split_csv=split_csv,
        target_shape=target_shape,
        normalization=normalization,
        augment=augment,
        return_label=False,
        limit_samples=limit_samples,
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )
