"""Sentinel-1 chips: indexing, event split, normalisation, PyTorch dataset."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import torch
from torch.utils.data import Dataset

# Backscatter range kept for (VV, VH), in dB. Outside it: speckle or very bright targets.
DB_MIN = np.array([-30.0, -35.0], dtype=np.float32)
DB_MAX = np.array([5.0, 0.0], dtype=np.float32)
IGNORE = -1  # label value meaning "no data / not valid"


def index_chips(root: str | Path) -> pd.DataFrame:
    """One row per chip that has both an image and a label."""
    root = Path(root)
    rows = []
    for s1 in sorted((root / "S1Hand").glob("*_S1Hand.tif")):
        chip = s1.name.removesuffix("_S1Hand.tif")
        label = root / "LabelHand" / f"{chip}_LabelHand.tif"
        if label.exists():
            rows.append({"chip": chip, "event": chip.rsplit("_", 1)[0], "s1": s1, "label": label})
    return pd.DataFrame(rows, columns=["chip", "event", "s1", "label"])


def split_by_event(chips: pd.DataFrame, val: list[str], test: list[str]) -> dict[str, pd.DataFrame]:
    if set(val) & set(test):
        raise ValueError("an event cannot be in both validation and test")
    missing = (set(val) | set(test)) - set(chips.event)
    if missing:
        raise ValueError(f"events not found in the data: {sorted(missing)}")
    held = set(val) | set(test)
    return {
        "train": chips[~chips.event.isin(held)].reset_index(drop=True),
        "val": chips[chips.event.isin(val)].reset_index(drop=True),
        "test": chips[chips.event.isin(test)].reset_index(drop=True),
    }


def normalise(db: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(2, H, W) backscatter in dB -> image in [0, 1] and a boolean valid mask."""
    if db.ndim != 3 or db.shape[0] != 2:
        raise ValueError(f"expected 2 bands (VV, VH), got shape {db.shape}")
    valid = np.isfinite(db).all(axis=0)
    lo, hi = DB_MIN[:, None, None], DB_MAX[:, None, None]
    img = (np.clip(np.where(np.isfinite(db), db, lo), lo, hi) - lo) / (hi - lo)
    return img.astype(np.float32), valid


def read_chip(s1: Path, label: Path) -> tuple[np.ndarray, np.ndarray]:
    with rasterio.open(s1) as src:
        img, valid = normalise(src.read().astype(np.float32))
    with rasterio.open(label) as src:
        lab = src.read(1).astype(np.int64)
    if lab.shape != valid.shape:
        raise ValueError(f"{s1.name}: image {valid.shape} and label {lab.shape} differ")
    lab[~valid] = IGNORE
    return img, lab


class ChipDataset(Dataset):
    def __init__(self, chips: pd.DataFrame, crop: int | None = None, augment: bool = False):
        self.chips, self.crop, self.augment = chips, crop, augment

    def __len__(self) -> int:
        return len(self.chips)

    def __getitem__(self, i: int):
        row = self.chips.iloc[i]
        img, lab = read_chip(row.s1, row.label)
        x, y = torch.from_numpy(img), torch.from_numpy(lab)
        if self.crop and self.crop < x.shape[1]:
            top = int(torch.randint(0, x.shape[1] - self.crop + 1, (1,)))
            left = int(torch.randint(0, x.shape[2] - self.crop + 1, (1,)))
            x = x[:, top:top + self.crop, left:left + self.crop]
            y = y[top:top + self.crop, left:left + self.crop]
        if self.augment:
            for dim in (-1, -2):
                if torch.rand(1) < 0.5:
                    x, y = x.flip(dim), y.flip(dim)
        return x.contiguous(), y.contiguous(), row.event
