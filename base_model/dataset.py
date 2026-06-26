"""
BraTS Dataset
=============
Loads BraTS2020 / BraTS2021 NIfTI volumes and converts the raw segmentation
labels into three overlapping binary masks for multi-label training.

Expected folder layout (one subject per directory):
    data_root/
        BraTS20_Training_001/
            BraTS20_Training_001_flair.nii.gz
            BraTS20_Training_001_t1.nii.gz
            BraTS20_Training_001_t1ce.nii.gz
            BraTS20_Training_001_t2.nii.gz
            BraTS20_Training_001_seg.nii.gz
        ...

Label mapping:
    Raw values → 0 (bg), 1 (NCR/NET), 2 (oedema), 4 (enhancing tumour)
    Output channels:
        0 = WT: labels {1, 2, 4}
        1 = TC: labels {1, 4}
        2 = ET: label  {4}
"""

import os
import random
from pathlib import Path
from typing import List, Optional, Tuple

import nibabel as nib
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader


# ─────────────────────────────────────────────
#  Label helpers
# ─────────────────────────────────────────────

def seg_to_multilabel(seg: np.ndarray) -> np.ndarray:
    """
    Convert raw BraTS seg array to a (3, H, W, D) float32 multi-label array.
    Returns numpy array; conversion to tensor is done in __getitem__.
    """
    wt = (seg > 0).astype(np.float32)              # whole tumour
    tc = ((seg == 1) | (seg == 4)).astype(np.float32)  # tumour core
    et = (seg == 4).astype(np.float32)              # enhancing tumour
    return np.stack([wt, tc, et], axis=0)           # (3, H, W, D)


# ─────────────────────────────────────────────
#  Augmentations (minimal, applied to tensors)
# ─────────────────────────────────────────────

def random_flip(image: torch.Tensor, label: torch.Tensor):
    """Random axis flips — safe for 3D volumes."""
    for axis in [1, 2, 3]:           # H, W, D axes (channel is 0)
        if random.random() > 0.5:
            image = torch.flip(image, [axis])
            label = torch.flip(label, [axis])
    return image, label


def random_intensity_shift(image: torch.Tensor, shift: float = 0.1, scale: float = 0.1):
    """Per-channel random brightness + contrast augmentation."""
    for c in range(image.shape[0]):
        image[c] = image[c] * (1 + scale * (2 * random.random() - 1)) \
                             + shift * (2 * random.random() - 1)
    return image


# ─────────────────────────────────────────────
#  Dataset
# ─────────────────────────────────────────────

class BraTSDataset(Dataset):
    """
    Args:
        data_root  : path to the folder containing per-subject subdirectories
        subject_ids: list of subject folder names; if None, all subdirs are used
        roi_size   : (H, W, D) crop size for centre-crop; None = full volume
        augment    : apply random flips + intensity shift during training
        modalities : which MRI sequences to load (default: all 4)
    """

    MODALITIES = ["flair", "t1", "t1ce", "t2"]

    def __init__(
        self,
        data_root: str,
        subject_ids: Optional[List[str]] = None,
        roi_size: Optional[Tuple[int, int, int]] = (128, 128, 128),
        augment: bool = False,
        modalities: Optional[List[str]] = None,
    ):
        self.data_root  = Path(data_root)
        self.roi_size   = roi_size
        self.augment    = augment
        self.modalities = modalities or self.MODALITIES

        if subject_ids is not None:
            self.subjects = subject_ids
        else:
            self.subjects = sorted(
                d.name for d in self.data_root.iterdir() if d.is_dir()
            )

    def __len__(self):
        return len(self.subjects)

    # ── internal helpers ──────────────────────

    def _load_volume(self, path: Path) -> np.ndarray:
        return nib.load(str(path)).get_fdata(dtype=np.float32)

    def _find_file(self, subject_dir: Path, suffix: str) -> Path:
        """Find a file whose name ends with *suffix* (e.g. '_flair.nii.gz')."""
        matches = list(subject_dir.glob(f"*{suffix}*"))
        if not matches:
            matches_355 = list(subject_dir.glob("*Seg*"))
            if not matches_355:
                raise FileNotFoundError(
                    f"No file matching '*{suffix}*' in {subject_dir}"
                )
            else:
                return matches_355[0]
        return matches[0]

    def _normalise(self, vol: np.ndarray) -> np.ndarray:
        """Z-score normalisation over non-zero voxels (brain mask)."""
        mask = vol > 0
        if mask.sum() == 0:
            return vol
        mean = vol[mask].mean()
        std  = vol[mask].std() + 1e-8
        out  = np.zeros_like(vol)
        out[mask] = (vol[mask] - mean) / std
        return out

    def _centre_crop(
        self, image: np.ndarray, label: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Crop around the image centre to self.roi_size."""
        H, W, D = image.shape[1:]
        rH, rW, rD = self.roi_size
        sH = max(0, (H - rH) // 2)
        sW = max(0, (W - rW) // 2)
        sD = max(0, (D - rD) // 2)
        image = image[:, sH:sH+rH, sW:sW+rW, sD:sD+rD]
        label = label[:, sH:sH+rH, sW:sW+rW, sD:sD+rD]
        return image, label

    # ── __getitem__ ───────────────────────────

    def __getitem__(self, idx: int):
        subject = self.subjects[idx]
        subj_dir = self.data_root / subject

        # Load & normalise each modality
        vols = []
        for mod in self.modalities:
            path = self._find_file(subj_dir, mod)
            vol  = self._load_volume(path)
            vols.append(self._normalise(vol))

        image = np.stack(vols, axis=0)          # (C, H, W, D)

        # Load segmentation & convert to multi-label
        seg_path = self._find_file(subj_dir, "seg")
        seg = self._load_volume(seg_path).astype(np.int32)
        label = seg_to_multilabel(seg)          # (3, H, W, D)

        # Convert to tensors
        image = torch.from_numpy(image)
        label = torch.from_numpy(label)

        # Crop
        if self.roi_size is not None:
            image, label = self._centre_crop(image, label)

        # Augmentations (training only)
        if self.augment:
            image, label = random_flip(image, label)
            image = random_intensity_shift(image)

        return {"image": image, "label": label, "subject": subject}


# ─────────────────────────────────────────────
#  DataLoader factory
# ─────────────────────────────────────────────

def get_dataloaders(
    data_root: str,
    val_fraction: float = 0.2,
    batch_size: int = 1,
    roi_size: Tuple[int, int, int] = (128, 128, 128),
    num_workers: int = 4,
    seed: int = 42,
) -> Tuple[DataLoader, DataLoader]:
    """
    Split subjects into train / val and return DataLoaders.
    """
    root = Path(data_root)
    all_subjects = sorted(d.name for d in root.iterdir() if d.is_dir())

    random.seed(seed)
    random.shuffle(all_subjects)
    n_val = max(1, int(len(all_subjects) * val_fraction))
    val_ids   = all_subjects[:n_val]
    train_ids = all_subjects[n_val:]

    train_ds = BraTSDataset(data_root, train_ids, roi_size=roi_size, augment=True)
    val_ds   = BraTSDataset(data_root, val_ids,   roi_size=roi_size, augment=False)

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True, drop_last=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=1, shuffle=False,
        num_workers=num_workers, pin_memory=True,
    )
    return train_loader, val_loader


# ─────────────────────────────────────────────
#  Sanity check (no GPU / data needed)
# ─────────────────────────────────────────────

if __name__ == "__main__":
    seg = np.array([0, 1, 2, 4, 1, 0, 4])
    ml  = seg_to_multilabel(seg)
    print("WT:", ml[0])   # 0,1,1,1,1,0,1
    print("TC:", ml[1])   # 0,1,0,1,1,0,1
    print("ET:", ml[2])   # 0,0,0,1,0,0,1
