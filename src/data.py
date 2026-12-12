"""Data loading and ID-based splitting.

Loads:
  - Clean CIFAR-10 (torchvision) as the in-distribution source.
  - Official CIFAR-10-C .npy files from hendrycks/robustness.

Split (brief §6.2): by ORIGINAL IMAGE ID first. The calibration pool is carved from
the official test set's 10k image IDs (documented custom split); every clean image and
its corrupted copies inherit the same side. The eval set is SEALED.
"""
from __future__ import annotations

import numpy as np
import torch
from torchvision import datasets, transforms

from . import config as C


def get_clean_cifar10() -> tuple[np.ndarray, np.ndarray]:
    """Return (images [N,3,32,32] float32 in [0,1], labels [N]) for the test split."""
    tf = transforms.Compose([transforms.ToTensor()])
    ds = datasets.CIFAR10(root=C.DATA_DIR, train=False, download=True, transform=tf)
    imgs, labels = [], []
    for x, y in ds:
        imgs.append(x.numpy())
        labels.append(y)
    imgs = np.stack(imgs)  # already CHW float in [0,1]
    labels = np.asarray(labels, dtype=np.int64)
    return imgs, labels


def load_cifar10c() -> dict[str, np.ndarray]:
    """Load CIFAR-10-C from extracted .npy files.

    Returns dict: corruption_name -> array [50000, 32, 32, 3] of uint8 (0..255),
    HWC, **severity-major**: flat index = severity * 10000 + image_id, i.e. the
    first 10000 rows are severity 0 of all 10000 images, the next 10000 are
    severity 1, and so on through severity 4.

    Also loads labels.npy as `__labels__` [50000] uint8, severity-major with the
    same indexing (labels[s*10000 + i] = category of image i, identical across s).
    """
    d = C.CIFAR10_C_DIR
    if not d.exists():
        raise FileNotFoundError(f"CIFAR-10-C not extracted at {d}; run scripts/00_download_data.sh")
    out: dict[str, np.ndarray] = {}
    for corr in C.ALL_CORRUPTIONS + ["speckle_noise", "gaussian_blur", "saturate", "spatter"]:
        p = d / f"{corr}.npy"
        if p.exists():
            out[corr] = np.load(p)
    labels_path = d / "labels.npy"
    if labels_path.exists():
        out["__labels__"] = np.load(labels_path)
    return out


def make_id_split(seed: int = C.SEED) -> dict:
    """Deterministic, saved, ID-based split.

    Two-sided partition by ORIGINAL IMAGE ID:
      - calibration pool  = 2,000 image IDs, further split into:
          * `fit`  = calibration-pool IDs used to FIT temperatures (1,500)
          * `val`  = pilot-validation IDs (500), a subset of the calibration
                     pool used to EVALUATE the pilot. Disjoint from `fit`.
      - `eval` = 8,000 SEALED image IDs, reserved for the final 15-corruption
                 experiment (never used for fitting nor pilot evaluation).

    Every clean image and all its corrupted copies inherit the same side.
    Assertions enforce no overlap between `fit` and `val` and that `fit ∪ val`
    exactly equals the calibration pool.
    """
    rng = np.random.RandomState(seed)
    ids = rng.permutation(10_000)
    cal_pool = ids[: C.CALIBRATION_IDS]                       # 2,000
    val = cal_pool[: C.PILOT_VAL_IDS]                         # 500 (subset of cal pool)
    fit = cal_pool[C.PILOT_VAL_IDS:]                          # remaining 1,500
    eval_ids = ids[C.CALIBRATION_IDS: C.CALIBRATION_IDS + C.EVAL_IDS]  # 8,000 sealed

    # no overlap: pilot validation must be disjoint from temperature-fitting IDs
    assert len(set(val) & set(fit)) == 0, "pilot val IDs overlap fit IDs"
    assert set(val) | set(fit) == set(cal_pool), "fit ∪ val != calibration pool"
    assert len(set(cal_pool) & set(eval_ids)) == 0, "calibration overlaps sealed eval"
    return {
        "cal": cal_pool,      # = fit ∪ val (full calibration pool)
        "fit": fit,           # temperature-fitting IDs (1,500)
        "val": val,           # pilot-validation IDs (500)
        "eval": eval_ids,     # sealed final-eval IDs (8,000)
    }


def normalize_chw(imgs_chw_01: np.ndarray) -> np.ndarray:
    """CIFAR mean/std normalization for float CHW array in [0,1]."""
    mean = np.asarray(C.CIFAR_MEAN, dtype=np.float32).reshape(3, 1, 1)
    std = np.asarray(C.CIFAR_STD, dtype=np.float32).reshape(3, 1, 1)
    return (imgs_chw_01.astype(np.float32) - mean) / std


def normalize_hwc(imgs_hwc_u8: np.ndarray) -> np.ndarray:
    """Normalize uint8 HWC array in [0..255] -> float CHW normalized."""
    x = imgs_hwc_u8.astype(np.float32) / 255.0
    x = np.transpose(x, (0, 3, 1, 2))  # HWC -> CHW
    return normalize_chw(x)