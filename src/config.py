"""Global configuration for the corruption-calibration experiment.

All experiment decisions (splits, families, severities, metrics) live here so
every downstream script and the paper's recompute path share one source of truth.

Protocol (user-specified, binding):
  - One model first: CIFAR-10 MobileNetV2 x1.0 from chenyaofo/pytorch-cifar-models.
  - One dataset: official pre-generated CIFAR-10-C from hendrycks/robustness.
  - Split by ORIGINAL IMAGE ID first, then fit temperatures. Clean + all corrupted
    copies of an image stay on the same side. Calibration subset is carved from the
    official CIFAR-10 test set (a documented CUSTOM split).
  - Evaluation set is SEALED (never used for fitting T, nor for pilot debugging).
  - Four settings on the SAME eval images: A raw, B global-T-from-clean,
    C global-T-from-corrupted, D per-family-T (same samples/labels/severity as C).
  - Core comparison: D vs C. D is a conditional (known corruption family) experiment.
  - All temperatures > 0, fit by minimizing NLL on their calibration set.
  - Transfer test: fit severity {1,3,5}, eval severity {2,4}.
  - Metrics: NLL, ECE (15 equal-width bins), accuracy, paired D-C; CI by image-ID resample.
  - Positive-temperature class-invariance is an automated assertion.
"""
from __future__ import annotations

import os
from pathlib import Path

# --------------------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
WEIGHTS_DIR = ROOT / "weights"
RESULTS_DIR = ROOT / "results"
SPLITS_DIR = ROOT / "splits"
LOGS_DIR = ROOT / "logs"
PREDS_DIR = ROOT / "results" / "predictions"

for _d in (DATA_DIR, WEIGHTS_DIR, RESULTS_DIR, SPLITS_DIR, LOGS_DIR, PREDS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------------- model
MODEL_NAME = "cifar10_mobilenetv2_x1_0"
MODEL_WIDTH_MULT = 1.0
NUM_CLASSES = 10
WEIGHT_FILENAME = "cifar10_mobilenetv2_x1_0-fe6a5b48.pt"
WEIGHT_URL = (
    "https://github.com/chenyaofo/pytorch-cifar-models/releases/download/"
    "mobilenetv2/cifar10_mobilenetv2_x1_0-fe6a5b48.pt"
)
# SHA-256 of the 9,193,273-byte release asset, recomputed from a byte-complete
# download (matches the '-fe6a5b48' fragment in the release filename).
WEIGHT_SHA256 = "fe6a5b4808c9b1b7a440c02fa19a10dc3d8ea5c63e38381b2f60b1937958735e"
WEIGHT_SIZE = 9193273
# author-reported clean CIFAR-10 test accuracy (pytorch-cifar-models README)
REPORTED_CLEAN_ACC = 93.79  # %

# CIFAR-10 (clean) normalization constants.
#
# The publisher (chenyaofo/pytorch-cifar-models) records std (0.2023, 0.1994,
# 0.2010) — the CIFAR-10 per-channel population std on [0,1] — NOT the torchvision
# default (0.2470, 0.2435, 0.2616). A single-variable clean-accuracy re-test
# (results/CLEAN_ACC_VERIFICATION.md) confirmed the publisher std reproduces the
# reported accuracy: 94.05% measured vs 93.79% reported. All formal experiments
# therefore use the publisher std uniformly so settings B/C/D share one
# preprocessing. Mean is identical under both conventions.
CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2023, 0.1994, 0.2010)

# Normalization parameters as a single frozen dict, recorded verbatim into the
# logits-cache metadata so any consumer can verify which preprocessing a cached
# logits file was produced with.
NORMALIZATION: dict[str, tuple[float, float, float]] = {
    "mean": CIFAR_MEAN,
    "std": CIFAR_STD,
}

# --------------------------------------------------------------------------- data
CIFAR10_C_TAR = DATA_DIR / "CIFAR-10-C.tar"
# The Hendrycks CIFAR-10-C tar extracts with a top-level "CIFAR-10-C/" dir, so the
# .npy files land under DATA_DIR/CIFAR-10-C/CIFAR-10-C/. Point CIFAR10_C_DIR at
# that actual location (00_download_data.py extracts to DATA_DIR/CIFAR-10-C and the
# tar's own CIFAR-10-C/ prefix produces this nesting).
CIFAR10_C_DIR = DATA_DIR / "CIFAR-10-C" / "CIFAR-10-C"
CIFAR10_C_URL = "https://zenodo.org/records/2535967/files/CIFAR-10-C.tar"
CIFAR10_C_SHA256 = None  # filled post-download; see data/CHECKSUMS.md
CIFAR10_C_SIZE = 2918471680  # byte-complete size of the official CIFAR-10-C.tar

# Corruption taxonomy (ImageNet-C). Families used to group per-family temperatures.
CORRUPTIONS_BY_FAMILY: dict[str, list[str]] = {
    "noise": ["gaussian_noise", "shot_noise", "impulse_noise", "speckle_noise"],
    "blur": ["defocus_blur", "glass_blur", "motion_blur", "zoom_blur"],
    "weather": ["snow", "frost", "fog", "brightness"],
    "digital": ["contrast", "elastic_transform", "pixelate", "jpeg_compression"],
}
FAMILY_OF: dict[str, str] = {
    c: f for f, cs in CORRUPTIONS_BY_FAMILY.items() for c in cs
}
ALL_CORRUPTIONS: list[str] = [c for cs in CORRUPTIONS_BY_FAMILY.values() for c in cs]
# The primary experiment uses the 15 standard corruptions below. The archive also
# contains speckle_noise, gaussian_blur, spatter and saturate.
STANDARD_15: list[str] = [
    "gaussian_noise", "shot_noise", "impulse_noise", "defocus_blur", "glass_blur",
    "motion_blur", "zoom_blur", "snow", "frost", "fog", "brightness", "contrast",
    "elastic_transform", "pixelate", "jpeg_compression",
]
SEVERITIES = [1, 2, 3, 4, 5]

# Pilot corruptions: ONE per family (brief §6.5 "pilot = one corruption per family").
PILOT_CORRUPTIONS: dict[str, str] = {
    "noise": "gaussian_noise",
    "blur": "defocus_blur",
    "weather": "fog",
    "digital": "jpeg_compression",
}

# --------------------------------------------------------------------- split scheme
# The official CIFAR-10 test set has 10,000 images. We carve a CUSTOM split:
#   calibration pool = 2,000 image IDs
#       fit = 1,500 IDs  (temperature fitting)
#       val = 500 IDs    (pilot validation; DISJOINT from fit, subset of the pool)
#   eval (sealed)  = 8,000 IDs  (final 15-corruption experiment ONLY)
# Each image's clean + all corrupted copies inherit its side. The sealed eval set is
# never used for fitting NOR for pilot evaluation — it is reserved for the final run.
CALIBRATION_IDS = 2000
EVAL_IDS = 8000          # 10000 - CALIBRATION_IDS
PILOT_VAL_IDS = 500      # pilot-validation IDs, carved from the calibration side
SEED = 20261120          # fixes the ID shuffle -> fully reproducible split

# Transfer-test severities (fit vs eval), brief §6.4.
TRANSFER_FIT_SEVERITIES = [1, 3, 5]
TRANSFER_EVAL_SEVERITIES = [2, 4]

# ---------------------------------------------------------------------- metrics
ECE_N_BINS = 15          # equal-WIDTH confidence bins (brief §4, §6.4)
N_RESAMPLE = 500         # image-ID bootstrap replicates for CIs
TEMPERATURE_LB = 1e-3    # minimum temperature (T > 0; fit in log-space to enforce)

# ------------------------------------------------------------------------ compute
DEVICE = "cuda" if os.environ.get("USE_CUDA", "1") == "1" else "cpu"
BATCH_SIZE = 512  # small enough for 4GB VRAM with 32x32 inputs
NUM_WORKERS = 2
