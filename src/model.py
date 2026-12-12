"""Model loading and inference.

Loads the CIFAR-10-dedicated MobileNetV2 x1.0 from chenyaofo/pytorch-cifar-models
(vendored architecture in mobilenetv2_vendor.py) and produces per-sample logits.

Weight integrity (brief §6.1): source, version, SHA-256 and size are asserted
on load; the classifier output is asserted to be 10-class.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import torch

from . import config as C
from .mobilenetv2_vendor import MobileNetV2


def verify_weight_file() -> dict:
    """Return integrity info; raise if the weight file is missing/mismatched."""
    p = Path(C.WEIGHTS_DIR) / C.WEIGHT_FILENAME
    if not p.exists():
        raise FileNotFoundError(f"Missing weights at {p}")
    data = p.read_bytes()
    info = {
        "path": str(p),
        "size": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
        "url": C.WEIGHT_URL,
        "expected_sha256": C.WEIGHT_SHA256,
        "expected_size": C.WEIGHT_SIZE,
    }
    if info["size"] != C.WEIGHT_SIZE:
        raise RuntimeError(
            f"Weight size mismatch: got {info['size']}, expected {C.WEIGHT_SIZE} "
            f"(likely a truncated download of {p})."
        )
    if info["sha256"] != C.WEIGHT_SHA256:
        raise RuntimeError(
            f"Weight SHA-256 mismatch: got {info['sha256']}, "
            f"expected {C.WEIGHT_SHA256}."
        )
    return info


def load_model(device: str | None = None) -> MobileNetV2:
    device = device or C.DEVICE
    info = verify_weight_file()
    model = MobileNetV2(num_classes=C.NUM_CLASSES, width_mult=C.MODEL_WIDTH_MULT)
    sd = torch.load(info["path"], map_location="cpu", weights_only=True)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"State-dict mismatch: missing={missing}, unexpected={unexpected}")
    # assert 10-class output
    out_classes = model.classifier[-1].out_features
    assert out_classes == C.NUM_CLASSES, f"classifier output {out_classes} != {C.NUM_CLASSES}"
    model.eval()
    model.to(device)
    return model


@torch.no_grad()
def compute_logits(model, images_chw_normalized: torch.Tensor, device: str | None = None):
    """images_chw_normalized: [N,3,32,32] float32, already CIFAR mean/std normalized.

    Returns logits [N, C] on CPU.
    """
    device = device or C.DEVICE
    model.eval()
    outs = []
    for i in range(0, len(images_chw_normalized), C.BATCH_SIZE):
        batch = images_chw_normalized[i : i + C.BATCH_SIZE].to(device)
        outs.append(model(batch).detach().cpu())
    return torch.cat(outs, dim=0)