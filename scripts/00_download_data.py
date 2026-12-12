#!/usr/bin/env python
"""Download required assets (weights, CIFAR-10-C) with integrity checks.

- Weights: chenyaofo/pytorch-cifar-models MobileNetV2 x1.0 (9,193,273 bytes).
- CIFAR-10-C: hendrycks/robustness official pre-generated corruptions (2.92 GB).
- Clean CIFAR-10: torchvision (downloads on first use in data.py).

Resumes partial downloads via HTTP Range; verifies size + SHA-256.
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import urllib.request

from src import config as C


def _download(url: str, dest: Path, expected_size: int, sha256: str | None = None):
    dest.parent.mkdir(parents=True, exist_ok=True)
    existing = dest.stat().st_size if dest.exists() else 0
    if existing == expected_size:
        print(f"  {dest.name}: already complete ({existing} bytes), skipping")
    elif existing > expected_size:
        raise RuntimeError(
            f"{dest}: existing size {existing} > expected {expected_size}; "
            f"file is corrupt (over-appended) — delete it to re-download cleanly."
        )
    else:
        headers = {}
        if existing > 0:
            headers["Range"] = f"bytes={existing}-"
        req = urllib.request.Request(url, headers=headers)
        mode = "ab" if existing > 0 else "wb"
        with urllib.request.urlopen(req) as r, open(dest, mode) as f:
            total = existing
            while True:
                chunk = r.read(1 << 20)
                if not chunk:
                    break
                f.write(chunk)
                total += len(chunk)
                frac = total / expected_size
                print(f"  {dest.name}: {total/1e9:.2f}/{expected_size/1e9:.2f} GB "
                      f"({frac*100:.1f}%)", end="\r", flush=True)
        print()

    size = dest.stat().st_size
    if size != expected_size:
        raise RuntimeError(f"{dest}: size {size} != expected {expected_size}")
    if sha256:
        got = hashlib.sha256(dest.read_bytes()).hexdigest()
        if got != sha256:
            raise RuntimeError(f"{dest}: SHA-256 {got} != expected {sha256}")
        print(f"{dest.name}: OK (sha256 {got[:16]}...)")


def main():
    print("== weights ==")
    _download(C.WEIGHT_URL, Path(C.WEIGHTS_DIR) / C.WEIGHT_FILENAME,
              C.WEIGHT_SIZE, C.WEIGHT_SHA256)

    print("== CIFAR-10-C ==")
    _download(C.CIFAR10_C_URL, C.CIFAR10_C_TAR, C.CIFAR10_C_SIZE, C.CIFAR10_C_SHA256)

    print("== extract CIFAR-10-C ==")
    import tarfile
    # The tar's top-level entry is "CIFAR-10-C/", so extract into
    # CIFAR10_C_DIR.parent (= DATA_DIR/"CIFAR-10-C") to land the .npy files at
    # CIFAR10_C_DIR (= DATA_DIR/"CIFAR-10-C"/"CIFAR-10-C"). Idempotent by checking
    # for labels.npy.
    labels_npy = C.CIFAR10_C_DIR / "labels.npy"
    if not labels_npy.exists():
        C.CIFAR10_C_DIR.parent.mkdir(parents=True, exist_ok=True)
        with tarfile.open(C.CIFAR10_C_TAR) as t:
            t.extractall(C.CIFAR10_C_DIR.parent)
        print("extracted")
    else:
        print("already extracted")

    print("DONE")


if __name__ == "__main__":
    main()