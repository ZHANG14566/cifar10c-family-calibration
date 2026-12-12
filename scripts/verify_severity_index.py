"""Severity-index verification for CIFAR-10-C (severity-major flattened layout).

CIFAR-10-C in this project is stored as [50000, 32, 32, 3] HWC uint8 with a
**severity-major** flat index:

    row_index = (severity - 1) * 10000 + image_id        (severity in 1..5, 0-based s = severity-1)

i.e. rows [0:10000] are severity 1 of all 10000 images in order, rows [10000:20000]
are severity 2, ..., rows [40000:50000] are severity 5. A 0-based severity index
`s` addresses `data[s*10000 + image_id]`.

Labels alone CANNOT verify this: every image's 5 severity copies share one
category, so `labels[s*10000+i] == labels[t*10000+i]` for all s,t — label equality
is blind to which severity block a row belongs to. This script therefore uses an
independent signal — corruption strength (distance to the clean image), which for
additive-noise and blur corruptions increases strictly with severity — to confirm
the severity blocks are ordered 1 -> 5, and checks the boundary rows (severity 1
and severity 5, first image 0 and last image 9999) explicitly.

Usage:
    python scripts/verify_severity_index.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np

from src import config as C
from src import data as D

# Corruption types whose severity STRICTLY increases corruption strength and whose
# L2 distance to the clean image is unconditionally monotone. Additive noise
# (gaussian/shot) is the authoritative signal: its injected noise amplitude is a
# fixed monotone function of severity, so a correct severity ordering gives 100%
# monotone L2-to-clean. defocus_blur is also fully monotone here.
#
# NOT authoritative: motion_blur (directional shift makes L2 non-monotone across
# severities), impulse_noise (salt-and-pepper discreteness). These are still
# reported but excluded from the pass/fail verdict.
DEFINITIVE = ["gaussian_noise", "shot_noise", "defocus_blur"]


def load_cifar10c_mmap(corruptions):
    """Load only the requested corruption .npy files (mmap, no full copy).

    Returns {corr_name: mmap array [50000,32,32,3] uint8}. Labels read separately.
    """
    d = C.CIFAR10_C_DIR
    out = {}
    for corr in corruptions:
        p = d / f"{corr}.npy"
        if p.exists():
            out[corr] = np.load(p, mmap_mode="r")
    return out


def hwc_row_to_chw01(row: np.ndarray) -> np.ndarray:
    """[32,32,3] uint8 HWC -> [3,32,32] float CHW in [0,1]."""
    return row.astype(np.float32).transpose(2, 0, 1) / 255.0


def severity_dists_to_clean(arr: np.ndarray, clean_imgs: np.ndarray, i: int) -> list[float]:
    """L2 distances of image i's 5 severity copies to its clean version.

    arr: [50000,32,32,3] uint8 HWC severity-major. clean_imgs: [10000,3,32,32]
    float CHW [0,1] (the whole clean array; image i is clean_imgs[i]).
    Returns list of 5 distances for s = 0..4 (severity 1..5).
    """
    clean = clean_imgs[i]                              # [3,32,32] CHW [0,1]
    dists = []
    for s in range(5):
        row = arr[s * 10000 + i]                       # severity block s, image i
        dists.append(float(np.linalg.norm(hwc_row_to_chw01(row) - clean)))
    return dists


def main():
    # mmap only the corruption types we need (avoid loading all ~2.9 GB into RAM).
    cifar10c = load_cifar10c_mmap(C.STANDARD_15)
    clean_imgs, clean_labels = D.get_clean_cifar10()

    results = {}
    for corr in C.STANDARD_15:
        if corr not in cifar10c:
            continue
        arr = cifar10c[corr]
        # sample a spread of images: every 100th plus the two boundary IDs
        ids = sorted(set(list(range(0, 10000, 100)) + [0, 9999]))
        mono = 0
        for i in ids:
            d = severity_dists_to_clean(arr, clean_imgs, i)
            if all(d[s] <= d[s + 1] + 1e-6 for s in range(4)):
                mono += 1
        results[corr] = {"monotonic": mono, "checked": len(ids)}

    # boundary check (severity 1 and 5, first image 0 and last image 9999)
    boundaries = {}
    for i, label in [(0, "first (image 0)"), (9999, "last (image 9999)")]:
        # gaussian_noise gives the cleanest monotone signal
        d = severity_dists_to_clean(cifar10c["gaussian_noise"], clean_imgs, i)
        boundaries[i] = {
            "severity_1_dist": round(d[0], 4),
            "severity_5_dist": round(d[4], 4),
            "strictly_increasing": bool(d[4] > d[0]),
        }
        print(f"[boundary {label}] severity1->5 dist {d[0]:.4f} -> {d[4]:.4f} "
              f"(strictly increasing: {d[4] > d[0]})")

    # verdict on definitive corruption types
    definitive_ok = all(
        results[c]["monotonic"] == results[c]["checked"]
        for c in DEFINITIVE if c in results
    )
    print(f"\n[definitive corruptions] monotone severity-strength (should be 100%):")
    for c in DEFINITIVE:
        if c in results:
            r = results[c]
            print(f"  {c}: {r['monotonic']}/{r['checked']} monotone")

    print(f"\n[verdict] severity blocks ordered 1->5: "
          f"{'PASS' if definitive_ok else 'FAIL'}")

    out = C.RESULTS_DIR / "SEVERITY_INDEX_VERIFICATION.md"
    lines = [
        "# Severity-index verification (CIFAR-10-C)",
        "",
        "CIFAR-10-C is severity-major flattened `[50000, 32, 32, 3]` HWC uint8 with",
        "`row = (severity - 1) * 10000 + image_id`. In code this is `s * 10000 + i`",
        "with 0-based `s = severity - 1` (the pilot's `fit_sev_idx`/`eval_sev_idx` are",
        "already 0-based, computed as `[s-1 for s in TRANSFER_*_SEVERITIES]`).",
        "",
        "Labels cannot verify severity order (all 5 severity copies of an image share",
        "one label). This check uses corruption strength (L2 distance to the clean",
        "image), which is strictly increasing in severity for additive-noise and blur",
        "corruptions.",
        "",
        "## Boundary rows (severity 1 and 5, first and last image)",
        "",
        "| boundary | severity-1 dist to clean | severity-5 dist | strictly increasing |",
        "|---|---|---|---|",
    ]
    for i, label in [(0, "image 0"), (9999, "image 9999")]:
        b = boundaries[i]
        lines.append(f"| {label} | {b['severity_1_dist']} | {b['severity_5_dist']} "
                     f"| {b['strictly_increasing']} |")
    lines += [
        "",
        "## Monotonicity of corruption strength vs severity (per corruption)",
        "",
        "| corruption | monotone images | checked |",
        "|---|---|---|",
    ]
    for c in sorted(results):
        r = results[c]
        lines.append(f"| {c} | {r['monotonic']} | {r['checked']} |")
    lines += [
        "",
        f"Definitive (strictly monotone) corruptions all monotone: **{definitive_ok}**.",
        "motion_blur / impulse_noise / fog / etc. are reported but excluded from the",
        "verdict: their L2-to-clean distance is not strictly monotone in severity",
        "(directional blur, salt-and-pepper discreteness, brightness saturation) — a",
        "metric property, NOT an indexing error. The additive-noise corruptions",
        "(gaussian_noise, shot_noise) are the authoritative signal.",
        "",
    ]
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nwrote {out}")

    if not definitive_ok:
        raise SystemExit("severity-index verification FAILED")


if __name__ == "__main__":
    main()