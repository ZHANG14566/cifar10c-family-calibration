"""Recompute the paired family-level ECE differences and image-ID bootstrap intervals."""
import csv
from pathlib import Path

import numpy as np
from extended_analysis import FAMILIES, scores

ROOT = Path(__file__).resolve().parents[1]


def main():
    with np.load(ROOT/"results/predictions/formal_logits.npz") as data:
        y, ids, families = (data[key] for key in ("labels", "image_ids", "families"))
        sc = {key: scores(data[key], y) for key in ("C", "D")}
    rows = []
    for family in FAMILIES:
        mask = families == family
        unique, inverse = np.unique(ids[mask], return_inverse=True)
        n_ids, n = len(unique), int(mask.sum())
        count = np.bincount(inverse)
        residual = {}
        for key, values in sc.items():
            confidence = values["conf"][mask]
            bins = np.digitize(confidence, np.linspace(0, 1, 16)[1:-1])
            residual[key] = np.bincount(15*inverse+bins, weights=confidence-values["hit"][mask],
                                        minlength=15*n_ids).reshape(n_ids, 15)
        points = {key: np.abs(v.sum(axis=0)).sum()/n for key, v in residual.items()}
        rng = np.random.RandomState(0)
        boot = []
        for _ in range(500):
            draw = rng.choice(n_ids, size=n_ids, replace=True)
            gaps = {key: np.abs(v[draw].sum(axis=0)).sum()/count[draw].sum()
                    for key, v in residual.items()}
            boot.append(100*(gaps["D"]-gaps["C"]))
        lo, hi = np.percentile(boot, [2.5, 97.5])
        rows.append(dict(family=family, n_ids=n_ids, n_samples=n, ece_C=points["C"],
                         ece_D=points["D"], delta_pp=100*(points["D"]-points["C"]),
                         ci_lo_pp=lo, ci_hi_pp=hi))
    with (ROOT/"results/family_ece_delta.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()

