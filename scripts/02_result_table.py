#!/usr/bin/env python
"""Render the pilot result table.

Two modes:
  - default: read results/pilot_results.json (produced by 01_pilot.py) and print
    the markdown table (overall + paired D-C with CIs).
  - --recompute: ignore the JSON and recompute NLL / ECE / Acc / paired D-C
    directly from the saved per-sample logits (results/predictions/eval_logits.npz).
    This is the single-command route to regenerate the table from saved logits.

Usage:
    python scripts/02_result_table.py
    python scripts/02_result_table.py --recompute
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import config as C
from src import metrics as ME


def _recompute_and_print(npz: Path):
    d = np.load(npz)
    raw = torch.from_numpy(d["raw"]).double()
    B = torch.from_numpy(d["B"]).double()
    Cc = torch.from_numpy(d["C"]).double()
    D = torch.from_numpy(d["D"]).double()
    labels = torch.from_numpy(d["labels"])
    ids = d["image_ids"]

    rows = {}
    for name, lg in [("A", raw), ("B", B), ("C", Cc), ("D", D)]:
        rows[name] = {
            "nll": ME.nll(lg, labels),
            "ece": ME.ece(lg, labels),
            "acc": ME.accuracy(lg, labels),
        }
    pd = {
        "nll": ME.paired_nll_diff(D, labels, Cc),
        "ece": ME.paired_ece_diff(D, labels, Cc),
    }

    # bootstrap CIs (image-ID resample) on D-C paired diffs + per-setting NLL/ECE
    c = {}
    for name, lg in [("A", raw), ("B", B), ("C", Cc), ("D", D)]:
        for m, fn in [("nll", ME.nll), ("ece", ME.ece)]:
            lo, hi, _ = ME.bootstrap_ci_interval(fn, lg, labels, ids)
            c[f"{name}_{m}"] = (lo, hi)
    loN, hiN, _ = ME.bootstrap_ci_interval(ME.paired_nll_diff, D, labels, ids, paired_other_logits=Cc)
    loE, hiE, _ = ME.bootstrap_ci_interval(ME.paired_ece_diff, D, labels, ids, paired_other_logits=Cc)

    print("# Pilot results (recomputed from saved logits)\n")
    print("| setting | NLL | ECE(15) | Acc |")
    print("|---|---|---|---|")
    for name in ["A", "B", "C", "D"]:
        r = rows[name]
        print(f"| **{name}** | {r['nll']:.4f} | {r['ece']:.4f} | {r['acc']*100:.2f}% |")
    print(f"\n| D - C (paired) | {pd['nll']:+.4f} [95% CI {loN:+.4f}, {hiN:+.4f}] "
          f"| {pd['ece']:+.4f} [95% CI {loE:+.4f}, {hiE:+.4f}] | -- |")


def _print_from_json(p: Path):
    r = json.loads(p.read_text())
    meta = r["meta"]
    print("# Pilot results -- Robust Calibration with Multi-domain Temperature Scaling\n")
    print(f"- model: `{meta['model']}`, weight sha256 `{meta['weight_sha256'][:16]}...`")
    print(f"- corruptions (one per family): {meta['corruptions']}")
    print(f"- fit severities {meta['fit_severities']}, eval severities {meta['eval_severities']}")
    print(f"- fit on {meta['n_fit_ids']} IDs, evaluated on {meta['n_pilot_val_ids']} "
          f"pilot-val IDs (disjoint); {meta['n_sealed_eval_ids']} sealed IDs reserved")
    print(f"- eval samples: {meta['n_eval_samples']}")
    print(f"- normalization mean {meta['normalization']['mean']}, "
          f"std {meta['normalization']['std']}")
    print(f"- temperatures: T_B={meta['T_B']:.4f} T_C={meta['T_C']:.4f} "
          f"per-family={ {k: round(v,4) for k,v in meta['per_family_T'].items()} }")
    print(f"- wall-clock {meta['wall_clock_s']:.1f}s, peak VRAM {meta['peak_vram_mb']:.0f}MB\n")

    print("| setting | NLL | ECE(15) | Acc |")
    print("|---|---|---|---|")
    for name in ["A", "B", "C", "D"]:
        x = r[name]
        print(f"| **{name}** | {x['nll']:.4f} | {x['ece']:.4f} | {x['acc']*100:.2f}% |")
    pd = r["paired_D_minus_C"]
    print(f"\n| D - C (paired) | {pd['nll']:+.4f} | {pd['ece']:+.4f} | -- |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recompute", action="store_true",
                    help="recompute the table from saved per-sample logits")
    args = ap.parse_args()

    npz = C.PREDS_DIR / "eval_logits.npz"
    if args.recompute:
        if not npz.exists():
            print(f"no saved logits at {npz}; run scripts/01_pilot.py first")
            return
        _recompute_and_print(npz)
        return

    p = C.RESULTS_DIR / "pilot_results.json"
    if not p.exists():
        print(f"no results at {p}; run scripts/01_pilot.py first")
        return
    _print_from_json(p)


if __name__ == "__main__":
    main()