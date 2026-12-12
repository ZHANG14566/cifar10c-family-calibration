#!/usr/bin/env python
"""Recompute the formal main table directly from the saved formal logits.

Independent of formal_results.json: reads results/predictions/formal_logits.npz and
recomputes NLL / ECE / Acc / paired D-C (with image-ID bootstrap 95% CIs), plus a
per-corruption-family breakdown.

Usage:
    python scripts/04_formal_recompute.py
    python scripts/04_formal_recompute.py --out results/FORMAL_RECOMPUTE.md
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import config as C
from src import metrics as ME


def _fmt(x: float, nd: int = 4) -> str:
    return f"{x:.{nd}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None, help="write markdown to this file")
    ap.add_argument("--npz", default=None, help="logits npz (default formal_logits.npz)")
    args = ap.parse_args()

    npz_path = Path(args.npz) if args.npz else (C.PREDS_DIR / "formal_logits.npz")
    d = np.load(npz_path)

    raw = torch.from_numpy(d["raw"]).double()
    B = torch.from_numpy(d["B"]).double()
    Cc = torch.from_numpy(d["C"]).double()
    Dg = torch.from_numpy(d["D"]).double()
    labels = torch.from_numpy(d["labels"])
    ids = d["image_ids"]
    families = d["families"]
    corruptions = d["corruptions"]
    sev = d["sev"]

    n_eval_ids = len(np.unique(ids))
    n_samples = len(labels)
    n_corr = len(np.unique(corruptions))

    lines = []
    add = lines.append

    add("# Formal main table (recomputed from saved logits)\n")
    add(f"- eval set: **{n_eval_ids} sealed image IDs**, {n_samples} samples "
        f"({n_corr} corruptions x transfer-eval severities {C.TRANSFER_EVAL_SEVERITIES}).")
    add(f"- fit: {C.TRANSFER_FIT_SEVERITIES} severities on the "
        f"{C.CALIBRATION_IDS - C.PILOT_VAL_IDS} fit IDs (same as pilot). "
        f"D = one temperature per corruption family, conditional on the known family.\n")

    rows = {}
    for name, lg in [("A", raw), ("B", B), ("C", Cc), ("D", Dg)]:
        rows[name] = {
            "nll": ME.nll(lg, labels),
            "ece": ME.ece(lg, labels),
            "acc": ME.accuracy(lg, labels),
        }
    pd = {
        "nll": ME.paired_nll_diff(Dg, labels, Cc),
        "ece": ME.paired_ece_diff(Dg, labels, Cc),
    }

    # CIs
    ci, pd_ci = {}, {}
    for name, lg in [("A", raw), ("B", B), ("C", Cc), ("D", Dg)]:
        for m, fn in [("nll", ME.nll), ("ece", ME.ece)]:
            lo, hi, _ = ME.bootstrap_ci_interval(fn, lg, labels, ids)
            ci[f"{name}_{m}"] = (lo, hi)
    loN, hiN, _ = ME.bootstrap_ci_interval(
        ME.paired_nll_diff, Dg, labels, ids, paired_other_logits=Cc)
    loE, hiE, _ = ME.bootstrap_ci_interval(
        ME.paired_ece_diff, Dg, labels, ids, paired_other_logits=Cc)
    pd_ci = {"nll": (loN, hiN), "ece": (loE, hiE)}

    add("| setting | NLL | ECE(15) | Acc |")
    add("|---|---|---|---|")
    for name in ["A", "B", "C", "D"]:
        r = rows[name]
        add(f"| **{name}** | {_fmt(r['nll'])} | {_fmt(r['ece'])} | {r['acc']*100:.2f}% |")
    add("")
    add("**D − C (paired, image-ID bootstrap 95% CI):**")
    add("")
    add("| metric | D − C | 95% CI |")
    add("|---|---|---|")
    add(f"| NLL | {pd['nll']:+.4f} | [{pd_ci['nll'][0]:+.4f}, {pd_ci['nll'][1]:+.4f}] |")
    add(f"| ECE | {pd['ece']:+.4f} | [{pd_ci['ece'][0]:+.4f}, {pd_ci['ece'][1]:+.4f}] |")
    add("")

    # per-family breakdown of D vs C (NLL and ECE)
    add("## Per-family D − C (NLL / ECE)")
    add("")
    add("| family | n samples | NLL C | NLL D | ΔNLL (D−C) | ECE C | ECE D | ΔECE (D−C) |")
    add("|---|---|---|---|---|---|---|---|")
    fam_order = sorted(set(families.tolist()))
    for fam in fam_order:
        m = families == fam
        n = int(m.sum())
        nll_c = ME.nll(Cc[m], labels[m])
        nll_d = ME.nll(Dg[m], labels[m])
        ece_c = ME.ece(Cc[m], labels[m])
        ece_d = ME.ece(Dg[m], labels[m])
        add(f"| {fam} | {n} | {_fmt(nll_c)} | {_fmt(nll_d)} | {nll_d-nll_c:+.4f} "
            f"| {_fmt(ece_c)} | {_fmt(ece_d)} | {ece_d-ece_c:+.4f} |")
    add("")

    text = "\n".join(lines)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
        print(f"\n(written to {args.out})")
    else:
        # print ASCII-safe (Windows console may be cp936/gbk and cannot encode
        # the U+2212 minus sign); the --out path writes full UTF-8.
        print(text.replace("−", "-").replace("–", "-"))


if __name__ == "__main__":
    main()