"""Stage-3 formal run: all 15 standard corruptions on the sealed 8,000-ID eval set.

Mirrors the validated pilot (scripts/01_pilot.py) exactly, but:
  - runs ALL 15 standard corruptions (config.STANDARD_15), grouped into the four
    corruption families (noise/blur/weather/digital),
  - evaluates on the SEALED 8,000 eval image IDs (never used for fitting nor for
    the pilot), at transfer-eval severities {2,4},
  - fits temperatures on the same 1,500 fit IDs at transfer-fit severities {1,3,5}.

The frozen split (splits/*.npy) and the frozen preprocessing (publisher std) are
re-asserted on load so the formal numbers are reproducible from the pilot commit.

Outputs (distinct from the pilot):
  - results/formal_results.json        -> metrics, temperatures, CIs, meta
  - results/predictions/formal_logits.npz -> per-sample logits A/B/C/D + labels/etc.
  - results/FORMAL_RECOMPUTE.md        -> main table recomputed from the logits

Usage:
    python scripts/03_formal.py           # full 15-corruption formal run
    python scripts/03_formal.py --debug   # single-corruption smoke test (no save)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import config as C
from src import data as D
from src import metrics as ME
from src import temperature as T
from src import model as M
from src.model import load_model, compute_logits


def _peak_vram_mb(device: str) -> float:
    if device == "cuda":
        return torch.cuda.max_memory_allocated() / 1e6
    return 0.0


def _assert_frozen_split(split: dict) -> dict[str, np.ndarray]:
    """Recompute-and-compare the deterministic split against the committed arrays,
    so the formal run provably uses the same fit/val/eval IDs as the pilot."""
    for key in ("cal", "fit", "val", "eval"):
        committed = np.load(C.SPLITS_DIR / f"{key}_ids.npy")
        mine = np.asarray(split[key])
        assert np.array_equal(np.sort(committed), np.sort(mine)), (
            f"split {key} differs from committed {key}_ids.npy"
        )
    return {k: np.asarray(v) for k, v in split.items()}


def _gather(selection: list[tuple[str, np.ndarray, int]], labels: np.ndarray,
            fam_of: dict, ids: np.ndarray) -> tuple:
    """Gather aligned arrays over (corr, logits[5,10000,C], sev_idx) selections.

    For each (corr, logits, s) in `selection`, take rows `ids` at 0-based severity
    `s` and stack. Returns:
      logits[N,C], labels[N], families[N], image_ids[N], sev[N] (1-based), corr[N]
    """
    ids = np.asarray(ids)
    lg_l, lb_l, fa_l, id_l, sev_l, co_l = [], [], [], [], [], []
    for corr, logits, s in selection:
        lg_l.append(logits[s, ids, :])
        lb_l.append(labels[s * 10000 + ids])
        fa_l.append(np.full(len(ids), fam_of[corr]))
        id_l.append(ids)
        sev_l.append(np.full(len(ids), s + 1))
        co_l.append(np.full(len(ids), corr))
    return (
        np.concatenate(lg_l),
        np.concatenate(lb_l),
        np.concatenate(fa_l),
        np.concatenate(id_l),
        np.concatenate(sev_l),
        np.concatenate(co_l),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--debug", action="store_true",
                    help="single-corruption smoke test, no files saved")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    device = args.device or C.DEVICE
    t0 = time.time()

    corruptions = C.STANDARD_15
    if args.debug:
        corruptions = corruptions[:1]

    # ---- 1. model + integrity ----------------------------------------------
    info = M.verify_weight_file()
    print(f"[model] SHA-256 {info['sha256'][:16]}... size {info['size']} (verified)")
    model = load_model(device)

    # ---- 2. data + frozen split --------------------------------------------
    clean_imgs, clean_labels = D.get_clean_cifar10()     # [10000,3,32,32] CHW [0,1]
    cifar10c = D.load_cifar10c()
    assert cifar10c["__labels__"].shape[0] == 50000
    split = _assert_frozen_split(D.make_id_split())

    fit_ids = split["fit"]
    val_ids = split["val"]
    eval_ids = split["eval"]   # sealed 8,000
    assert len(set(eval_ids) & set(fit_ids)) == 0
    assert len(set(eval_ids) & set(val_ids)) == 0
    assert len(eval_ids) == C.EVAL_IDS

    # ---- 3. clean-set logits (for T_B and clean accuracy) -------------------
    clean_t = torch.from_numpy(D.normalize_chw(clean_imgs)).float()
    clean_logits = compute_logits(model, clean_t, device)      # [10000, 10]
    clean_acc = ME.accuracy(clean_logits, torch.from_numpy(clean_labels))
    print(f"[clean] measured {clean_acc*100:.2f}% (publisher reports "
          f"{C.REPORTED_CLEAN_ACC}%)")

    # ---- 4. per-corruption logits (all 5 severities, all 10000 images) -----
    labels_c = torch.from_numpy(cifar10c["__labels__"].astype(np.int64))
    logits_by_corr: dict[str, np.ndarray] = {}
    for ci, corr in enumerate(corruptions, 1):
        arr = cifar10c[corr]                                   # [50000,32,32,3] u8 HWC
        imgs = D.normalize_hwc(arr)                            # [50000,3,32,32] CHW norm
        lg = compute_logits(model, torch.from_numpy(imgs).float(), device)
        logits_by_corr[corr] = lg.numpy().reshape(5, 10000, -1)
        print(f"[logits] ({ci}/{len(corruptions)}) {corr}: done [5,10000,10]")

    # ---- 5. assemble fit (transfer-fit severities) and eval (transfer-eval) --
    fit_sev_idx = [s - 1 for s in C.TRANSFER_FIT_SEVERITIES]     # 0,2,4  (sev 1,3,5)
    eval_sev_idx = [s - 1 for s in C.TRANSFER_EVAL_SEVERITIES]   # 1,3    (sev 2,4)

    # fitting pool: all corruptions at FIT severities on FIT ids
    fit_sel = [(corr, logits_by_corr[corr], s) for corr in corruptions for s in fit_sev_idx]
    fit_logits, fit_labels, fit_fam, _fid, _fsv, _fc = _gather(
        fit_sel, labels_c.numpy(), C.FAMILY_OF, fit_ids)
    fit_logits_t = torch.from_numpy(fit_logits)
    fit_labels_t = torch.from_numpy(fit_labels)

    # eval pool: all corruptions at EVAL severities on sealed EVAL ids
    eval_sel = [(corr, logits_by_corr[corr], s) for corr in corruptions for s in eval_sev_idx]
    eval_logits, eval_labels, eval_fam, eval_ids_arr, eval_sev, eval_corr = _gather(
        eval_sel, labels_c.numpy(), C.FAMILY_OF, eval_ids)
    eval_logits_t = torch.from_numpy(eval_logits)
    eval_labels_t = torch.from_numpy(eval_labels)

    # ---- 6. fit temperatures -----------------------------------------------
    fit_clean_logits = clean_logits[fit_ids]
    fit_clean_labels_t = torch.from_numpy(clean_labels[fit_ids])
    T_B = T.fit_temperature(fit_clean_logits, fit_clean_labels_t)
    T_C = T.fit_temperature(fit_logits_t, fit_labels_t)
    per_fam_T = T.fit_per_family_temperatures(fit_logits_t, fit_labels_t, fit_fam)
    print(f"[temp] T_B={T_B:.4f} T_C={T_C:.4f} per-family="
          f"{ {k: round(v,4) for k,v in per_fam_T.items()} }")

    # ---- 7. four settings on the sealed eval set ----------------------------
    raw = eval_logits_t
    b = T.apply_global_temperature(eval_logits_t, T_B)
    c = T.apply_global_temperature(eval_logits_t, T_C)
    d = T.apply_family_temperatures(eval_logits_t, eval_fam, per_fam_T)

    assert ME.class_invariance_check(raw, b), "B changed a prediction"
    assert ME.class_invariance_check(raw, c), "C changed a prediction"
    assert ME.class_invariance_check(raw, d), "D changed a prediction"
    print("[check] positive-T class invariance: PASSED")

    results = {}
    for name, lg in [("A", raw), ("B", b), ("C", c), ("D", d)]:
        results[name] = {
            "nll": ME.nll(lg, eval_labels_t),
            "ece": ME.ece(lg, eval_labels_t),
            "acc": ME.accuracy(lg, eval_labels_t),
        }
    results["paired_D_minus_C"] = {
        "nll": ME.paired_nll_diff(d, eval_labels_t, c),
        "ece": ME.paired_ece_diff(d, eval_labels_t, c),
    }

    # ---- 8. bootstrap CIs (image-ID resample) -------------------------------
    for name, lg in [("A", raw), ("B", b), ("C", c), ("D", d)]:
        for m in ["nll", "ece"]:
            fn = ME.nll if m == "nll" else ME.ece
            lo, hi, mean = ME.bootstrap_ci_interval(fn, lg, eval_labels_t, eval_ids_arr)
            results[name][f"{m}_ci95"] = [round(lo, 5), round(hi, 5)]
    lo, hi, _ = ME.bootstrap_ci_interval(
        ME.paired_nll_diff, d, eval_labels_t, eval_ids_arr, paired_other_logits=c)
    results["paired_D_minus_C"]["nll_ci95"] = [round(lo, 5), round(hi, 5)]
    lo, hi, _ = ME.bootstrap_ci_interval(
        ME.paired_ece_diff, d, eval_labels_t, eval_ids_arr, paired_other_logits=c)
    results["paired_D_minus_C"]["ece_ci95"] = [round(lo, 5), round(hi, 5)]

    # ---- 9. save (unless debug) ----------------------------------------------
    elapsed = time.time() - t0
    results["meta"] = {
        "model": C.MODEL_NAME, "weight_sha256": info["sha256"],
        "corruptions": corruptions,
        "n_corruptions": len(corruptions),
        "fit_severities": C.TRANSFER_FIT_SEVERITIES,
        "eval_severities": C.TRANSFER_EVAL_SEVERITIES,
        "n_fit_ids": int(len(fit_ids)), "n_eval_ids": int(len(eval_ids)),
        "n_fit_samples": int(len(fit_logits_t)),
        "n_eval_samples": int(len(eval_logits_t)),
        "split_note": "formal fit on 'fit' IDs, evaluated on the 8,000 SEALED 'eval' IDs",
        "T_B": T_B, "T_C": T_C, "per_family_T": per_fam_T,
        "clean_acc": clean_acc,
        "wall_clock_s": elapsed, "peak_vram_mb": _peak_vram_mb(device),
        "device": device,
        "normalization": {"mean": list(C.CIFAR_MEAN), "std": list(C.CIFAR_STD)},
        "corruptions_by_family": C.CORRUPTIONS_BY_FAMILY,
    }

    print("\n========== FORMAL RESULTS (all 15 corruptions, sealed eval) ==========")
    for name in ["A", "B", "C", "D"]:
        r = results[name]
        print(f"{name}: NLL={r['nll']:.4f}  ECE={r['ece']:.4f}  Acc={r['acc']*100:.2f}%")
    pd = results["paired_D_minus_C"]
    print(f"D - C : NLL={pd['nll']:+.4f} [95% CI {pd['nll_ci95'][0]:+.4f}, "
          f"{pd['nll_ci95'][1]:+.4f}]  "
          f"ECE={pd['ece']:+.4f} [95% CI {pd['ece_ci95'][0]:+.4f}, "
          f"{pd['ece_ci95'][1]:+.4f}]")
    print(f"wall-clock={elapsed:.1f}s  peak_vram={results['meta']['peak_vram_mb']:.0f}MB")

    if args.debug:
        print("[debug] not saving")
        return

    C.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    C.PREDS_DIR.mkdir(parents=True, exist_ok=True)
    with open(C.RESULTS_DIR / "formal_results.json", "w") as f:
        json.dump(results, f, indent=2)

    # per-sample logits + per-sample corruption/family/severity for the recompute
    # path and the per-family breakdown in the paper.
    np.savez_compressed(
        C.PREDS_DIR / "formal_logits.npz",
        raw=raw.numpy(), B=b.numpy(), C=c.numpy(), D=d.numpy(),
        labels=eval_labels, families=eval_fam, sev=eval_sev,
        corruptions=eval_corr, image_ids=eval_ids_arr,
        clean_mean=np.asarray(C.CIFAR_MEAN, dtype=np.float32),
        clean_std=np.asarray(C.CIFAR_STD, dtype=np.float32),
    )
    # also persist per-corruption logits at ALL severities for full-accountability
    # (saved compactly as float16; the eval/fit slices above are exact float32 copies).
    np.savez_compressed(
        C.PREDS_DIR / "formal_allcorr_logits.npz",
        **{corr: logits_by_corr[corr].astype(np.float16)
           for corr in corruptions},
        labels_c=labels_c.numpy().astype(np.int64),
        clean_logits=clean_logits.numpy().astype(np.float32),
        clean_labels=clean_labels.astype(np.int64),
    )
    print(f"results -> {C.RESULTS_DIR / 'formal_results.json'}")
    print(f"logits  -> {C.PREDS_DIR / 'formal_logits.npz'}")


if __name__ == "__main__":
    main()