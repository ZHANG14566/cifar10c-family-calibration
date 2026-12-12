"""Stage 2 pilot: one model (MobileNetV2 x1.0), one corruption per family.

End-to-end run of the four settings A/B/C/D on shared, ID-split eval images, with
the pre-fixed transfer test (fit severity {1,3,5}, eval {2,4}).

Outputs (brief §6.5): per-sample logits, split files, fitted temperatures, a JSON
result table, and a printed summary with wall-clock + peak VRAM.

Usage:
    python scripts/01_pilot.py           # full pilot (one corruption per family)
    python scripts/01_pilot.py --debug   # tiny val-side smoke test
"""
from __future__ import annotations

import argparse
import json
import time
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import config as C
from src import data as D
from src import model as M
from src import temperature as T
from src import metrics as ME
from src.model import load_model, compute_logits


def _peak_vram_mb(device: str) -> float:
    if device == "cuda":
        return torch.cuda.max_memory_allocated() / 1e6
    return 0.0


def _gather_pilot(logits_by_corr, labels, fam_of, corruptions, sev_slices, ids):
    """Stack logits for the pilot corruptions at the requested severities, selecting
    only the given image `ids`, returning aligned arrays:
    logits [M,C], labels [M], families [M], image_ids [M], sev [M].

    `logits_by_corr[corr]` is [5, 10000, C] severity-major (logits[s, i, :]).
    `labels` is [50000] severity-major (labels[s*10000 + i] = category of image i).
    `ids` is an int array of image indices (0..9999); `sev_slices` is 0-based.
    """
    ids = np.asarray(ids)
    logits_list, labels_list, fam_list, id_list, sev_list = [], [], [], [], []
    for corr in corruptions:
        fam = fam_of[corr]
        logits = logits_by_corr[corr]  # [5, 10000, C]
        for s in sev_slices:  # 0-based severity index
            logits_list.append(logits[s, ids, :])            # [len(ids), C]
            labels_list.append(labels[s * 10000 + ids])      # severity-major labels
            fam_list.append(np.full(len(ids), fam))
            id_list.append(ids)
            sev_list.append(np.full(len(ids), s + 1))
    return (
        np.concatenate(logits_list, axis=0),
        np.concatenate(labels_list),
        np.concatenate(fam_list),
        np.concatenate(id_list),
        np.concatenate(sev_list),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--debug", action="store_true", help="tiny smoke test on val side")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    device = args.device or C.DEVICE
    t0 = time.time()

    # ---- 1. load model, verify integrity + clean accuracy -------------------
    info = M.verify_weight_file()
    print(f"[model] SHA-256 {info['sha256'][:16]}... size {info['size']} (verified)")
    model = load_model(device)

    # ---- 2. load data + splits ---------------------------------------------
    clean_imgs, clean_labels = D.get_clean_cifar10()          # [10000,3,32,32] CHW [0,1]
    cifar10c = D.load_cifar10c()
    # CIFAR-10-C is severity-major flattened: [50000, 32, 32, 3], index s*10000+i.
    assert cifar10c["__labels__"].shape[0] == 50000
    split = D.make_id_split()

    # save splits
    C.SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    for k, v in split.items():
        np.save(C.SPLITS_DIR / f"{k}_ids.npy", v)
    with open(C.SPLITS_DIR / "split_meta.json", "w") as f:
        json.dump({
            "seed": C.SEED, "n_total_ids": 10000,
            "n_cal_pool": int(len(split["cal"])),
            "n_fit": int(len(split["fit"])),
            "n_pilot_val": int(len(split["val"])),
            "n_sealed_eval": int(len(split["eval"])),
            "fit_val_disjoint": bool(len(set(split["fit"]) & set(split["val"])) == 0),
            "note": "custom split carved from CIFAR-10 test; clean+corrupt copies share side; "
                    "pilot fits on 'fit', evaluates on 'val'; 'eval' is sealed for the final run",
        }, f, indent=2)

    # ---- 3. clean-set accuracy check ----------------------------------------
    clean_t = torch.from_numpy(D.normalize_chw(clean_imgs)).float()
    clean_logits = compute_logits(model, clean_t, device)      # [10000, 10]
    clean_acc = ME.accuracy(clean_logits, torch.from_numpy(clean_labels))
    print(f"[clean] measured {clean_acc*100:.2f}%, publisher reports "
          f"{C.REPORTED_CLEAN_ACC}%, gap {abs(clean_acc*100-C.REPORTED_CLEAN_ACC):.2f}pp (cause TBD)")

    # ---- 4. per-corruption logits (all severities, all images) -------------
    logits_by_corr: dict[str, np.ndarray] = {}
    # severity-major labels: labels_c[s*10000 + i] = category of image i.
    labels_c = torch.from_numpy(cifar10c["__labels__"].astype(np.int64))
    for corr in C.PILOT_CORRUPTIONS.values():
        arr = cifar10c[corr]                                    # [50000, 32, 32, 3] uint8 HWC
        imgs = D.normalize_hwc(arr)                             # [50000, 3, 32, 32] normalized CHW
        lg = compute_logits(model, torch.from_numpy(imgs).float(), device)  # [50000, 10]
        # storage layout: [5, 10000, C] severity-major -> logits[s, i, :] = image i @ severity s
        logits_by_corr[corr] = lg.numpy().reshape(5, 10000, -1)
        print(f"[logits] {corr}: done 10000x5 (as [5,10000,10])")

    # ---- 5. assemble pilot fitting & validation sets -------------------------
    # fit   : calibration-pool IDs used to FIT temperatures (1,500)
    # val   : pilot-validation IDs (500), subset of the calibration pool, DISJOINT
    #         from fit — the pilot is EVALUATED here, not on the sealed eval set.
    # eval  : 8,000 SEALED IDs, reserved for the final 15-corruption experiment
    #         (never used here).
    fit_ids = np.asarray(split["fit"])
    val_ids = np.asarray(split["val"])
    sealed_eval_ids = np.asarray(split["eval"])

    # enforce pilot-protocol disjointness (brief §6.5 correction): pilot val must
    # share NO image IDs with the temperature-fitting set.
    assert len(set(val_ids) & set(fit_ids)) == 0, "pilot val overlaps fit IDs"
    assert len(set(val_ids) & set(sealed_eval_ids)) == 0, "pilot val overlaps sealed eval"
    fit_sev_idx = [s - 1 for s in C.TRANSFER_FIT_SEVERITIES]   # [0,2,4]
    eval_sev_idx = [s - 1 for s in C.TRANSFER_EVAL_SEVERITIES]  # [1,3]

    # fitting pool (corrupted): families at fit severities, on FIT ids (1,500)
    fit_logits, fit_labels, fit_fam, fit_ids_arr, fit_sev = _gather_pilot(
        logits_by_corr, labels_c.numpy(), C.FAMILY_OF,
        list(C.PILOT_CORRUPTIONS.values()), fit_sev_idx, fit_ids)
    fit_logits_t = torch.from_numpy(fit_logits)
    fit_labels_t = torch.from_numpy(fit_labels)

    # pilot evaluation pool (corruptions at eval severities, on VAL ids, 500)
    eval_logits, eval_labels, eval_fam, eval_ids_arr, eval_sev = _gather_pilot(
        logits_by_corr, labels_c.numpy(), C.FAMILY_OF,
        list(C.PILOT_CORRUPTIONS.values()), eval_sev_idx, val_ids)
    eval_logits_t = torch.from_numpy(eval_logits)
    eval_labels_t = torch.from_numpy(eval_labels)

    # ---- 6. fit temperatures ------------------------------------------------
    # B: global T from CLEAN fit set (clean calibration images, fit side only)
    fit_clean_logits = clean_logits[fit_ids]                    # [1500, 10]
    fit_clean_labels_t = torch.from_numpy(clean_labels[fit_ids])
    T_B = T.fit_temperature(fit_clean_logits, fit_clean_labels_t)
    # C: global T from corrupted fit set (same samples/labels/severity as D)
    T_C = T.fit_temperature(fit_logits_t, fit_labels_t)
    # D: per-family T from corrupted fit set
    per_fam_T = T.fit_per_family_temperatures(fit_logits_t, fit_labels_t, fit_fam)
    print(f"[temp] T_B (clean global) = {T_B:.4f}")
    print(f"[temp] T_C (corrupted global) = {T_C:.4f}")
    print(f"[temp] per-family: { {k: round(v,4) for k,v in per_fam_T.items()} }")

    # ---- 7. evaluate four settings on the pilot validation set ---------------
    raw = eval_logits_t                           # A
    b = T.apply_global_temperature(eval_logits_t, T_B)
    c = T.apply_global_temperature(eval_logits_t, T_C)
    d = T.apply_family_temperatures(eval_logits_t, eval_fam, per_fam_T)

    # class-invariance assertion (positive T must not change predicted class)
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
    # paired D - C
    results["paired_D_minus_C"] = {
        "nll": ME.paired_nll_diff(d, eval_labels_t, c),
        "ece": ME.paired_ece_diff(d, eval_labels_t, c),
    }

    # ---- 8. bootstrap CIs (image-ID resample) --------------------------------
    # NLL and ECE for each setting, paired D-C diff
    for name, lg in [("A", raw), ("B", b), ("C", c), ("D", d)]:
        for m in ["nll", "ece"]:
            fn = ME.nll if m == "nll" else ME.ece
            lo, hi, mean = ME.bootstrap_ci_interval(fn, lg, eval_labels_t, eval_ids_arr)
            results[name][f"{m}_ci95"] = [round(lo, 5), round(hi, 5)]
    lo, hi, mean = ME.bootstrap_ci_interval(
        ME.paired_nll_diff, d, eval_labels_t, eval_ids_arr, paired_other_logits=c)
    results["paired_D_minus_C"]["nll_ci95"] = [round(lo, 5), round(hi, 5)]
    lo, hi, mean = ME.bootstrap_ci_interval(
        ME.paired_ece_diff, d, eval_labels_t, eval_ids_arr, paired_other_logits=c)
    results["paired_D_minus_C"]["ece_ci95"] = [round(lo, 5), round(hi, 5)]

    # ---- 9. save outputs -----------------------------------------------------
    elapsed = time.time() - t0
    results["meta"] = {
        "model": C.MODEL_NAME, "weight_sha256": info["sha256"],
        "corruptions": list(C.PILOT_CORRUPTIONS.values()),
        "fit_severities": C.TRANSFER_FIT_SEVERITIES,
        "eval_severities": C.TRANSFER_EVAL_SEVERITIES,
        "n_fit_ids": int(len(fit_ids)), "n_pilot_val_ids": int(len(val_ids)),
        "n_sealed_eval_ids": int(len(sealed_eval_ids)),
        "n_eval_samples": int(len(eval_logits_t)),
        "split_note": "pilot fit on 'fit' IDs, evaluated on 'val' IDs (disjoint); "
                      "sealed 'eval' IDs reserved for the final 15-corruption run",
        "T_B": T_B, "T_C": T_C, "per_family_T": per_fam_T,
        "wall_clock_s": elapsed, "peak_vram_mb": _peak_vram_mb(device),
        "device": device,
        "normalization": {"mean": list(C.CIFAR_MEAN), "std": list(C.CIFAR_STD)},
    }
    C.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = C.RESULTS_DIR / "pilot_results.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)

    # per-sample logits (settings) saved for paper recompute. The normalization
    # parameters are recorded verbatim in the cache metadata so that B/C/D (and
    # any downstream recompute) provably share one preprocessing.
    np.savez_compressed(
        C.PREDS_DIR / "eval_logits.npz",
        raw=raw.numpy(), B=b.numpy(), C=c.numpy(), D=d.numpy(),
        labels=eval_labels, families=eval_fam, sev=eval_sev, image_ids=eval_ids_arr,
        clean_mean=np.asarray(C.CIFAR_MEAN, dtype=np.float32),
        clean_std=np.asarray(C.CIFAR_STD, dtype=np.float32),
    )

    # ---- 10. summary ---------------------------------------------------------
    print("\n========== PILOT RESULTS ==========")
    for name in ["A", "B", "C", "D"]:
        r = results[name]
        print(f"{name}: NLL={r['nll']:.4f}  ECE={r['ece']:.4f}  Acc={r['acc']*100:.2f}%")
    print(f"D - C : NLL={results['paired_D_minus_C']['nll']:+.4f}  ECE={results['paired_D_minus_C']['ece']:+.4f}")
    print(f"wall-clock={elapsed:.1f}s  peak_vram={results['meta']['peak_vram_mb']:.0f}MB")
    print(f"results -> {out_path}")


if __name__ == "__main__":
    main()