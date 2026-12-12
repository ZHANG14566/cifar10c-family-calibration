"""Paired bootstrap of fitting IDs and evaluation IDs for C, D and E."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

from review_controls import centered, entropy

HERE = Path(__file__).resolve().parent
BINS = np.linspace(0, 1, 16)[1:-1]
METRICS = ("nll", "ece")


def fitted(z, true_z, w):
    # Convex NLL in inverse temperature; derivative is E_p[z] minus true logit.
    def derivative(beta):
        e = np.exp(z * beta)
        expected = (z*e).sum(axis=1)/e.sum(axis=1)
        return np.sum(w*(expected-true_z))
    return brentq(derivative, .10, 1.30, xtol=1e-9)


def evaluate(z, true_z, hit, scale, eval_w):
    denom = np.exp(z * scale[:, None]).sum(axis=1)
    conf = 1/denom
    nll = np.log(denom) - true_z * scale
    bins = np.digitize(conf, BINS)
    errors = conf-hit
    original_ece = np.abs(np.bincount(bins, weights=errors, minlength=15)).sum()/len(z)
    joint_ece = np.abs(np.bincount(bins, weights=errors*eval_w, minlength=15)).sum()/len(z)
    return np.array([[nll.mean(), original_ece], [np.mean(nll*eval_w), joint_ece]])


def run(project, repeats):
    meta = json.loads((project/"results/formal_results.json").read_text())["meta"]
    preds = project/"results/predictions"
    ids = np.load(project/"splits/fit_ids.npy")
    sealed = np.load(project/"splits/eval_ids.npy")
    assert len(ids) == 1500 and len(sealed) == 8000 and not np.intersect1d(ids, sealed).size
    ops = meta["corruptions"]
    groups = meta["corruptions_by_family"]
    fam_names = list(groups)
    with np.load(preds/"formal_allcorr_logits.npz") as f:
        y = np.tile(f["clean_labels"][ids], 3*len(ops))
        x = centered(np.concatenate([f[op][[0, 2, 4]][:, ids].reshape(-1, 10) for op in ops]))
    train_idx = np.tile(np.arange(len(ids)), len(ops)*3)
    train_fam = np.repeat([next(i for i,f in enumerate(fam_names) if op in groups[f])
                           for op in ops], 3*len(ids))
    raw_h = entropy(x)
    true_x = x[np.arange(len(x)), y]
    with np.load(preds/"formal_logits.npz") as f:
        z, y = centered(f["raw"]), f["labels"]
        test_ids, test_idx = np.unique(f["image_ids"], return_inverse=True)
        test_idx = test_idx.ravel()
        assert np.array_equal(test_ids, np.sort(sealed)) and np.all(np.bincount(test_idx) == 30)
        fi = f["families"]
    test_fam = np.array([fam_names.index(f) for f in fi])
    test_h = entropy(z)
    true_z = z[np.arange(len(z)), y]
    hit = z.argmax(1) == y
    family_blocks = [(x[train_fam==i], true_x[train_fam==i], train_idx[train_fam==i])
                     for i in range(4)]
    # Fit-only and joint summaries share every refit, so they can be compared directly.
    rng_fit, rng_eval = [np.random.default_rng(s) for s in np.random.SeedSequence(217).spawn(2)]
    rows = []
    for b in range(repeats+1):
        if b == 0:
            draw = np.arange(len(ids))
            ew = np.ones(len(z))
        else:
            draw = rng_fit.integers(len(ids), size=len(ids))
            edraw = rng_eval.integers(len(test_ids), size=len(test_ids))
            ew = np.bincount(edraw, minlength=len(test_ids))[test_idx]
        counts = np.bincount(draw, minlength=len(ids))
        w = counts[train_idx]
        cg = fitted(x, true_x, w)
        dg = np.array([fitted(block, yy, counts[idx]) for block, yy, idx in family_blocks])
        # np.quantile on actual replicated entropy values preserves NumPy's interpolation convention.
        cuts = np.quantile(np.repeat(raw_h, w), [.25, .5, .75])
        hgroup = np.searchsorted(cuts, raw_h)
        eg = []
        for k in range(4):
            mask = hgroup == k
            eg.append(fitted(x[mask], true_x[mask], w[mask]))
        rules = (np.full(len(z), cg), dg[test_fam], np.array(eg)[np.searchsorted(cuts, test_h)])
        c, d, e = [evaluate(z, true_z, hit, scale, ew) for scale in rules]
        for delta, val in [("D-C", d-c), ("E-D", e-d)]:
            for k, mode in enumerate(("fit_only", "joint")):
                rows.append(dict(replicate=b, contrast=delta, mode=mode, nll=val[k,0], ece=val[k,1]))
        if b % 100 == 0:
            print("Replicate", b, flush=True)
    with (HERE/"refit_draws.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    results = {}
    for delta in ("D-C", "E-D"):
        results[delta] = {}
        for mode in ("fit_only", "joint"):
            group = [r for r in rows if r["mode"] == mode and r["contrast"] == delta]
            results[delta][mode] = {m: [group[0][m], *np.quantile([r[m] for r in group[1:]], [.025,.975])]
                                    for m in METRICS}
    summary = dict(replicates=repeats, seed=217, contrasts=results)
    prior = json.loads((HERE/"review_controls.json").read_text())
    for delta, (left, right) in {"D-C": ("family", "global"), "E-D": ("entropy", "family")}.items():
        for m in METRICS:
            assert abs(results[delta]["joint"][m][0] - (prior[left][m]-prior[right][m])) < .00003
    (HERE/"refit_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=HERE.parent)
    args = parser.parse_args()
    run(args.project, 500)

