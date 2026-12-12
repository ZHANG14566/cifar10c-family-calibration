"""Post-hoc calibration controls. From the project root: python analysis/review_controls.py"""
import argparse
import csv
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize_scalar

from extended_analysis import scores, metrics

HERE = Path(__file__).resolve().parent
SEED = 2026
DRAWS = 500


def centered(z):
    z = z.astype(np.float64)
    return z - z.max(axis=1, keepdims=True)


def loss(z, y, beta):
    return np.log(np.exp(beta * z).sum(axis=1)).mean() - beta * z[np.arange(len(y)), y].mean()


def minimize(fun):
    sol = minimize_scalar(fun, bounds=(0.1, 1.3), method="bounded",
                          options={"xatol": 1e-10})
    assert sol.success and 0.101 < sol.x < 1.299
    return sol.x


def entropy(z):
    exp = np.exp(z)
    p = exp / exp.sum(axis=1, keepdims=True)
    return -(p * np.log(p)).sum(axis=1)


def summary(z, y, beta):
    s = scores(z * np.broadcast_to(beta, (len(y),))[:, None], y)
    m = metrics(s, np.ones(len(y), dtype=bool))
    # Equal-frequency bins are computed separately for each rule.
    order = np.argsort(s["conf"], kind="stable")
    m["equal_mass_ece"] = sum(abs((s["conf"][idx] - s["hit"][idx]).sum())
                              for idx in np.array_split(order, 15)) / len(y)
    return {k: float(v) for k, v in m.items()}


def write_csv(name, rows):
    with (HERE / name).open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(project):
    preds = project / "results" / "predictions"
    fit, val, sealed = [np.load(project / "splits" / (name + "_ids.npy"))
                        for name in ("fit", "val", "eval")]
    assert (len(fit), len(val), len(sealed)) == (1500, 500, 8000)
    assert len(np.unique(np.concatenate([fit, val, sealed]))) == 10000
    d = np.load(preds / "formal_logits.npz")
    archive = np.load(preds / "formal_allcorr_logits.npz")
    ops, op_idx = np.unique(d["corruptions"], return_inverse=True)
    op_idx = op_idx.ravel()
    families, severity, ids = d["families"], d["sev"], d["image_ids"]
    raw, y = d["raw"], d["labels"]
    z = centered(raw)
    clean_y = archive["clean_labels"]
    assert np.array_equal(clean_y[ids], y)
    grid = np.linspace(.1, 1.3, 121)
    train, test, fit_z, names = [], [], [], []
    fit_y = np.tile(clean_y[fit], 3)
    for i, op in enumerate(ops):
        cells = op_idx == i
        family = np.unique(families[cells])
        assert len(family) == 1
        names.append(family[0])
        block = archive[op]
        for s in (2, 4):
            mask = cells & (severity == s)
            assert np.array_equal(np.sort(ids[mask]), np.sort(sealed))
            assert np.array_equal(block[s-1, ids[mask]], raw[mask].astype(np.float16))
        zz = centered(block[[0, 2, 4]][:, fit].reshape(-1, 10))
        fit_z.append(zz)
        train.append([loss(zz, fit_y, b) for b in grid])
        ez, ey = z[cells], y[cells]
        test.append([loss(ez, ey, b) for b in grid])
    names = np.array(names)
    groups = tuple(tuple(np.flatnonzero(names == f)) for f in ("noise", "blur", "weather", "digital"))
    assert [len(g) for g in groups] == [3, 4, 4, 4]
    grid_fit = np.array(train)
    test_curves = [CubicSpline(grid, curve) for curve in test]

    @lru_cache(None)
    def fitted(group):
        curve = CubicSpline(grid, grid_fit[list(group)].mean(axis=0))
        return minimize(curve)

    all_ops = tuple(range(len(ops)))
    global_b = fitted(all_ops)
    family_b = np.empty(len(ops))
    for g in groups:
        family_b[list(g)] = fitted(g)
    result = {"global": summary(z, y, global_b), "family": summary(z, y, family_b[op_idx])}
    canonical = {tag: summary(centered(d[k]), y, 1) for tag, k in [("global", "C"), ("family", "D")]}
    for tag in canonical:
        for metric in ("nll", "ece"):
            assert abs(result[tag][metric] - canonical[tag][metric]) < 0.0003
    result["archived_rules"] = canonical

    # Uniform shuffling followed by fixed-sized cuts samples unlabeled partitions uniformly.
    rng = np.random.default_rng(SEED)
    seen = {tuple(sorted(groups))}
    partitions = []
    while len(partitions) < DRAWS:
        blocks = np.split(rng.permutation(len(ops)), [3, 7, 11])
        key = tuple(sorted(tuple(sorted(block)) for block in blocks))
        if key in seen:
            continue
        seen.add(key)
        beta = np.empty(len(ops))
        for g in key:
            beta[list(g)] = fitted(g)
        nll = np.mean([curve(b) for curve, b in zip(test_curves, beta)])
        if len(partitions) < 5:
            assert abs(nll - summary(z, y, beta[op_idx])["nll"]) < 1e-6
        partitions.append(dict(groups=" | ".join(",".join(ops[list(g)]) for g in key), nll=nll))
    write_csv("review_partitions.csv", partitions)
    null = np.array([r["nll"] for r in partitions])
    result["partition"] = dict(draws=DRAWS, seed=SEED, quantiles=np.quantile(null, [.025, .5, .975]).tolist(),
                               at_least_as_good=int(np.sum(null <= result["family"]["nll"])), best=float(min(null)))

    beta_c, beta_d = np.empty(len(ops)), np.empty(len(ops))
    rows = []
    for i, op in enumerate(ops):
        beta_c[i] = fitted(tuple(j for j in all_ops if j != i))
        peers = tuple(j for j in all_ops if j != i and names[j] == names[i])
        beta_d[i] = fitted(peers)
        mask = op_idx == i
        c, fam = [summary(z[mask], y[mask], b) for b in (beta_c[i], beta_d[i])]
        rows.append(dict(operator=op, family=names[i], global_t=1/beta_c[i], family_t=1/beta_d[i],
                         nll_global=c["nll"], nll_family=fam["nll"],
                         ece_global=c["ece"], ece_family=fam["ece"]))
    write_csv("review_heldout.csv", rows)
    result["heldout"] = dict(global_score=summary(z, y, beta_c[op_idx]), family_score=summary(z, y, beta_d[op_idx]),
                             improved_nll=sum(r["nll_family"] < r["nll_global"] for r in rows),
                             improved_ece=sum(r["ece_family"] < r["ece_global"] for r in rows))

    zz, yy = np.concatenate(fit_z), np.tile(fit_y, len(ops))
    fit_h = entropy(zz)
    cuts = np.quantile(fit_h, [.25, .5, .75])
    fit_group = np.searchsorted(cuts, fit_h)
    betas = []
    for i in range(4):
        subset, labels = zz[fit_group == i], yy[fit_group == i]
        betas.append(minimize(lambda b: loss(subset, labels, b)))
    entropy_beta = np.array(betas)[np.searchsorted(cuts, entropy(z))]
    result["entropy"] = dict(cuts=cuts.tolist(), temperatures=(1/np.array(betas)).tolist(),
                             **summary(z, y, entropy_beta))
    result["within_family_ece"] = {}
    for name in np.unique(names):
        mask = families == name
        result["within_family_ece"][name] = {
            key: summary(z[mask], y[mask], scale[mask])["ece"]
            for key, scale in [("entropy", entropy_beta), ("family", family_b[op_idx])]}

    # Preserve all replicated views of an ID when recomputing the pooled ECE.
    unique_ids, id_index = np.unique(ids, return_inverse=True)
    id_index = id_index.ravel()
    residuals, nll_sums = [], []
    for scale in (entropy_beta, family_b[op_idx]):
        s = scores(z * scale[:, None], y)
        bins = np.digitize(s["conf"], np.linspace(0, 1, 16)[1:-1])
        residuals.append(np.bincount(id_index*15 + bins, weights=s["conf"]-s["hit"],
                                     minlength=len(unique_ids)*15).reshape(-1, 15))
        nll_sums.append(np.bincount(id_index, weights=s["nll"]))
    rng = np.random.default_rng(0)
    diffs = []
    for _ in range(500):
        draw = rng.integers(len(unique_ids), size=len(unique_ids))
        ec = [np.abs(r[draw].sum(axis=0)).sum() / len(y) for r in residuals]
        diffs.append([ec[0]-ec[1], (nll_sums[0][draw]-nll_sums[1][draw]).sum() / len(y)])
    result["entropy_minus_family_percentiles_ece_nll"] = np.quantile(diffs, [.025, .975], axis=0).tolist()
    (HERE / "review_controls.json").write_text(json.dumps(result, indent=2), encoding="utf8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=HERE.parent)
    run(parser.parse_args().project)

