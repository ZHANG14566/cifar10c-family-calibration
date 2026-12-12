"""Metrics and evaluation.

Metrics (brief §4, §6.4): NLL, ECE with 15 equal-WIDTH confidence bins, accuracy,
and paired D-C differences. Confidence intervals by resampling on ORIGINAL IMAGE
ID (bootstrap). Positive-temperature class-invariance is checked here too.
"""
from __future__ import annotations

import numpy as np
import torch

from . import config as C


def probs_from_logits(logits: torch.Tensor) -> torch.Tensor:
    return torch.softmax(logits.double(), dim=1)


def accuracy(logits: torch.Tensor, labels: torch.Tensor) -> float:
    return float((logits.argmax(dim=1) == labels.to(logits.device)).float().mean().item())


def nll(logits: torch.Tensor, labels: torch.Tensor) -> float:
    return float(torch.nn.functional.cross_entropy(logits.double(), labels.to(torch.long)).item())


def ece(logits: torch.Tensor, labels: torch.Tensor, n_bins: int = C.ECE_N_BINS) -> float:
    """Expected Calibration Error with equal-WIDTH confidence bins (not equal-mass)."""
    logits = logits.double()
    probs = torch.softmax(logits, dim=1)
    conf, pred = probs.max(dim=1)
    acc = (pred == labels.to(logits.device)).double()
    conf_np = conf.cpu().numpy()
    acc_np = acc.cpu().numpy()
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.digitize(conf_np, bins[1:-1])  # bins 0..n_bins-1
    e = 0.0
    n = len(conf_np)
    for b in range(n_bins):
        m = idx == b
        if m.sum() == 0:
            continue
        e += (m.sum() / n) * abs(conf_np[m].mean() - acc_np[m].mean())
    return float(e)


def class_invariance_check(raw_logits: torch.Tensor, temp_logits: torch.Tensor) -> bool:
    """A positive temperature must not change any image's predicted class."""
    return bool((raw_logits.argmax(dim=1) == temp_logits.argmax(dim=1)).all().item())


def bootstrap_ci_interval(
    metric_fn, logits: torch.Tensor, labels: torch.Tensor, image_ids: np.ndarray,
    n_resample: int = C.N_RESAMPLE, seed: int = 0, paired_other_logits: torch.Tensor | None = None,
):
    """Bootstrap a metric's 95% CI by resampling ORIGINAL IMAGE IDs.

    metric_fn(logits, labels, [other_logits]) -> float.
    If paired_other_logits is given, metric receives it as a third arg (paired diff).
    """
    rng = np.random.RandomState(seed)
    ids = np.asarray(image_ids)
    unique_ids = np.unique(ids)
    n = len(unique_ids)
    id_to_indices = {u: np.where(ids == u)[0] for u in unique_ids}
    vals = []
    for _ in range(n_resample):
        sampled_ids = rng.choice(unique_ids, size=n, replace=True)
        idx = np.concatenate([id_to_indices[u] for u in sampled_ids])
        if paired_other_logits is not None:
            vals.append(metric_fn(logits[idx], labels[idx], paired_other_logits[idx]))
        else:
            vals.append(metric_fn(logits[idx], labels[idx]))
    vals = np.asarray(vals)
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi), float(vals.mean())


def paired_nll_diff(logits_d: torch.Tensor, labels: torch.Tensor, logits_c: torch.Tensor) -> float:
    """NLL(D) - NLL(C): negative = D improves over C."""
    return nll(logits_d, labels) - nll(logits_c, labels)


def paired_ece_diff(logits_d: torch.Tensor, labels: torch.Tensor, logits_c: torch.Tensor) -> float:
    return ece(logits_d, labels) - ece(logits_c, labels)