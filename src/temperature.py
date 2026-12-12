"""Temperature scaling: fitting and application.

All temperatures are positive and fit by minimizing NLL on their calibration
set (brief §6.3). Positive T is enforced by optimizing log(T) (T = exp(log_T)),
so class order is invariant (scaling logits by T>0 never changes argmax) — this
becomes an automated assertion downstream.

Settings (brief §6.3):
  A  raw logits
  B  one global T fit on CLEAN calibration set
  C  one global T fit on CORRUPTED calibration set
  D  one T per corruption FAMILY, fit on exactly the same samples/labels/severity
     as C (known-family / conditional at inference).
"""
from __future__ import annotations

import numpy as np
import torch

from . import config as C


def _nll(logits: torch.Tensor, labels: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """Mean NLL of logits/T for the given labels. t may be a scalar (fits all) or
    a per-sample vector (for grouped/vector fitting)."""
    return torch.nn.functional.cross_entropy(logits / t, labels.to(torch.long))


def fit_temperature(logits: torch.Tensor, labels: torch.Tensor, lr: float = 0.05,
                    iters: int = 200) -> float:
    """Fit a single positive temperature by minimizing NLL (log-space, scalar T)."""
    t = torch.zeros(1, dtype=torch.float64, requires_grad=False)
    log_t = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=lr, max_iter=iters,
                            line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = _nll(logits.double(), labels, torch.exp(log_t))
        loss.backward()
        return loss

    opt.step(closure)
    return float(torch.exp(log_t.detach()).item())


def fit_per_family_temperatures(
    logits: torch.Tensor,
    labels: torch.Tensor,
    families: np.ndarray,
    lr: float = 0.05,
    iters: int = 200,
) -> dict[str, float]:
    """Fit one temperature per family. `families` is a str array aligned to logits.

    Fits each family's scalar T independently on that family's samples.
    """
    temps: dict[str, float] = {}
    for fam in sorted(set(families.tolist())):
        mask = families == fam
        temps[fam] = fit_temperature(logits[mask], labels[mask], lr=lr, iters=iters)
    return temps


def apply_global_temperature(logits: torch.Tensor, t: float) -> torch.Tensor:
    return logits / t


def apply_family_temperatures(
    logits: torch.Tensor, families: np.ndarray, temps: dict[str, float]
) -> torch.Tensor:
    out = logits.clone()
    for fam, t in temps.items():
        mask = families == fam
        out[mask] = out[mask] / t
    return out