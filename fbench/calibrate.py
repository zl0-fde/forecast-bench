"""Post-hoc calibration with Platt scaling, evaluated by cross-fitting.

LLMs are often over-confident (or hedge everything toward 50%). Platt scaling learns
p' = sigmoid(a * logit(p) + b). Fitting and scoring on the same questions would be
cheating, so every question is recalibrated by a model fit on the *other* folds.
"""
from __future__ import annotations

import numpy as np

from .schema import ForecastRecord

EPS = 1e-4


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def fit_platt(p: np.ndarray, y: np.ndarray, l2: float = 1e-2, iters: int = 50) -> tuple[float, float]:
    """Logistic regression on logit(p) via Newton's method (tiny problem, no sklearn needed).

    A small L2 pull toward the identity (a=1, b=0) keeps it stable on small samples.
    """
    x = _logit(p)
    a, b = 1.0, 0.0
    for _ in range(iters):
        z = 1 / (1 + np.exp(-(a * x + b)))
        g_a = np.sum((z - y) * x) + l2 * (a - 1)
        g_b = np.sum(z - y) + l2 * b
        w = z * (1 - z)
        h = np.array([[np.sum(w * x * x) + l2, np.sum(w * x)], [np.sum(w * x), np.sum(w) + l2]])
        step = np.linalg.solve(h, [g_a, g_b])
        a, b = a - step[0], b - step[1]
        if np.abs(step).max() < 1e-8:
            break
    return float(a), float(b)


def apply_platt(p: np.ndarray, a: float, b: float) -> np.ndarray:
    return 1 / (1 + np.exp(-(a * _logit(p) + b)))


def cross_fit_calibrate(records: list[ForecastRecord], k: int = 5, seed: int = 0) -> list[ForecastRecord]:
    """Return copies of records with out-of-fold calibrated probabilities."""
    p = np.array([r.probability for r in records])
    y = np.array([r.outcome for r in records], dtype=float)
    folds = np.random.default_rng(seed).permutation(len(records)) % k
    out = p.copy()
    for f in range(k):
        train, test = folds != f, folds == f
        if train.sum() < 5 or len(set(y[train])) < 2:
            continue
        a, b = fit_platt(p[train], y[train])
        # clip: a perfectly separable training fold would otherwise push outputs to 0/1
        out[test] = np.clip(apply_platt(p[test], a, b), 0.01, 0.99)
    return [r.model_copy(update={"probability": float(q)}) for r, q in zip(records, out, strict=True)]
