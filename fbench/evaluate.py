"""Scoring: is the agent accurate, calibrated, and better than simple baselines?"""
from __future__ import annotations

import math
from collections import defaultdict

from .schema import ForecastRecord

EPS = 1e-6


def brier(p: float, y: int) -> float:
    return (p - y) ** 2


def log_loss(p: float, y: int) -> float:
    p = min(1 - EPS, max(EPS, p))
    return -(y * math.log(p) + (1 - y) * math.log(1 - p))


def calibration_bins(records: list[ForecastRecord], n_bins: int = 10) -> list[dict]:
    bins = defaultdict(list)
    for r in records:
        bins[min(int(r.probability * n_bins), n_bins - 1)].append(r)
    out = []
    for b in sorted(bins):
        rs = bins[b]
        out.append({"bin": f"{b / n_bins:.1f}-{(b + 1) / n_bins:.1f}", "n": len(rs),
                    "mean_pred": sum(r.probability for r in rs) / len(rs),
                    "freq_yes": sum(r.outcome for r in rs) / len(rs)})
    return out


def ece(records: list[ForecastRecord], n_bins: int = 10) -> float:
    """Expected calibration error: weighted gap between predicted and observed frequency."""
    n = len(records)
    return sum(b["n"] / n * abs(b["mean_pred"] - b["freq_yes"]) for b in calibration_bins(records, n_bins))


def summarize(records: list[ForecastRecord], exclude_memorized: bool = True) -> dict:
    rs = [r for r in records if not (exclude_memorized and r.memorization_flag)]
    if not rs:
        return {"n": 0}
    n = len(rs)
    base_rate = sum(r.outcome for r in rs) / n
    summary = {
        "n": n,
        "excluded_memorized": len(records) - n,
        "brier": sum(brier(r.probability, r.outcome) for r in rs) / n,
        "log_loss": sum(log_loss(r.probability, r.outcome) for r in rs) / n,
        "ece": ece(rs),
        "baseline_coinflip_brier": 0.25,
        "baseline_base_rate_brier": sum(brier(base_rate, r.outcome) for r in rs) / n,
        "leaky_docs_dropped": sum(r.dropped_leaky_docs for r in rs),
        "mean_latency_s": sum(r.latency_s for r in rs) / n,
        "total_cost_usd": sum(r.cost_usd for r in rs),
    }
    with_mkt = [r for r in rs if r.market_prob_at_cutoff is not None]
    if with_mkt:
        summary["agent_brier_vs_market_subset"] = sum(brier(r.probability, r.outcome) for r in with_mkt) / len(with_mkt)
        summary["market_brier"] = sum(brier(r.market_prob_at_cutoff, r.outcome) for r in with_mkt) / len(with_mkt)
    return summary


def plot_reliability(records: list[ForecastRecord], path: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    bins = calibration_bins(records)
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], linestyle="--", color="#999", label="perfect calibration")
    ax.plot([b["mean_pred"] for b in bins], [b["freq_yes"] for b in bins], marker="o", color="#2563eb", label="agent")
    for b in bins:
        ax.annotate(str(b["n"]), (b["mean_pred"], b["freq_yes"]), textcoords="offset points", xytext=(5, -10), fontsize=8)
    ax.set_xlabel("Predicted probability")
    ax.set_ylabel("Observed frequency of YES")
    ax.set_title("Reliability diagram")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Statistical rigour: a Brier difference on 40 questions can easily be noise.
# ---------------------------------------------------------------------------

def brier_decomposition(records: list[ForecastRecord], n_bins: int = 10) -> dict:
    """Murphy decomposition: Brier ≈ reliability - resolution + uncertainty.

    reliability: calibration error (lower is better)
    resolution:  how much forecasts separate YES from NO cases (higher is better)
    uncertainty: base-rate variance, fixed by the question set
    """
    n = len(records)
    base = sum(r.outcome for r in records) / n
    rel = res = 0.0
    for b in calibration_bins(records, n_bins):
        rel += b["n"] * (b["mean_pred"] - b["freq_yes"]) ** 2
        res += b["n"] * (b["freq_yes"] - base) ** 2
    return {"reliability": rel / n, "resolution": res / n, "uncertainty": base * (1 - base)}


def bootstrap_ci(records: list[ForecastRecord], metric=brier, n_boot: int = 2000,
                 alpha: float = 0.05, seed: int = 0) -> tuple[float, float, float]:
    """Mean per-question score with a percentile bootstrap confidence interval."""
    import numpy as np

    scores = np.array([metric(r.probability, r.outcome) for r in records])
    rng = np.random.default_rng(seed)
    boots = scores[rng.integers(0, len(scores), (n_boot, len(scores)))].mean(axis=1)
    return float(scores.mean()), float(np.quantile(boots, alpha / 2)), float(np.quantile(boots, 1 - alpha / 2))


def paired_compare(a: list[ForecastRecord], b: list[ForecastRecord], n_boot: int = 5000, seed: int = 0) -> dict:
    """Is model A really better than B? Compare on the *same* questions (paired), not two separate means.

    Pairing removes question difficulty from the comparison, which makes small test sets usable.
    Returns mean Brier(A) - Brier(B) (negative = A better), its bootstrap CI and a two-sided p-value.
    """
    import numpy as np

    bmap = {r.question_id: r for r in b}
    pairs = [(r, bmap[r.question_id]) for r in a if r.question_id in bmap]
    if not pairs:
        return {"n_paired": 0}
    d = np.array([brier(x.probability, x.outcome) - brier(y.probability, y.outcome) for x, y in pairs])
    rng = np.random.default_rng(seed)
    boots = d[rng.integers(0, len(d), (n_boot, len(d)))].mean(axis=1)
    p = 2 * min((boots <= 0).mean(), (boots >= 0).mean())
    return {"n_paired": len(d), "mean_diff": float(d.mean()),
            "ci95": (float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))),
            "p_value": float(min(1.0, p)), "a_wins": int((d < 0).sum()), "b_wins": int((d > 0).sum())}
