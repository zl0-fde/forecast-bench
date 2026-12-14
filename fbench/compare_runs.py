"""Leaderboard across runs, with confidence intervals and paired significance tests.

    python -m fbench.compare_runs runs/<run_a> runs/<run_b> [...] > leaderboard.md
"""
from __future__ import annotations

import sys
from pathlib import Path

from .calibrate import cross_fit_calibrate
from .evaluate import bootstrap_ci, brier_decomposition, ece, log_loss, paired_compare
from .schema import ForecastRecord


def load_run(run_dir: str | Path) -> list[ForecastRecord]:
    with open(Path(run_dir) / "trace.jsonl", encoding="utf-8") as f:
        return [r for r in (ForecastRecord.model_validate_json(x) for x in f if x.strip()) if not r.memorization_flag]


def leaderboard(run_dirs: list[str]) -> str:
    runs = {Path(d).name: load_run(d) for d in run_dirs}
    common = set.intersection(*(set(r.question_id for r in rs) for rs in runs.values()))
    runs = {k: [r for r in rs if r.question_id in common] for k, rs in runs.items()}
    rows = []
    for name, rs in runs.items():
        b, lo, hi = bootstrap_ci(rs)
        cal_b, _, _ = bootstrap_ci(cross_fit_calibrate(rs))
        dec = brier_decomposition(rs)
        n = len(rs)
        rows.append((b, f"| {rs[0].model_id} | {n} | {b:.4f} [{lo:.4f}, {hi:.4f}] | {cal_b:.4f} | "
                        f"{sum(log_loss(r.probability, r.outcome) for r in rs) / n:.3f} | {ece(rs):.3f} | "
                        f"{dec['reliability']:.4f} / {dec['resolution']:.4f} | "
                        f"{sum(r.cost_usd for r in rs) / n:.4f} | {sum(r.latency_s for r in rs) / n:.1f} |", name))
    rows.sort()
    lines = [f"Questions compared (shared by all runs, memorised excluded): **{len(common)}**", "",
             "| model | n | Brier [95% CI] | Brier after Platt (CV) | log loss | ECE | reliability / resolution | $/question | s/question |",
             "|---|---|---|---|---|---|---|---|---|"] + [r[1] for r in rows]
    best = rows[0][2]
    lines += ["", f"Paired comparison vs best (**{runs[best][0].model_id}**), Brier difference (negative = best is better):", "",
              "| other model | mean Δ | 95% CI | p-value | best wins / other wins |", "|---|---|---|---|---|"]
    for _, _, name in rows[1:]:
        c = paired_compare(runs[best], runs[name])
        lines.append(f"| {runs[name][0].model_id} | {c['mean_diff']:+.4f} | [{c['ci95'][0]:+.4f}, {c['ci95'][1]:+.4f}] | "
                     f"{c['p_value']:.3f} | {c['a_wins']} / {c['b_wins']} |")
    return "\n".join(lines)


if __name__ == "__main__":
    print(leaderboard(sys.argv[1:]))
