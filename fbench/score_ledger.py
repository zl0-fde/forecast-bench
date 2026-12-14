"""Score the live forecast ledger once questions resolve -> a public, append-only track record.

    resolutions.csv:  id,outcome      (1 = YES, 0 = NO)
    python -m fbench.score_ledger forecasts/ledger.jsonl resolutions.csv

Forecasts were locked (timestamped) *before* resolution, so this score cannot be leaked.
Commit ledger.jsonl to git: the commit history proves when each forecast was made.
"""
from __future__ import annotations

import csv
import json
import sys
from datetime import datetime

from .evaluate import bootstrap_ci, summarize
from .schema import ForecastRecord


def score(ledger_path: str, resolutions_path: str) -> dict:
    with open(resolutions_path, newline="", encoding="utf-8") as f:
        outcomes = {row["id"]: int(row["outcome"]) for row in csv.DictReader(f)}
    records = []
    with open(ledger_path, encoding="utf-8") as f:
        for line in f:
            e = json.loads(line)
            if e["id"] in outcomes:
                records.append(ForecastRecord(run_id="live", question_id=e["id"], model_id=e["model"],
                                              cutoff=datetime.fromisoformat(e["locked_at"]),
                                              probability=e["probability"], outcome=outcomes[e["id"]]))
    out = summarize(records)
    if records:
        out["brier_ci95"] = bootstrap_ci(records)[1:]
    out["pending"] = sum(1 for _ in open(ledger_path, encoding="utf-8")) - len(records)
    return out


if __name__ == "__main__":
    print(json.dumps(score(sys.argv[1], sys.argv[2]), indent=2, default=str))
