#!/usr/bin/env bash
# Rerun a backtest until every question succeeds, for when the news API keeps answering 429.
#
#   scripts/run_until_complete.sh [max_passes] -- <run_backtest arguments>
#   scripts/run_until_complete.sh 4 -- --questions data/polymarket_5_with_market_price.jsonl \
#       --research-model claude-sonnet-5-5 --forecast-model claude-haiku-5-5 --workers 1
#
# Before each pass it waits until GDELT answers (one probe every 2 minutes, up to 30 minutes).
# Evidence snapshots and the LLM cache persist between passes, so a pass only pays for
# what earlier passes could not fetch; questions that already succeeded cost nothing.
# Set PYTHON to choose the interpreter (default: python).
set -u
MAX_PASSES=4
if [ $# -gt 0 ] && [ "$1" != "--" ]; then MAX_PASSES=$1; shift; fi
[ "${1:-}" = "--" ] && shift
PYTHON=${PYTHON:-python}
PROBE="https://api.gdeltproject.org/api/v2/doc/doc?query=federal%20reserve&mode=ArtList&format=json&maxrecords=1"

for pass in $(seq 1 "$MAX_PASSES"); do
  for i in $(seq 1 15); do
    code=$(curl -s -m 30 -o /dev/null -w "%{http_code}" "$PROBE")
    echo "pass $pass, probe $i: HTTP $code"
    [ "$code" = "200" ] && break
    sleep 120
  done
  sleep 15
  log=$(mktemp)
  "$PYTHON" -m fbench.run_backtest "$@" 2>&1 | tee "$log"
  line=$(grep -o '[0-9]*/[0-9]* questions succeeded' "$log" | tail -1)
  rm -f "$log"
  echo "pass $pass: ${line:-no summary line}"
  done_n=${line%%/*}; rest=${line#*/}; total_n=${rest%% *}
  if [ -n "$line" ] && [ "$done_n" = "$total_n" ]; then echo "all questions succeeded"; exit 0; fi
  [ "$pass" -lt "$MAX_PASSES" ] && sleep 300
done
echo "stopped after $MAX_PASSES passes with failed questions"
exit 1
