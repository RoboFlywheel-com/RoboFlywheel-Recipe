#!/bin/bash
# Poll the output tree while a conversion runs in the background.
#
# Counting episodes_meta files is the cheapest honest progress signal: it shows
# real throughput and it immediately exposes the "process is alive but producing
# nothing" state that a log tail cannot distinguish from slow progress.
#
# Usage: ./monitor.sh <out_root> "<dataset> [dataset...]" [iterations] [interval_s]
OUT=${1:?usage: monitor.sh <out_root> "<datasets>" [iters] [interval]}
DATASETS=${2:?}
MAX=${3:-96}
INTERVAL=${4:-60}

for _ in $(seq 1 "$MAX"); do
  line="[$(date '+%H:%M:%S')]"
  fin=0; n=0
  for ds in $DATASETS; do
    n=$((n+1))
    tot=$(python3 -c "import json;print(json.load(open('$OUT/$ds/manifest_info.json'))['total_episodes'])" 2>/dev/null || echo '?')
    done_n=$(ls "$OUT/$ds/episodes_meta" 2>/dev/null | wc -l)
    shards=$(ls "$OUT/$ds"/.done_shard_* 2>/dev/null | wc -l)
    fails=$(cat "$OUT/$ds"/failed_*.jsonl 2>/dev/null | wc -l)
    du_h=$(du -sh "$OUT/$ds" 2>/dev/null | cut -f1)
    if [ -f "$OUT/$ds/meta/info.json" ]; then
      st="FINALIZED($(python3 -c "import json;print(json.load(open('$OUT/$ds/meta/info.json'))['total_episodes'])" 2>/dev/null))"
      fin=$((fin+1))
    else
      st="running"
    fi
    line="$line  ${ds}:${done_n}/${tot} shards=$shards fail=$fails ${du_h} $st"
  done
  echo "$line"
  [ "$fin" -eq "$n" ] && { echo "ALL FINALIZED"; break; }
  sleep "$INTERVAL"
done
