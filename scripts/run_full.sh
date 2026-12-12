#!/usr/bin/env bash
# Full run, unattended: waits for an in-progress extract (pid in logs/extract_full.pid), then runs every stage.
set -euo pipefail
cd "$(dirname "$0")/.."
if [ -f logs/extract_full.pid ]; then
  while kill -0 "$(cat logs/extract_full.pid)" 2>/dev/null; do sleep 60; done
fi
stamp() { echo "[$(date '+%F %T')] $*"; }
stamp "extract (retry pass)"; make extract >> logs/extract_full.log 2>&1
stamp "dedup";     make dedup   > logs/dedup.log 2>&1
stamp "quality";   make quality > logs/quality.log 2>&1
stamp "arms";      make arms    > logs/arms.log 2>&1
stamp "report (data only)"; make report > logs/report.log 2>&1
stamp "train+eval"; make train SEEDS="${SEEDS:-0}" > logs/train_all.log 2>&1
stamp "report";    make report >> logs/report.log 2>&1
stamp "done"
