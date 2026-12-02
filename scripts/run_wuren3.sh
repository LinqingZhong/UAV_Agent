#!/bin/bash
# Reproduced wuren3 pipeline on the drone tasks (agent/run_wuren3.py). Needs scripts/serve_wuren3_review.sh.
# usage: run_wuren3.sh <gpu> <port> <tag> "<extra args>" <case> [<case> ...]
#   tag "wuren3"        -> extra ""               (as published)
#   tag "wuren3-alt18"  -> extra "--obs-alt 18"   (ablation: inspect at 18 m above ground)
source "$(dirname "$0")/env.sh"
gpu=$1; port=$2; tag=$3; extra=$4; shift 4
mkdir -p "$RESULTS/drone"; cd "$BENCH"
for c in "$@"; do
  echo "[$(date +%T)] start $tag $c"
  CUDA_VISIBLE_DEVICES=$gpu timeout 3600 $PY "$REPO/agent/run_wuren3.py" --case $c --rounds ${ROUNDS:-3} --port $port --gpu $gpu \
    --cloud-url $CLOUD_URL --cloud-model $CLOUD_MODEL $extra --output "$RESULTS/drone/${tag}_$c" > "$RESULTS/drone/${tag}_$c.log" 2>&1
  echo "[$(date +%T)] done  $tag $c"; grep "^{" "$RESULTS/drone/${tag}_$c.log" | cut -c1-150
done
