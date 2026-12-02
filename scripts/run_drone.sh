#!/bin/bash
# Drone tasks with our agent (agent/run5.py).
# usage: run_drone.sh <gpu> <port> <tag> "<extra args>" <case> [<case> ...]
#   tag "agent"        -> extra "--hca"   (final configuration)
#   tag "agent-nohca"  -> extra ""        (same agent without the locate skill)
# env: ROUNDS (default 3)
source "$(dirname "$0")/env.sh"
gpu=$1; port=$2; tag=$3; extra=$4; shift 4
mkdir -p "$RESULTS/drone"; cd "$BENCH"
for c in "$@"; do
  echo "[$(date +%T)] start $tag $c"
  CUDA_VISIBLE_DEVICES=$gpu timeout 3600 $PY "$REPO/agent/run5.py" --case $c --variant json --rounds ${ROUNDS:-3} \
    --port $port --gpu $gpu --cloud-url $CLOUD_URL --cloud-model $CLOUD_MODEL --edge-device cuda:0 --edge-per-drone 0 \
    $extra --output "$RESULTS/drone/${tag}_$c" > "$RESULTS/drone/${tag}_$c.log" 2>&1
  echo "[$(date +%T)] done  $tag $c"; grep "^{" "$RESULTS/drone/${tag}_$c.log" | cut -c1-150
done
