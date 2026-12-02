#!/bin/bash
# Car tasks with our agent (agent/run_car.py): town01_road_delivery, town01_car_cross_bridge.
# usage: run_car.sh <gpu> <port> <tag> "<extra args, e.g. --seed 3543612527>" <case> [<case> ...]
source "$(dirname "$0")/env.sh"
gpu=$1; port=$2; tag=$3; extra=$4; shift 4
mkdir -p "$RESULTS/car"; cd "$BENCH"
for c in "$@"; do
  echo "[$(date +%T)] start $tag $c"
  CUDA_VISIBLE_DEVICES=$gpu timeout 5400 $PY "$REPO/agent/run_car.py" --case $c --rounds ${ROUNDS:-3} --port $port --gpu $gpu \
    --cloud-url $CLOUD_URL --cloud-model $CLOUD_MODEL $extra --output "$RESULTS/car/${tag}_$c" > "$RESULTS/car/${tag}_$c.log" 2>&1
  echo "[$(date +%T)] done  $tag $c"; grep "^{" "$RESULTS/car/${tag}_$c.log" | cut -c1-150
done
