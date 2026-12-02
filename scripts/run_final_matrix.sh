#!/bin/bash
# Everything in the README result tables (§12), with the final code.
# Simulators + 1B edge on GPUs 0/1, Qwen3.8 on GPUs 2/3 (scripts/serve_qwen38.sh), wuren3 review model on GPU 1
# (scripts/serve_wuren3_review.sh). Run scripts/install_cases.sh once before.
D="$(dirname "$0")"
S=town01_four_uav_semantic
AMBIG="town01_four_uav_ambig_a town01_four_uav_ambig_d"                                  # 6 rounds each
FOUR="${S}_anchor_a ${S}_return ${S}_fault_overlap ${S}_near_d ${S}_relaxed town01_four_uav_failure town01_four_uav_failure_landslide"
OTHER="town01_ground_coverage island_tiger_inspection town01_scout_supply"
( ROUNDS=6 "$D/run_drone.sh" 0 57701 agent --hca $AMBIG; "$D/run_drone.sh" 0 57701 agent --hca $FOUR $OTHER ) &
( ROUNDS=6 "$D/run_drone.sh" 0 57741 agent-nohca "" $AMBIG; "$D/run_drone.sh" 0 57741 agent-nohca "" $FOUR ) &
( ROUNDS=6 "$D/run_wuren3.sh" 1 57711 wuren3 "" $AMBIG; "$D/run_wuren3.sh" 1 57711 wuren3 "" $FOUR
  "$D/run_wuren3.sh" 1 57711 wuren3-alt18 "--obs-alt 18" $AMBIG $FOUR ) &
( "$D/run_car.sh" 1 57751 agent "" town01_road_delivery town01_car_cross_bridge
  ROUNDS=1 "$D/run_car.sh" 1 57751 agent-seed3543612527 "--seed 3543612527" town01_car_cross_bridge ) &
wait
echo ALL DONE
