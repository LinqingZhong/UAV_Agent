#!/usr/bin/env bash
# Run flight_test.py ON THE DRONE with the vendor ROS environment (same as deploy/owl/run_service.sh).
#   bash ~/uav_agent/tests/flight_test.sh [step]      steps: check (default) takeoff nudge rotate hover land_smooth all
#   A flying step starts when the RC link is up, or (RC off) the operator presses Enter at the prompt (ssh -t),
#   or FLIGHT_CONFIRM=YES is exported as the non-interactive stand-in for that Enter. Every flying step ends
#   with land_smooth.
set -eo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source /opt/ros/noetic/setup.bash
source "${OWL_ROS_WORKSPACE_SETUP:-$HOME/ros_ws/devel/setup.bash}"
export ROS_MASTER_URI="${ROS_MASTER_URI:-http://localhost:11311}"
export PYTHONIOENCODING="${PYTHONIOENCODING:-utf-8}"
export PYTHONPATH="${HERE}/../sdk${PYTHONPATH:+:${PYTHONPATH}}"
# On-board token for the HTTP service (written by the deploy step, mode 600): the script drives the drone
# through the service, which is the single owner of the setpoint stream.
export OWL_TOKEN="${OWL_TOKEN:-$(cat "${HERE}/../token" 2>/dev/null || true)}"
exec /usr/bin/python3 "${HERE}/flight_test.py" "$@"
