#!/bin/bash
# Start one SDK component in the verified, isolated Go2 demo deployment.
set -eo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo="$here/workspace"
sdk="$repo/robot/robot_sdk/unitree"
pkg=go2_waypoint_executor
install="$here/executor/install"
export PATH="/usr/bin:/bin:$PATH"
export GO2_EXECUTOR_SETUP="$install/local_setup.bash"
case "${1:-}" in planner|chassis|gateway) ;; *) exit 2;; esac
test -f "$GO2_EXECUTOR_SETUP"
cmp "$install/$pkg/lib/$pkg/waypoint_sequence" "$sdk/$pkg/scripts/waypoint_sequence.py"
cmp "$install/$pkg/share/$pkg/launch/waypoint_preview.launch.py" "$sdk/$pkg/launch/waypoint_preview.launch.py"
# A stale environment file must not silently point ROS at another checkout.
(
  project=${GO2_PROJECT:-$HOME/uav_agent}
  [ ! -r "$project/go2.env" ] || source "$project/go2.env"
  source "${UNITREE_ROS_SETUP:-$HOME/unitree_ros2/setup.sh}"
  source "${AUTONOMY_SETUP:-$HOME/autonomy_stack_go2/install/setup.bash}"
  if [[ $1 == planner && -n ${GO2_FAR_SETUP:-} ]]; then source "$GO2_FAR_SETUP"; fi
  source "$GO2_EXECUTOR_SETUP"
  test "$(ros2 pkg prefix "$pkg")" = "$install/$pkg" || { echo "Unexpected executor overlay" >&2; exit 1; }
)
echo $$ > "$here/$1.pid"
exec bash "$sdk/run.sh" "$1"
