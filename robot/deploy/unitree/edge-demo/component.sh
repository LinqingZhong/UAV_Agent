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
check_only=0
if [[ ${1:-} == check-planner ]]; then check_only=1; set -- planner; fi
case "${1:-}" in planner|chassis|gateway) ;; *) exit 2;; esac
test -f "$GO2_EXECUTOR_SETUP"
cmp "$install/$pkg/lib/$pkg/waypoint_sequence" "$sdk/$pkg/scripts/waypoint_sequence.py"
cmp "$install/$pkg/share/$pkg/launch/waypoint_preview.launch.py" "$sdk/$pkg/launch/waypoint_preview.launch.py"
if [[ $1 == planner ]]; then
  export GO2_FAR_SETUP="$here/far_ws/install/local_setup.bash"
  test -r "$GO2_FAR_SETUP"
  if [[ -d "$here/approach_overlay" ]]; then
    export GO2_APPROACH_OVERLAY="$here/approach_overlay"
    test -x "$GO2_APPROACH_OVERLAY/lib/local_planner/pathFollower" || {
      echo "Incomplete approach overlay: $GO2_APPROACH_OVERLAY" >&2
      exit 1
    }
  fi
fi
# A stale environment file must not silently point ROS at another checkout.
(
  project=${GO2_PROJECT:-$HOME/uav_agent}
  [ ! -r "$project/go2.env" ] || source "$project/go2.env"
  source "${UNITREE_ROS_SETUP:-$HOME/unitree_ros2/setup.sh}"
  source "${AUTONOMY_SETUP:-$HOME/autonomy_stack_go2/install/setup.bash}"
  if [[ $1 == planner ]]; then
    test "$GO2_FAR_SETUP" = "$here/far_ws/install/local_setup.bash"
    source "$GO2_FAR_SETUP"
  fi
  source "$GO2_EXECUTOR_SETUP"
  test "$(ros2 pkg prefix "$pkg")" = "$install/$pkg" || { echo "Unexpected executor overlay" >&2; exit 1; }
  if [[ $1 == planner ]]; then
    far="$here/far_ws/install/far_planner"
    test "$(ros2 pkg prefix far_planner)" = "$far" || { echo "Unexpected FAR overlay" >&2; exit 1; }
    echo "179a253873ec6735cdee0345ed6a19a6a318787a4f7fa5e3969c3b48dd75a0e4  $far/lib/far_planner/far_planner" | sha256sum -c -
    echo "Verified $far and $install/$pkg"
  fi
)
if [[ $check_only == 1 ]]; then exit 0; fi
echo $$ > "$here/$1.pid"
exec bash "$sdk/run.sh" "$1"
