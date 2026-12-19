#!/usr/bin/env bash
# Entry for an installed device or a standalone copy with ROS overlays already available.
set -eo pipefail
here=$(cd "$(dirname "$0")" && pwd -P)
project=${GO2_PROJECT:-$HOME/uav_agent}
[ ! -r "$project/go2.env" ] || source "$project/go2.env"
source "${UNITREE_ROS_SETUP:-$HOME/unitree_ros2/setup.sh}"
source "${AUTONOMY_SETUP:-$HOME/autonomy_stack_go2/install/setup.bash}"
if [[ ${1:-gateway} == planner && -n ${GO2_FAR_SETUP:-} ]]; then source "$GO2_FAR_SETUP"; fi
source "${GO2_EXECUTOR_SETUP:-$here/go2_ws/install/local_setup.bash}"
cd "$here/.."
component=${1:-gateway}
if [[ $component == planner && -n ${GO2_APPROACH_OVERLAY:-} ]]; then
  export AMENT_PREFIX_PATH="$GO2_APPROACH_OVERLAY:$AMENT_PREFIX_PATH"
  [[ $(ros2 pkg prefix local_planner) == "$GO2_APPROACH_OVERLAY" ]] || exit 2
fi
case "$component" in
  planner|chassis|gateway) ;;
  *) echo "Usage: $0 {planner|chassis|gateway}" >&2; exit 2 ;;
esac
config=${GO2_ROBOT_CONFIG:-$here/robot.json}
if [[ $component == gateway && -z ${UNITREE_SDK_TOKEN:-} ]]; then
  export UNITREE_SDK_TOKEN="$(cat "${GO2_TOKEN_FILE:-$project/unitree.token}")"
fi
mkdir -p "$project"
lock="$project/go2-$component.lock"
# Coordinate with pre-existing SDK bridge installations during migration.
[[ $component != chassis ]] || lock="$project/waypoint-chassis.lock"
exec flock -n -F "$lock" /usr/bin/python3 -m unitree "$component" --config "$config"
