#!/usr/bin/env bash
# systemd ExecStart for robot_sdk on the drone. Sources the ROS environment like the vendor
# scripts do, then runs the HTTP service over the real OwlRobot. systemd env is minimal, so keep
# `set -u` off until the setup files have been sourced.
set -eo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"
ROS_SETUP="${ROS_SETUP:-/opt/ros/noetic/setup.bash}"
OWL_ROS_WORKSPACE_SETUP="${OWL_ROS_WORKSPACE_SETUP:-/home/visbot/ros_ws/devel/setup.bash}"
ROBOT_SDK_CONFIG="${ROBOT_SDK_CONFIG:-${SCRIPT_DIR}/robot.json}"

for f in "${ROS_SETUP}" "${OWL_ROS_WORKSPACE_SETUP}" "${ROBOT_SDK_CONFIG}"; do
  if [[ ! -f "${f}" ]]; then
    echo "robot_sdk: required file not found: ${f}" >&2
    exit 1
  fi
done
source "${ROS_SETUP}"
source "${OWL_ROS_WORKSPACE_SETUP}"
export PYTHONPATH="${ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
cd "${ROOT}"
exec /usr/bin/python3 -m robot_sdk.server --config "${ROBOT_SDK_CONFIG}"
