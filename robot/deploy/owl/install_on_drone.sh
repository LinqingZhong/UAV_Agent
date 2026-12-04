#!/usr/bin/env bash
# Run ON THE DRONE with sudo after deploy.sh copied the files:
#   sudo bash ~/uav_agent/sdk/deploy/owl/install_on_drone.sh
set -euo pipefail

if [[ "${EUID}" -ne 0 ]]; then
  echo "Run with sudo on the drone: sudo bash ~/uav_agent/sdk/deploy/owl/install_on_drone.sh" >&2
  exit 1
fi
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"
SERVICE_TARGET="/etc/systemd/system/uav_agent.service"
ENV_TARGET="/etc/uav_agent.env"

if [[ ! -x /usr/bin/python3 ]]; then
  echo "/usr/bin/python3 not found" >&2
  exit 1
fi
/usr/bin/python3 -c "import rospy, cv2, numpy" 2>/dev/null || {
  # outside a ROS shell the check above can fail; try with the ROS setup sourced
  bash -c "source /opt/ros/noetic/setup.bash && /usr/bin/python3 -c 'import rospy, cv2, numpy'" || {
    echo "python3 deps missing (rospy/cv2/numpy). Check the ROS python env." >&2; exit 1; }
}

chmod 0755 "${SCRIPT_DIR}/run_service.sh"
install -m 0644 "${SCRIPT_DIR}/uav_agent.service" "${SERVICE_TARGET}"
if [[ ! -f "${ENV_TARGET}" ]]; then
  read -r -s -p "OWL_TOKEN for the HTTP console (>= 16 chars): " OWL_INSTALL_TOKEN
  echo
  if [[ "${#OWL_INSTALL_TOKEN}" -lt 16 ]]; then
    echo "Token must be at least 16 characters" >&2
    exit 1
  fi
  umask 077
  printf 'OWL_TOKEN=%s\n' "${OWL_INSTALL_TOKEN}" > "${ENV_TARGET}"
  unset OWL_INSTALL_TOKEN
fi
chmod 0600 "${ENV_TARGET}"

systemctl daemon-reload
systemctl enable --now uav_agent.service
sleep 2
systemctl --no-pager --full status uav_agent.service || true
echo
echo "console: http://192.168.2.20:8801/#token=<OWL_TOKEN>   (edit deploy/owl/robot.json to change host/port)"
