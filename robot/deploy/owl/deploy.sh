#!/usr/bin/env bash
# From the PC: push this repo to the drone's project directory over the AP Wi-Fi and optionally install
# the systemd service there.
#   bash deploy/owl/deploy.sh [ssh-target] [--install]
#   ssh target defaults to the ~/.ssh/config alias "mty" (visbot@192.168.2.20, key auth).
#   Layout on the drone:  ~/uav_agent/sdk   <- this whole directory (robot/)
#                        ~/uav_agent/tests <- robot/flight_tests/   (real-flight test scripts)
#                        ~/uav_agent/logs <- nohup server logs
#                        ~/uav_agent/uav.sh <- one-shot start/stop/status of the HTTP service (no sudo)
#   The drone AP has no internet: switching to it drops your other connections for ~10 s.
set -euo pipefail

HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROBOT="$(cd -- "${HERE}/../.." && pwd)"          # .../robot
TARGET="${1:-mty}"
INSTALL="${2:-}"
PROJECT="uav_agent"            # ~/${PROJECT}/{sdk,tests,logs}
SDK="${PROJECT}/sdk"
TESTS="${PROJECT}/tests"

ssh "${TARGET}" "mkdir -p ~/${SDK}/deploy/owl ~/${TESTS} ~/${PROJECT}/logs"
scp -r -q "${ROBOT}/robot_sdk" "${TARGET}:~/${SDK}/"
scp -q "${HERE}/robot.json" "${HERE}/run_service.sh" "${HERE}/install_on_drone.sh" "${HERE}/uav_agent.service" "${HERE}/README.md" "${HERE}/TROUBLESHOOTING.md" "${TARGET}:~/${SDK}/deploy/owl/"
scp -q "${ROBOT}/README.md" "${TARGET}:~/${SDK}/"
scp -q "${HERE}/uav.sh" "${TARGET}:~/${PROJECT}/uav.sh"
if [[ -d "${ROBOT}/flight_tests" ]]; then
  scp -q "${ROBOT}"/flight_tests/* "${TARGET}:~/${TESTS}/"
fi
ssh "${TARGET}" "chmod +x ~/${PROJECT}/uav.sh && cd ~/${SDK} && find . -name __pycache__ -type d -prune -exec rm -rf {} + ; ls -la ~/${PROJECT} ~/${SDK} ~/${SDK}/deploy/owl ~/${TESTS}"
echo "pushed robot/ -> ${TARGET}:~/${SDK}   (tests -> ~/${TESTS})"

if [[ "${INSTALL}" == "--install" ]]; then
  ssh -t "${TARGET}" "sudo bash ~/${SDK}/deploy/owl/install_on_drone.sh"
fi
