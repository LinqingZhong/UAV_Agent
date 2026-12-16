#!/usr/bin/env bash
# Run on the workstation in bash. Only the device package and its installer are transferred.
set -euo pipefail
target=${1:?Usage: deploy.sh SSH_TARGET [--install]}
[[ $target != -* && $# -le 2 && (${2:-} == "" || ${2:-} == --install) ]] || exit 2
robot=$(cd "$(dirname "$0")/../.." && pwd)
release=$(ssh "$target" 'umask 077; mkdir -p "$HOME/uav_agent/releases" && mktemp -d "$HOME/uav_agent/releases/go2.XXXXXXXX"')
[[ $release =~ ^/[a-zA-Z0-9_./-]+/go2\.[a-zA-Z0-9]+$ ]] || { echo "Unexpected remote release path" >&2; exit 1; }
tar --exclude=__pycache__ --exclude='*.pyc' -C "$robot" -czf - robot_sdk/unitree deploy/unitree |
  ssh "$target" "tar -xzf - -C '$release'"
if [[ ${2:-} == --install ]]; then
  ssh -t "$target" "bash '$release/deploy/unitree/install_on_go2.sh'"
else
  echo "Uploaded. On the Go2 run: bash '$release/deploy/unitree/install_on_go2.sh'"
fi
