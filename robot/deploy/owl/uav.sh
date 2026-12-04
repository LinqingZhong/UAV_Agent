#!/usr/bin/env bash
# One-shot control of the uav_agent HTTP service ON THE DRONE. No sudo, no systemd, never touches
# the vendor stack (visquad.sh / Captain / mavros):
#   ~/uav_agent/uav.sh start | stop | restart | status | log [-f] | url
# `start` runs deploy/owl/run_service.sh (same environment as the systemd ExecStart: ROS noetic +
# ~/ros_ws + PYTHONPATH) under nohup, OWL_TOKEN from ~/uav_agent/token, log -> ~/uav_agent/logs/server.log.
set -eo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ -d "${SCRIPT_DIR}/sdk/robot_sdk" ]]; then            # installed copy: ~/uav_agent/uav.sh
  PROJECT="${SCRIPT_DIR}"; ROOT="${SCRIPT_DIR}/sdk"
elif [[ -d "${SCRIPT_DIR}/../../robot_sdk" ]]; then        # repo copy: sdk/deploy/owl/uav.sh
  ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"; PROJECT="$(cd -- "${ROOT}/.." && pwd)"
else
  echo "uav.sh: cannot find robot_sdk relative to ${SCRIPT_DIR}" >&2; exit 1
fi
CONFIG="${ROOT}/deploy/owl/robot.json"
TOKEN_FILE="${PROJECT}/token"
LOGS="${PROJECT}/logs"; LOG="${LOGS}/server.log"; PIDFILE="${LOGS}/server.pid"
PATTERN='robot_sdk[.]server'        # [.] so pgrep/pkill never match this script's own command line
PORT="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["server"]["port"])' "${CONFIG}")"
IP="$(hostname -I 2>/dev/null | tr ' ' '\n' | grep -m1 '^192\.168\.2\.' || echo 192.168.2.20)"

pids() { pgrep -f "${PATTERN}" 2>/dev/null || true; }
token() {
  if [[ -n "${OWL_TOKEN:-}" ]]; then printf '%s' "${OWL_TOKEN}"
  elif [[ -s "${TOKEN_FILE}" ]]; then tr -d '[:space:]' < "${TOKEN_FILE}"; fi
}
health() { curl -s -m 3 -H "Authorization: Bearer $(token)" "http://127.0.0.1:${PORT}/health" 2>/dev/null || true; }
url() { echo "http://${IP}:${PORT}/#token=$(token)"; }
joined() { echo "${1//$'\n'/ }"; }
show() {
  local h; h="$(health)"
  if [[ -n "${h}" ]]; then
    printf '%s' "${h}" | python3 -c 'import json,sys; h=json.load(sys.stdin); print("  mode=%s armed=%s airborne=%s battery=%.0f%% localisation_ok=%s captain=%s" % (h.get("mode"), h.get("armed"), h.get("airborne"), 100*(h.get("battery_fraction") or 0), h.get("localisation_ok"), h.get("captain")))'
  else
    echo "  no answer on 127.0.0.1:${PORT} (still starting, or port/token mismatch)"
  fi
}

start() {
  local running; running="$(pids)"
  if [[ -n "${running}" ]]; then
    echo "uav_agent service already running (pid $(joined "${running}"))"; show; echo "  console: $(url)"; return 0
  fi
  if [[ -z "$(token)" ]]; then
    echo "no token: put one (>=16 chars) in ${TOKEN_FILE} or export OWL_TOKEN" >&2; return 1
  fi
  mkdir -p "${LOGS}"
  if [[ -f "${LOG}" ]]; then mv -f "${LOG}" "${LOGS}/server.prev.log"; fi
  echo "starting robot_sdk.server (config ${CONFIG}) ..."
  PYTHONUNBUFFERED=1 OWL_TOKEN="$(token)" nohup bash "${ROOT}/deploy/owl/run_service.sh" > "${LOG}" 2>&1 &
  echo $! > "${PIDFILE}"
  for _ in $(seq 1 15); do
    sleep 1
    if [[ -n "$(health)" ]]; then
      echo "uav_agent service up (pid $(joined "$(pids)"))"; show
      echo "  console: $(url)"; echo "  log:     ~/uav_agent/uav.sh log -f"; return 0
    fi
    if [[ -z "$(pids)" ]]; then
      echo "service exited during startup -- last log lines:" >&2; tail -n 15 "${LOG}" >&2
      echo "hint: vendor stack down? mavros/Captain (visquad.sh) must run first; the server needs the /mavros services" >&2
      return 1
    fi
  done
  echo "service running (pid $(joined "$(pids)")) but /health did not answer within 15 s; check ${LOG}" >&2; return 1
}

stop() {
  local running; running="$(pids)"
  if [[ -z "${running}" ]]; then echo "uav_agent service not running"; rm -f "${PIDFILE}"; return 0; fi
  echo "stopping (pid $(joined "${running}")) ..."
  pkill -TERM -f "${PATTERN}" 2>/dev/null || true
  for _ in $(seq 1 5); do if [[ -z "$(pids)" ]]; then break; fi; sleep 1; done
  if [[ -n "$(pids)" ]]; then echo "no exit after SIGTERM, sending SIGKILL"; pkill -KILL -f "${PATTERN}" 2>/dev/null || true; sleep 1; fi
  rm -f "${PIDFILE}"
  if [[ -n "$(pids)" ]]; then echo "FAILED: still running: $(joined "$(pids)")" >&2; return 1; fi
  echo "uav_agent service stopped"
}

case "${1:-}" in
  start) start ;;
  stop) stop ;;
  restart) stop; start ;;
  status)
    running="$(pids)"
    if [[ -n "${running}" ]]; then
      first="$(echo "${running}" | head -1)"
      echo "uav_agent service running (pid $(joined "${running}"), up $(ps -o etime= -p "${first}" | tr -d ' '))"; show; echo "  console: $(url)"
    else
      echo "uav_agent service not running"
    fi ;;
  log) if [[ "${2:-}" == "-f" ]]; then exec tail -n 50 -f "${LOG}"; else tail -n 50 "${LOG}"; fi ;;
  url) url ;;
  *) sed -n '2,6p' "${BASH_SOURCE[0]}"; exit 2 ;;
esac
