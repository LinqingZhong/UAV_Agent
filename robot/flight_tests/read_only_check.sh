#!/usr/bin/env bash
# READ-ONLY check on the drone. Publishes nothing on /control or /move_base_simple/goal.
#   bash ~/uav_agent/tests/read_only_check.sh
# 1) vendor stack: nodes, who publishes /control and /mavros/setpoint_raw/local, Captain params, other agents
# 2) SDK gate (flight_test.py check): Captain link, odom, battery, RC, camera
source /opt/ros/noetic/setup.bash 2>/dev/null
source "${OWL_ROS_WORKSPACE_SETUP:-$HOME/ros_ws/devel/setup.bash}" 2>/dev/null
export ROS_MASTER_URI="${ROS_MASTER_URI:-http://localhost:11311}"
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

echo "=== ROS nodes ==="; timeout 15 rosnode list 2>&1 | sort | tr '\n' ' '; echo
echo "=== /control (SDK -> Captain) ==="; timeout 15 rostopic info /control 2>&1
echo "=== /mavros/setpoint_raw/local publishers (expect mavros_controller only, never us) ==="
timeout 15 rostopic info /mavros/setpoint_raw/local 2>&1 | sed -n '/^Publishers/,/^Subscribers/p'
echo "=== Captain params ==="
for p in $(rosparam list 2>/dev/null | grep -i -E 'hover|oaenable|oa_enable|max_vel|max_acc|start_task'); do
  echo "  $p = $(rosparam get "$p" 2>&1)"
done
echo "=== other agents that also talk to /control (leave their APIs alone during a test) ==="
ps -eo pid,etime,args | grep -E 'owl_robot_server|edge_agent|tjk' | grep -v grep | cut -c1-140
echo "=== python deps / disk ==="
python3 -c "import rospy, cv2, numpy; print('rospy ok, cv2', cv2.__version__, 'numpy', numpy.__version__)" 2>&1
df -h / | tail -1
echo "=== SDK gate (read-only) ==="
exec bash "${HERE}/flight_test.sh" check
