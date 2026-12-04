#!/bin/bash
# Full vendor-stack restart as root (the stack is root-owned), then restart our SDK service and verify.
echo "=== before: health ==="; curl -s -m 5 -H "Authorization: Bearer $(cat /home/visbot/uav_agent/token)" http://127.0.0.1:8801/health; echo
echo "=== 1. stop our service + stray test processes ==="
pkill -f 'robot_sdk.server' 2>/dev/null; pkill -f 'flight_test.py' 2>/dev/null; sleep 1
echo "=== 2. stop vendor stack (root) ==="
sudo -n pkill -f 'robot_sdk.server' 2>/dev/null
sudo -n pkill -f 'flight_test.py' 2>/dev/null
sudo -n killall -q roslaunch 2>/dev/null; sleep 2
sudo -n killall -q rosmaster rosout 2>/dev/null; sleep 1
# anything left that holds a ROS node name (fastlio_mapping etc. are children of roslaunch, already gone)
sudo -n pkill -q -f 'ros_ws/(devel|install)/lib' 2>/dev/null; sleep 1
echo "remaining ROS procs:"; ps -eo pid,user,args | grep -E 'rosmaster|roslaunch|ros_ws/(devel|install)/lib|robot_sdk' | grep -v grep | cut -c1-100 || echo "  none"
echo "=== 3. start vendor stack as root: visquad.sh (= visquad.sh.lidar) ==="
sudo -n bash -c 'cd /opt/appNormalfs/sbin && nohup ./visquad.sh > /tmp/visquad_restart.out 2>&1 &'
sleep 45
echo "--- visquad.out ---"; cat /tmp/visquad_restart.out
echo "=== 4. ROS nodes ==="; source /opt/ros/noetic/setup.bash; source /home/visbot/ros_ws/devel/setup.bash; export ROS_MASTER_URI=http://localhost:11311
rosnode list 2>&1 | tr '\n' ' '; echo
echo "=== 5. fast_lio alive? ==="; ps -eo pid,etime,rss,args | grep -E 'fastlio_mapping' | grep -v grep | cut -c1-100 || echo "NOT RUNNING"
echo "=== 6. restart our service ==="
cd /home/visbot/uav_agent/sdk
export OWL_TOKEN="$(cat /home/visbot/uav_agent/token)"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
nohup /usr/bin/python3 -m robot_sdk.server --config deploy/owl/robot.json > /home/visbot/uav_agent/logs/server.log 2>&1 &
sleep 8
echo "=== 7. health ==="; curl -s -m 5 -H "Authorization: Bearer $(cat /home/visbot/uav_agent/token)" http://127.0.0.1:8801/health; echo
echo "=== 8. position trend 30 s ==="; for i in 1 2 3 4 5 6; do curl -s -m 3 -H "Authorization: Bearer $(cat /home/visbot/uav_agent/token)" http://127.0.0.1:8801/state | python3 -c "import sys,json; s=json.load(sys.stdin)['state']; print('  pos=%s loc_ok=%s jumps=%s mode=%s landed=%s' % ([round(c,2) for c in s['position']], s['localisation_ok'], s['jumps'], s['mode'], s['landed_state']))" 2>&1; sleep 5; done
echo "=== 9. mem ==="; free -m | head -2