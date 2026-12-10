#!/usr/bin/env bash
# Run as the Go2 operator on Ubuntu 20.04 with the ROS 2 Foxy apt repository configured.
set -eo pipefail
here=$(cd "$(dirname "$0")" && pwd -P)
release=$(cd "$here/../.." && pwd -P)
runtime="$release/robot_sdk/unitree"
project="$HOME/uav_agent"
deps="$project/go2-deps"
mkdir -p "$deps"
exec 9>"$project/go2-install.lock"
flock -n 9 || { echo "Another Go2 install is active" >&2; exit 1; }
[[ $(id -u) != 0 ]] || { echo "Run as the robot user with sudo available for apt." >&2; exit 1; }
# Never replace the device release under a running managed component.
for component in planner chassis gateway; do
  if systemctl --user --quiet is-active "go2@$component.service" 2>/dev/null; then
    echo "Stop go2@$component.service before upgrading the release." >&2; exit 1
  fi
done
packages=(git build-essential cmake libyaml-cpp-dev libusb-dev libopencv-dev python3-opencv python3-numpy python3-yaml
  python3-colcon-common-extensions ros-foxy-ros-base ros-foxy-nav2-msgs ros-foxy-tf2-ros ros-foxy-tf2-geometry-msgs ros-foxy-tf2-sensor-msgs
  ros-foxy-sensor-msgs-py ros-foxy-perception-pcl ros-foxy-launch-xml ros-foxy-joy
  ros-foxy-rosidl-generator-dds-idl ros-foxy-rmw-cyclonedds-cpp ros-foxy-tf-transformations)
missing=()
for p in "${packages[@]}"; do
  [[ $(dpkg-query -W -f='${Status}' "$p" 2>/dev/null || true) == "install ok installed" ]] || missing+=("$p")
done
if (( ${#missing[@]} )); then sudo apt-get update; sudo apt-get install -y "${missing[@]}"; fi
checkout() {
  local url=$1 commit=$2 dir=$3
  if [[ ! -d "$dir/.git" ]]; then
    git clone --no-checkout "$url" "$dir"
    git -C "$dir" checkout --detach "$commit"
  fi
  [[ $(git -C "$dir" rev-parse HEAD) == "$commit" ]] || { echo "Unexpected revision in $dir" >&2; return 1; }
}
vendor=${UNITREE_ROS_SETUP:-$HOME/unitree_ros2/setup.sh}
if [[ ! -r "$vendor" ]]; then
  checkout https://github.com/unitreerobotics/unitree_ros2 eea2719816eb5920a7c7df08cf880a79b2de42f4 "$deps/unitree_ros2"
  ws="$deps/unitree_ros2/cyclonedds_ws"
  checkout https://github.com/eclipse-cyclonedds/cyclonedds 5041f3560c088c99e5088b2b8520b69169621196 "$ws/src/cyclonedds"
  checkout https://github.com/ros2/rmw_cyclonedds c12abc56983204f1d91f2d839d394528c7b29b42 "$ws/src/rmw_cyclonedds"
  (cd "$ws"; env -u AMENT_PREFIX_PATH -u CMAKE_PREFIX_PATH -u COLCON_PREFIX_PATH colcon build --packages-select cyclonedds)
  (cd "$ws"; source /opt/ros/foxy/setup.bash; source install/local_setup.bash; colcon build --packages-up-to rmw_cyclonedds_cpp unitree_go unitree_api)
  iface=${GO2_DDS_INTERFACE:-eth0}
  [[ $iface =~ ^[A-Za-z0-9_.:-]+$ && -d /sys/class/net/$iface ]] || { echo "Check GO2_DDS_INTERFACE: $iface" >&2; exit 1; }
  vendor="$deps/vendor-env.bash"
  printf 'source /opt/ros/foxy/setup.bash\nsource %q\nexport RMW_IMPLEMENTATION=rmw_cyclonedds_cpp\nexport CYCLONEDDS_URI=%q\n' \
    "$ws/install/local_setup.bash" "<CycloneDDS><Domain><General><Interfaces><NetworkInterface name=\"$iface\"/></Interfaces></General></Domain></CycloneDDS>" > "$vendor"
fi
source "$vendor"
/usr/bin/python3 -c 'from unitree_go.msg import LowState; from unitree_api.msg import Request'
planner=${AUTONOMY_SETUP:-$HOME/autonomy_stack_go2/install/setup.bash}
patchfile="$runtime/go2_waypoint_executor/patches/local_planner_stop_distance.patch"
if [[ ! -r "$planner" ]]; then
  stack="$deps/autonomy_stack_go2"
  checkout https://github.com/jizhang-cmu/autonomy_stack_go2 43d5f54b389b251713f0097893c30fa76c870d54 "$stack"
  if ! git -C "$stack" apply --reverse --check "$patchfile" 2>/dev/null; then git -C "$stack" apply "$patchfile"; fi
  (cd "$stack"; colcon build --packages-up-to far_planner local_planner terrain_analysis terrain_analysis_ext --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF)
  planner="$stack/install/setup.bash"
fi
source "$planner"
# Keep the system FAR and all other consumers of the vendor stack untouched.
far_src=${GO2_FAR_SOURCE:-$(dirname "$(dirname "$planner")")/src/route_planner/far_planner}
bash "$runtime/go2_waypoint_executor/patches/build_precise_far.sh" "$far_src" "$release/far_ws"
source "$release/far_ws/install/local_setup.bash"
launch="$(ros2 pkg prefix local_planner)/share/local_planner/launch/local_planner.launch"
for arg in stopDisThre slowDwnDisThre; do
  grep -q "<arg name=\"$arg\"" "$launch" || { echo "Existing local_planner must support $arg (see $patchfile)" >&2; exit 1; }
done
mkdir -p "$release/go2_ws"
(cd "$release/go2_ws"; colcon build --base-paths "$runtime/go2_waypoint_executor" --packages-select go2_waypoint_executor --cmake-args -DBUILD_TESTING=OFF)
source "$release/go2_ws/install/local_setup.bash"
(cd "$runtime/.."; /usr/bin/python3 -c 'from unitree import gateway, chassis, map_feed, monitor, planner_map, fusion_feed, approach_limit; import cv2; from nav2_msgs.action import FollowWaypoints')
umask 077
if [[ ! -e "$project/unitree.token" ]]; then /usr/bin/python3 -c 'import secrets; print(secrets.token_urlsafe(32))' > "$project/unitree.token"; fi
[[ -s "$project/unitree.token" ]] || { echo "Empty unitree.token" >&2; exit 1; }
if [[ ! -e "$project/go2.json" ]]; then cp "$runtime/robot.json" "$project/go2.json"; fi
tmp=$(mktemp "$project/go2.env.XXXXXXXX")
printf 'export UNITREE_ROS_SETUP=%q\nexport AUTONOMY_SETUP=%q\nexport GO2_ROBOT_CONFIG=%q\nexport GO2_EXECUTOR_SETUP=%q\n' "$vendor" "$planner" "$project/go2.json" "$release/go2_ws/install/local_setup.bash" > "$tmp"
printf 'export GO2_FAR_SETUP=%q\n' "$release/far_ws/install/local_setup.bash" >> "$tmp"
mv -f "$tmp" "$project/go2.env"
link="$project/go2-current"
[[ ! -e "$link" || -L "$link" ]] || { echo "Expected a symlink at $link" >&2; exit 1; }
ln -s "$release" "$project/.go2-current.$$"
mv -Tf "$project/.go2-current.$$" "$link"
mkdir -p "$HOME/.config/systemd/user"
install -m 644 "$here/go2@.service" "$HOME/.config/systemd/user/go2@.service"
if systemctl --user show-environment >/dev/null 2>&1; then systemctl --user daemon-reload; fi
echo "Installed at $link. Set robot_id in $project/go2.json before bringing up a new device."
