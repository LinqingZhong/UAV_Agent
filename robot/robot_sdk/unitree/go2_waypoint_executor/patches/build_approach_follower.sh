#!/usr/bin/env bash
# Build a private overlay against the verified Foxy source. Never patch the
# installed planner. Source Unitree and the autonomy workspace before running.
set -eo pipefail
here=$(cd "$(dirname "$0")" && pwd -P)
src=${1:?local_planner source}
dest=${2:?new absolute overlay directory}
[[ $dest == /* && ! -e $dest ]]
original=$(ros2 pkg prefix local_planner)
echo "c7193a0da03725f0bc8b48d0927069f6b2e40c2cf6d78c956c83d3aa015a8454  $src/src/pathFollower.cpp" | sha256sum -c -
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
cp -a "$src" "$tmp/local_planner"
cp "$here/approach_heading.hpp" "$tmp/local_planner/src/"
cd "$tmp/local_planner"
python3 - <<'PY'
from pathlib import Path

path = Path('src/pathFollower.cpp')
code = path.read_text()
def before(marker, snippet):
    global code
    if code.count(marker) != 1:
        raise ValueError(marker)
    code = code.replace(marker, snippet + '\n' + marker)

before('#include <time.h>', '''#include "approach_heading.hpp"
#include <geometry_msgs/msg/point_stamped.hpp>''')
before('  auto subOdom =', '''  geometry_msgs::msg::PointStamped::ConstSharedPtr hint;
  auto bearingSub = nh->create_subscription<geometry_msgs::msg::PointStamped>(
      "approach_target", 1, [&hint](geometry_msgs::msg::PointStamped::ConstSharedPtr msg) {
        hint = msg;
      });''')
before('      if (vehicleYawRate > maxYawRate', '''      if (autonomyMode && !safetyStop && navFwd && joySpeed2 > 0 &&
          pathSize > 1 && dis > stopDisThre && hint && hint->header.frame_id == "odom") {
        const auto &p = hint->point;
        const double error = std::remainder(std::atan2(p.y - vehicleY, p.x - vehicleX) - vehicleYaw, 2 * PI);
        const bool omni = dis < goalCloseDis;
        const double nominal = vehicleYawRate;
        vehicleYawRate = approachYaw(vehicleYawRate, dirDiff, error, p.z, vehicleSpeed,
                                     odomTime - rclcpp::Time(hint->header.stamp).seconds(),
                                     omni ? omniDirDiffThre : dirDiffThre, omni);
        if (std::abs(vehicleYawRate - nominal) > 0.01) {
          RCLCPP_INFO_THROTTLE(nh->get_logger(), *nh->get_clock(), 400,
                               "Approach yaw distance=%.2f error=%.3f nominal=%.3f requested=%.3f omni=%d",
                               p.z, error, nominal, static_cast<double>(vehicleYawRate), static_cast<int>(omni));
        }
      }''')
path.write_text(code)
PY
cmake -S . -B "$tmp/build" -DCMAKE_BUILD_TYPE=Release
cmake --build "$tmp/build" --target pathFollower -j1
cp -aL "$original" "$dest"
install -m 755 "$tmp/build/pathFollower" "$dest/lib/local_planner/pathFollower"
