#include <cassert>
#include <cmath>
#include <limits>

#include "../../robot_sdk/unitree/go2_waypoint_executor/patches/approach_heading.hpp"

int main() {
  const double nominal = -0.15;
  const double nan = std::numeric_limits<double>::quiet_NaN();
  for (double age : {-0.01, 0.221, nan})
    assert(approachYaw(nominal, 0.1, 0.5, 0.55, 0.2, age, 0.4, false) == nominal);
  for (double d : {0.15, 1.25, nan})
    assert(approachYaw(nominal, 0.1, 0.5, d, 0.2, 0.1, 0.4, false) == nominal);
  for (double v : {-0.1, 0.0, 0.035, nan})
    assert(approachYaw(nominal, 0.1, 0.5, 0.55, v, 0.1, 0.4, false) == nominal);
  assert(approachYaw(nominal, 0.37, 0.4, 0.55, 0.2, 0.1, 0.4, false) == nominal);
  assert(approachYaw(nominal, 0.1, 1.5, 0.55, 0.2, 0.1, 0.4, false) == nominal);
  // A short detour does not qualify for the wider near-goal angle.
  assert(approachYaw(nominal, 0.30, 0.5, 0.25, 0.2, 0.1, 0.4, false) < 0);
  assert(approachYaw(nominal, 0.30, 0.5, 0.25, 0.2, 0.1, 1.5, true) > 0);
  // Ideal yaw integration at 100 Hz for mirrored 41-degree approaches.
  for (double side : {-1., 1.}) {
    double yaw = 0;
    for (int i = 0; i < 545; ++i) {
      const double distance = 1.25 - i * 0.002;
      const bool omni = distance < 0.40;
      const double rate = approachYaw(-1.5 * yaw, yaw, side * 0.716 - yaw,
                                      distance, 0.2, 0.08, omni ? 1.5 : 0.4, omni);
      assert(std::abs(rate) <= 0.45);
      yaw += rate * 0.01;
      assert(std::abs(yaw) <= (omni ? 0.8 : 0.28));
    }
    assert(std::abs(side * 0.716 - yaw) < 0.10);
  }
}
