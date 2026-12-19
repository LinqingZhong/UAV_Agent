#pragma once

#include <algorithm>
#include <cmath>

// dirDiff = body yaw - path yaw. Keep that measured angle for translation.
// Change only the heading setpoint, inside the follower's active drive cone.
inline double approachYaw(double nominal, double pathError, double targetError,
                          double distance, double speed, double age,
                          double driveCone, bool omni) {
  if (!(age >= 0 && age <= 0.22 && distance > 0.15 && distance < 1.25 &&
        speed > 0.035 && std::isfinite(speed) && std::isfinite(driveCone) &&
        std::abs(pathError) < 0.90 * driveCone &&
        std::abs(targetError) < 1.40 && std::isfinite(nominal))) {
    return nominal;
  }
  const double ramp = std::min(1.0, (1.25 - distance) / 0.40);
  // Only use the wider cone when the original follower accepts lateral
  // travel AND the final waypoint is close, never at a short detour segment.
  const double close = omni ? std::max(0.0, std::min(1.0, (0.45 - distance) / 0.16)) : 0.0;
  const double limit = std::min(0.72 * driveCone, 0.28 + 0.52 * close);
  const double offset = std::max(-limit, std::min(limit, pathError + targetError));
  const double rate = std::max(-0.45, std::min(0.45, 2.0 * (offset - pathError)));
  return (1.0 - ramp) * nominal + ramp * rate;
}
