#pragma once

#include <algorithm>
#include <cmath>

// Bias the path follower only during forward tracking. Translation stays on
// the selected path. All of the follower's yaw limits and stops run afterwards.
inline double approachYaw(double nominal, double pathError, double targetError,
                          double distance, double speed, double age) {
  if (!(age >= 0 && age <= 0.22 && distance > 0.15 && distance < 0.85 &&
        speed > 0.035 && std::abs(pathError) < 0.28 &&
        std::abs(targetError) < 1.40 && std::isfinite(nominal))) {
    return nominal;
  }
  const double ramp = std::min(1.0, std::min((0.85 - distance) / 0.35,
                                            (distance - 0.15) / 0.12));
  const double weight = ramp * std::min(1.0, (0.28 - std::abs(pathError)) / 0.10);
  const double bias = std::max(-0.24, std::min(0.24, targetError * 0.70));
  return nominal + weight * bias;
}
