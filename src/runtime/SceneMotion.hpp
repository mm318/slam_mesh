#pragma once

#include <Magnum/Math/Vector3.h>

#include <algorithm>
#include <cmath>

namespace slam_mesh {

struct SceneMotionHit {
  float distance;
  Magnum::Vector3 normal;
};

// Sweep the full camera volume, then slide remaining movement along contacts.
// sweep returns the nearest optional SceneMotionHit for a unit direction.
template <class Sweep>
Magnum::Vector3 limitSceneMotion(const Magnum::Vector3& start,
                                 Magnum::Vector3 remaining, float radius,
                                 Sweep&& sweep) {
  Magnum::Vector3 position = start;
  const bool horizontal =
      std::abs(remaining.x()) + std::abs(remaining.z()) > 1e-6f;
  const bool vertical = std::abs(remaining.y()) > 1e-6f;

  for (int contact = 0; contact < 3; ++contact) {
    const float distance = remaining.length();
    if (distance < 1e-6f) break;

    const auto direction = remaining / distance;
    const auto hit = sweep(position, direction, distance, radius);
    if (!hit) {
      position += remaining;
      break;
    }

    // Stay slightly outside the contact to avoid floating-point sticking.
    const float travel = std::clamp(hit->distance - 0.001f, 0.0f, distance);
    position += direction * travel;
    remaining -= direction * travel;
    const auto normal = hit->normal.normalized();
    const float inward = Magnum::Math::dot(remaining, normal);
    if (inward >= 0.0f) break;
    remaining -= normal * inward;

    // Surface slopes must not introduce movement into unrequested controls.
    if (!vertical) remaining.y() = 0.0f;
    if (!horizontal) remaining.x() = remaining.z() = 0.0f;
  }

  return position - start;
}

}  // namespace slam_mesh
