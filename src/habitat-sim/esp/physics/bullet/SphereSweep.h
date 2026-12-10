#pragma once

#include <btBulletCollisionCommon.h>

#include <optional>

namespace esp {
namespace physics {
struct SphereSweepHit {
  btScalar fraction;
  btVector3 point, normal;
};

inline std::optional<SphereSweepHit>
sweepCollisionSphere(btCollisionWorld &world, const btVector3 &start,
                     const btVector3 &end, btScalar radius) {
  struct ClosestHit : btCollisionWorld::ClosestConvexResultCallback {
    btVector3 movement;
    ClosestHit(const btVector3 &from, const btVector3 &to)
        : ClosestConvexResultCallback(from, to), movement(to - from) {}
    btScalar addSingleResult(btCollisionWorld::LocalConvexResult &hit,
                             bool normal_in_world) override {
      const btVector3 normal =
          normal_in_world
              ? hit.m_hitNormalLocal
              : hit.m_hitCollisionObject->getWorldTransform().getBasis() *
                    hit.m_hitNormalLocal;
      // Contacts allow moving parallel to or away from a surface.
      if (normal.dot(movement) >= -SIMD_EPSILON)
        return btScalar(1);
      return ClosestConvexResultCallback::addSingleResult(hit, normal_in_world);
    }
  } hit(start, end);
  btSphereShape sphere(radius);
  const btQuaternion rotation = btQuaternion::getIdentity();
  world.convexSweepTest(&sphere, btTransform(rotation, start),
                        btTransform(rotation, end), hit);
  if (!hit.hasHit())
    return std::nullopt;
  return SphereSweepHit{hit.m_closestHitFraction, hit.m_hitPointWorld,
                        hit.m_hitNormalWorld.normalized()};
}
} // namespace physics
} // namespace esp
