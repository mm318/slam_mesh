#include <btBulletCollisionCommon.h>

#include <cmath>
#include <iostream>
#include <optional>
#include <stdexcept>

#include "SceneMotion.hpp"
#include "esp/physics/bullet/SphereSweep.h"

namespace {

void near(float actual, float expected, const char* message) {
  if (std::abs(actual - expected) > 0.003f) throw std::runtime_error(message);
}

}  // namespace

int main() {
  try {
    btDefaultCollisionConfiguration config;
    btCollisionDispatcher dispatcher(&config);
    btDbvtBroadphase broadphase;
    btCollisionWorld world(&dispatcher, &broadphase, &config);
    btBoxShape horizontal({5.0f, 0.1f, 5.0f});
    btBoxShape wall_x({0.1f, 5.0f, 5.0f});
    btBoxShape wall_z({5.0f, 5.0f, 0.1f});
    btCollisionObject surfaces[6];
    const btVector3 centers[] = {{0, -0.1f, 0},    {0, 3.1f, 0},
                                 {-3.1f, 1.5f, 0}, {3.1f, 1.5f, 0},
                                 {0, 1.5f, -3.1f}, {0, 1.5f, 3.1f}};
    for (int i = 0; i < 6; ++i) {
      surfaces[i].setCollisionShape(i < 2   ? &horizontal
                                    : i < 4 ? &wall_x
                                            : &wall_z);
      surfaces[i].setWorldTransform(
          btTransform(btQuaternion::getIdentity(), centers[i]));
      world.addCollisionObject(&surfaces[i]);
    }

    auto sweep = [&](const Magnum::Vector3& origin,
                     const Magnum::Vector3& direction, float distance,
                     float radius) -> std::optional<slam_mesh::SceneMotionHit> {
      const btVector3 start{origin.x(), origin.y(), origin.z()};
      const auto hit = esp::physics::sweepCollisionSphere(
          world, start,
          start +
              btVector3(direction.x(), direction.y(), direction.z()) * distance,
          radius);
      if (!hit) return std::nullopt;
      return slam_mesh::SceneMotionHit{
          hit->fraction * distance,
          {hit->normal.x(), hit->normal.y(), hit->normal.z()}};
    };

    auto move = [&](const Magnum::Vector3& start,
                    const Magnum::Vector3& delta) {
      return start + slam_mesh::limitSceneMotion(start, delta, 0.2f, sweep);
    };

    const Magnum::Vector3 eye{0, 1.5f, 0};
    for (int axis = 0; axis < 3; ++axis) {
      for (float sign : {-1.0f, 1.0f}) {
        Magnum::Vector3 small{}, large{};
        small[axis] = sign * 0.05f;
        large[axis] = sign * 100.0f;
        near((move(eye, small) - eye - small).length(), 0,
             "free movement in six directions");
        const auto stopped = move(eye, large);
        const float boundary = axis == 1 && sign < 0 ? 0.2f : sign * 2.8f;
        near(stopped[axis], boundary, "large step must stop at scene geometry");
        near((move(stopped, large) - stopped).length(), 0,
             "held keys stay at boundary");
        near((move(stopped, -small) - stopped + small).length(), 0,
             "can move away from contacts");
      }
    }

    const auto corner = move(eye, {100, 0, 100});
    near(corner.x(), 2.8f, "diagonal corner X clearance");
    near(corner.z(), 2.8f, "diagonal corner Z clearance");
    near(corner.y(), eye.y(), "horizontal motion preserves altitude");

    const auto at_wall = move(eye, {100, 0, 0});
    const auto slide = move(at_wall, {1, 0, 1});
    near(slide.x(), at_wall.x(), "slide stays outside wall");
    near(slide.z(), 1, "diagonal input slides along wall");

    const auto floor = move(eye, {0, -100, 0});
    const auto floor_slide = move(floor, {1, -1, 0});
    near(floor_slide.y(), 0.2f, "diagonal input stays above floor");
    near(floor_slide.x(), 1, "can slide along floor");

    near((move(eye, {}) - eye).length(), 0, "opposite keys cancel");

    // A center ray fits through this 30 cm gap; the camera volume must not.
    btBoxShape post_shape({0.1f, 0.8f, 0.1f});
    btCollisionObject posts[2];
    for (int i = 0; i < 2; ++i) {
      posts[i].setCollisionShape(&post_shape);
      posts[i].setWorldTransform(btTransform(
          btQuaternion::getIdentity(), {i == 0 ? -0.25f : 0.25f, 1.5f, -1.5f}));
      world.addCollisionObject(&posts[i]);
    }
    if (move(eye, {0, 0, -100}).z() < -1.4f)
      throw std::runtime_error("camera volume passed through undersized gap");
    for (auto& post : posts) world.removeCollisionObject(&post);

    btBoxShape slope_shape({1.0f, 0.1f, 1.0f});
    btCollisionObject slope;
    slope.setCollisionShape(&slope_shape);
    slope.setWorldTransform(
        btTransform(btQuaternion({0, 0, 1}, 0.2f), {0, 0.5f, 0}));
    world.addCollisionObject(&slope);
    const auto on_slope = move(eye, {0, -100, 0});
    near(on_slope.x(), eye.x(),
         "vertical movement must not drift on sloped floors");
    near((move(on_slope, {0, -100, 0}) - on_slope).length(), 0,
         "held Z stays still on sloped floors");
    world.removeCollisionObject(&slope);

    btCollisionObject tilted_wall;
    tilted_wall.setCollisionShape(&wall_x);
    tilted_wall.setWorldTransform(
        btTransform(btQuaternion({0, 0, 1}, 0.2f), {1.5f, 1.5f, 0}));
    world.addCollisionObject(&tilted_wall);
    near(move(eye, {100, 0, 0}).y(), eye.y(),
         "horizontal movement preserves altitude against sloping walls");
    world.removeCollisionObject(&tilted_wall);

    for (auto& surface : surfaces) world.removeCollisionObject(&surface);

    std::cout << "Six-direction sweeps, held keys, sliding, corners, altitude, "
                 "and narrow-gap checks passed\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
