#pragma once

#include <functional>
#include <memory>
#include <string>

#include "Config.hpp"
#include "Sensors.hpp"

namespace slam_mesh {

struct VioOutput {
  StereoFrame frame;
  Eigen::Matrix4d pose = Eigen::Matrix4d::Identity();
  Eigen::Vector3d velocity =
      Eigen::Vector3d::Zero();  // IMU velocity, aligned Z-up world.
  Eigen::Vector3d accel_bias = Eigen::Vector3d::Zero();  // IMU body, m/s^2.
  Eigen::Vector3d gyro_bias = Eigen::Vector3d::Zero();   // IMU body, rad/s.
  size_t stereo_tracks = 0;
  bool healthy = false;
};

class BasaltTracker {
 public:
  using Output = std::function<void(VioOutput)>;
  using Failure = std::function<void(const std::string&)>;

  BasaltTracker(const PipelineConfig& config, Output output, Failure failure);
  ~BasaltTracker();

  void submit(StereoFrame frame);
  void finish();

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace slam_mesh
