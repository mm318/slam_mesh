#pragma once

#include <Eigen/Geometry>
#include <cmath>
#include <cstdint>
#include <deque>
#include <opencv2/core.hpp>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace slam_mesh {

struct ImuSample {
  int64_t timestamp_ns = 0;
  Eigen::Vector3d accel =
      Eigen::Vector3d::Zero();  // Body specific force, m/s^2.
  Eigen::Vector3d gyro = Eigen::Vector3d::Zero();  // Body angular rate, rad/s.
};

// Basalt propagates over the interval ENDING at timestamp_ns using midpoint
// orientation. Average instantaneous endpoint readings for that interval.
inline ImuSample preintegrationSample(const ImuSample& previous,
                                      const ImuSample& current) {
  ImuSample result = current;
  result.accel = (previous.accel + current.accel) * 0.5;
  result.gyro = (previous.gyro + current.gyro) * 0.5;
  return result;
}

struct StereoFrame {
  cv::Mat left, right, metric_depth;
  int64_t timestamp_ns = 0;
  Eigen::Matrix4d ground_truth =
      Eigen::Matrix4d::Identity();  // Z-up camera-to-world.
  std::vector<ImuSample> imu;
  bool reset = false;
};

struct TrackedFrame {
  StereoFrame frame;
  size_t map_epoch = 0;
  Eigen::Matrix4d pose =
      Eigen::Matrix4d::Identity();  // Z-up left camera-to-world.
};

// Central differences put force and angular rate at the SAME pose timestamp.
// Call at every fixed simulator step, including steps without a camera frame.
class SyntheticImu {
 public:
  explicit SyntheticImu(int64_t step_ns) : step_ns_(step_ns) {
    if (step_ns <= 0) throw std::runtime_error("Invalid IMU timestep");
  }

  void reset() { poses_.clear(); }

  std::optional<ImuSample> sample(int64_t timestamp_ns,
                                  const Eigen::Matrix4d& pose) {
    if (!pose.allFinite() ||
        (!poses_.empty() && timestamp_ns - poses_.back().first != step_ns_))
      throw std::runtime_error("IMU poses must be finite and uniformly timed");

    poses_.emplace_back(timestamp_ns, pose);
    if (poses_.size() < 3) return std::nullopt;

    const auto& a = poses_[0].second;
    const auto& b = poses_[1].second;
    const auto& c = poses_[2].second;
    const double dt = step_ns_ * 1e-9;
    const Eigen::Matrix3d R = b.block<3, 3>(0, 0);
    const Eigen::Vector3d acceleration =
        (c.block<3, 1>(0, 3) - 2 * b.block<3, 1>(0, 3) + a.block<3, 1>(0, 3)) /
        (dt * dt);

    auto log = [](const Eigen::Matrix3d& rotation) {
      const Eigen::AngleAxisd aa(rotation);
      return Eigen::Vector3d(aa.angle() * aa.axis());
    };

    ImuSample out;
    out.timestamp_ns = poses_[1].first;
    // Habitat world is Y-up. The IMU is at the left camera, OpenCV axes.
    out.accel = R.transpose() * (acceleration - Eigen::Vector3d(0, -9.81, 0));
    out.gyro = (log(R.transpose() * c.block<3, 3>(0, 0)) -
                log(R.transpose() * a.block<3, 3>(0, 0))) /
               (2 * dt);
    poses_.pop_front();
    return out;
  }

 private:
  int64_t step_ns_;
  std::deque<std::pair<int64_t, Eigen::Matrix4d>> poses_;
};

inline Eigen::Matrix4d habitatToZUp() {
  Eigen::Matrix4d result = Eigen::Matrix4d::Identity();
  result.block<3, 3>(0, 0) << 1, 0, 0, 0, 0, -1, 0, 1, 0;
  return result;
}

// Translate the initial camera to the origin and align its heading with +X.
// Only change world yaw: preserve gravity alignment and camera pitch/roll.
inline Eigen::Matrix4d alignWorld(const Eigen::Matrix4d& first_camera) {
  const Eigen::Vector3d forward = first_camera.block<3, 1>(0, 2);
  const double yaw = std::hypot(forward.x(), forward.y()) > 1e-8
                         ? std::atan2(forward.y(), forward.x())
                         : 0;
  Eigen::Matrix4d out = Eigen::Matrix4d::Identity();
  out.block<3, 3>(0, 0) =
      Eigen::AngleAxisd(-yaw, Eigen::Vector3d::UnitZ()).matrix();
  out.block<3, 1>(0, 3) =
      -out.block<3, 3>(0, 0) * first_camera.block<3, 1>(0, 3);
  return out;
}

}  // namespace slam_mesh
