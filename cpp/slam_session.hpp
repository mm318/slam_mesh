#pragma once

#include <tbb/global_control.h>

#include <Eigen/Core>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include "BasaltTracker.hpp"
#include "Config.hpp"
#include "Sensors.hpp"

namespace slam_bridge {

struct PoseEstimate {
  int64_t timestamp_ns = 0;
  Eigen::Matrix4d pose = Eigen::Matrix4d::Identity();  // T_w_c0, Z-up world.
  bool healthy = false;
  size_t stereo_tracks = 0;
  double speed = 0;
};

// Feeds Basalt from a simulator: synthesizes IMU from camera poses, attaches
// it to stereo frames with the required lookahead, and queues pose estimates.
// Simulator poses drive the IMU only; they never initialize or correct VIO.
class SlamSession {
 public:
  explicit SlamSession(const slam_mesh::PipelineConfig& config);
  ~SlamSession();

  // Call every IMU period with the left camera pose (Y-up world, OpenCV axes).
  void addPose(int64_t timestamp_ns, const Eigen::Matrix4d& pose_y_up);

  // Queue a stereo frame; it is submitted once IMU data extends beyond it.
  void addStereo(int64_t timestamp_ns, cv::Mat left_bgr, cv::Mat right_bgr);

  // Newest estimate at or after `timestamp_ns`, or the newest of any age once
  // `timeout` expires. Basalt may legitimately skip frames.
  std::optional<PoseEstimate> waitPose(int64_t timestamp_ns,
                                       std::chrono::milliseconds timeout);

  void finish();

 private:
  void submitReady();
  void throwIfFailed() const;

  tbb::global_control worker_limit_;
  slam_mesh::SyntheticImu imu_;
  std::vector<slam_mesh::ImuSample> samples_;
  std::deque<slam_mesh::StereoFrame> frames_;

  mutable std::mutex mutex_;
  std::condition_variable ready_;
  std::optional<PoseEstimate> latest_;
  std::string error_;

  // Last member: destroyed first, while its callback targets are still alive.
  std::unique_ptr<slam_mesh::BasaltTracker> tracker_;
};

}  // namespace slam_bridge
