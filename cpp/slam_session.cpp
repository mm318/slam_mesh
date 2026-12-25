#include "slam_session.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace slam_bridge {

SlamSession::SlamSession(const slam_mesh::PipelineConfig& config)
    : worker_limit_(tbb::global_control::max_allowed_parallelism,
                    size_t(std::max(1, config.worker_threads))),
      imu_(std::llround(1e9 / config.imu_rate)) {
  tracker_ = std::make_unique<slam_mesh::BasaltTracker>(
      config,
      [this](slam_mesh::VioOutput result) {
        PoseEstimate estimate;
        estimate.timestamp_ns = result.frame.timestamp_ns;
        estimate.pose = result.pose;
        estimate.healthy = result.healthy;
        estimate.stereo_tracks = result.stereo_tracks;
        estimate.speed = result.velocity.norm();
        std::lock_guard lock(mutex_);
        latest_ = estimate;
        ready_.notify_all();
      },
      [this](const std::string& message) {
        std::lock_guard lock(mutex_);
        if (error_.empty()) error_ = message;
        ready_.notify_all();
      });
}

SlamSession::~SlamSession() { finish(); }

void SlamSession::addPose(int64_t timestamp_ns,
                          const Eigen::Matrix4d& pose_y_up) {
  if (auto sample = imu_.sample(timestamp_ns, pose_y_up))
    samples_.push_back(*sample);
  submitReady();
}

void SlamSession::addStereo(int64_t timestamp_ns, cv::Mat left_bgr,
                            cv::Mat right_bgr) {
  slam_mesh::StereoFrame frame;
  frame.timestamp_ns = timestamp_ns;
  frame.left = std::move(left_bgr);
  frame.right = std::move(right_bgr);
  frames_.push_back(std::move(frame));
  submitReady();
}

void SlamSession::submitReady() {
  while (!frames_.empty() && !samples_.empty() &&
         samples_.back().timestamp_ns > frames_.front().timestamp_ns) {
    auto frame = std::move(frames_.front());
    frames_.pop_front();
    // The first images can precede the first IMU sample; Basalt needs both.
    if (samples_.front().timestamp_ns > frame.timestamp_ns) continue;

    // Keep samples beyond this frame's one-sample lookahead for the next.
    const auto after = std::find_if(
        samples_.begin(), samples_.end(),
        [&](const auto& s) { return s.timestamp_ns > frame.timestamp_ns; });
    const auto end = std::next(after);
    frame.imu.assign(samples_.begin(), end);
    samples_.erase(samples_.begin(), end);
    throwIfFailed();
    tracker_->submit(std::move(frame));
  }
}

std::optional<PoseEstimate> SlamSession::waitPose(
    int64_t timestamp_ns, std::chrono::milliseconds timeout) {
  std::unique_lock lock(mutex_);
  ready_.wait_for(lock, timeout, [&] {
    return !error_.empty() ||
           (latest_ && latest_->timestamp_ns >= timestamp_ns);
  });
  if (!error_.empty()) throw std::runtime_error("Basalt: " + error_);
  return latest_;
}

void SlamSession::throwIfFailed() const {
  std::lock_guard lock(mutex_);
  if (!error_.empty()) throw std::runtime_error("Basalt: " + error_);
}

void SlamSession::finish() {
  if (tracker_) tracker_->finish();
}

}  // namespace slam_bridge
