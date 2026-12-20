#pragma once

#include <tbb/global_control.h>

#include <atomic>
#include <memory>
#include <thread>

#include "Config.hpp"
#include "Depth.hpp"
#include "Queue.hpp"
#include "Sensors.hpp"
#include "viewer/RenderData.hpp"

namespace slam_mesh {

class BasaltTracker;

struct DepthFrame {
  TrackedFrame tracked;
  cv::Mat depth;
};

class Pipeline {
 public:
  explicit Pipeline(PipelineConfig config);
  ~Pipeline();

  bool submit(StereoFrame frame);
  std::unique_ptr<RenderData> latestRender();
  void finish();
  std::string error() const;

  size_t integratedFrames() const { return integrated_; }
  size_t trackedFrames() const { return tracked_count_; }
  size_t lostFrames() const { return lost_count_; }
  size_t mapResets() const { return reset_count_; }
  size_t motionSkippedFrames() const { return motion_skipped_; }

 private:
  void track();
  void depth();
  void map();
  void fail(const std::exception& error);
  void trackingUnavailable(TrackingStatus status);
  void publishTracked(TrackedFrame frame, TrackingStatus status);

  PipelineConfig config_;
  tbb::global_control worker_limit_;
  std::unique_ptr<NeuralDepth> neural_;

  Queue<StereoFrame> input_{8};
  Queue<TrackedFrame> tracked_{1, true};
  Queue<DepthFrame> depths_{1, true};

  std::thread tracking_thread_, depth_thread_, mapping_thread_;

  mutable std::mutex mutex_;
  std::string error_;
  std::unique_ptr<RenderData> render_;
  RenderData current_render_;

  std::atomic_size_t integrated_{0}, rejected_{0}, motion_skipped_{0};
  std::atomic_size_t tracked_count_{0}, lost_count_{0}, reset_count_{0};
  std::atomic_size_t active_epoch_{0};
  bool finished_ = false;
};

}  // namespace slam_mesh
