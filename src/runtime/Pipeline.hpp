#pragma once
#include <atomic>
#include <functional>
#include <memory>
#include <thread>

#include "Config.hpp"
#include "Depth.hpp"
#include "Queue.hpp"
#include "viewer/RenderData.hpp"
namespace stella_vslam {
class system;
namespace data {
class keyframe;
}
}  // namespace stella_vslam
namespace slam_mesh {
struct StereoFrame {
  cv::Mat left, right, metric_depth;
  double timestamp = 0;
  Eigen::Matrix4d ground_truth = Eigen::Matrix4d::Identity();
};
struct TrackedFrame {
  StereoFrame frame;
  size_t map_epoch = 0;
  Eigen::Matrix4d pose = Eigen::Matrix4d::Identity();
  std::shared_ptr<stella_vslam::data::keyframe> anchor;
  Eigen::Matrix4d anchor_to_camera = Eigen::Matrix4d::Identity();
};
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

 private:
  void track();
  void depth();
  void map();
  void fail(const std::exception& error);
  void trackingUnavailable(TrackingStatus status);
  PipelineConfig config_;
  std::unique_ptr<stella_vslam::system> slam_;
  std::unique_ptr<NeuralDepth> neural_;
  Queue<StereoFrame> input_{2};
  Queue<TrackedFrame> tracked_{1, true};
  Queue<DepthFrame> depths_{1, true};
  std::thread tracking_thread_, depth_thread_, mapping_thread_;
  mutable std::mutex mutex_;
  std::string error_;
  std::unique_ptr<RenderData> render_;
  RenderData current_render_;
  std::atomic_size_t integrated_{0}, rejected_{0};
  std::atomic_size_t tracked_count_{0}, lost_count_{0}, reset_count_{0};
  size_t display_epoch_ = 0;
  bool finished_ = false;
};
}  // namespace slam_mesh
