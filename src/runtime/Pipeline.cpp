#include "Pipeline.hpp"

#include <glog/logging.h>
#include <vdbfusion/VDBVolume.h>

#include <cmath>
#include <fstream>

#include "BasaltTracker.hpp"
#include "StartupProgress.hpp"

namespace slam_mesh {
namespace {

void savePly(const std::string& path, const RenderData& mesh) {
  if (path.empty()) return;

  std::osyncstream(std::cout)
      << "[mesh] Saving reconstruction to " << path << std::endl;

  const auto parent = std::filesystem::path(path).parent_path();
  if (!parent.empty()) std::filesystem::create_directories(parent);
  std::ofstream out(path);
  if (!out) throw std::runtime_error("Cannot write mesh: " + path);

  out << "ply\nformat ascii 1.0\nelement vertex " << mesh.mesh_vertices_.rows
      << "\nproperty float x\nproperty float y\nproperty float z\nelement face "
      << mesh.mesh_polygons_.rows / 4
      << "\nproperty list uchar int vertex_indices\nend_header\n";

  for (int i = 0; i < mesh.mesh_vertices_.rows; ++i) {
    auto p = mesh.mesh_vertices_.at<cv::Point3f>(i);
    out << p.x << ' ' << p.y << ' ' << p.z << '\n';
  }

  for (int i = 0; i < mesh.mesh_polygons_.rows; i += 4)
    out << "3 " << mesh.mesh_polygons_.at<int>(i + 1) << ' '
        << mesh.mesh_polygons_.at<int>(i + 2) << ' '
        << mesh.mesh_polygons_.at<int>(i + 3) << '\n';

  out.close();
  if (!out) throw std::runtime_error("Mesh write failed: " + path);
  std::osyncstream(std::cout)
      << "[mesh] Saved " << mesh.mesh_vertices_.rows << " vertices and "
      << mesh.mesh_polygons_.rows / 4 << " triangles to " << path << std::endl;
}

}  // namespace

Pipeline::Pipeline(PipelineConfig config)
    : config_(std::move(config)),
      worker_limit_(tbb::global_control::max_allowed_parallelism,
                    std::max(1, config_.worker_threads)) {
  config_.validate();
  if (config_.pose_source != "basalt" && config_.pose_source != "ground_truth")
    throw std::runtime_error("pose_source must be basalt or ground_truth");

  if (config_.depth_source == "neural")
    neural_ = std::make_unique<NeuralDepth>(config_);
  else if (config_.depth_source != "simulator")
    throw std::runtime_error("depth_source must be neural or simulator");

  try {
    mapping_thread_ = std::thread([this] {
      try {
        map();
      } catch (const std::exception& e) {
        fail(e);
      }
    });

    depth_thread_ = std::thread([this] {
      try {
        depth();
      } catch (const std::exception& e) {
        fail(e);
      }
      depths_.close();
    });

    tracking_thread_ = std::thread([this] {
      try {
        track();
      } catch (const std::exception& e) {
        fail(e);
      }
      tracked_.close();
    });
  } catch (...) {
    input_.close();
    tracked_.close();
    depths_.close();
    finish();
    throw;
  }
}

Pipeline::~Pipeline() {
  try {
    finish();
  } catch (const std::exception& e) {
    LOG(ERROR) << e.what();
  }
}

bool Pipeline::submit(StereoFrame frame) {
  {
    std::lock_guard lock(mutex_);
    current_render_.camera_image_ = frame.left;
    current_render_.camera_image_right_ = frame.right;
    render_ = std::make_unique<RenderData>(current_render_);
  }

  if (!input_.push(std::move(frame))) {
    ++rejected_;
    fail(std::runtime_error(
        "Sensor queue overflow/closed; refusing to drop stereo or IMU data"));
    return false;
  }
  return true;
}

void Pipeline::fail(const std::exception& e) {
  {
    std::lock_guard lock(mutex_);
    if (error_.empty()) error_ = e.what();
  }

  input_.close();
  tracked_.close();
  depths_.close();
}

std::string Pipeline::error() const {
  std::lock_guard lock(mutex_);
  return error_;
}

std::unique_ptr<RenderData> Pipeline::latestRender() {
  std::lock_guard lock(mutex_);
  return std::move(render_);
}

void Pipeline::finish() {
  if (finished_) return;

  input_.close();
  if (tracking_thread_.joinable()) tracking_thread_.join();
  tracked_.close();
  if (depth_thread_.joinable()) depth_thread_.join();
  depths_.close();
  if (mapping_thread_.joinable()) mapping_thread_.join();
  finished_ = true;

  LOG(INFO) << "Integrated frames=" << integrated_
            << ", rejected sensor submissions=" << rejected_
            << ", tracked frames=" << tracked_count_
            << ", lost frames=" << lost_count_
            << ", map resets=" << reset_count_
            << ", motion-gated frames=" << motion_skipped_;
}

void Pipeline::track() {
  size_t epoch = 0;
  int64_t last_diagnostic_ns = -1;

  auto createTracker = [&] {
    return std::make_unique<BasaltTracker>(
        config_,
        [this, epoch, &last_diagnostic_ns](VioOutput result) {
          if (result.frame.timestamp_ns - last_diagnostic_ns >= 1000000000LL ||
              last_diagnostic_ns < 0) {
            std::osyncstream(std::cout)
                << "[vio] t=" << result.frame.timestamp_ns
                << " tracks=" << result.stereo_tracks
                << " speed=" << result.velocity.norm()
                << " m/s accel_bias=" << result.accel_bias.norm()
                << " gyro_bias=" << result.gyro_bias.norm() << std::endl;
            last_diagnostic_ns = result.frame.timestamp_ns;
          }

          if (VLOG_IS_ON(1) && epoch == 0 &&
              result.frame.ground_truth.allFinite()) {
            const Eigen::Matrix4d error =
                result.frame.ground_truth.inverse() * result.pose;
            VLOG(1) << "VIO reference t_ns=" << result.frame.timestamp_ns
                    << " epoch=" << epoch
                    << " position_error_m=" << error.block<3, 1>(0, 3).norm()
                    << " angle_error_rad="
                    << Eigen::AngleAxisd(error.block<3, 3>(0, 0)).angle();
          }

          if (!result.healthy) {
            trackingUnavailable(tracked_count_ ? TrackingStatus::Lost
                                               : TrackingStatus::Initializing);
            return;
          }

          TrackedFrame tracked;
          tracked.frame = std::move(result.frame);
          tracked.map_epoch = epoch;
          tracked.pose = result.pose;
          publishTracked(std::move(tracked), TrackingStatus::Tracking);
        },
        [this](const std::string& message) {
          fail(std::runtime_error(message));
        });
  };

  std::unique_ptr<BasaltTracker> tracker;
  if (config_.pose_source == "basalt") {
    StartupProgress progress("Initializing Basalt stereo-inertial tracker");
    tracker = createTracker();
  }

  int64_t last_timestamp_ns = -1;
  while (auto frame = input_.pop()) {
    if (frame->timestamp_ns <= last_timestamp_ns)
      throw std::runtime_error("Camera timestamps must be strictly increasing");
    last_timestamp_ns = frame->timestamp_ns;

    if (frame->reset) {
      if (tracker) tracker->finish();
      active_epoch_ = ++epoch;
      ++reset_count_;
      {
        std::lock_guard lock(mutex_);
        const auto left = current_render_.camera_image_;
        const auto right = current_render_.camera_image_right_;
        current_render_ = RenderData{};
        current_render_.camera_image_ = left;
        current_render_.camera_image_right_ = right;
        render_ = std::make_unique<RenderData>(current_render_);
      }
      std::osyncstream(std::cout)
          << "[tracking] Sensor reset; starting a fresh reconstruction."
          << std::endl;
      if (tracker) tracker = createTracker();
    }

    if (tracker) {
      tracker->submit(std::move(*frame));
    } else {
      TrackedFrame tracked;
      tracked.pose = frame->ground_truth;
      tracked.map_epoch = epoch;
      tracked.frame = std::move(*frame);
      if (!tracked.pose.allFinite())
        throw std::runtime_error("Ground-truth pose is not finite");
      publishTracked(std::move(tracked), TrackingStatus::GroundTruth);
    }
  }

  if (tracker) tracker->finish();
}

void Pipeline::publishTracked(TrackedFrame frame, TrackingStatus status) {
  ++tracked_count_;
  bool changed;

  {
    std::lock_guard lock(mutex_);
    changed = current_render_.tracking_status_ != status;
    current_render_.tracking_status_ = status;
    current_render_.camera_pose_valid_ = true;
    current_render_.camera_pose_ = toCvPose(frame.pose);
    Eigen::Matrix4d right = frame.pose;
    right.block<3, 1>(0, 3) += frame.pose.block<3, 3>(0, 0) *
                               Eigen::Vector3d(config_.camera.baseline, 0, 0);
    current_render_.camera_pose_right_ = toCvPose(right);
    current_render_.trajectory_poses_.push_back(current_render_.camera_pose_);
    if (current_render_.trajectory_poses_.size() > 10000)
      current_render_.trajectory_poses_.erase(
          current_render_.trajectory_poses_.begin(),
          current_render_.trajectory_poses_.begin() + 1000);
    render_ = std::make_unique<RenderData>(current_render_);
  }

  if (changed)
    std::osyncstream(std::cout)
        << "[tracking] "
        << (status == TrackingStatus::Tracking ? "Basalt VIO active"
                                               : "Ground-truth pose active")
        << "; fusion enabled." << std::endl;

  tracked_.push(std::move(frame));
}

void Pipeline::trackingUnavailable(TrackingStatus status) {
  if (status == TrackingStatus::Lost) ++lost_count_;
  bool changed;

  {
    std::lock_guard lock(mutex_);
    changed = current_render_.tracking_status_ != status;
    current_render_.tracking_status_ = status;
    current_render_.camera_pose_valid_ = false;
    render_ = std::make_unique<RenderData>(current_render_);
  }

  if (changed)
    std::osyncstream(std::cout)
        << "[tracking] "
        << (status == TrackingStatus::Lost
                ? "VIO observations unreliable; fusion paused. Slow down and "
                  "restore a textured view."
                : "Initializing VIO; fusion paused.")
        << std::endl;
}

void Pipeline::depth() {
  bool first_frame = true;

  while (auto t = tracked_.pop()) {
    DepthFrame d;
    d.tracked = std::move(*t);

    if (neural_ && first_frame) {
      StartupProgress progress("Computing first stereo depth frame");
      d.depth = neural_->estimate(d.tracked.frame.left, d.tracked.frame.right);
    } else
      d.depth = neural_ ? neural_->estimate(d.tracked.frame.left,
                                            d.tracked.frame.right)
                        : d.tracked.frame.metric_depth;

    first_frame = false;
    if (d.depth.empty())
      throw std::runtime_error(
          "Simulator depth was requested but not captured");
    depths_.push(std::move(d));
  }
}

void Pipeline::map() {
  auto create = [&] {
    return std::make_unique<vdbfusion::VDBVolume>(
        config_.voxel_size, config_.sdf_trunc, config_.space_carving);
  };

  auto volume = create();
  size_t mapping_epoch = 0, epoch_integrated = 0;
  std::optional<Eigen::Matrix4d> last_integrated_pose;
  bool announced_mesh = false;

  auto extract = [&] {
    auto [vertices, triangles] =
        volume->ExtractTriangleMesh(false, config_.min_weight);

    RenderData mesh;
    mesh.mesh_vertices_ =
        cv::Mat(static_cast<int>(vertices.size()), 1, CV_32FC3);
    mesh.mesh_polygons_ =
        cv::Mat(static_cast<int>(triangles.size() * 4), 1, CV_32S);

    for (size_t i = 0; i < vertices.size(); ++i)
      mesh.mesh_vertices_.at<cv::Point3f>(i) =
          cv::Point3f(vertices[i].x(), vertices[i].y(), vertices[i].z());
    for (size_t i = 0; i < triangles.size(); ++i) {
      mesh.mesh_polygons_.at<int>(4 * i) = 3;
      for (int j = 0; j < 3; ++j)
        mesh.mesh_polygons_.at<int>(4 * i + j + 1) = triangles[i][j];
    }

    if (!announced_mesh && !triangles.empty()) {
      std::osyncstream(std::cout)
          << "[startup] First mesh ready: " << vertices.size()
          << " vertices and " << triangles.size() << " triangles." << std::endl;
      announced_mesh = true;
    }

    {
      std::lock_guard lock(mutex_);
      if (active_epoch_ == mapping_epoch) {
        current_render_.mesh_vertices_ = mesh.mesh_vertices_;
        current_render_.mesh_polygons_ = mesh.mesh_polygons_;
        render_ = std::make_unique<RenderData>(current_render_);
      }
    }
    return mesh;
  };

  while (auto d = depths_.pop()) {
    if (d->tracked.map_epoch != active_epoch_) continue;
    if (mapping_epoch != d->tracked.map_epoch) {
      volume = create();
      mapping_epoch = d->tracked.map_epoch;
      epoch_integrated = 0;
      last_integrated_pose.reset();
      announced_mesh = false;
    }

    const auto& pose = d->tracked.pose;
    const size_t bootstrap = std::max(config_.motion_bootstrap_frames,
                                      int(std::ceil(config_.min_weight)) + 1);
    if (last_integrated_pose && epoch_integrated >= bootstrap) {
      const Eigen::Matrix4d delta = last_integrated_pose->inverse() * pose;
      if (delta.block<3, 1>(0, 3).norm() < config_.min_translation &&
          Eigen::AngleAxisd(delta.block<3, 3>(0, 0)).angle() <
              config_.min_rotation_deg * 3.14159265358979323846 / 180) {
        ++motion_skipped_;
        continue;
      }
    }

    auto points = unproject(d->depth, config_.camera, config_.pixel_stride);
    if (points.empty()) continue;
    for (auto& point : points)
      point = pose.block<3, 3>(0, 0) * point + pose.block<3, 1>(0, 3);

    volume->Integrate(points, Eigen::Vector3d(pose.block<3, 1>(0, 3)),
                      [](float) { return 1.0f; });
    last_integrated_pose = pose;
    ++integrated_;
    ++epoch_integrated;
    if (epoch_integrated % config_.mesh_every == 0) extract();
  }

  if (epoch_integrated && mapping_epoch == active_epoch_)
    savePly(config_.output_mesh, extract());
  else
    std::osyncstream(std::cout)
        << "[mesh] No mesh saved: no depth was integrated in the active map."
        << std::endl;
}

}  // namespace slam_mesh
