#include "Pipeline.hpp"
#include "StartupProgress.hpp"

#include <glog/logging.h>
#include <stella_vslam/config.h>
#include <stella_vslam/data/keyframe.h>
#include <stella_vslam/publish/frame_publisher.h>
#include <stella_vslam/publish/map_publisher.h>
#include <stella_vslam/system.h>
#include <vdbfusion/VDBVolume.h>
#include <yaml-cpp/yaml.h>

#include <chrono>
#include <deque>
#include <fstream>
namespace slam_mesh {
namespace {
YAML::Node stellaConfig(const Camera& c) {
  YAML::Node n;
  auto camera = n["Camera"];
  camera["name"] = "Habitat stereo";
  camera["setup"] = "stereo";
  camera["model"] = "perspective";
  camera["color_order"] = "BGR";
  camera["cols"] = c.width;
  camera["rows"] = c.height;
  camera["fps"] = c.rate;
  camera["fx"] = c.fx;
  camera["fy"] = c.fy;
  camera["cx"] = c.cx;
  camera["cy"] = c.cy;
  for (const char* k : {"k1", "k2", "k3", "p1", "p2"}) camera[k] = 0.0;
  camera["focal_x_baseline"] = c.fx * c.baseline;
  n["Feature"]["ini_fast_threshold"] = 12;
  n["Feature"]["min_fast_threshold"] = 5;
  n["Preprocessing"]["min_size"] = 400;
  n["Tracking"]["backend"] = "g2o";
  n["Mapping"]["backend"] = "g2o";
  return n;
}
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
Pipeline::Pipeline(PipelineConfig config) : config_(std::move(config)) {
  config_.camera.validate();
  if (config_.depth_source == "neural")
    neural_ = std::make_unique<NeuralDepth>(config_);
  else if (config_.depth_source != "simulator")
    throw std::runtime_error("depth_source must be neural or simulator");
  if (config_.pose_source == "stella") {
    StartupProgress progress("Loading Stella stereo tracker and vocabulary");
    if (!std::filesystem::is_regular_file(config_.vocabulary))
      throw std::runtime_error("FBoW vocabulary missing: " +
                               config_.vocabulary);
    auto cfg =
        std::make_shared<stella_vslam::config>(stellaConfig(config_.camera));
    slam_ = std::make_unique<stella_vslam::system>(cfg, config_.vocabulary);
    slam_->startup();
  } else if (config_.pose_source != "ground_truth")
    throw std::runtime_error("pose_source must be stella or ground_truth");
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
  // Live display must keep advancing even when tracking is lost or overloaded.
  {
    std::lock_guard lock(mutex_);
    current_render_.camera_image_ = frame.left;
    current_render_.camera_image_right_ = frame.right;
    render_ = std::make_unique<RenderData>(current_render_);
  }
  if (!input_.push(std::move(frame))) {
    ++rejected_;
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
  if (slam_) slam_->shutdown();
  finished_ = true;
  LOG(INFO) << "Integrated frames=" << integrated_
            << ", rejected tracking submissions=" << rejected_
            << ", tracked frames=" << tracked_count_
            << ", lost frames=" << lost_count_
            << ", map resets=" << reset_count_;
}
void Pipeline::track() {
  std::shared_ptr<stella_vslam::data::keyframe> previous_root;
  size_t epoch = 0;
  while (auto frame = input_.pop()) {
    TrackedFrame t;
    t.frame = std::move(*frame);
    if (slam_) {
      // Pinned Stella returns T_wc directly. Never invert this result.
      auto pose = slam_->feed_stereo_frame(t.frame.left, t.frame.right,
                                           t.frame.timestamp);
      const auto state = slam_->get_frame_publisher()->get_tracking_state();
      if (!pose || state != "Tracking") {
        trackingUnavailable(state == "Initializing" ? TrackingStatus::Initializing
                                                    : TrackingStatus::Lost);
        continue;
      }
      t.pose = *pose;
      std::vector<std::shared_ptr<stella_vslam::data::keyframe>> keys;
      slam_->get_map_publisher()->get_keyframes(keys);
      std::shared_ptr<stella_vslam::data::keyframe> root;
      for (auto& key : keys)
        if (!root || key->id_ < root->id_) root = key;
      if (root && previous_root && root != previous_root) {
        ++epoch;
        ++reset_count_;
        LOG(WARNING)
            << "Stella reset its coordinate frame; starting a fresh TSDF";
      }
      previous_root = root;
      t.map_epoch = epoch;
      for (auto& key : keys)
        if (!key->will_be_erased() && key->timestamp_ <= t.frame.timestamp &&
            (!t.anchor || key->timestamp_ > t.anchor->timestamp_))
          t.anchor = key;
      if (!t.anchor) {
        trackingUnavailable(TrackingStatus::Initializing);
        continue;
      }
      // Keep replay anchors in the graph so subsequent loop corrections remain
      // available.
      t.anchor->set_not_to_be_erased();
      t.anchor_to_camera = t.anchor->get_pose_cw() * t.pose;
    } else
      t.pose = t.frame.ground_truth;
    if (!t.pose.allFinite()) {
      trackingUnavailable(TrackingStatus::Lost);
      continue;
    }
    ++tracked_count_;
    const auto status =
        slam_ ? TrackingStatus::Tracking : TrackingStatus::GroundTruth;
    bool status_changed = false;
    {
      std::lock_guard lock(mutex_);
      status_changed = current_render_.tracking_status_ != status;
      if (display_epoch_ != t.map_epoch) {
        const auto left = current_render_.camera_image_;
        const auto right = current_render_.camera_image_right_;
        current_render_ = RenderData{};
        current_render_.camera_image_ = left;
        current_render_.camera_image_right_ = right;
        display_epoch_ = t.map_epoch;
      }
      current_render_.tracking_status_ = status;
      current_render_.camera_pose_valid_ = true;
      current_render_.camera_pose_ = toCvPose(cameraToDisplay(t.pose));
      Eigen::Matrix4d right = t.pose;
      right.block<3, 1>(0, 3) += t.pose.block<3, 3>(0, 0) *
                                 Eigen::Vector3d(config_.camera.baseline, 0, 0);
      current_render_.camera_pose_right_ = toCvPose(cameraToDisplay(right));
      current_render_.trajectory_poses_.push_back(current_render_.camera_pose_);
      if (current_render_.trajectory_poses_.size() > 10000)
        current_render_.trajectory_poses_.erase(
            current_render_.trajectory_poses_.begin(),
            current_render_.trajectory_poses_.begin() + 1000);
      render_ = std::make_unique<RenderData>(current_render_);
    }
    if (status_changed)
      std::osyncstream(std::cout)
          << "[tracking] "
          << (slam_ ? "Stereo tracking active" : "Ground-truth pose active")
          << "; fusion enabled." << std::endl;
    tracked_.push(std::move(t));
  }
}
void Pipeline::trackingUnavailable(TrackingStatus status) {
  ++lost_count_;
  bool changed;
  {
    std::lock_guard lock(mutex_);
    changed = current_render_.tracking_status_ != status;
    current_render_.tracking_status_ = status;
    current_render_.camera_pose_valid_ = false;
    render_ = std::make_unique<RenderData>(current_render_);
  }
  if (changed) {
    std::osyncstream(std::cout)
        << "[tracking] "
        << (status == TrackingStatus::Lost
                ? "Tracking lost; fusion paused. Return to a previously tracked view to relocalize."
                : "Initializing tracking; fusion paused.")
        << std::endl;
  }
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
      d.depth =
          neural_ ? neural_->estimate(d.tracked.frame.left, d.tracked.frame.right)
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
  // Compressed depth journal keeps full-scene replay possible without retaining
  // dense images in RAM.
  const auto run = std::to_string(
      std::chrono::steady_clock::now().time_since_epoch().count());
  auto journal = std::filesystem::path(config_.cache_dir) / "replay" / run;
  std::filesystem::create_directories(journal);
  struct Record {
    std::string path;
    Eigen::Matrix4d pose, relative;
    std::shared_ptr<stella_vslam::data::keyframe> anchor;
  };
  std::vector<Record> records;
  size_t mapping_epoch = 0;
  auto integrate = [&](const cv::Mat& depth, const Eigen::Matrix4d& pose) {
    auto points = unproject(depth, config_.camera, config_.pixel_stride);
    const Eigen::Matrix4d world = cameraToDisplay(pose);
    for (auto& p : points)
      p = world.block<3, 3>(0, 0) * p + world.block<3, 1>(0, 3);
    volume->Integrate(points, Eigen::Vector3d(world.block<3, 1>(0, 3)),
                      [](float) { return 1.0f; });
  };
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
          << "[startup] First mesh ready: " << vertices.size() << " vertices and "
          << triangles.size() << " triangles." << std::endl;
      announced_mesh = true;
    }
    {
      std::lock_guard lock(mutex_);
      if (display_epoch_ == mapping_epoch) {
        current_render_.mesh_vertices_ = mesh.mesh_vertices_;
        current_render_.mesh_polygons_ = mesh.mesh_polygons_;
        render_ = std::make_unique<RenderData>(current_render_);
      }
    }
    return mesh;
  };
  while (auto d = depths_.pop()) {
    auto points = unproject(d->depth, config_.camera, config_.pixel_stride);
    if (points.empty()) continue;
    if (mapping_epoch != d->tracked.map_epoch) {
      volume = create();
      records.clear();
      mapping_epoch = d->tracked.map_epoch;
      // Keep earlier epochs' journals for diagnostics, with independent
      // origins.
      journal = std::filesystem::path(config_.cache_dir) / "replay" /
                (run + "-epoch-" + std::to_string(mapping_epoch));
      std::filesystem::create_directories(journal);
    }
    Record r;
    r.anchor = d->tracked.anchor;
    r.relative = d->tracked.anchor_to_camera;
    r.pose = r.anchor ? Eigen::Matrix4d(r.anchor->get_pose_wc() * r.relative)
                      : d->tracked.pose;
    r.path = (journal / (std::to_string(records.size()) + ".yml.gz")).string();
    {
      cv::FileStorage f(r.path, cv::FileStorage::WRITE);
      if (!f.isOpened()) throw std::runtime_error("Cannot open replay journal");
      f << "depth" << d->depth;
    }
    records.push_back(std::move(r));
    bool rebuild = false;
    // Check translation AND rotation; replay every retained frame, never
    // truncate the map to a ring buffer.
    for (auto& record : records)
      if (record.anchor) {
        Eigen::Matrix4d corrected =
            record.anchor->get_pose_wc() * record.relative;
        const auto delta = record.pose.inverse() * corrected;
        if (delta.block<3, 1>(0, 3).norm() > config_.voxel_size ||
            Eigen::AngleAxisd(delta.block<3, 3>(0, 0)).angle() > 0.01)
          rebuild = true;
      }
    if (rebuild) {
      volume = create();
      for (auto& record : records) {
        if (record.anchor)
          record.pose = record.anchor->get_pose_wc() * record.relative;
        cv::FileStorage f(record.path, cv::FileStorage::READ);
        cv::Mat depth;
        f["depth"] >> depth;
        integrate(depth, record.pose);
      }
      LOG(INFO) << "Rebuilt TSDF from " << records.size()
                << " corrected observations";
    } else
      integrate(d->depth, records.back().pose);
    ++integrated_;
    if (integrated_ % config_.mesh_every == 0) extract();
  }
  if (integrated_ > 0)
    savePly(config_.output_mesh, extract());
  else
    std::osyncstream(std::cout)
        << "[mesh] No mesh saved: no depth frames were integrated." << std::endl;
}
}  // namespace slam_mesh
