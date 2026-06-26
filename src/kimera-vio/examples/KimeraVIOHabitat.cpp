/* ----------------------------------------------------------------------------
 * Copyright 2017, Massachusetts Institute of Technology,
 * Cambridge, MA 02139
 * All Rights Reserved
 * Authors: Luca Carlone, et al. (see THANKS for the full author list)
 * See LICENSE for the license information
 * -------------------------------------------------------------------------- */

/**
 * @file   KimeraVIOHabitat.cpp
 * @brief  Habitat-Sim stereo viewer driving Kimera-VIO and MinimalRvizDisplay.
 */

#include <gflags/gflags.h>
#include <glog/logging.h>

#include <Corrade/Containers/Array.h>
#include <Magnum/GL/DefaultFramebuffer.h>
#include <Magnum/GL/Renderer.h>
#include <Magnum/Image.h>
#include <Magnum/ImageView.h>
#include <Magnum/Math/Quaternion.h>
#include <Magnum/PixelFormat.h>
#include <Magnum/Platform/GlfwApplication.h>
#include <Magnum/Timeline.h>

#include <Eigen/Geometry>

#include <limits.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include <opencv2/imgproc.hpp>

#include <voxblox/core/tsdf_map.h>
#include <voxblox/integrator/tsdf_integrator.h>
#include <voxblox/io/mesh_ply.h>
#include <voxblox/mesh/mesh_integrator.h>

#include "esp/core/Esp.h"
#include "esp/core/Logging.h"
#include "esp/gfx/RenderTarget.h"
#include "esp/gfx/LightSetup.h"
#include "esp/metadata/MetadataMediator.h"
#include "esp/metadata/attributes/PbrShaderAttributes.h"
#include "esp/nav/PathFinder.h"
#include "esp/scene/SceneNode.h"
#include "esp/sensor/CameraSensor.h"
#include "esp/sensor/VisualSensor.h"
#include "esp/sim/Simulator.h"
#include "kimera-vio/backend/VioBackend-definitions.h"
#include "kimera-vio/frontend/CameraParams.h"
#include "kimera-vio/frontend/Frame.h"
#include "kimera-vio/frontend/OdometryParams.h"
#include "kimera-vio/frontend/StereoCamera.h"
#include "kimera-vio/frontend/StereoMatcher.h"
#include "kimera-vio/frontend/StereoVisionImuFrontend-definitions.h"
#include "kimera-vio/imu-frontend/ImuFrontend-definitions.h"
#include "kimera-vio/logging/Logger.h"
#include "kimera-vio/pipeline/Pipeline-definitions.h"
#include "kimera-vio/pipeline/StereoImuPipeline.h"
#include "kimera-vio/utils/Statistics.h"
#include "kimera-vio/utils/Timer.h"
#include "kimera-vio/utils/UtilsOpenCV.h"
#include "kimera-vio/utils/YamlParser.h"
#include "kimera-vio/visualizer/Display.h"
#include "kimera-vio/visualizer/MinimalRvizDisplay.h"
#include "kimera-vio/visualizer/MinimalRvizVisualizer3D.h"

DEFINE_string(
    params_folder_path,
    "../../params/habitat-sim",
    "Path to the Kimera parameter folder for the Habitat-driven bridge.");
DECLARE_string(vocabulary_path);

DEFINE_string(
    habitat_shared_params_path,
    "../../params/habitat-sim/SharedParams.yaml",
    "Path to the shared Habitat/Kimera source-of-truth parameters.");
DEFINE_string(
    habitat_scene,
    "",
    "Required scene path. If relative, resolved against habitat_root.");
DEFINE_int32(
    habitat_max_frames,
    -1,
    "Exit automatically after publishing this many stereo frames. Negative keeps running.");
DEFINE_int32(
    habitat_bootstrap_min_corners,
    12,
    "Skip startup stereo frames until left image has at least this many Shi-Tomasi corners. "
    "Set to 0 to disable the bootstrap guard.");

DEFINE_string(dense_tsdf_mesh_output,
              "/tmp/kimera_habitat_dense_tsdf_mesh.ply",
              "Output PLY file for the direct dense TSDF mesh.");
DEFINE_double(dense_tsdf_voxel_size,
              0.05,
              "TSDF voxel size in meters for direct dense reconstruction.");
DEFINE_int32(dense_tsdf_voxels_per_side,
             16,
             "Number of voxels per TSDF block side.");
DEFINE_double(dense_tsdf_truncation_distance,
              -1.0,
              "TSDF truncation distance in meters. If <= 0, use 4 * voxel size.");
DEFINE_string(dense_tsdf_method,
              "fast",
              "TSDF integrator: simple, merged, or fast.");
DEFINE_int32(dense_tsdf_pixel_stride,
             2,
             "Pixel stride used when converting dense stereo depth to TSDF points.");
DEFINE_double(dense_tsdf_max_depth_m,
              10.0,
              "Maximum valid dense stereo depth integrated into TSDF.");
DEFINE_int32(dense_tsdf_threads,
             4,
             "Thread count for direct TSDF integration and meshing.");

namespace Cr = Corrade;
namespace Mn = Magnum;

namespace {

constexpr const char* kLeftCameraUuid = "kimera_left_camera";
constexpr const char* kRightCameraUuid = "kimera_right_camera";
constexpr double kPi = 3.14159265358979323846;

struct SharedParams {
  std::string filepath_;
  std::string habitat_root_;

  double action_rate_hz_ = 60.0;
  double move_speed_mps_ = 4.2;
  double look_speed_deg_per_sec_ = 54.0;

  double camera_rate_hz_ = 20.0;
  double imu_rate_hz_ = 200.0;
  double odom_rate_hz_ = 200.0;

  int image_width_ = 720;
  int image_height_ = 480;
  double fx_ = 415.69219381653056;
  double fy_ = 415.69219381653056;
  double cx_ = 360.0;
  double cy_ = 240.0;
  double hfov_deg_ = 81.78678929826181;
  double near_plane_m_ = 0.1;
  double far_plane_m_ = 1000.0;
  double sensor_height_m_ = 1.5;
  double stereo_baseline_m_ = 0.1;
  bool pbr_map_output_to_srgb_ = true;
  bool pbr_use_direct_tonemap_ = true;
  double pbr_tonemap_exposure_ = 6.0;
  double pbr_gamma_ = 2.2;
  std::optional<Mn::Vector3> initial_body_position_m_;
  std::optional<double> initial_yaw_deg_;
  std::optional<double> initial_pitch_deg_;

  gtsam::Vector3 gravity_world_ = gtsam::Vector3(0.0, 0.0, -9.81);
  gtsam::Pose3 left_camera_body_pose_;
  gtsam::Pose3 right_camera_body_pose_;
  gtsam::Pose3 odom_body_pose_;

  double odom_position_precision_ = 1.0e-3;
  double odom_rotation_precision_ = 1.0e-4;
  double odom_velocity_precision_ = 1.0e-2;

  static SharedParams load(const std::string& filepath) {
    SharedParams params;
    params.filepath_ = filepath;
    VIO::YamlParser yaml(filepath);

    if (yaml.hasParam("habitat_root")) {
      yaml.getYamlParam("habitat_root", &params.habitat_root_);
    }
    params.habitat_root_ = resolvePath(
        std::filesystem::absolute(std::filesystem::path(filepath))
            .parent_path()
            .string(),
        params.habitat_root_);
    yaml.getYamlParam("action_rate_hz", &params.action_rate_hz_);
    yaml.getYamlParam("move_speed_mps", &params.move_speed_mps_);
    yaml.getYamlParam("look_speed_deg_per_sec", &params.look_speed_deg_per_sec_);
    yaml.getYamlParam("camera_rate_hz", &params.camera_rate_hz_);
    yaml.getYamlParam("imu_rate_hz", &params.imu_rate_hz_);
    yaml.getYamlParam("odom_rate_hz", &params.odom_rate_hz_);

    std::vector<int> resolution;
    yaml.getYamlParam("resolution", &resolution);
    CHECK_EQ(resolution.size(), 2u);
    params.image_width_ = resolution.at(0);
    params.image_height_ = resolution.at(1);

    std::vector<double> intrinsics;
    yaml.getYamlParam("intrinsics", &intrinsics);
    CHECK_EQ(intrinsics.size(), 4u);
    params.fx_ = intrinsics.at(0);
    params.fy_ = intrinsics.at(1);
    params.cx_ = intrinsics.at(2);
    params.cy_ = intrinsics.at(3);

    yaml.getYamlParam("hfov_deg", &params.hfov_deg_);
    yaml.getYamlParam("near_plane_m", &params.near_plane_m_);
    yaml.getYamlParam("far_plane_m", &params.far_plane_m_);
    yaml.getYamlParam("sensor_height_m", &params.sensor_height_m_);
    yaml.getYamlParam("stereo_baseline_m", &params.stereo_baseline_m_);
    if (yaml.hasParam("pbr_map_output_to_srgb")) {
      yaml.getYamlParam("pbr_map_output_to_srgb",
                        &params.pbr_map_output_to_srgb_);
    }
    if (yaml.hasParam("pbr_use_direct_tonemap")) {
      yaml.getYamlParam("pbr_use_direct_tonemap",
                        &params.pbr_use_direct_tonemap_);
    }
    if (yaml.hasParam("pbr_tonemap_exposure")) {
      yaml.getYamlParam("pbr_tonemap_exposure",
                        &params.pbr_tonemap_exposure_);
    }
    if (yaml.hasParam("pbr_gamma")) {
      yaml.getYamlParam("pbr_gamma", &params.pbr_gamma_);
    }
    if (yaml.hasParam("initial_body_position_m")) {
      std::vector<double> initial_body_position;
      yaml.getYamlParam("initial_body_position_m", &initial_body_position);
      CHECK_EQ(initial_body_position.size(), 3u);
      params.initial_body_position_m_ = Mn::Vector3{
          static_cast<float>(initial_body_position.at(0)),
          static_cast<float>(initial_body_position.at(1)),
          static_cast<float>(initial_body_position.at(2))};
    }
    if (yaml.hasParam("initial_yaw_deg")) {
      double initial_yaw_deg = 0.0;
      yaml.getYamlParam("initial_yaw_deg", &initial_yaw_deg);
      params.initial_yaw_deg_ = initial_yaw_deg;
    }
    if (yaml.hasParam("initial_pitch_deg")) {
      double initial_pitch_deg = 0.0;
      yaml.getYamlParam("initial_pitch_deg", &initial_pitch_deg);
      params.initial_pitch_deg_ = initial_pitch_deg;
    }

    std::vector<double> gravity;
    yaml.getYamlParam("gravity_mps2", &gravity);
    CHECK_EQ(gravity.size(), 3u);
    params.gravity_world_ =
        gtsam::Vector3(gravity.at(0), gravity.at(1), gravity.at(2));

    params.left_camera_body_pose_ =
        readPoseFromYaml(yaml, "left_camera_T_BS");
    params.right_camera_body_pose_ =
        readPoseFromYaml(yaml, "right_camera_T_BS");
    params.odom_body_pose_ = readPoseFromYaml(yaml, "odom_T_BS");

    yaml.getYamlParam(
        "odomPositionPrecision", &params.odom_position_precision_);
    yaml.getYamlParam(
        "odomRotationPrecision", &params.odom_rotation_precision_);
    yaml.getYamlParam("odomVelPrecision", &params.odom_velocity_precision_);
    return params;
  }

  cv::Size imageSize() const { return cv::Size(image_width_, image_height_); }

  std::string resolveHabitatScenePath() const {
    if (FLAGS_habitat_scene.empty()) {
      LOG(FATAL) << "--habitat_scene is required. Pass an absolute path or "
                 << "a path relative to habitat_root (" << habitat_root_
                 << ").";
    }
    const std::string scene_path =
        resolvePath(habitat_root_, FLAGS_habitat_scene);
    CHECK(std::filesystem::exists(scene_path))
        << "Habitat scene does not exist: " << scene_path;
    return scene_path;
  }

 private:
  static gtsam::Pose3 readPoseFromYaml(const VIO::YamlParser& yaml,
                                       const std::string& node_name) {
    std::vector<double> vector_pose;
    yaml.getNestedYamlParam(node_name, "data", &vector_pose);
    return VIO::UtilsOpenCV::poseVectorToGtsamPose3(vector_pose);
  }

  static std::string resolvePath(const std::string& root,
                                 const std::string& path_value) {
    if (path_value.empty()) {
      return std::filesystem::path(root).lexically_normal().string();
    }
    const std::filesystem::path path(path_value);
    if (path.is_absolute()) {
      return path.string();
    }
    return (std::filesystem::path(root) / path).lexically_normal().string();
  }
};

bool isFiniteVector(const Mn::Vector3& value) {
  return std::isfinite(value.x()) && std::isfinite(value.y()) &&
         std::isfinite(value.z());
}

double yawDegForForward(const Mn::Vector3& forward) {
  const Mn::Vector3 forward_xz = Mn::Vector3{forward.x(), 0.0f, forward.z()};
  if (forward_xz.dot() > 1.0e-6f) {
    return std::atan2(-static_cast<double>(forward_xz.x()),
                      -static_cast<double>(forward_xz.z())) *
           180.0 / kPi;
  }
  return 0.0;
}

struct ColorStereoFrame {
  cv::Mat left_bgr_;
  cv::Mat right_bgr_;
};

struct TimedPoseState {
  double t_sec_ = 0.0;
  gtsam::Pose3 world_pose_;
  gtsam::Velocity3 world_velocity_ = gtsam::Velocity3::Zero();
  gtsam::Vector3 world_acceleration_ = gtsam::Vector3::Zero();
  gtsam::Vector3 body_angular_velocity_ = gtsam::Vector3::Zero();
};

std::string getExecutableDirectory() {
  char executable_path[PATH_MAX];
  const ssize_t length =
      readlink("/proc/self/exe", executable_path, sizeof(executable_path) - 1);
  if (length <= 0) {
    return ".";
  }

  executable_path[length] = '\0';
  const std::string path(executable_path);
  const auto last_separator = path.find_last_of('/');
  if (last_separator == std::string::npos) {
    return ".";
  }
  return path.substr(0, last_separator);
}

std::string getPathRelativeToExecutable(const std::string& relative_path) {
  return getExecutableDirectory() + "/" + relative_path;
}

std::string findExistingPathRelativeToExecutable(
    const std::vector<std::string>& relative_paths) {
  for (const auto& relative_path : relative_paths) {
    const std::filesystem::path candidate =
        std::filesystem::path(getPathRelativeToExecutable(relative_path))
            .lexically_normal();
    if (std::filesystem::exists(candidate)) {
      return candidate.string();
    }
  }
  return std::filesystem::path(
             getPathRelativeToExecutable(relative_paths.front()))
      .lexically_normal()
      .string();
}

void setDefaultAssetPaths() {
  FLAGS_params_folder_path = findExistingPathRelativeToExecutable({
      "../params/habitat-sim",
      "../../params/habitat-sim",
      "../../install/params/habitat-sim"});
  FLAGS_habitat_shared_params_path =
      std::filesystem::path(FLAGS_params_folder_path)
          .append("SharedParams.yaml")
          .string();
  FLAGS_vocabulary_path = findExistingPathRelativeToExecutable({
      "../vocabulary/ORBvoc.yml",
      "../../src/kimera-vio/vocabulary/ORBvoc.yml",
      "../../install/vocabulary/ORBvoc.yml"});
}

bool hasCommandLineFlag(const int argc,
                        char* argv[],
                        const std::string& name) {
  const std::string long_name = "--" + name;
  for (int i = 1; i < argc; ++i) {
    const std::string arg(argv[i]);
    if (arg == long_name || arg.rfind(long_name + "=", 0) == 0) {
      return true;
    }
  }
  return false;
}

std::string getCommandLineStringFlag(const int argc,
                                     char* argv[],
                                     const std::string& name,
                                     const std::string& fallback) {
  const std::string long_name = "--" + name;
  for (int i = 1; i < argc; ++i) {
    const std::string arg(argv[i]);
    if (arg.rfind(long_name + "=", 0) == 0) {
      return arg.substr(long_name.size() + 1);
    }
    if (arg == long_name && i + 1 < argc) {
      return argv[i + 1];
    }
  }
  return fallback;
}

void readDefaultKimeraFlagfilesIfNeeded(const int argc, char* argv[]) {
  if (hasCommandLineFlag(argc, argv, "flagfile")) {
    return;
  }

  const std::string params_folder = getCommandLineStringFlag(
      argc, argv, "params_folder_path", FLAGS_params_folder_path);
  const std::vector<std::string> flagfiles = {
      "Mesher.flags",
      "RegularVioBackend.flags",
      "VioBackend.flags",
      "Visualizer3D.flags",
      "stereoVIOHabitatViewer.flags"};
  for (const std::string& flagfile : flagfiles) {
    const std::string flagfile_path = params_folder + "/flags/" + flagfile;
    if (!google::ReadFromFlagsFile(flagfile_path, argv[0], false)) {
      LOG(WARNING) << "Could not read default Kimera-VIO flagfile: "
                   << flagfile_path;
    }
  }
}

VIO::Timestamp secToTimestampNs(double t_sec) {
  return static_cast<VIO::Timestamp>(std::llround(t_sec * 1e9));
}

Eigen::Matrix3d habitatToKimeraBasis() {
  Eigen::Matrix3d R;
  R << 0.0, 0.0, -1.0, -1.0, 0.0, 0.0, 0.0, 1.0, 0.0;
  return R;
}

Eigen::Matrix4d magnumToEigenMatrix(const Mn::Matrix4& matrix) {
  Eigen::Matrix4d eigen = Eigen::Matrix4d::Identity();
  for (int col = 0; col < 4; ++col) {
    for (int row = 0; row < 4; ++row) {
      eigen(row, col) = matrix[col][row];
    }
  }
  return eigen;
}

gtsam::Pose3 habitatRigTransformToKimeraPose(const Mn::Matrix4& transform_h) {
  const Eigen::Matrix4d transform_eigen = magnumToEigenMatrix(transform_h);
  const Eigen::Matrix3d R_wh_bh = transform_eigen.block<3, 3>(0, 0);
  const Eigen::Vector3d t_wh = transform_eigen.block<3, 1>(0, 3);

  const Eigen::Matrix3d R_kh = habitatToKimeraBasis();
  const Eigen::Matrix3d R_wk_bk = R_kh * R_wh_bh * R_kh.transpose();
  const Eigen::Vector3d t_wk = R_kh * t_wh;

  return gtsam::Pose3(gtsam::Rot3(R_wk_bk), gtsam::Point3(t_wk));
}

gtsam::Pose3 interpolatePose(const gtsam::Pose3& start,
                             const gtsam::Pose3& end,
                             double alpha) {
  const gtsam::Point3 translation =
      (1.0 - alpha) * start.translation() + alpha * end.translation();
  const Eigen::Quaterniond q_start(start.rotation().matrix());
  const Eigen::Quaterniond q_end(end.rotation().matrix());
  const Eigen::Quaterniond q_interp = q_start.slerp(alpha, q_end);
  return gtsam::Pose3(gtsam::Rot3(q_interp.toRotationMatrix()), translation);
}

class HabitatFrameCache {
 public:
  void store(const VIO::Timestamp timestamp,
             const cv::Mat& left_bgr,
             const cv::Mat& right_bgr) {
    std::lock_guard<std::mutex> lock(mutex_);
    frames_[timestamp] = {left_bgr.clone(), right_bgr.clone()};
    while (frames_.size() > kMaxFrames) {
      frames_.erase(frames_.begin());
    }
  }

  bool get(const VIO::Timestamp timestamp, ColorStereoFrame* frame) const {
    CHECK_NOTNULL(frame);
    std::lock_guard<std::mutex> lock(mutex_);
    const auto it = frames_.find(timestamp);
    if (it == frames_.end()) {
      return false;
    }
    frame->left_bgr_ = it->second.left_bgr_.clone();
    frame->right_bgr_ = it->second.right_bgr_.clone();
    return true;
  }

 private:
  static constexpr size_t kMaxFrames = 64u;
  mutable std::mutex mutex_;
  std::map<VIO::Timestamp, ColorStereoFrame> frames_;
};

class LatestDisplayCapture final : public VIO::DisplayBase {
 public:
  LatestDisplayCapture() : VIO::DisplayBase(VIO::DisplayType::kMinimalRviz) {}

  void spinOnce(VIO::DisplayInputBase::UniquePtr&& display_input) override {
    std::lock_guard<std::mutex> lock(mutex_);
    latest_output_ = std::move(display_input);
  }

  VIO::DisplayInputBase::UniquePtr takeLatest() {
    std::lock_guard<std::mutex> lock(mutex_);
    return std::move(latest_output_);
  }

 private:
  std::mutex mutex_;
  VIO::DisplayInputBase::UniquePtr latest_output_;
};

class MinimalRvizDisplayWorker {
 public:
  MinimalRvizDisplayWorker(const std::shared_ptr<VIO::DisplayParams>& display_params,
                           std::function<void()> close_callback)
      : display_params_(CHECK_NOTNULL(display_params)),
        close_callback_(std::move(close_callback)),
        shutdown_requested_(false),
        worker_thread_(&MinimalRvizDisplayWorker::run, this) {}

  ~MinimalRvizDisplayWorker() { shutdown(); }

  void submit(VIO::DisplayInputBase::UniquePtr&& display_input) {
    std::lock_guard<std::mutex> lock(mutex_);
    latest_output_ = std::move(display_input);
  }

  void shutdown() {
    shutdown_requested_ = true;
    if (worker_thread_.joinable()) {
      worker_thread_.join();
    }
  }

 private:
  void run() {
    try {
      VIO::MinimalRvizDisplay display(
          display_params_,
          [this]() {
            shutdown_requested_ = true;
            if (close_callback_) {
              close_callback_();
            }
          });
      while (!shutdown_requested_.load()) {
        display.spinOnce(takeLatest());
        std::this_thread::sleep_for(std::chrono::milliseconds(16));
      }
    } catch (const std::exception& e) {
      LOG(ERROR) << "MinimalRviz display worker failed: " << e.what();
      shutdown_requested_ = true;
      if (close_callback_) {
        close_callback_();
      }
    }
  }

  VIO::DisplayInputBase::UniquePtr takeLatest() {
    std::lock_guard<std::mutex> lock(mutex_);
    return std::move(latest_output_);
  }

 private:
  std::shared_ptr<VIO::DisplayParams> display_params_;
  std::function<void()> close_callback_;
  std::atomic_bool shutdown_requested_;
  std::mutex mutex_;
  VIO::DisplayInputBase::UniquePtr latest_output_;
  std::thread worker_thread_;
};

class SyntheticMotionPublisher {
 public:
  SyntheticMotionPublisher(const double imu_rate_hz,
                           const gtsam::Vector3& gravity_world)
      : imu_dt_sec_(1.0 / imu_rate_hz),
        gravity_world_(gravity_world),
        initialized_(false),
        next_imu_time_sec_(0.0),
        interval_start_(),
        interval_end_() {
    CHECK_GT(imu_rate_hz, 0.0);
  }

  void advance(const TimedPoseState& state,
               const std::function<void(const VIO::ImuMeasurement&)>& imu_cb,
               const std::function<void(const VIO::ExternalOdomMeasurement&)>&
                   odom_cb) {
    CHECK(imu_cb);
    CHECK(odom_cb);

    if (!initialized_) {
      initialized_ = true;
      interval_start_ = state;
      interval_end_ = state;
      next_imu_time_sec_ = state.t_sec_ + imu_dt_sec_;
      return;
    }

    if (state.t_sec_ <= interval_end_.t_sec_) {
      return;
    }

    const double dt_sec = state.t_sec_ - interval_end_.t_sec_;
    CHECK_GT(dt_sec, 0.0);

    interval_start_ = interval_end_;
    interval_end_ = state;
    interval_end_.world_velocity_ =
        (interval_end_.world_pose_.translation() -
         interval_start_.world_pose_.translation()) /
        dt_sec;
    interval_end_.world_acceleration_ =
        (interval_end_.world_velocity_ - interval_start_.world_velocity_) /
        dt_sec;
    interval_end_.body_angular_velocity_ =
        gtsam::Rot3::Logmap(interval_start_.world_pose_.rotation().between(
            interval_end_.world_pose_.rotation())) /
        dt_sec;

    while (next_imu_time_sec_ <= interval_end_.t_sec_ + 1e-9) {
      const TimedPoseState sample = interpolate(next_imu_time_sec_);
      publishSample(sample, imu_cb, odom_cb);
      next_imu_time_sec_ += imu_dt_sec_;
    }
  }

 private:
  TimedPoseState interpolate(const double sample_time_sec) const {
    const double dt_total = interval_end_.t_sec_ - interval_start_.t_sec_;
    const double alpha =
        dt_total > 0.0 ? (sample_time_sec - interval_start_.t_sec_) / dt_total
                       : 0.0;

    TimedPoseState sample;
    sample.t_sec_ = sample_time_sec;
    sample.world_pose_ =
        interpolatePose(interval_start_.world_pose_, interval_end_.world_pose_,
                        std::clamp(alpha, 0.0, 1.0));
    sample.world_velocity_ =
        (1.0 - alpha) * interval_start_.world_velocity_ +
        alpha * interval_end_.world_velocity_;
    sample.world_acceleration_ = interval_end_.world_acceleration_;
    sample.body_angular_velocity_ = interval_end_.body_angular_velocity_;
    return sample;
  }

  void publishSample(
      const TimedPoseState& sample,
      const std::function<void(const VIO::ImuMeasurement&)>& imu_cb,
      const std::function<void(const VIO::ExternalOdomMeasurement&)>& odom_cb)
      const {
    const gtsam::Vector3 specific_force_body =
        sample.world_pose_.rotation().unrotate(sample.world_acceleration_ -
                                               gravity_world_);
    VIO::ImuAccGyr imu_acc_gyr;
    imu_acc_gyr << specific_force_body, sample.body_angular_velocity_;
    imu_cb(VIO::ImuMeasurement(secToTimestampNs(sample.t_sec_), imu_acc_gyr));
    odom_cb(VIO::ExternalOdomMeasurement(
        secToTimestampNs(sample.t_sec_),
        gtsam::NavState(sample.world_pose_, sample.world_velocity_)));
  }

 private:
  double imu_dt_sec_;
  gtsam::Vector3 gravity_world_;
  bool initialized_;
  double next_imu_time_sec_;
  TimedPoseState interval_start_;
  TimedPoseState interval_end_;
};

void clearCvMesh(cv::Mat* vertices, cv::Mat* polygons) {
  CHECK_NOTNULL(vertices);
  CHECK_NOTNULL(polygons);
  vertices->release();
  polygons->release();
}

void convertVoxbloxMeshToCvMat(const voxblox::Mesh& mesh,
                               cv::Mat* vertices,
                               cv::Mat* polygons) {
  CHECK_NOTNULL(vertices);
  CHECK_NOTNULL(polygons);
  if (mesh.vertices.empty() || mesh.indices.size() < 3u) {
    clearCvMesh(vertices, polygons);
    return;
  }

  CHECK_LE(mesh.vertices.size(), static_cast<size_t>(INT_MAX));
  CHECK_EQ(mesh.indices.size() % 3u, 0u);
  const size_t triangle_count = mesh.indices.size() / 3u;
  CHECK_LE(triangle_count * 4u, static_cast<size_t>(INT_MAX));

  *vertices = cv::Mat(static_cast<int>(mesh.vertices.size()), 1, CV_32FC3);
  for (size_t i = 0; i < mesh.vertices.size(); ++i) {
    const voxblox::Point& point = mesh.vertices[i];
    vertices->at<cv::Point3f>(static_cast<int>(i), 0) =
        cv::Point3f(point.x(), point.y(), point.z());
  }

  *polygons = cv::Mat(static_cast<int>(triangle_count * 4u), 1, CV_32S);
  for (size_t triangle_index = 0; triangle_index < triangle_count;
       ++triangle_index) {
    const int row = static_cast<int>(triangle_index * 4u);
    polygons->at<int32_t>(row + 0, 0) = 3;
    polygons->at<int32_t>(row + 1, 0) =
        static_cast<int32_t>(mesh.indices[triangle_index * 3u + 0u]);
    polygons->at<int32_t>(row + 2, 0) =
        static_cast<int32_t>(mesh.indices[triangle_index * 3u + 1u]);
    polygons->at<int32_t>(row + 3, 0) =
        static_cast<int32_t>(mesh.indices[triangle_index * 3u + 2u]);
  }
}

bool getCvMeshVertex(const cv::Mat& vertices,
                     const int row,
                     cv::Point3f* vertex) {
  CHECK_NOTNULL(vertex);
  if (vertices.empty() || row < 0 || row >= vertices.rows ||
      vertices.channels() != 3) {
    return false;
  }

  if (vertices.depth() == CV_32F) {
    *vertex = vertices.at<cv::Point3f>(row, 0);
    return true;
  }

  if (vertices.depth() == CV_64F) {
    const cv::Vec3d point = vertices.at<cv::Vec3d>(row, 0);
    *vertex = cv::Point3f(
        static_cast<float>(point[0]),
        static_cast<float>(point[1]),
        static_cast<float>(point[2]));
    return true;
  }

  return false;
}

double getCvMatEntryAsDouble(const cv::Mat& matrix,
                             const int row,
                             const int col) {
  CHECK_GE(row, 0);
  CHECK_GE(col, 0);
  CHECK_LT(row, matrix.rows);
  CHECK_LT(col, matrix.cols);
  if (matrix.depth() == CV_64F) {
    return matrix.at<double>(row, col);
  }
  if (matrix.depth() == CV_32F) {
    return static_cast<double>(matrix.at<float>(row, col));
  }
  LOG(FATAL) << "Unsupported matrix depth for camera projection: "
             << matrix.depth();
  return 0.0;
}

bool projectWorldPointToInset(const cv::Affine3d& W_Pose_C,
                              const cv::Mat& projection_matrix,
                              const cv::Point3f& point_W,
                              cv::Point2f* point_px) {
  CHECK_NOTNULL(point_px);
  if (projection_matrix.empty() || projection_matrix.rows < 3 ||
      projection_matrix.cols < 4) {
    return false;
  }

  const cv::Affine3d C_Pose_W = W_Pose_C.inv();
  const cv::Vec3d point_C =
      C_Pose_W * cv::Vec3d(point_W.x, point_W.y, point_W.z);
  if (!std::isfinite(point_C[0]) || !std::isfinite(point_C[1]) ||
      !std::isfinite(point_C[2]) || point_C[2] <= 1e-4) {
    return false;
  }

  const double fx = getCvMatEntryAsDouble(projection_matrix, 0, 0);
  const double fy = getCvMatEntryAsDouble(projection_matrix, 1, 1);
  const double cx = getCvMatEntryAsDouble(projection_matrix, 0, 2);
  const double cy = getCvMatEntryAsDouble(projection_matrix, 1, 2);
  point_px->x = static_cast<float>(fx * point_C[0] / point_C[2] + cx);
  point_px->y = static_cast<float>(fy * point_C[1] / point_C[2] + cy);
  return std::isfinite(point_px->x) && std::isfinite(point_px->y);
}

void drawProjectedMeshInset(const cv::Mat& vertices,
                            const cv::Mat& polygons,
                            const cv::Affine3d& camera_pose,
                            const cv::Mat& projection_matrix,
                            const size_t max_triangles,
                            const cv::Scalar& line_color,
                            cv::Mat* inset_image) {
  CHECK_NOTNULL(inset_image);
  if (inset_image->empty() || vertices.empty() || polygons.empty() ||
      polygons.rows < 4) {
    return;
  }

  if (inset_image->channels() == 1) {
    cv::cvtColor(*inset_image, *inset_image, cv::COLOR_GRAY2BGR);
  } else if (inset_image->channels() == 4) {
    cv::cvtColor(*inset_image, *inset_image, cv::COLOR_BGRA2BGR);
  }

  const int image_width = inset_image->cols;
  const int image_height = inset_image->rows;
  if (image_width <= 0 || image_height <= 0) {
    return;
  }

  const size_t triangle_count = static_cast<size_t>(polygons.rows / 4);
  const size_t triangle_stride = max_triangles > 0u
                                     ? std::max<size_t>(1u,
                                                        triangle_count /
                                                            max_triangles)
                                     : 1u;

  for (size_t triangle_index = 0; triangle_index < triangle_count;
       triangle_index += triangle_stride) {
    const int row = static_cast<int>(triangle_index * 4u);
    if (polygons.at<int32_t>(row, 0) != 3) {
      continue;
    }

    const int i0 = polygons.at<int32_t>(row + 1, 0);
    const int i1 = polygons.at<int32_t>(row + 2, 0);
    const int i2 = polygons.at<int32_t>(row + 3, 0);
    cv::Point3f v0_W;
    cv::Point3f v1_W;
    cv::Point3f v2_W;
    if (!getCvMeshVertex(vertices, i0, &v0_W) ||
        !getCvMeshVertex(vertices, i1, &v1_W) ||
        !getCvMeshVertex(vertices, i2, &v2_W)) {
      continue;
    }

    cv::Point2f p0;
    cv::Point2f p1;
    cv::Point2f p2;
    if (!projectWorldPointToInset(camera_pose, projection_matrix, v0_W, &p0) ||
        !projectWorldPointToInset(camera_pose, projection_matrix, v1_W, &p1) ||
        !projectWorldPointToInset(camera_pose, projection_matrix, v2_W, &p2)) {
      continue;
    }

    const float min_x = std::min({p0.x, p1.x, p2.x});
    const float max_x = std::max({p0.x, p1.x, p2.x});
    const float min_y = std::min({p0.y, p1.y, p2.y});
    const float max_y = std::max({p0.y, p1.y, p2.y});
    if (max_x < 0.0f || max_y < 0.0f || min_x >= image_width ||
        min_y >= image_height) {
      continue;
    }

    cv::line(*inset_image, p0, p1, line_color, 1, cv::LINE_AA, 0);
    cv::line(*inset_image, p1, p2, line_color, 1, cv::LINE_AA, 0);
    cv::line(*inset_image, p2, p0, line_color, 1, cv::LINE_AA, 0);
  }
}

voxblox::Transformation gtsamPoseToVoxblox(const gtsam::Pose3& pose) {
  Eigen::Matrix4f transform = Eigen::Matrix4f::Identity();
  transform.block<3, 3>(0, 0) = pose.rotation().matrix().cast<float>();
  const gtsam::Point3 translation = pose.translation();
  transform(0, 3) = static_cast<float>(translation.x());
  transform(1, 3) = static_cast<float>(translation.y());
  transform(2, 3) = static_cast<float>(translation.z());
  return voxblox::Transformation::constructAndRenormalizeRotation(transform);
}

class DenseStereoTsdfReconstructor {
 public:
  explicit DenseStereoTsdfReconstructor(
      const VIO::StereoCamera::ConstPtr& stereo_camera,
      const VIO::StereoMatchingParams& stereo_matching_params)
      : stereo_camera_(CHECK_NOTNULL(stereo_camera)),
        stereo_matcher_(stereo_camera_, stereo_matching_params),
        tsdf_map_(nullptr),
        tsdf_integrator_(nullptr),
        mesh_layer_(nullptr),
        integrated_keyframes_(0u),
        integrated_points_(0u) {
    CHECK_GT(FLAGS_dense_tsdf_voxel_size, 0.0);
    CHECK_GT(FLAGS_dense_tsdf_voxels_per_side, 0);
    CHECK_GT(FLAGS_dense_tsdf_pixel_stride, 0);
    CHECK_GT(FLAGS_dense_tsdf_max_depth_m, 0.0);

    voxblox::TsdfMap::Config map_config;
    map_config.tsdf_voxel_size =
        static_cast<float>(FLAGS_dense_tsdf_voxel_size);
    map_config.tsdf_voxels_per_side =
        static_cast<size_t>(FLAGS_dense_tsdf_voxels_per_side);
    tsdf_map_ = std::make_unique<voxblox::TsdfMap>(map_config);

    voxblox::TsdfIntegratorBase::Config integrator_config;
    integrator_config.default_truncation_distance =
        FLAGS_dense_tsdf_truncation_distance > 0.0
            ? static_cast<float>(FLAGS_dense_tsdf_truncation_distance)
            : static_cast<float>(4.0 * FLAGS_dense_tsdf_voxel_size);
    integrator_config.integrator_threads =
        static_cast<size_t>(std::max(1, FLAGS_dense_tsdf_threads));
    integrator_config.max_ray_length_m =
        static_cast<float>(FLAGS_dense_tsdf_max_depth_m);

    if (FLAGS_dense_tsdf_method == "simple") {
      tsdf_integrator_ = std::make_unique<voxblox::SimpleTsdfIntegrator>(
          integrator_config, tsdf_map_->getTsdfLayerPtr());
    } else if (FLAGS_dense_tsdf_method == "merged") {
      tsdf_integrator_ = std::make_unique<voxblox::MergedTsdfIntegrator>(
          integrator_config, tsdf_map_->getTsdfLayerPtr());
    } else if (FLAGS_dense_tsdf_method == "fast") {
      tsdf_integrator_ = std::make_unique<voxblox::FastTsdfIntegrator>(
          integrator_config, tsdf_map_->getTsdfLayerPtr());
    } else {
      LOG(FATAL) << "Unsupported dense TSDF method: "
                 << FLAGS_dense_tsdf_method;
    }

    mesh_layer_ = std::make_unique<voxblox::MeshLayer>(tsdf_map_->block_size());
    voxblox::MeshIntegratorConfig mesh_config;
    mesh_config.use_color = true;
    mesh_config.integrator_threads =
        static_cast<size_t>(std::max(1, FLAGS_dense_tsdf_threads));
    mesh_integrator_ =
        std::make_unique<voxblox::MeshIntegrator<voxblox::TsdfVoxel>>(
            mesh_config, tsdf_map_->getTsdfLayerPtr(), mesh_layer_.get());
  }

  void enqueueFrontendOutput(const VIO::FrontendOutputPacketBase::Ptr& output) {
    auto stereo_output =
        std::dynamic_pointer_cast<const VIO::StereoFrontendOutput>(output);
    if (!stereo_output || !stereo_output->is_keyframe_) {
      return;
    }
    handlePairing(stereo_output, nullptr);
  }

  void enqueueBackendOutput(const VIO::BackendOutput::Ptr& output) {
    handlePairing(nullptr, output);
  }

  bool finalize() {
    processPendingPairs();

    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (!frontend_outputs_.empty() || !backend_outputs_.empty()) {
        LOG(WARNING) << "Dense TSDF finalization saw unmatched packets. "
                     << "frontend=" << frontend_outputs_.size()
                     << " backend=" << backend_outputs_.size();
      }
    }

    bool ok = false;
    size_t integrated_keyframes = 0u;
    size_t integrated_points = 0u;
    size_t allocated_blocks = 0u;
    {
      std::lock_guard<std::mutex> state_lock(state_mutex_);
      mesh_integrator_->generateMesh(false, false);
      updateRenderMeshCacheLocked();
      ok = voxblox::outputMeshLayerAsPly(FLAGS_dense_tsdf_mesh_output,
                                         *mesh_layer_);
      integrated_keyframes = integrated_keyframes_;
      integrated_points = integrated_points_;
      allocated_blocks = tsdf_map_->getTsdfLayer().getNumberOfAllocatedBlocks();
    }

    LOG(INFO) << "Dense TSDF integrated keyframes: " << integrated_keyframes
              << ", points: " << integrated_points
              << ", blocks: " << allocated_blocks
              << ", mesh file: " << FLAGS_dense_tsdf_mesh_output;
    return ok;
  }

  void copyLatestRenderMesh(cv::Mat* vertices, cv::Mat* polygons) const {
    CHECK_NOTNULL(vertices);
    CHECK_NOTNULL(polygons);
    std::lock_guard<std::mutex> state_lock(state_mutex_);
    *vertices = render_mesh_vertices_.clone();
    *polygons = render_mesh_polygons_.clone();
  }

 private:
  void handlePairing(const VIO::StereoFrontendOutput::ConstPtr& frontend_output,
                     const VIO::BackendOutput::ConstPtr& backend_output) {
    VIO::StereoFrontendOutput::ConstPtr matched_frontend;
    VIO::BackendOutput::ConstPtr matched_backend;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (frontend_output) {
        frontend_outputs_[frontend_output->timestamp_] = frontend_output;
      }
      if (backend_output) {
        backend_outputs_[backend_output->timestamp_] = backend_output;
      }

      const VIO::Timestamp timestamp =
          frontend_output ? frontend_output->timestamp_
                          : backend_output->timestamp_;
      auto frontend_it = frontend_outputs_.find(timestamp);
      auto backend_it = backend_outputs_.find(timestamp);
      if (frontend_it == frontend_outputs_.end() ||
          backend_it == backend_outputs_.end()) {
        return;
      }

      matched_frontend = frontend_it->second;
      matched_backend = backend_it->second;
      frontend_outputs_.erase(frontend_it);
      backend_outputs_.erase(backend_it);
    }

    integrateKeyframe(*CHECK_NOTNULL(matched_frontend.get()),
                      *CHECK_NOTNULL(matched_backend.get()));
  }

  void processPendingPairs() {
    std::vector<std::pair<VIO::StereoFrontendOutput::ConstPtr,
                          VIO::BackendOutput::ConstPtr>>
        pairs;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      for (auto frontend_it = frontend_outputs_.begin();
           frontend_it != frontend_outputs_.end();) {
        auto backend_it = backend_outputs_.find(frontend_it->first);
        if (backend_it == backend_outputs_.end()) {
          ++frontend_it;
          continue;
        }
        pairs.emplace_back(frontend_it->second, backend_it->second);
        backend_outputs_.erase(backend_it);
        frontend_it = frontend_outputs_.erase(frontend_it);
      }
    }

    for (const auto& pair : pairs) {
      integrateKeyframe(*CHECK_NOTNULL(pair.first.get()),
                        *CHECK_NOTNULL(pair.second.get()));
    }
  }

  bool buildDensePointCloud(const VIO::StereoFrame& stereo_frame,
                            voxblox::Pointcloud* pointcloud,
                            voxblox::Colors* colors) {
    CHECK_NOTNULL(pointcloud);
    CHECK_NOTNULL(colors);
    pointcloud->clear();
    colors->clear();

    if (!stereo_frame.isRectified()) {
      LOG(WARNING) << "Skipping dense TSDF integration: stereo frame is not "
                      "rectified.";
      return false;
    }

    const cv::Mat left_rectified = stereo_frame.getLeftImgRectified();
    const cv::Mat right_rectified = stereo_frame.getRightImgRectified();
    if (left_rectified.empty() || right_rectified.empty()) {
      LOG(WARNING) << "Skipping dense TSDF integration: missing rectified "
                      "stereo images.";
      return false;
    }

    cv::Mat disparity(left_rectified.rows, left_rectified.cols, CV_32F);
    stereo_matcher_.denseStereoReconstruction(
        left_rectified, right_rectified, &disparity);

    cv::Mat disparity_float;
    if (disparity.type() == CV_16S) {
      disparity.convertTo(disparity_float, CV_32F, 1.0f / 16.0f);
    } else if (disparity.type() == CV_32F) {
      disparity_float = disparity;
    } else {
      LOG(WARNING) << "Skipping dense TSDF integration: unsupported disparity "
                   << "type " << disparity.type();
      return false;
    }

    cv::Mat depth_map;
    stereo_camera_->backProjectDisparityTo3D(disparity_float, &depth_map);
    CHECK_EQ(depth_map.type(), CV_32FC3);

    const int stride = std::max(1, FLAGS_dense_tsdf_pixel_stride);
    pointcloud->reserve(static_cast<size_t>(depth_map.rows / stride) *
                        static_cast<size_t>(depth_map.cols / stride));
    colors->reserve(pointcloud->capacity());

    for (int v = 0; v < depth_map.rows; v += stride) {
      for (int u = 0; u < depth_map.cols; u += stride) {
        const cv::Point3f& xyz = depth_map.at<cv::Point3f>(v, u);
        if (!std::isfinite(xyz.x) || !std::isfinite(xyz.y) ||
            !std::isfinite(xyz.z) || xyz.z <= 0.0f ||
            xyz.z > FLAGS_dense_tsdf_max_depth_m) {
          continue;
        }

        pointcloud->emplace_back(xyz.x, xyz.y, xyz.z);
        if (left_rectified.channels() == 1) {
          const uint8_t intensity = left_rectified.at<uint8_t>(v, u);
          colors->emplace_back(intensity, intensity, intensity, 255u);
        } else {
          const cv::Vec3b& bgr = left_rectified.at<cv::Vec3b>(v, u);
          colors->emplace_back(bgr[2], bgr[1], bgr[0], 255u);
        }
      }
    }

    return !pointcloud->empty();
  }

  void integrateKeyframe(const VIO::StereoFrontendOutput& frontend_output,
                         const VIO::BackendOutput& backend_output) {
    voxblox::Pointcloud pointcloud_C;
    voxblox::Colors colors;
    if (!buildDensePointCloud(frontend_output.stereo_frame_lkf_,
                              &pointcloud_C,
                              &colors)) {
      LOG(WARNING) << "Dense TSDF integration skipped keyframe at timestamp "
                   << frontend_output.timestamp_ << ": no valid dense points.";
      return;
    }

    const gtsam::Pose3 W_Pose_C =
        backend_output.W_State_Blkf_.pose_.compose(
            frontend_output.b_Pose_camL_rect_);
    {
      std::lock_guard<std::mutex> state_lock(state_mutex_);
      tsdf_integrator_->integratePointCloud(
          gtsamPoseToVoxblox(W_Pose_C), pointcloud_C, colors);
      mesh_integrator_->generateMesh(true, true);
      updateRenderMeshCacheLocked();
      ++integrated_keyframes_;
      integrated_points_ += pointcloud_C.size();
    }

    LOG(INFO) << "Dense TSDF integrated keyframe ts="
              << frontend_output.timestamp_ << " points=" << pointcloud_C.size();
  }

  void updateRenderMeshCacheLocked() {
    DCHECK(mesh_layer_);
    voxblox::Mesh combined_mesh(
        mesh_layer_->block_size(), voxblox::Point::Zero());
    if (!voxblox::convertMeshLayerToMesh(*mesh_layer_, &combined_mesh, true)) {
      clearCvMesh(&render_mesh_vertices_, &render_mesh_polygons_);
      return;
    }
    convertVoxbloxMeshToCvMat(
        combined_mesh, &render_mesh_vertices_, &render_mesh_polygons_);
  }

 private:
  VIO::StereoCamera::ConstPtr stereo_camera_;
  VIO::StereoMatcher stereo_matcher_;
  std::unique_ptr<voxblox::TsdfMap> tsdf_map_;
  std::unique_ptr<voxblox::TsdfIntegratorBase> tsdf_integrator_;
  std::unique_ptr<voxblox::MeshLayer> mesh_layer_;
  std::unique_ptr<voxblox::MeshIntegrator<voxblox::TsdfVoxel>>
      mesh_integrator_;

  std::mutex mutex_;
  mutable std::mutex state_mutex_;
  std::unordered_map<VIO::Timestamp, VIO::StereoFrontendOutput::ConstPtr>
      frontend_outputs_;
  std::unordered_map<VIO::Timestamp, VIO::BackendOutput::ConstPtr>
      backend_outputs_;
  cv::Mat render_mesh_vertices_;
  cv::Mat render_mesh_polygons_;

  size_t integrated_keyframes_;
  size_t integrated_points_;
};

class HabitatMinimalRvizVisualizer3D final
    : public VIO::MinimalRvizVisualizer3D {
 public:
  HabitatMinimalRvizVisualizer3D(
      const VIO::VisualizationType& viz_type,
      const VIO::BackendType& backend_type,
      std::shared_ptr<HabitatFrameCache> frame_cache,
      std::shared_ptr<DenseStereoTsdfReconstructor> tsdf_reconstructor,
      VIO::StereoCamera::ConstPtr stereo_camera)
      : VIO::MinimalRvizVisualizer3D(viz_type, backend_type),
        frame_cache_(std::move(frame_cache)),
        tsdf_reconstructor_(std::move(tsdf_reconstructor)),
        stereo_camera_(std::move(stereo_camera)) {}

  VIO::DisplayInputBase::UniquePtr spinOnce(
      const VIO::VisualizerInput& input) override {
    VIO::DisplayInputBase::UniquePtr output =
        VIO::MinimalRvizVisualizer3D::spinOnce(input);
    auto* rviz_output = dynamic_cast<VIO::RvizVisualizerOutput*>(output.get());
    const auto stereo_output =
        std::dynamic_pointer_cast<const VIO::StereoFrontendOutput>(
            input.frontend_output_);
    if (!rviz_output || !stereo_output || !stereo_camera_ ||
        !input.backend_output_) {
      return output;
    }

    VIO::MinimalRvizRenderData& render_data = rviz_output->render_data_;
    const cv::Affine3d right_camera_pose =
        VIO::UtilsOpenCV::gtsamPose3ToCvAffine3d(
            input.backend_output_->W_State_Blkf_.pose_.compose(
                stereo_output->b_Pose_camR_rect_));
    render_data.camera_pose_right_ = right_camera_pose;

    if (tsdf_reconstructor_) {
      tsdf_reconstructor_->copyLatestRenderMesh(
          &render_data.overlay_mesh_vertices_,
          &render_data.overlay_mesh_polygons_);
    }

    ColorStereoFrame color_frames;
    const bool has_color_frames =
        frame_cache_ && frame_cache_->get(input.timestamp_, &color_frames);
    if (has_color_frames) {
      render_data.mesh_texture_ = color_frames.left_bgr_.clone();
      render_data.camera_image_ = color_frames.left_bgr_.clone();
      render_data.camera_image_right_ = color_frames.right_bgr_.clone();
    } else if (stereo_output->stereo_frame_lkf_.isRectified()) {
      render_data.camera_image_right_ =
          stereo_output->stereo_frame_lkf_.getRightImgRectified().clone();
    } else {
      render_data.camera_image_right_ =
          stereo_output->stereo_frame_lkf_.right_frame_.img_.clone();
    }

    static const cv::Scalar kSparseInsetColor(0, 255, 0);
    static const cv::Scalar kDenseInsetColor(0, 170, 255);
    static constexpr size_t kMaxDenseInsetTriangles = 30000u;

    drawProjectedMeshInset(render_data.mesh_vertices_,
                           render_data.mesh_polygons_,
                           render_data.camera_pose_,
                           stereo_camera_->getP1(),
                           0u,
                           kSparseInsetColor,
                           &render_data.camera_image_);
    drawProjectedMeshInset(render_data.mesh_vertices_,
                           render_data.mesh_polygons_,
                           right_camera_pose,
                           stereo_camera_->getP2(),
                           0u,
                           kSparseInsetColor,
                           &render_data.camera_image_right_);

    drawProjectedMeshInset(render_data.overlay_mesh_vertices_,
                           render_data.overlay_mesh_polygons_,
                           render_data.camera_pose_,
                           stereo_camera_->getP1(),
                           kMaxDenseInsetTriangles,
                           kDenseInsetColor,
                           &render_data.camera_image_);
    drawProjectedMeshInset(render_data.overlay_mesh_vertices_,
                           render_data.overlay_mesh_polygons_,
                           right_camera_pose,
                           stereo_camera_->getP2(),
                           kMaxDenseInsetTriangles,
                           kDenseInsetColor,
                           &render_data.camera_image_right_);
    return output;
  }

 private:
  std::shared_ptr<HabitatFrameCache> frame_cache_;
  std::shared_ptr<DenseStereoTsdfReconstructor> tsdf_reconstructor_;
  VIO::StereoCamera::ConstPtr stereo_camera_;
};

class StereoImuPipelineHabitat final : public VIO::StereoImuPipeline {
 public:
  StereoImuPipelineHabitat(const VIO::VioParams& params,
                           std::shared_ptr<HabitatFrameCache> frame_cache)
      : StereoImuPipelineHabitat(
            params, std::move(frame_cache), makeConstructionState(params, frame_cache)) {}

  bool saveDenseTsdfMesh() {
    return tsdf_reconstructor_ ? tsdf_reconstructor_->finalize() : false;
  }

  VIO::DisplayInputBase::UniquePtr takeLatestDisplayInput() {
    return capture_display_ ? capture_display_->takeLatest() : nullptr;
  }

 private:
  struct ConstructionState {
    std::shared_ptr<DenseStereoTsdfReconstructor> tsdf_reconstructor;
    VIO::StereoCamera::ConstPtr stereo_camera;
    VIO::Visualizer3D::UniquePtr visualizer;
    VIO::DisplayBase::UniquePtr displayer;
    LatestDisplayCapture* capture_display = nullptr;
  };

  static ConstructionState makeConstructionState(
      const VIO::VioParams& params,
      const std::shared_ptr<HabitatFrameCache>& frame_cache) {
    ConstructionState state;
    state.stereo_camera = std::make_shared<VIO::StereoCamera>(
        params.camera_params_.at(0), params.camera_params_.at(1));
    state.tsdf_reconstructor =
        std::make_shared<DenseStereoTsdfReconstructor>(
            state.stereo_camera, params.frontend_params_.stereo_matching_params_);

    if (FLAGS_visualize && params.display_params_ &&
        params.display_params_->display_type_ ==
            VIO::DisplayType::kMinimalRviz) {
      state.visualizer = std::make_unique<HabitatMinimalRvizVisualizer3D>(
          static_cast<VIO::VisualizationType>(FLAGS_viz_type),
          static_cast<VIO::BackendType>(params.backend_type_),
          frame_cache,
          state.tsdf_reconstructor,
          state.stereo_camera);
      state.displayer = std::make_unique<LatestDisplayCapture>();
      state.capture_display =
          static_cast<LatestDisplayCapture*>(state.displayer.get());
    }
    return state;
  }

  StereoImuPipelineHabitat(const VIO::VioParams& params,
                           std::shared_ptr<HabitatFrameCache> frame_cache,
                           ConstructionState construction_state)
      : VIO::StereoImuPipeline(params,
                               std::move(construction_state.visualizer),
                               std::move(construction_state.displayer)),
        frame_cache_(std::move(frame_cache)),
        tsdf_reconstructor_(
            std::move(construction_state.tsdf_reconstructor)),
        capture_display_(construction_state.capture_display) {
    registerFrontendOutputCallback(
        [this](const VIO::FrontendOutputPacketBase::Ptr& output) {
          if (tsdf_reconstructor_) {
            tsdf_reconstructor_->enqueueFrontendOutput(output);
          }
        });
    registerBackendOutputCallback(
        [this](const VIO::BackendOutput::Ptr& output) {
          if (tsdf_reconstructor_) {
            tsdf_reconstructor_->enqueueBackendOutput(output);
          }
        });
  }

 private:
  std::shared_ptr<HabitatFrameCache> frame_cache_;
  std::shared_ptr<DenseStereoTsdfReconstructor> tsdf_reconstructor_;
  LatestDisplayCapture* capture_display_;
};

VIO::CameraParams buildCameraParams(const VIO::CameraParams& template_params,
                                    const std::string& camera_id,
                                    const SharedParams& shared,
                                    const gtsam::Pose3& body_pose_cam) {
  VIO::CameraParams params = template_params;
  params.camera_id_ = camera_id;
  params.camera_model_ = VIO::CameraModel::PINHOLE;
  params.image_size_ = shared.imageSize();
  params.frame_rate_ = shared.camera_rate_hz_;
  params.intrinsics_ = {shared.fx_, shared.fy_, shared.cx_, shared.cy_};
  VIO::CameraParams::convertIntrinsicsVectorToMatrix(
      params.intrinsics_, &params.K_);
  params.body_Pose_cam_ = body_pose_cam;
  params.distortion_model_ = VIO::DistortionModel::RADTAN;
  params.distortion_coeff_ = {0.0, 0.0, 0.0, 0.0};
  VIO::CameraParams::convertDistortionVectorToMatrix(
      params.distortion_coeff_, &params.distortion_coeff_mat_);
  params.depth.valid = false;
  return params;
}

void applySharedParams(const SharedParams& shared, VIO::VioParams* params) {
  CHECK_NOTNULL(params);
  CHECK_EQ(params->camera_params_.size(), 2u);

  params->camera_params_.at(0) = buildCameraParams(
      params->camera_params_.at(0),
      "left_cam",
      shared,
      shared.left_camera_body_pose_);
  params->camera_params_.at(1) = buildCameraParams(
      params->camera_params_.at(1),
      "right_cam",
      shared,
      shared.right_camera_body_pose_);

  params->imu_params_.nominal_sampling_time_s_ = 1.0 / shared.imu_rate_hz_;
  params->imu_params_.n_gravity_ = shared.gravity_world_;

  VIO::OdometryParams odom_params;
  odom_params.body_Pose_ext_odom_ = shared.odom_body_pose_;
  odom_params.betweenRotationPrecision_ = shared.odom_rotation_precision_;
  odom_params.betweenTranslationPrecision_ = shared.odom_position_precision_;
  odom_params.velocityPrecision_ = shared.odom_velocity_precision_;
  odom_params.nominal_sampling_time_s_ = 1.0 / shared.odom_rate_hz_;
  odom_params.time_shift_s_ = 0.0;
  params->odom_params_ = odom_params;

  params->display_type_ = VIO::DisplayType::kMinimalRviz;
  params->parallel_run_ = true;
  if (!params->display_params_) {
    params->display_params_ =
        std::make_shared<VIO::DisplayParams>(VIO::DisplayType::kMinimalRviz);
  }
  params->display_params_->display_type_ = VIO::DisplayType::kMinimalRviz;
}

class HabitatKimeraViewer final : public Mn::Platform::Application {
 public:
  explicit HabitatKimeraViewer(const Arguments& arguments)
      : Mn::Platform::Application(
            arguments,
            Configuration{}
                .setTitle("Habitat Kimera Viewer")
                .setSize({1600, 720})
                .setWindowFlags(Configuration::WindowFlag::Resizable),
            GLConfiguration{}.setColorBufferSize(Mn::Vector4i(8, 8, 8, 8))),
        shared_params_(),
        frame_cache_(std::make_shared<HabitatFrameCache>()),
        pipeline_(nullptr),
        pipeline_spin_thread_(),
        pipeline_viz_thread_(),
        minimal_rviz_display_worker_(nullptr),
        logging_context_(),
        simulator_(nullptr),
        active_scene_graph_(nullptr),
        agent_body_node_(nullptr),
        sensor_rig_node_(nullptr),
        left_camera_params_(),
        right_camera_params_(),
        left_rgba_buffer_(),
        right_rgba_buffer_(),
        timeline_(),
        sim_time_sec_(0.0),
        last_camera_frame_sec_(-1.0),
        body_position_(0.0f, 0.0f, 0.0f),
        yaw_deg_(0.0),
        pitch_deg_(0.0),
        look_drag_active_(false),
        previous_mouse_point_(),
        skipped_bootstrap_frame_count_(0u),
        published_frame_count_(0u),
        next_frame_id_(0u),
        exit_requested_(false),
        motion_publisher_(1.0, gtsam::Vector3::Zero()) {
    setDefaultAssetPaths();
    readDefaultKimeraFlagfilesIfNeeded(arguments.argc, arguments.argv);

    int argc = arguments.argc;
    char** argv = arguments.argv;
    google::ParseCommandLineFlags(&argc, &argv, true);
    google::InitGoogleLogging(argv[0]);

    shared_params_ = SharedParams::load(FLAGS_habitat_shared_params_path);
    motion_publisher_ = SyntheticMotionPublisher(
        shared_params_.imu_rate_hz_, shared_params_.gravity_world_);

    VIO::VioParams vio_params(FLAGS_params_folder_path);
    applySharedParams(shared_params_, &vio_params);
    left_camera_params_ = vio_params.camera_params_.at(0);
    right_camera_params_ = vio_params.camera_params_.at(1);

    pipeline_ =
        std::make_shared<StereoImuPipelineHabitat>(vio_params, frame_cache_);

    Mn::GL::Renderer::enable(Mn::GL::Renderer::Feature::DepthTest);
    Mn::GL::Renderer::enable(Mn::GL::Renderer::Feature::FaceCulling);

    setupHabitatSimulator();
    initializeStartupPose();
    syncRigTransforms();

    // Start background workers only after Habitat startup succeeds, so a
    // failing scene/config initialization does not unwind across joinable
    // threads.
    pipeline_->registerShutdownCallback([this]() { exit_requested_ = true; });
    pipeline_spin_thread_ = std::thread([this]() {
      CHECK(pipeline_);
      pipeline_->spin();
    });
    pipeline_viz_thread_ = std::thread([this]() {
      CHECK(pipeline_);
      pipeline_->spinViz();
    });

    if (FLAGS_visualize && vio_params.display_params_ &&
        vio_params.display_params_->display_type_ ==
            VIO::DisplayType::kMinimalRviz) {
      minimal_rviz_display_worker_ = std::make_unique<MinimalRvizDisplayWorker>(
          vio_params.display_params_,
          [this]() { exit_requested_ = true; });
    }

    timeline_.start();
    setWindowTitle("Habitat Kimera Viewer @ " +
                   std::filesystem::path(
                       shared_params_.resolveHabitatScenePath())
                       .filename()
                       .string());
    redraw();
  }

  ~HabitatKimeraViewer() {
    if (minimal_rviz_display_worker_) {
      minimal_rviz_display_worker_->shutdown();
      minimal_rviz_display_worker_.reset();
    }
    if (pipeline_) {
      if (!pipeline_->isShutdown()) {
        pipeline_->shutdown();
      }
      if (pipeline_viz_thread_.joinable()) {
        pipeline_viz_thread_.join();
      }
      if (pipeline_spin_thread_.joinable()) {
        pipeline_spin_thread_.join();
      }
      pipeline_->saveDenseTsdfMesh();
    }
  }

 private:
  void drawEvent() override {
    timeline_.nextFrame();
    const double dt_sec =
        std::max(0.0, static_cast<double>(timeline_.previousFrameDuration()));
    sim_time_sec_ += dt_sec;

    applyInteractiveMotion(dt_sec);
    renderStereoToDefaultFramebuffer();
    publishMotionSamples();

    if (shouldPublishStereoFrame()) {
      cv::Mat left_bgr;
      cv::Mat right_bgr;
      if (readStereoBgrImages(&left_bgr, &right_bgr)) {
        publishStereoFrame(left_bgr, right_bgr);
      }
    }

    pumpMinimalRvizDisplay();

    // Habitat sensor render targets are offscreen; the window stays stale
    // unless we explicitly present the default framebuffer every frame.
    Mn::GL::defaultFramebuffer.bind();
    swapBuffers();

    if (exit_requested_.load() ||
        (FLAGS_habitat_max_frames >= 0 &&
         static_cast<int>(published_frame_count_) >= FLAGS_habitat_max_frames)) {
      exit_requested_ = true;
      exit(0);
      return;
    }

    redraw();
  }

  void viewportEvent(ViewportEvent& event) override {
    Mn::GL::defaultFramebuffer.setViewport({{}, event.framebufferSize()});
  }

  void keyPressEvent(KeyEvent& event) override {
    if (event.key() == Key::Esc) {
      exit_requested_ = true;
      exit(0);
      return;
    }
    if (event.key() == Key::H) {
      LOG(INFO) << "Controls: WASD move, Z/X down/up, arrow keys look, "
                   "left or right mouse drag look, Esc quit.";
      event.setAccepted();
      return;
    }
  }

  void pointerPressEvent(PointerEvent& event) override {
    if (event.pointer() == Pointer::MouseLeft ||
        event.pointer() == Pointer::MouseRight) {
      look_drag_active_ = true;
      previous_mouse_point_ = getMousePosition(event.position());
      event.setAccepted();
    }
  }

  void pointerReleaseEvent(PointerEvent& event) override {
    if (event.pointer() == Pointer::MouseLeft ||
        event.pointer() == Pointer::MouseRight) {
      look_drag_active_ = false;
      event.setAccepted();
    }
  }

  void pointerMoveEvent(PointerMoveEvent& event) override {
    if (!look_drag_active_) {
      return;
    }
    if (!(event.pointers() & Pointer::MouseLeft) &&
        !(event.pointers() & Pointer::MouseRight)) {
      return;
    }
    const Mn::Vector2 delta = event.relativePosition();
    yaw_deg_ -= static_cast<double>(delta.x());
    pitch_deg_ =
        std::clamp(pitch_deg_ - static_cast<double>(delta.y()), -89.0, 89.0);
    syncRigTransforms();
    previous_mouse_point_ = getMousePosition(event.position());
    event.setAccepted();
  }

  void scrollEvent(ScrollEvent& event) override {
    event.setAccepted();
  }

  void setupHabitatSimulator() {
    esp::sim::SimulatorConfiguration config;
    config.activeSceneName = shared_params_.resolveHabitatScenePath();
    config.sceneDatasetConfigFile = "default";
    config.enablePhysics = false;
    config.frustumCulling = true;
    config.requiresTextures = true;
    config.overrideSceneLightDefaults = true;
    config.sceneLightSetupKey = esp::DEFAULT_LIGHTING_KEY;

    auto metadata = std::make_shared<esp::metadata::MetadataMediator>(config);
    metadata->setSimulatorConfiguration(config);
    configurePbrOutput(metadata.get());
    simulator_ = esp::sim::Simulator::create_unique(config, metadata);
    installSceneLighting();
    active_scene_graph_ = &simulator_->getActiveSceneGraph();
    agent_body_node_ = &active_scene_graph_->getRootNode().createChild();
    sensor_rig_node_ = &agent_body_node_->createChild();

    esp::sensor::SensorSetup sensor_specs;
    sensor_specs.emplace_back(makeCameraSpec(
        kLeftCameraUuid, shared_params_.stereo_baseline_m_ * -0.5));
    sensor_specs.emplace_back(makeCameraSpec(
        kRightCameraUuid, shared_params_.stereo_baseline_m_ * 0.5));

    for (const auto& spec : sensor_specs) {
      simulator_->addSensorToObject(esp::RIGID_STAGE_ID, spec);
      auto sensor = active_scene_graph_->getRootNode().getNodeSensors().at(
          spec->uuid);
      sensor.get().node().setParent(sensor_rig_node_);
    }
    bindRenderTargets();
  }

  void configurePbrOutput(esp::metadata::MetadataMediator* metadata) {
    CHECK_NOTNULL(metadata);
    const auto& pbr_manager = metadata->getPbrShaderAttributesManager();
    CHECK(pbr_manager);

    const std::string source_handle =
        metadata->getCurrDefaultPbrAttributesHandle();
    auto pbr_config = pbr_manager->getObjectByHandle(source_handle);
    CHECK(pbr_config) << "Could not load Habitat PBR config: " << source_handle;

    const std::string override_handle = "kimera_habitat_display_pbr";
    pbr_config->setMapOutputToSRGB(shared_params_.pbr_map_output_to_srgb_);
    pbr_config->setUseDirectLightTonemap(
        shared_params_.pbr_use_direct_tonemap_);
    pbr_config->setTonemapExposure(shared_params_.pbr_tonemap_exposure_);
    pbr_config->setGamma(shared_params_.pbr_gamma_);

    const int pbr_id =
        pbr_manager->registerObject(pbr_config, override_handle, true);
    CHECK_NE(pbr_id, esp::ID_UNDEFINED)
        << "Failed to register Habitat display PBR config.";
    CHECK(metadata->setCurrDefaultPbrAttributesHandle(override_handle))
        << "Failed to activate Habitat display PBR config.";

    LOG(INFO) << "Configured Habitat display PBR output: handle="
              << override_handle
              << " map_output_to_srgb="
              << shared_params_.pbr_map_output_to_srgb_
              << " use_direct_tonemap="
              << shared_params_.pbr_use_direct_tonemap_
              << " tonemap_exposure="
              << shared_params_.pbr_tonemap_exposure_
              << " gamma=" << shared_params_.pbr_gamma_;
  }

  void installSceneLighting() {
    CHECK(simulator_);
    const Mn::Range3D scene_aabb = simulator_->getSceneAabb();
    esp::gfx::LightSetup bright_lights =
        esp::gfx::getLightsAtBoxCorners(scene_aabb, Mn::Color3{6.0f});
    // Add a mild overhead directional fill so narrow hallways and wall-adjacent
    // poses do not collapse into near-black views.
    bright_lights.push_back({Mn::Vector4{0.0f, -1.0f, 0.0f, 0.0f},
                             Mn::Color3{1.5f},
                             esp::gfx::LightPositionModel::Global});
    simulator_->setLightSetup(std::move(bright_lights),
                              esp::DEFAULT_LIGHTING_KEY);
    LOG(INFO) << "Installed bright Habitat scene lighting for AABB min=["
              << scene_aabb.min().x() << ", " << scene_aabb.min().y() << ", "
              << scene_aabb.min().z() << "] max=[" << scene_aabb.max().x()
              << ", " << scene_aabb.max().y() << ", "
              << scene_aabb.max().z() << "]";
  }

  void initializeStartupPose() {
    if (shared_params_.initial_body_position_m_) {
      body_position_ = *shared_params_.initial_body_position_m_;
      LOG(INFO) << "Using explicit Habitat initial body position from "
                << shared_params_.filepath_ << ": [" << body_position_.x()
                << ", " << body_position_.y() << ", " << body_position_.z()
                << "]";
    } else {
      initializeBodyPositionFromNavmesh();
    }

    if (shared_params_.initial_yaw_deg_) {
      yaw_deg_ = *shared_params_.initial_yaw_deg_;
    } else {
      yaw_deg_ = deriveStartupYawDeg(body_position_);
    }
    pitch_deg_ = shared_params_.initial_pitch_deg_.value_or(0.0);

    LOG(INFO) << "Habitat initial pose: position=[" << body_position_.x()
              << ", " << body_position_.y() << ", " << body_position_.z()
              << "], yaw_deg=" << yaw_deg_
              << ", pitch_deg=" << pitch_deg_;
  }

  void initializeBodyPositionFromNavmesh() {
    if (!simulator_) {
      return;
    }
    const auto pathfinder = simulator_->getPathFinder();
    if (!pathfinder || !pathfinder->isLoaded()) {
      LOG(WARNING) << "No Habitat navmesh loaded for scene "
                   << shared_params_.resolveHabitatScenePath()
                   << ". Keeping startup body position at the origin.";
      return;
    }

    int best_island = esp::ID_UNDEFINED;
    float best_island_radius = -1.0f;
    for (int island_index = 0; island_index < pathfinder->numIslands();
         ++island_index) {
      const float island_radius = pathfinder->islandRadius(island_index);
      if (island_radius > best_island_radius) {
        best_island_radius = island_radius;
        best_island = island_index;
      }
    }

    pathfinder->seed(7u);
    const Mn::Vector3 sample =
        pathfinder->getRandomNavigablePoint(64, best_island);
    if (!isFiniteVector(sample) || !pathfinder->isNavigable(sample)) {
      LOG(WARNING) << "Could not sample a valid Habitat startup point from the "
                      "navmesh. Keeping startup body position at the origin.";
      return;
    }

    body_position_ = sample;
    LOG(INFO) << "Sampled Habitat startup body position from navmesh island "
              << best_island << " (radius " << best_island_radius << ").";
  }

  double deriveStartupYawDeg(const Mn::Vector3& position) const {
    if (!simulator_) {
      return 0.0;
    }
    const auto pathfinder = simulator_->getPathFinder();
    if (!pathfinder || !pathfinder->isLoaded()) {
      return 0.0;
    }

    const auto bounds = pathfinder->bounds();
    Mn::Vector3 look_target = (bounds.first + bounds.second) * 0.5f;
    look_target.y() = position.y();
    const Mn::Vector3 forward = look_target - position;
    if (!isFiniteVector(forward) || forward.dot() < 1.0e-6f) {
      return 0.0;
    }
    return yawDegForForward(forward);
  }

  esp::sensor::CameraSensorSpec::ptr makeCameraSpec(const std::string& uuid,
                                                    const double x_offset_m) {
    auto spec = esp::sensor::CameraSensorSpec::create();
    spec->uuid = uuid;
    spec->sensorType = esp::sensor::SensorType::Color;
    spec->sensorSubType = esp::sensor::SensorSubType::Pinhole;
    spec->position = Mn::Vector3{
        static_cast<float>(x_offset_m), 0.0f, 0.0f};
    spec->orientation = Mn::Vector3{0.0f, 0.0f, 0.0f};
    spec->resolution =
        Mn::Vector2i(shared_params_.image_width_, shared_params_.image_height_)
            .flipped();
    spec->hfov = Mn::Deg{static_cast<float>(shared_params_.hfov_deg_)};
    spec->near = static_cast<float>(shared_params_.near_plane_m_);
    spec->far = static_cast<float>(shared_params_.far_plane_m_);
    return spec;
  }

  void bindRenderTargets() {
    for (auto& it : sensor_rig_node_->getSubtreeSensors()) {
      if (!it.second.get().isVisualSensor()) {
        continue;
      }
      auto& visual_sensor =
          static_cast<esp::sensor::VisualSensor&>(it.second.get());
      simulator_->getRenderer()->bindRenderTarget(visual_sensor);
    }
  }

  Mn::Vector3 filterBodyTranslation(const Mn::Vector3& start,
                                    const Mn::Vector3& desired_end) const {
    if (!simulator_) {
      return desired_end;
    }
    const auto pathfinder = simulator_->getPathFinder();
    if (!pathfinder || !pathfinder->isLoaded()) {
      return desired_end;
    }
    return pathfinder->tryStep(start, desired_end);
  }

  void applyInteractiveMotion(const double dt_sec) {
    const float move_step =
        static_cast<float>(shared_params_.move_speed_mps_ * dt_sec);
    const double look_step_deg = shared_params_.look_speed_deg_per_sec_ * dt_sec;

    const Mn::Matrix4 yaw_rotation =
        Mn::Matrix4::rotationY(Mn::Deg{static_cast<float>(yaw_deg_)});
    const Mn::Vector3 forward =
        yaw_rotation.transformVector(Mn::Vector3{0.0f, 0.0f, -1.0f});
    const Mn::Vector3 right =
        yaw_rotation.transformVector(Mn::Vector3{1.0f, 0.0f, 0.0f});
    bool moved_horizontally = false;
    Mn::Vector3 desired_body_position = body_position_;

    if (isKeyPressed(Key::W)) {
      desired_body_position += forward * move_step;
      moved_horizontally = true;
    }
    if (isKeyPressed(Key::S)) {
      desired_body_position -= forward * move_step;
      moved_horizontally = true;
    }
    if (isKeyPressed(Key::A)) {
      desired_body_position -= right * move_step;
      moved_horizontally = true;
    }
    if (isKeyPressed(Key::D)) {
      desired_body_position += right * move_step;
      moved_horizontally = true;
    }
    if (moved_horizontally) {
      body_position_ = filterBodyTranslation(body_position_, desired_body_position);
    }
    if (isKeyPressed(Key::X)) {
      body_position_.y() += move_step;
    }
    if (isKeyPressed(Key::Z)) {
      body_position_.y() -= move_step;
    }
    if (isKeyPressed(Key::Left)) {
      yaw_deg_ += look_step_deg;
    }
    if (isKeyPressed(Key::Right)) {
      yaw_deg_ -= look_step_deg;
    }
    if (isKeyPressed(Key::Up)) {
      pitch_deg_ = std::clamp(pitch_deg_ + look_step_deg, -89.0, 89.0);
    }
    if (isKeyPressed(Key::Down)) {
      pitch_deg_ = std::clamp(pitch_deg_ - look_step_deg, -89.0, 89.0);
    }
    syncRigTransforms();
  }

  void syncRigTransforms() {
    const Mn::Matrix4 body_transform =
        Mn::Matrix4::translation(body_position_) *
        Mn::Matrix4::rotationY(Mn::Deg{static_cast<float>(yaw_deg_)});
    agent_body_node_->setTransformation(body_transform);

    const Mn::Matrix4 rig_transform =
        Mn::Matrix4::translation(
            Mn::Vector3{0.0f, static_cast<float>(shared_params_.sensor_height_m_),
                        0.0f}) *
        Mn::Matrix4::rotationX(Mn::Deg{static_cast<float>(pitch_deg_)});
    sensor_rig_node_->setTransformation(rig_transform);
  }

  void renderStereoToDefaultFramebuffer() {
    Mn::GL::defaultFramebuffer.clear(Mn::GL::FramebufferClear::Color |
                                     Mn::GL::FramebufferClear::Depth);
    simulator_->drawObservation(kLeftCameraUuid);
    simulator_->drawObservation(kRightCameraUuid);

    auto* left_target = simulator_->getRenderTarget(kLeftCameraUuid);
    auto* right_target = simulator_->getRenderTarget(kRightCameraUuid);
    CHECK(left_target);
    CHECK(right_target);

    const Mn::Vector2i default_size =
        Mn::GL::defaultFramebuffer.viewport().size();
    const Mn::Range2Di left_area{{0, 0}, {default_size.x() / 2, default_size.y()}};
    const Mn::Range2Di right_area{
        {default_size.x() / 2, 0}, {default_size.x(), default_size.y()}};
    const Mn::Vector2i sensor_size(shared_params_.image_width_,
                                   shared_params_.image_height_);

    left_target->blitRgbaTo(Mn::GL::defaultFramebuffer,
                            aspectFitRect(left_area, sensor_size));
    right_target->blitRgbaTo(Mn::GL::defaultFramebuffer,
                             aspectFitRect(right_area, sensor_size));
  }

  void publishMotionSamples() {
    if (!pipeline_) {
      return;
    }
    const TimedPoseState state = currentPoseState();
    motion_publisher_.advance(
        state,
        [this](const VIO::ImuMeasurement& imu_measurement) {
          pipeline_->fillSingleImuQueue(imu_measurement);
        },
        [this](const VIO::ExternalOdomMeasurement& odom_measurement) {
          pipeline_->fillExternalOdomQueue(odom_measurement);
        });
  }

  bool shouldPublishStereoFrame() const {
    if (last_camera_frame_sec_ < 0.0) {
      return true;
    }
    return (sim_time_sec_ - last_camera_frame_sec_) >=
           (1.0 / shared_params_.camera_rate_hz_);
  }

  bool bootstrapFrameHasEnoughTexture(const cv::Mat& left_gray) {
    if (FLAGS_habitat_bootstrap_min_corners <= 0) {
      return true;
    }
    CHECK_EQ(left_gray.type(), CV_8UC1);

    std::vector<cv::Point2f> corners;
    cv::goodFeaturesToTrack(left_gray,
                            corners,
                            std::max(FLAGS_habitat_bootstrap_min_corners, 64),
                            0.001,
                            8.0,
                            cv::noArray(),
                            3,
                            false,
                            0.04);
    if (static_cast<int>(corners.size()) >= FLAGS_habitat_bootstrap_min_corners) {
      return true;
    }

    ++skipped_bootstrap_frame_count_;
    if (skipped_bootstrap_frame_count_ <= 5u ||
        skipped_bootstrap_frame_count_ % 30u == 0u) {
      cv::Scalar mean;
      cv::Scalar stddev;
      cv::meanStdDev(left_gray, mean, stddev);
      LOG(WARNING) << "Skipping Habitat bootstrap frame "
                   << skipped_bootstrap_frame_count_ << ": only "
                   << corners.size() << " corners in left image, need "
                   << FLAGS_habitat_bootstrap_min_corners
                   << ". Move camera until textured view visible."
                   << " mean=" << mean[0] << " stddev=" << stddev[0];
    }
    return false;
  }

  bool readStereoBgrImages(cv::Mat* left_bgr, cv::Mat* right_bgr) {
    CHECK_NOTNULL(left_bgr);
    CHECK_NOTNULL(right_bgr);
    auto* left_target = simulator_->getRenderTarget(kLeftCameraUuid);
    auto* right_target = simulator_->getRenderTarget(kRightCameraUuid);
    CHECK(left_target);
    CHECK(right_target);

    const Mn::Vector2i sensor_size = left_target->framebufferSize();
    const std::size_t rgba_bytes =
        static_cast<std::size_t>(sensor_size.x()) *
        static_cast<std::size_t>(sensor_size.y()) * 4u;
    if (left_rgba_buffer_.size() != rgba_bytes) {
      left_rgba_buffer_ = Cr::Containers::Array<char>{Cr::NoInit, rgba_bytes};
    }
    if (right_rgba_buffer_.size() != rgba_bytes) {
      right_rgba_buffer_ = Cr::Containers::Array<char>{Cr::NoInit, rgba_bytes};
    }

    Mn::MutableImageView2D left_view{
        Mn::PixelFormat::RGBA8Unorm, sensor_size, left_rgba_buffer_};
    Mn::MutableImageView2D right_view{
        Mn::PixelFormat::RGBA8Unorm, sensor_size, right_rgba_buffer_};
    left_target->readFrameRgba(left_view);
    right_target->readFrameRgba(right_view);

    const cv::Mat left_rgba(sensor_size.y(),
                            sensor_size.x(),
                            CV_8UC4,
                            left_rgba_buffer_.data());
    const cv::Mat right_rgba(sensor_size.y(),
                             sensor_size.x(),
                             CV_8UC4,
                             right_rgba_buffer_.data());
    cv::Mat left_rgba_flipped;
    cv::Mat right_rgba_flipped;
    cv::flip(left_rgba, left_rgba_flipped, 0);
    cv::flip(right_rgba, right_rgba_flipped, 0);
    cv::cvtColor(left_rgba_flipped, *left_bgr, cv::COLOR_RGBA2BGR);
    cv::cvtColor(right_rgba_flipped, *right_bgr, cv::COLOR_RGBA2BGR);
    return !left_bgr->empty() && !right_bgr->empty();
  }

  void publishStereoFrame(const cv::Mat& left_bgr, const cv::Mat& right_bgr) {
    CHECK(pipeline_);
    cv::Mat left_gray;
    cv::Mat right_gray;
    cv::cvtColor(left_bgr, left_gray, cv::COLOR_BGR2GRAY);
    cv::cvtColor(right_bgr, right_gray, cv::COLOR_BGR2GRAY);
    if (!bootstrapFrameHasEnoughTexture(left_gray)) {
      return;
    }

    const VIO::Timestamp timestamp = secToTimestampNs(sim_time_sec_);
    frame_cache_->store(timestamp, left_bgr, right_bgr);

    auto left_frame = std::make_unique<VIO::Frame>(
        next_frame_id_, timestamp, left_camera_params_, left_gray.clone());
    auto right_frame = std::make_unique<VIO::Frame>(
        next_frame_id_, timestamp, right_camera_params_, right_gray.clone());
    pipeline_->fillRightFrameQueue(std::move(right_frame));
    pipeline_->fillLeftFrameQueue(std::move(left_frame));

    ++next_frame_id_;
    ++published_frame_count_;
    last_camera_frame_sec_ = sim_time_sec_;
  }

  void pumpMinimalRvizDisplay() {
    if (!minimal_rviz_display_worker_) {
      return;
    }
    VIO::DisplayInputBase::UniquePtr latest_output =
        pipeline_ ? pipeline_->takeLatestDisplayInput() : nullptr;
    minimal_rviz_display_worker_->submit(std::move(latest_output));
  }

  TimedPoseState currentPoseState() const {
    TimedPoseState state;
    state.t_sec_ = sim_time_sec_;
    state.world_pose_ = habitatRigTransformToKimeraPose(
        sensor_rig_node_->absoluteTransformationMatrix());
    return state;
  }

  Mn::Range2Di aspectFitRect(const Mn::Range2Di& area,
                             const Mn::Vector2i& source_size) const {
    const Mn::Vector2i area_size = area.size();
    if (area_size.x() <= 0 || area_size.y() <= 0 || source_size.x() <= 0 ||
        source_size.y() <= 0) {
      return area;
    }

    const double source_aspect =
        static_cast<double>(source_size.x()) / source_size.y();
    const double area_aspect =
        static_cast<double>(area_size.x()) / area_size.y();

    Mn::Vector2i fitted_size = area_size;
    if (area_aspect > source_aspect) {
      fitted_size = {
          static_cast<int>(std::round(area_size.y() * source_aspect)),
          area_size.y()};
    } else {
      fitted_size = {
          area_size.x(),
          static_cast<int>(std::round(area_size.x() / source_aspect))};
    }

    const Mn::Vector2i min_corner =
        area.min() + (area_size - fitted_size) / 2;
    return {min_corner, min_corner + fitted_size};
  }

  Mn::Vector2i getMousePosition(const Mn::Vector2& mouse_position) const {
    const Mn::Vector2 scaling =
        Mn::Vector2{framebufferSize()} / Mn::Vector2{windowSize()};
    return Mn::Vector2i(mouse_position * scaling);
  }

 private:
  SharedParams shared_params_;
  std::shared_ptr<HabitatFrameCache> frame_cache_;
  std::shared_ptr<StereoImuPipelineHabitat> pipeline_;
  std::thread pipeline_spin_thread_;
  std::thread pipeline_viz_thread_;
  std::unique_ptr<MinimalRvizDisplayWorker> minimal_rviz_display_worker_;
  esp::logging::LoggingContext logging_context_;

  esp::sim::Simulator::ptr simulator_;
  esp::scene::SceneGraph* active_scene_graph_;
  esp::scene::SceneNode* agent_body_node_;
  esp::scene::SceneNode* sensor_rig_node_;

  VIO::CameraParams left_camera_params_;
  VIO::CameraParams right_camera_params_;
  Cr::Containers::Array<char> left_rgba_buffer_;
  Cr::Containers::Array<char> right_rgba_buffer_;

  Mn::Timeline timeline_;
  double sim_time_sec_;
  double last_camera_frame_sec_;
  Mn::Vector3 body_position_;
  double yaw_deg_;
  double pitch_deg_;
  bool look_drag_active_;
  Mn::Vector2i previous_mouse_point_;

  std::size_t skipped_bootstrap_frame_count_;
  std::size_t published_frame_count_;
  VIO::FrameId next_frame_id_;
  std::atomic_bool exit_requested_;
  SyntheticMotionPublisher motion_publisher_;
};

}  // namespace

MAGNUM_APPLICATION_MAIN(HabitatKimeraViewer)
