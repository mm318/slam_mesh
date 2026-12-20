#pragma once

#include <Eigen/Geometry>
#include <filesystem>
#include <opencv2/core.hpp>
#include <opencv2/core/affine.hpp>
#include <optional>
#include <string>

namespace slam_mesh {

struct Camera {
  int width = 640, height = 480;
  double fx = 415.69219381653056, fy = fx, cx = 320, cy = 240;
  double baseline = 0.1, rate = 20, z_min = 0.25, z_max = 10;

  void validate() const;
};

struct PipelineConfig {
  Camera camera;
  std::string pose_source = "basalt", depth_source = "neural",
              provider = "migraphx";
  std::string model, cache_dir, output_mesh;

  float voxel_size = 0.04f, sdf_trunc = 0.12f, min_weight = 3;
  int pixel_stride = 3, mesh_every = 5;
  bool space_carving = false;
  bool migraphx_fp16 = false;

  double imu_rate = 200, gyro_noise = 0.000282, accel_noise = 0.016;
  double gyro_bias_noise = 0.0001, accel_bias_noise = 0.001;
  double max_velocity = 15, max_accel_bias = 2, max_gyro_bias = 0.5;

  double min_translation = 0.01, min_rotation_deg = 0.5;
  int worker_threads = 4, feature_grid_size = 40, min_stereo_tracks = 12;
  int vio_max_states = 3, vio_max_keyframes = 7, motion_bootstrap_frames = 5;

  void validate() const;
};

PipelineConfig loadConfig(const std::string& path);
cv::Affine3d toCvPose(const Eigen::Matrix4d& pose);

}  // namespace slam_mesh
