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
  std::string pose_source = "stella", depth_source = "neural",
              provider = "migraphx";
  std::string model, vocabulary, cache_dir, output_mesh;
  float voxel_size = 0.04f, sdf_trunc = 0.12f, min_weight = 3;
  int pixel_stride = 3, mesh_every = 5;
  bool space_carving = false;
  bool migraphx_fp16 = false;
};
PipelineConfig loadConfig(const std::string& path);
Eigen::Matrix4d cameraToDisplay(const Eigen::Matrix4d& camera_pose);
cv::Affine3d toCvPose(const Eigen::Matrix4d& pose);
}  // namespace slam_mesh
