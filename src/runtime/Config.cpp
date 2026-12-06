#include "Config.hpp"

#include <yaml-cpp/yaml.h>

#include <cmath>
#include <stdexcept>
namespace slam_mesh {
void Camera::validate() const {
  if (width <= 0 || height <= 0 || width % 32 || height % 32 ||
      !std::isfinite(fx) || !std::isfinite(fy) || !std::isfinite(cx) ||
      !std::isfinite(cy) || !std::isfinite(baseline) || !std::isfinite(rate) ||
      !std::isfinite(z_min) || !std::isfinite(z_max) || fx <= 0 || fy <= 0 ||
      baseline <= 0 || rate <= 0 || z_min <= 0 || z_max <= z_min)
    throw std::runtime_error(
        "Invalid stereo calibration: positive geometry and dimensions "
        "divisible by 32 required");
}
PipelineConfig loadConfig(const std::string& path) {
  auto n = YAML::LoadFile(path);
  PipelineConfig p;
  const auto c = n["camera"];
  p.camera.width = c["width"].as<int>();
  p.camera.height = c["height"].as<int>();
  p.camera.fx = c["fx"].as<double>();
  p.camera.fy = c["fy"].as<double>();
  p.camera.cx = c["cx"].as<double>();
  p.camera.cy = c["cy"].as<double>();
  p.camera.baseline = c["baseline_m"].as<double>();
  p.camera.rate = c["rate_hz"].as<double>();
  p.camera.z_min = c["z_min_m"].as<double>();
  p.camera.z_max = c["z_max_m"].as<double>();
  p.pose_source = n["pose_source"].as<std::string>(p.pose_source);
  p.depth_source = n["depth_source"].as<std::string>(p.depth_source);
  p.provider = n["provider"].as<std::string>(p.provider);
  p.migraphx_fp16 = n["migraphx_fp16_enable"].as<bool>(p.migraphx_fp16);
  const auto base = std::filesystem::absolute(path).parent_path();
  auto resolve = [&](const char* key, const char* fallback) {
    auto v = std::filesystem::path(n[key].as<std::string>(fallback));
    return v.empty()
               ? std::string()
               : (v.is_absolute() ? v : base / v).lexically_normal().string();
  };
  p.model = resolve("model", "");
  p.vocabulary = resolve("vocabulary", "");
  p.cache_dir = resolve("cache_dir", "../../build/migraphx-cache");
  p.output_mesh = resolve("output_mesh", "../../build/scene.ply");
  const auto m = n["mapping"];
  p.voxel_size = m["voxel_size_m"].as<float>(p.voxel_size);
  p.sdf_trunc = m["sdf_trunc_m"].as<float>(p.sdf_trunc);
  p.min_weight = m["min_weight"].as<float>(p.min_weight);
  p.space_carving = m["space_carving"].as<bool>(p.space_carving);
  p.pixel_stride = m["pixel_stride"].as<int>(p.pixel_stride);
  p.mesh_every = m["mesh_every"].as<int>(p.mesh_every);
  p.camera.validate();
  if (!std::isfinite(p.voxel_size) || !std::isfinite(p.sdf_trunc) ||
      !std::isfinite(p.min_weight) || p.voxel_size <= 0 ||
      p.sdf_trunc < p.voxel_size || p.min_weight < 0 || p.pixel_stride < 1 ||
      p.mesh_every < 1)
    throw std::runtime_error("Invalid mapping parameters");
  return p;
}
Eigen::Matrix4d cameraToDisplay(const Eigen::Matrix4d& pose) {
  // Stella's initial OpenCV camera frame -> Z-up display frame.
  Eigen::Matrix4d basis = Eigen::Matrix4d::Identity();
  basis.block<3, 3>(0, 0) << 0, 0, 1, -1, 0, 0, 0, -1, 0;
  return basis * pose;
}
cv::Affine3d toCvPose(const Eigen::Matrix4d& p) {
  cv::Matx44d m;
  for (int r = 0; r < 4; ++r)
    for (int c = 0; c < 4; ++c) m(r, c) = p(r, c);
  return cv::Affine3d(m);
}
}  // namespace slam_mesh
