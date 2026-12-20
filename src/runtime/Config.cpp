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
  p.cache_dir = resolve("cache_dir", "../../build/migraphx-cache");
  p.output_mesh = resolve("output_mesh", "../../build/scene.ply");

  const auto m = n["mapping"];
  p.voxel_size = m["voxel_size_m"].as<float>(p.voxel_size);
  p.sdf_trunc = m["sdf_trunc_m"].as<float>(p.sdf_trunc);
  p.min_weight = m["min_weight"].as<float>(p.min_weight);
  p.space_carving = m["space_carving"].as<bool>(p.space_carving);
  p.pixel_stride = m["pixel_stride"].as<int>(p.pixel_stride);
  p.mesh_every = m["mesh_every"].as<int>(p.mesh_every);

  const auto vio = n["vio"] ? n["vio"] : YAML::Node(YAML::NodeType::Map);
  p.imu_rate = vio["imu_rate_hz"].as<double>(p.imu_rate);
  p.gyro_noise = vio["gyro_noise_std"].as<double>(p.gyro_noise);
  p.accel_noise = vio["accel_noise_std"].as<double>(p.accel_noise);
  p.gyro_bias_noise = vio["gyro_bias_std"].as<double>(p.gyro_bias_noise);
  p.accel_bias_noise = vio["accel_bias_std"].as<double>(p.accel_bias_noise);
  p.max_velocity = vio["max_velocity_mps"].as<double>(p.max_velocity);
  p.max_accel_bias = vio["max_accel_bias"].as<double>(p.max_accel_bias);
  p.max_gyro_bias = vio["max_gyro_bias"].as<double>(p.max_gyro_bias);
  p.feature_grid_size = vio["feature_grid_size"].as<int>(p.feature_grid_size);
  p.min_stereo_tracks = vio["min_stereo_tracks"].as<int>(p.min_stereo_tracks);
  p.vio_max_states = vio["max_states"].as<int>(p.vio_max_states);
  p.vio_max_keyframes = vio["max_keyframes"].as<int>(p.vio_max_keyframes);

  p.worker_threads = n["worker_threads"].as<int>(p.worker_threads);

  p.min_translation = m["min_translation_m"].as<double>(p.min_translation);
  p.min_rotation_deg = m["min_rotation_deg"].as<double>(p.min_rotation_deg);
  p.motion_bootstrap_frames =
      m["bootstrap_frames"].as<int>(p.motion_bootstrap_frames);

  p.validate();
  return p;
}

void PipelineConfig::validate() const {
  camera.validate();

  for (double value :
       {imu_rate, gyro_noise, accel_noise, gyro_bias_noise, accel_bias_noise,
        max_velocity, max_accel_bias, max_gyro_bias})
    if (!std::isfinite(value) || value <= 0)
      throw std::runtime_error(
          "VIO rate, noise, and health bounds must be positive and finite");

  if (imu_rate < camera.rate * 2 || imu_rate > 1000 || worker_threads < 1 ||
      feature_grid_size < 8 || min_stereo_tracks < 4 || vio_max_states < 2 ||
      vio_max_keyframes < 2 || motion_bootstrap_frames < 1 ||
      !std::isfinite(min_translation) || !std::isfinite(min_rotation_deg) ||
      min_translation < 0 || min_rotation_deg < 0)
    throw std::runtime_error("Invalid VIO or motion-gate configuration");

  if (!std::isfinite(voxel_size) || !std::isfinite(sdf_trunc) ||
      !std::isfinite(min_weight) || voxel_size <= 0 || sdf_trunc < voxel_size ||
      min_weight < 0 || pixel_stride < 1 || mesh_every < 1)
    throw std::runtime_error("Invalid mapping parameters");
}

cv::Affine3d toCvPose(const Eigen::Matrix4d& p) {
  cv::Matx44d m;
  for (int r = 0; r < 4; ++r)
    for (int c = 0; c < 4; ++c) m(r, c) = p(r, c);
  return cv::Affine3d(m);
}

}  // namespace slam_mesh
