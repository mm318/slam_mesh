#include "Depth.hpp"
#include "StartupProgress.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <stdexcept>

namespace slam_mesh {

std::vector<float> normalizedRgb(const cv::Mat& bgr) {
  if (bgr.type() != CV_8UC3)
    throw std::runtime_error("Neural stereo requires BGR8 input");

  const std::array<float, 3> mean{123.675f, 116.28f, 103.53f},
      stddev{58.395f, 57.12f, 57.375f};
  const size_t pixels = bgr.total();
  std::vector<float> result(3 * pixels);

  for (int y = 0; y < bgr.rows; ++y)
    for (int x = 0; x < bgr.cols; ++x)
      for (int c = 0; c < 3; ++c)
        result[c * pixels + y * bgr.cols + x] =
            (bgr.at<cv::Vec3b>(y, x)[2 - c] - mean[c]) / stddev[c];

  return result;
}

cv::Mat disparityToDepth(const cv::Mat& d, const Camera& c) {
  if (d.type() != CV_32FC1 || d.size() != cv::Size(c.width, c.height))
    throw std::runtime_error("Invalid disparity dimensions/type");

  cv::Mat z(d.size(), CV_32F, cv::Scalar(0));
  for (int y = 0; y < d.rows; ++y)
    for (int x = 0; x < d.cols; ++x) {
      float v = d.at<float>(y, x);
      if (!std::isfinite(v) || v <= 0) continue;
      float depth = c.fx * c.baseline / v;
      if (std::isfinite(depth) && depth >= c.z_min && depth <= c.z_max)
        z.at<float>(y, x) = depth;
    }

  return z;
}

std::vector<Eigen::Vector3d> unproject(const cv::Mat& z, const Camera& c,
                                       int stride) {
  if (stride < 1 || z.type() != CV_32FC1 ||
      z.size() != cv::Size(c.width, c.height))
    throw std::runtime_error("Invalid metric depth input");

  std::vector<Eigen::Vector3d> result;
  result.reserve(z.total() / (stride * stride));

  for (int y = 0; y < z.rows; y += stride)
    for (int x = 0; x < z.cols; x += stride) {
      const float v = z.at<float>(y, x);
      if (!std::isfinite(v) || v < c.z_min || v > c.z_max) continue;
      result.emplace_back((x - c.cx) * v / c.fx, (y - c.cy) * v / c.fy, v);
    }

  return result;
}

NeuralDepth::NeuralDepth(const PipelineConfig& p) : camera_(p.camera) {
  StartupProgress progress(
      "Loading stereo depth model on " +
      (p.provider == "migraphx"
           ? std::string("MIGraphX GPU (") + (p.migraphx_fp16 ? "FP16)" : "FP32)")
           : p.provider));

  if (!std::filesystem::is_regular_file(p.model))
    throw std::runtime_error("Fast-FoundationStereo ONNX model missing: " +
                             p.model);

  Ort::SessionOptions options;
  options.SetIntraOpNumThreads(2);
  options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);

  if (p.provider == "migraphx") {
    // Use MIOpen/rocBLAS GPU kernels by default on the target Radeon 890M.
    // The optional rocMLIR kernel tuner can stall during startup. An explicit
    // environment value of 0 allows opting back into that compilation path.
    if (std::getenv("MIGRAPHX_DISABLE_MLIR") == nullptr &&
        ::setenv("MIGRAPHX_DISABLE_MLIR", "1", 0) != 0)
      throw std::runtime_error("Could not configure the MIGraphX GPU compiler");
    const bool disable_mlir =
        std::string(std::getenv("MIGRAPHX_DISABLE_MLIR")) != "0";

    const auto providers = Ort::GetAvailableProviders();
    if (std::find(providers.begin(), providers.end(),
                  "MIGraphXExecutionProvider") == providers.end())
      throw std::runtime_error(
          "This ONNX Runtime has no MIGraphXExecutionProvider; install an AMD "
          "MIGraphX-enabled C++ runtime (CPU fallback is disabled)");

    std::filesystem::create_directories(p.cache_dir);

    // Separate cached exports and GPU compilation paths.
    auto identity = std::to_string(std::filesystem::file_size(p.model)) + "-" +
                    std::to_string(std::filesystem::last_write_time(p.model)
                                       .time_since_epoch()
                                       .count()) +
                    (disable_mlir ? "-no-mlir" : "-mlir");
    identity += p.migraphx_fp16 ? "-fp16" : "-fp32";
    const auto model_cache =
        (std::filesystem::path(p.cache_dir) / identity).string();
    std::filesystem::create_directories(model_cache);
    std::osyncstream(std::cout)
        << "[startup] GPU graph cache: " << model_cache
        << "; uncached kernels may take several minutes to compile." << std::endl;

    // Dictionary options avoid the legacy MIGraphX struct ABI and let the EP
    // manage compilation-cache filenames for its graph partitions.
    options.AppendExecutionProvider(
        "MIGraphX", {{"device_id", "0"},
                     {"migraphx_fp16_enable", p.migraphx_fp16 ? "1" : "0"},
                     {"migraphx_model_cache_dir", model_cache}});
    options.AddConfigEntry("session.disable_cpu_ep_fallback", "1");
  } else if (p.provider != "cpu")
    throw std::runtime_error(
        "provider must be migraphx or explicit debug provider cpu");

  session_ = Ort::Session(env_, p.model.c_str(), options);
  if (session_.GetInputCount() != 2 || session_.GetOutputCount() != 1)
    throw std::runtime_error(
        "Expected single-graph FFS with two inputs and one output");

  Ort::AllocatorWithDefaultOptions alloc;
  const std::vector<int64_t> expected{1, 3, camera_.height, camera_.width};
  for (size_t i = 0; i < 2; ++i) {
    auto name = session_.GetInputNameAllocated(i, alloc);
    if (std::string(name.get()) != (i == 0 ? "left_image" : "right_image"))
      throw std::runtime_error("Unexpected FFS input name");
    auto info = session_.GetInputTypeInfo(i);
    auto tensor = info.GetTensorTypeAndShapeInfo();
    if (tensor.GetShape() != expected ||
        tensor.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT)
      throw std::runtime_error(
          "FFS model must have static float32 NCHW inputs matching "
          "calibration");
  }

  auto info = session_.GetOutputTypeInfo(0);
  auto tensor = info.GetTensorTypeAndShapeInfo();
  if (tensor.GetShape() !=
          std::vector<int64_t>{1, 1, camera_.height, camera_.width} ||
      tensor.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT)
    throw std::runtime_error("Expected float32 disparity output [1,1,H,W]");
  auto name = session_.GetOutputNameAllocated(0, alloc);
  if (std::string(name.get()) != "disparity")
    throw std::runtime_error("Unexpected FFS output name");
}

cv::Mat NeuralDepth::estimate(const cv::Mat& left, const cv::Mat& right) {
  if (left.size() != cv::Size(camera_.width, camera_.height) ||
      right.size() != left.size())
    throw std::runtime_error("Stereo frame dimensions changed");

  auto l = normalizedRgb(left), r = normalizedRgb(right);
  const std::array<int64_t, 4> shape{1, 3, camera_.height, camera_.width};
  auto mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  std::array<Ort::Value, 2> inputs{
      Ort::Value::CreateTensor<float>(mem, l.data(), l.size(), shape.data(), 4),
      Ort::Value::CreateTensor<float>(mem, r.data(), r.size(), shape.data(),
                                      4)};
  const char* names[]{"left_image", "right_image"};
  const char* outputs[]{"disparity"};

  auto result = session_.Run(Ort::RunOptions{nullptr}, names, inputs.data(), 2,
                             outputs, 1);
  cv::Mat disparity(camera_.height, camera_.width, CV_32F,
                    result[0].GetTensorMutableData<float>());
  return disparityToDepth(disparity, camera_);
}

}  // namespace slam_mesh
