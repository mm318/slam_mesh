#pragma once

#include <onnxruntime_cxx_api.h>

#include <vector>

#include "Config.hpp"

namespace slam_mesh {

std::vector<float> normalizedRgb(const cv::Mat& bgr);
cv::Mat disparityToDepth(const cv::Mat& disparity, const Camera& camera);
std::vector<Eigen::Vector3d> unproject(const cv::Mat& depth,
                                       const Camera& camera, int stride);

class NeuralDepth {
 public:
  explicit NeuralDepth(const PipelineConfig& config);
  cv::Mat estimate(const cv::Mat& left, const cv::Mat& right);

 private:
  Camera camera_;
  Ort::Env env_{ORT_LOGGING_LEVEL_WARNING, "stereo-mesh"};
  Ort::Session session_{nullptr};
};

}  // namespace slam_mesh
