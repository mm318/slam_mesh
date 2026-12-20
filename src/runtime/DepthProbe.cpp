#include <chrono>
#include <iostream>
#include <opencv2/imgcodecs.hpp>

#include "Depth.hpp"

int main(int argc, char** argv) {
  try {
    if (argc < 5)
      throw std::runtime_error(
          "Usage: depth_probe config model left.png right.png [cpu|migraphx] "
          "[depth.yml.gz]");

    auto p = slam_mesh::loadConfig(argv[1]);
    p.model = argv[2];
    if (argc > 5) p.provider = argv[5];

    auto load_start = std::chrono::steady_clock::now();
    slam_mesh::NeuralDepth depth(p);
    const auto load_ms = std::chrono::duration<double, std::milli>(
                             std::chrono::steady_clock::now() - load_start)
                             .count();

    auto left = cv::imread(argv[3]), right = cv::imread(argv[4]);
    auto start = std::chrono::steady_clock::now();
    auto z = depth.estimate(left, right);
    auto points = slam_mesh::unproject(z, p.camera, p.pixel_stride);
    std::cout << "Valid points=" << points.size() << " center_depth="
              << z.at<float>(p.camera.height / 2, p.camera.width / 2)
              << " init_ms=" << load_ms << " latency_ms="
              << std::chrono::duration<double, std::milli>(
                     std::chrono::steady_clock::now() - start)
                     .count()
              << '\n';

    if (argc > 6) {
      cv::FileStorage output(argv[6], cv::FileStorage::WRITE);
      if (!output.isOpened())
        throw std::runtime_error("Cannot write depth output");
      output << "depth" << z;
    }

    return points.empty() ? 1 : 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
