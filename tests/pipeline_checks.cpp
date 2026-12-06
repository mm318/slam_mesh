#include <vdbfusion/VDBVolume.h>

#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

#include "Config.hpp"
#include "Depth.hpp"
#include "Queue.hpp"
using namespace slam_mesh;
void check(bool v, const char* text) {
  if (!v) throw std::runtime_error(text);
}
int main() {
  try {
    Camera c;
    c.validate();
    cv::Mat disparity(c.height, c.width, CV_32F,
                      cv::Scalar(c.fx * c.baseline / 2));
    disparity.at<float>(0, 0) = 0;
    disparity.at<float>(0, 1) = std::numeric_limits<float>::quiet_NaN();
    disparity.at<float>(0, 2) = -1;
    auto depth = disparityToDepth(disparity, c);
    check(depth.at<float>(0, 0) == 0 && depth.at<float>(0, 1) == 0 &&
              depth.at<float>(0, 2) == 0,
          "invalid disparity masking");
    check(std::abs(depth.at<float>(c.height / 2, c.width / 2) - 2) < 1e-6,
          "metric scale");
    auto points = unproject(depth, c, 8);
    check(!points.empty(), "plane unprojection");
    for (auto& p : points)
      check(std::abs(p.z() - 2) < 1e-6 && p.allFinite(), "planar geometry");
    Eigen::Matrix4d pose = Eigen::Matrix4d::Identity();
    pose.block<3, 3>(0, 0) =
        Eigen::AngleAxisd(M_PI / 2, Eigen::Vector3d::UnitY()).matrix();
    Eigen::Vector4d forward(0, 0, 2, 1);
    auto rotated = cameraToDisplay(pose) * forward;
    check(std::abs(rotated.x()) < 1e-9 && std::abs(rotated.y() + 2) < 1e-9,
          "90-degree pose/display convention");
    cv::Mat bgr(1, 1, CV_8UC3, cv::Scalar(0, 0, 255));
    auto rgb = normalizedRgb(bgr);
    check(std::abs(rgb[0] - (255 - 123.675) / 58.395) < 1e-5 &&
              std::abs(rgb[2] + 103.53 / 57.375) < 1e-5,
          "RGB NCHW normalization");
    Queue<int> mailbox(1, true);
    check(mailbox.push(1) && mailbox.push(2), "mailbox overwrite");
    mailbox.close();
    check(mailbox.pop() == 2 && !mailbox.pop(), "mailbox drain/close");
    Queue<int> fifo(2);
    check(fifo.push(1) && fifo.push(2) && !fifo.push(3),
          "tracking queue capacity");
    fifo.close();
    check(fifo.pop() == 1 && fifo.pop() == 2 && !fifo.pop(), "tracking FIFO");
    vdbfusion::VDBVolume volume(0.05f, 0.15f, false);
    for (int i = 0; i < 4; ++i)
      volume.Integrate(points, Eigen::Vector3d::Zero().eval(),
                       [](float) { return 1.f; });
    auto [vertices, triangles] = volume.ExtractTriangleMesh(false, 1.0f);
    check(!vertices.empty() && !triangles.empty(), "VDBFusion plane meshing");
    for (auto& p : vertices)
      check(std::abs(p.z() - 2) < 0.1, "TSDF plane accuracy");
    std::cout
        << "Projection, pose, preprocessing, queue, and TSDF checks passed\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
