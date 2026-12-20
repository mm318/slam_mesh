#include <basalt/imu/preintegration.h>
#include <vdbfusion/VDBVolume.h>

#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

#include "Config.hpp"
#include "Depth.hpp"
#include "Queue.hpp"
#include "Sensors.hpp"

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

    Eigen::Matrix4d upright_camera = Eigen::Matrix4d::Identity();
    upright_camera.block<3, 3>(0, 0) = Eigen::Vector3d(1, -1, -1).asDiagonal();
    Eigen::Matrix4d camera_world = habitatToZUp() * upright_camera;
    camera_world = (alignWorld(camera_world) * camera_world).eval();
    camera_world.block<3, 3>(0, 0) =
        Eigen::AngleAxisd(M_PI / 2, Eigen::Vector3d::UnitZ()).matrix() *
        camera_world.block<3, 3>(0, 0).eval();
    Eigen::Vector4d forward(0, 0, 2, 1);
    Eigen::Vector4d rotated = camera_world * forward;
    check(std::abs(rotated.x()) < 1e-9 && std::abs(rotated.y() - 2) < 1e-9,
          "90-degree gravity-aligned camera/world convention");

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

    PipelineConfig invalid;
    invalid.gyro_noise = 0;
    bool rejected_noise = false;
    try {
      invalid.validate();
    } catch (const std::exception&) {
      rejected_noise = true;
    }
    check(rejected_noise, "Zero IMU noise covariance must be rejected");

    SyntheticImu stationary(5000000);
    Eigen::Matrix4d stationary_pose = Eigen::Matrix4d::Identity();
    stationary_pose.block<3, 3>(0, 0) = Eigen::Vector3d(1, -1, -1).asDiagonal();
    std::optional<ImuSample> imu;
    for (int i = 0; i < 4; ++i)
      imu = stationary.sample(i * 5000000LL, stationary_pose);
    check(imu && (imu->accel - Eigen::Vector3d(0, -9.81, 0)).norm() < 1e-9 &&
              imu->gyro.norm() < 1e-9,
          "Stationary specific-force and gyro convention");

    SyntheticImu turn(5000000);
    double integrated_yaw = 0;
    int samples = 0;
    for (int i = -1; i <= 201; ++i) {
      const double t = i * .005;
      Eigen::Matrix4d camera = stationary_pose;
      camera.block<3, 3>(0, 0) =
          Eigen::AngleAxisd(t * M_PI / 2, Eigen::Vector3d::UnitY()).matrix() *
          stationary_pose.block<3, 3>(0, 0);
      if (auto s = turn.sample(i * 5000000LL, camera)) {
        check(std::abs(s->accel.norm() - 9.81) < 1e-9,
              "Rotating camera gravity norm");
        const double weight = samples == 0 || samples == 200 ? .5 : 1;
        integrated_yaw += -s->gyro.y() * .005 * weight;
        ++samples;
      }
    }
    check(samples == 201 && std::abs(integrated_yaw - M_PI / 2) < 1e-9,
          "Gyro must integrate to a positive 90-degree yaw");

    // A rotating IMU with a stationary origin must not acquire translation.
    // Exercise Basalt's actual midpoint propagation, not a second
    // implementation.
    basalt::PoseVelState<double> inertial_state;
    inertial_state.t_ns = 0;
    inertial_state.T_w_i = Sophus::SE3d();
    inertial_state.vel_w_i.setZero();
    std::optional<ImuSample> previous;
    for (int i = 0; i <= 200; ++i) {
      const double angle = i * .005 * M_PI / 2;
      ImuSample raw;
      raw.timestamp_ns = i * 5000000LL;
      const Eigen::Matrix3d rotation =
          Eigen::AngleAxisd(angle, Eigen::Vector3d::UnitX()).matrix();
      raw.accel = rotation.transpose() * Eigen::Vector3d(0, 0, 9.81);
      raw.gyro = Eigen::Vector3d(M_PI / 2, 0, 0);
      if (previous) {
        const auto interval = preintegrationSample(*previous, raw);
        basalt::ImuData<double> data;
        data.t_ns = interval.timestamp_ns;
        data.accel = interval.accel;
        data.gyro = interval.gyro;
        basalt::PoseVelState<double> next;
        basalt::IntegratedImuMeasurement<double>::propagateState(inertial_state,
                                                                 data, next);
        const double dt = (next.t_ns - inertial_state.t_ns) * 1e-9;
        next.T_w_i.translation() += Eigen::Vector3d(0, 0, -9.81) * dt * dt / 2;
        next.vel_w_i += Eigen::Vector3d(0, 0, -9.81) * dt;
        inertial_state = next;
      }
      previous = raw;
    }
    check(
        inertial_state.T_w_i.translation().norm() < 0.0001 &&
            inertial_state.vel_w_i.norm() < 0.0001,
        "Rotating stationary IMU produced false translation from sample phase");

    SyntheticImu accelerating(5000000);
    for (int i = 0; i < 8; ++i) {
      const double t = i * .005;
      auto camera = stationary_pose;
      camera(0, 3) = 0.5 * 2 * t * t;
      if (auto s = accelerating.sample(i * 5000000LL, camera))
        check((s->accel - Eigen::Vector3d(2, -9.81, 0)).norm() < 1e-8,
              "Accelerometer timestamps and body/world acceleration transform");
    }

    bool rejected_gap = false;
    try {
      stationary.sample(30000000LL, stationary_pose);
    } catch (const std::exception&) {
      rejected_gap = true;
    }
    check(rejected_gap, "Missing IMU ticks must be rejected");

    const Eigen::Matrix4d upright = habitatToZUp() * stationary_pose;
    const Eigen::Matrix4d aligned = alignWorld(upright) * upright;
    check(
        (aligned.block<3, 1>(0, 2) - Eigen::Vector3d::UnitX()).norm() < 1e-9 &&
            (aligned.block<3, 1>(0, 1) + Eigen::Vector3d::UnitZ()).norm() <
                1e-9,
        "Gravity-preserving camera/world alignment");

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
