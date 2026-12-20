#include <chrono>
#include <condition_variable>
#include <iostream>
#include <limits>
#include <mutex>
#include <opencv2/imgproc.hpp>
#include <stdexcept>
#include <thread>

#include "BasaltTracker.hpp"
#include "Pipeline.hpp"

using namespace slam_mesh;
using namespace std::chrono_literals;

namespace {

void check(bool value, const char* message) {
  if (!value) throw std::runtime_error(message);
}

template <class Predicate>
void waitFor(Pipeline& pipeline, Predicate ready, const char* message) {
  const auto deadline = std::chrono::steady_clock::now() + 15s;
  while (!ready()) {
    if (!pipeline.error().empty()) throw std::runtime_error(pipeline.error());
    check(std::chrono::steady_clock::now() < deadline, message);
    std::this_thread::sleep_for(2ms);
  }
}

// Render two frontoparallel textured surfaces at different metric depths.
// Camera motion changes image coordinates and the IMU trajectory together.
class StereoSource {
 public:
  explicit StereoSource(const Camera& camera) : camera_(camera) {
    texture_ = cv::Mat(camera.height, camera.width, CV_8UC3);
    cv::RNG random(42);
    random.fill(texture_, cv::RNG::UNIFORM, 0, 256);
    cv::GaussianBlur(texture_, texture_, cv::Size(3, 3), 0.7);
    imu_.sample(0, pose(0));
  }

  Eigen::Matrix4d pose(double t) const {
    Eigen::Matrix4d result = Eigen::Matrix4d::Identity();
    result.block<3, 3>(0, 0) = Eigen::Vector3d(1, -1, -1).asDiagonal();
    // One smooth, small lateral excursion after a stationary initialization.
    const double phase = std::clamp((t - 1.5) / 2, 0.0, 1.0);
    result(0, 3) = 0.15 * (1 - std::cos(2 * M_PI * phase)) / 2;
    return result;
  }

  StereoFrame next(bool blank = false, uint8_t marker = 0, bool reset = false) {
    ++frame_index_;
    StereoFrame frame;
    frame.timestamp_ns = frame_index_ * 50000000LL;
    frame.reset = reset;
    const double x = pose(frame.timestamp_ns * 1e-9)(0, 3);
    frame.left = cv::Mat(texture_.size(), texture_.type());
    frame.right = cv::Mat(texture_.size(), texture_.type());
    frame.metric_depth = cv::Mat(texture_.size(), CV_32F);
    for (int half = 0; half < 2; ++half) {
      const double disparity = half ? 32 : 16;
      const double depth = camera_.fx * camera_.baseline / disparity;
      const cv::Rect area(0, half * camera_.height / 2, camera_.width,
                          camera_.height / 2);
      for (int right = 0; right < 2; ++right) {
        cv::Mat affine = (cv::Mat_<double>(2, 3) << 1, 0,
                          -camera_.fx * x / depth - right * disparity, 0, 1, 0);
        cv::Mat warped;
        cv::warpAffine(texture_(area), warped, affine, area.size(),
                       cv::INTER_LINEAR, cv::BORDER_REFLECT);
        warped.copyTo((right ? frame.right : frame.left)(area));
      }
      frame.metric_depth(area).setTo(depth);
    }

    if (blank) {
      frame.left.setTo(cv::Scalar(marker, marker, marker));
      frame.right.setTo(cv::Scalar(marker, marker, marker));
    } else {
      frame.left.at<cv::Vec3b>(0, 0) = cv::Vec3b(marker, marker, marker);
      frame.right.at<cv::Vec3b>(0, 0) = cv::Vec3b(marker, marker, marker);
    }

    while (imu_time_ < frame.timestamp_ns + 10000000LL) {
      imu_time_ += 5000000LL;
      if (auto sample = imu_.sample(imu_time_, pose(imu_time_ * 1e-9)))
        frame.imu.push_back(*sample);
    }

    // Any accidental ground-truth use in the Basalt path must fail this test.
    frame.ground_truth.setConstant(std::numeric_limits<double>::quiet_NaN());
    return frame;
  }

 private:
  Camera camera_;
  cv::Mat texture_;
  SyntheticImu imu_{5000000};
  int64_t imu_time_ = 0, frame_index_ = 0;
};

}  // namespace

int main() {
  try {
    PipelineConfig config;
    config.depth_source = "simulator";
    config.pixel_stride = 4;
    config.min_weight = 1;
    config.mesh_every = 1;

    for (int invalid_case = 0; invalid_case < 4; ++invalid_case) {
      StereoSource invalid_source(config.camera);
      auto frame = invalid_source.next();
      if (invalid_case == 0) std::swap(frame.imu[0], frame.imu[1]);
      if (invalid_case == 1) frame.imu.erase(frame.imu.begin() + 2);
      if (invalid_case == 2) frame.imu.back().timestamp_ns = frame.timestamp_ns;
      if (invalid_case == 3) frame.right = cv::Mat(32, 32, CV_8UC3);
      BasaltTracker tracker(
          config, [](VioOutput) {}, [](const std::string&) {});
      bool rejected = false;
      try {
        tracker.submit(std::move(frame));
      } catch (const std::exception&) {
        rejected = true;
      }
      check(rejected, "Invalid calibration or IMU timing was accepted");
    }

    {
      tbb::global_control cap(tbb::global_control::max_allowed_parallelism, 4);
      std::mutex mutex;
      std::condition_variable changed;
      std::optional<VioOutput> output;
      std::string failure;
      BasaltTracker tracker(
          config,
          [&](VioOutput result) {
            std::lock_guard lock(mutex);
            output = std::move(result);
            changed.notify_all();
          },
          [&](const std::string& message) {
            std::lock_guard lock(mutex);
            failure = message;
            changed.notify_all();
          });
      StereoSource source(config.camera);
      for (int i = 0; i < 40; ++i) {
        auto frame = source.next();
        const auto timestamp = frame.timestamp_ns;
        tracker.submit(std::move(frame));
        std::unique_lock lock(mutex);
        check(changed.wait_for(lock, 15s,
                               [&] {
                                 return !failure.empty() ||
                                        (output && output->frame.timestamp_ns ==
                                                       timestamp);
                               }),
              "Basalt output did not match its RGB capture timestamp");
        check(failure.empty(), failure.c_str());
      }

      {
        std::lock_guard lock(mutex);
        // The generated camera is moving right at t=2 s. In the aligned Z-up
        // world, camera-right is -Y. Pose and velocity must use that same
        // basis.
        check(output && output->healthy && output->pose(1, 3) < -0.04 &&
                  output->velocity.y() < -0.15 &&
                  std::abs(output->velocity.x()) < 0.03 &&
                  std::abs(output->velocity.z()) < 0.03,
              "VIO pose and velocity disagree with metric motion/world axes");
      }
      tracker.finish();
    }

    Pipeline pipeline(config);
    StereoSource source(config.camera);
    std::unique_ptr<RenderData> display;
    auto refresh = [&] {
      if (auto update = pipeline.latestRender()) display = std::move(update);
    };

    auto submit = [&](StereoFrame frame, bool expect_healthy) {
      const auto processed = pipeline.trackedFrames() + pipeline.lostFrames();
      check(pipeline.submit(std::move(frame)), "Sensor submission failed");
      waitFor(
          pipeline,
          [&] {
            refresh();
            return pipeline.trackedFrames() + pipeline.lostFrames() > processed;
          },
          "Basalt did not return a timestamp-matched state");
      waitFor(
          pipeline,
          [&] {
            refresh();
            return display && display->camera_pose_valid_ == expect_healthy;
          },
          "Unexpected VIO health state");
    };

    for (int i = 0; i < 12; ++i) {
      const auto completed =
          pipeline.integratedFrames() + pipeline.motionSkippedFrames();
      submit(source.next(false, i), true);
      waitFor(
          pipeline,
          [&] {
            refresh();
            return pipeline.integratedFrames() +
                       pipeline.motionSkippedFrames() >
                   completed;
          },
          "Healthy posed frame did not reach the mapper");
    }

    check(
        pipeline.integratedFrames() == 5 && pipeline.motionSkippedFrames() == 7,
        "Stationary motion gate did not stop repeated TSDF integration");
    check(display && !display->mesh_polygons_.empty(),
          "Basalt did not produce a mesh");

    const auto integrated = pipeline.integratedFrames();
    submit(source.next(true, 30), false);
    submit(source.next(true, 70), false);
    refresh();
    check(display->camera_image_.at<cv::Vec3b>(0, 0) == cv::Vec3b(70, 70, 70) &&
              display->camera_image_right_.at<cv::Vec3b>(0, 0) ==
                  cv::Vec3b(70, 70, 70),
          "Live stereo insets froze when visual tracks were unavailable");
    check(!display->mesh_polygons_.empty() &&
              pipeline.integratedFrames() == integrated,
          "Unreliable tracking cleared or modified reconstruction");

    // Stereo features can be acquired again while the same inertial world
    // persists.
    for (int i = 0; i < 60; ++i) submit(source.next(false, i), true);
    waitFor(
        pipeline,
        [&] {
          refresh();
          return pipeline.integratedFrames() > integrated;
        },
        "Lateral motion did not resume fusion");

    // The camera has returned to its origin. World Z-up and metric stereo scale
    // should keep the inertial estimate close despite losing two visual frames.
    check(cv::norm(display->camera_pose_.translation()) < 0.08,
          "Stereo-inertial trajectory did not return near its origin");
    check(pipeline.mapResets() == 0,
          "Visual interruption changed the world origin");

    submit(source.next(false, 90, true), true);
    check(pipeline.mapResets() == 1,
          "Explicit sensor reset did not start a new map epoch");
    for (int i = 0; i < 6; ++i) submit(source.next(false, i), true);

    pipeline.finish();
    check(pipeline.error().empty(), pipeline.error().c_str());
    std::cout << "Basalt IMU/stereo synchronization, metric motion, live "
                 "display, idle gate, "
                 "visual recovery, reset, and shutdown checks passed\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
