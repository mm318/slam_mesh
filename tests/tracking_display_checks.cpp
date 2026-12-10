#include <spdlog/spdlog.h>

#include <chrono>
#include <iostream>
#include <opencv2/imgproc.hpp>
#include <stdexcept>
#include <thread>

#include "Pipeline.hpp"

using namespace slam_mesh;
using namespace std::chrono_literals;

namespace {
void check(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

template <class Predicate>
void waitFor(Pipeline& pipeline, Predicate ready, const char* message) {
  const auto deadline = std::chrono::steady_clock::now() + 10s;
  while (!ready()) {
    check(pipeline.error().empty(), pipeline.error().c_str());
    check(std::chrono::steady_clock::now() < deadline, message);
    std::this_thread::sleep_for(5ms);
  }
}

struct TemporaryCache {
  std::filesystem::path path =
      std::filesystem::temp_directory_path() /
      ("stereo-tracking-display-" +
       std::to_string(
           std::chrono::steady_clock::now().time_since_epoch().count()));
  ~TemporaryCache() { std::filesystem::remove_all(path); }
};
}  // namespace

int main(int argc, char** argv) {
  try {
    check(argc == 2, "Expected the FBoW vocabulary path");
    spdlog::set_level(spdlog::level::debug);
    TemporaryCache cache;
    PipelineConfig config;
    config.vocabulary = argv[1];
    config.depth_source = "simulator";
    config.cache_dir = cache.path.string();
    config.pixel_stride = 4;
    config.min_weight = 1;
    config.mesh_every = 1;
    Pipeline pipeline(config);

    // Two textured surfaces with known, rectified stereo disparities. Blank
    // images then force real Stella tracking loss, without a GPU or simulator
    // window.
    cv::Mat left(config.camera.height, config.camera.width, CV_8UC3);
    cv::RNG random(42);
    random.fill(left, cv::RNG::UNIFORM, 0, 256);
    cv::GaussianBlur(left, left, cv::Size(3, 3), 0.7);
    cv::Mat right = cv::Mat::zeros(left.size(), left.type());
    cv::Mat depth(left.size(), CV_32F);
    for (int half = 0; half < 2; ++half) {
      const int disparity = half == 0 ? 16 : 32;
      const int y = half * left.rows / 2;
      left(cv::Rect(disparity, y, left.cols - disparity, left.rows / 2))
          .copyTo(right(cv::Rect(0, y, left.cols - disparity, left.rows / 2)));
      depth.rowRange(y, y + left.rows / 2)
          .setTo(config.camera.fx * config.camera.baseline / disparity);
    }
    std::unique_ptr<RenderData> display;
    auto refresh = [&] {
      if (auto update = pipeline.latestRender()) display = std::move(update);
    };
    auto submit = [&](const cv::Mat& l, const cv::Mat& r, double timestamp) {
      const auto processed = pipeline.trackedFrames() + pipeline.lostFrames();
      StereoFrame frame;
      frame.left = l;
      frame.right = r;
      frame.metric_depth = depth;
      frame.timestamp = timestamp;
      check(pipeline.submit(std::move(frame)),
            "Unexpected tracking queue overflow");
      waitFor(
          pipeline,
          [&] {
            refresh();
            return pipeline.trackedFrames() + pipeline.lostFrames() > processed;
          },
          "Tracker did not process a frame");
    };

    // Wait for each integration so no valid depth frames remain queued at loss.
    for (int i = 0; i < 10; ++i) {
      submit(left, right, i / config.camera.rate);
      waitFor(
          pipeline,
          [&] {
            refresh();
            return pipeline.integratedFrames() == static_cast<size_t>(i + 1) &&
                   display && !display->mesh_polygons_.empty();
          },
          "Textured stereo did not produce a mesh");
    }
    check(display->tracking_status_ == TrackingStatus::Tracking &&
              display->camera_pose_valid_,
          "Valid tracking was not displayed");
    const auto integrated = pipeline.integratedFrames();
    const auto trajectory_size = display->trajectory_poses_.size();

    // A timestamp past Stella's initialization retry window prevents this
    // deliberate loss from resetting the map instead of trying relocalization.
    cv::Mat blank(left.size(), left.type(), cv::Scalar(30, 30, 30));
    submit(blank, blank, 10.0);
    waitFor(
        pipeline,
        [&] {
          refresh();
          return display && display->tracking_status_ == TrackingStatus::Lost &&
                 !display->camera_pose_valid_;
        },
        "Tracking loss was not displayed");
    cv::Mat changed(left.size(), left.type(), cv::Scalar(70, 70, 70));
    submit(changed, changed, 10.05);
    refresh();
    check(display->camera_image_.at<cv::Vec3b>(0, 0) == cv::Vec3b(70, 70, 70) &&
              display->camera_image_right_.at<cv::Vec3b>(0, 0) ==
                  cv::Vec3b(70, 70, 70),
          "Stereo insets froze during tracking loss");
    check(display->tracking_status_ == TrackingStatus::Lost &&
              !display->camera_pose_valid_,
          "A lost pose was marked valid");
    check(pipeline.integratedFrames() == integrated &&
              display->trajectory_poses_.size() == trajectory_size,
          "Untracked frames changed reconstruction or trajectory");
    // An extraction from the last valid integration may still finish after the
    // loss notification; it must not clear the retained geometry.
    check(!display->mesh_vertices_.empty() && !display->mesh_polygons_.empty(),
          "Last valid mesh was not retained");

    // Return to the same scene and let Stella's normal BoW relocalizer recover.
    for (int i = 0; i < 20; ++i) {
      submit(left, right, 10.1 + i / config.camera.rate);
      refresh();
      if (display->tracking_status_ == TrackingStatus::Tracking) break;
    }
    waitFor(
        pipeline,
        [&] {
          refresh();
          return display->tracking_status_ == TrackingStatus::Tracking &&
                 display->camera_pose_valid_ &&
                 pipeline.integratedFrames() > integrated;
        },
        "Tracking and fusion did not resume after relocalization");
    check(pipeline.mapResets() == 0,
          "Relocalization unexpectedly reset the map");
    pipeline.finish();
    check(pipeline.error().empty(), pipeline.error().c_str());
    std::cout << "Tracking loss, live stereo display, mesh retention, and "
                 "relocalization checks passed\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
