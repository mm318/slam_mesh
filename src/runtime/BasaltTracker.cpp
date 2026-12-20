#include "BasaltTracker.hpp"

#include <basalt/optical_flow/optical_flow.h>
#include <basalt/vi_estimator/vio_estimator.h>

#include <basalt/calibration/calibration.hpp>
#include <map>
#include <mutex>
#include <opencv2/imgproc.hpp>
#include <stdexcept>
#include <thread>

namespace slam_mesh {

struct BasaltTracker::Impl {
  PipelineConfig config;
  Output output;
  Failure failure;

  basalt::Calibration<double> calib;
  basalt::VioConfig settings;
  basalt::OpticalFlowBase::Ptr flow;
  basalt::VioEstimatorBase::Ptr vio;
  tbb::concurrent_bounded_queue<basalt::PoseVelBiasState<double>::Ptr> states;
  tbb::concurrent_bounded_queue<basalt::VioVisualizationData::Ptr>
      visualizations;

  std::thread consumer;
  std::mutex mutex;
  std::map<int64_t, StereoFrame> pending;

  std::optional<Eigen::Matrix4d> world_alignment;
  int64_t last_imu = -1, last_camera = -1;
  bool finished = false;
  std::optional<ImuSample> previous_imu;

  Impl(const PipelineConfig& c, Output o, Failure f)
      : config(c), output(std::move(o)), failure(std::move(f)) {
    config.validate();

    for (int i = 0; i < 2; ++i) {
      auto camera = basalt::GenericCamera<double>::fromString("pinhole");
      Eigen::Vector4d intrinsics(c.camera.fx, c.camera.fy, c.camera.cx,
                                 c.camera.cy);
      camera.setFromInit(intrinsics);
      calib.intrinsics.push_back(camera);
      calib.resolution.emplace_back(c.camera.width, c.camera.height);
      calib.T_i_c.emplace_back(Eigen::Quaterniond::Identity(),
                               Eigen::Vector3d(i * c.camera.baseline, 0, 0));
    }

    calib.imu_update_rate = c.imu_rate;
    calib.gyro_noise_std.setConstant(c.gyro_noise);
    calib.accel_noise_std.setConstant(c.accel_noise);
    calib.gyro_bias_std.setConstant(c.gyro_bias_noise);
    calib.accel_bias_std.setConstant(c.accel_bias_noise);

    settings.optical_flow_type = "frame_to_frame";
    settings.optical_flow_detection_grid_size = c.feature_grid_size;
    settings.optical_flow_levels = 3;
    settings.optical_flow_max_iterations = 5;
    settings.vio_max_states = c.vio_max_states;
    settings.vio_max_kfs = c.vio_max_keyframes;
    settings.vio_enforce_realtime = true;
    settings.vio_debug = false;

    states.set_capacity(16);
    visualizations.set_capacity(16);
  }

  void start() {
    vio = basalt::VioEstimatorFactory::getVioEstimator(
        settings, calib, basalt::constants::g, true, true);
    vio->imu_data_queue.set_capacity(4096);
    vio->out_state_queue = &states;
    vio->out_vis_queue = &visualizations;

    flow = basalt::OpticalFlowFactory::getOpticalFlow(settings, calib);
    flow->input_queue.set_capacity(16);
    flow->output_queue = &vio->vision_data_queue;

    consumer = std::thread([this] { consume(); });

    // Starts on the first packet, which must include IMU data. No ground-truth
    // orientation, velocity, or position is used to initialize the estimator.
    vio->initialize(Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero());
  }

  void consume() {
    bool failed = false;
    while (true) {
      basalt::PoseVelBiasState<double>::Ptr state;
      basalt::VioVisualizationData::Ptr vis;
      states.pop(state);
      visualizations.pop(vis);
      if (!state || !vis) break;
      if (failed) continue;  // Keep draining so producer threads can shut down.

      try {
        if (state->t_ns != vis->t_ns)
          throw std::runtime_error(
              "Basalt state/visualization timestamp mismatch");

        StereoFrame frame;
        {
          std::lock_guard lock(mutex);
          auto match = pending.find(state->t_ns);
          if (match == pending.end()) continue;
          frame = std::move(match->second);
          // Basalt's realtime backend may skip intermediate frontend results.
          pending.erase(pending.begin(), std::next(match));
        }

        VioOutput result;
        result.frame = std::move(frame);
        const Eigen::Matrix4d raw_pose =
            (state->T_w_i * calib.T_i_c[0]).matrix();
        if (raw_pose.allFinite() && !world_alignment)
          world_alignment = alignWorld(raw_pose);
        result.pose =
            world_alignment ? (*world_alignment * raw_pose).eval() : raw_pose;
        result.velocity = state->vel_w_i;
        if (world_alignment)
          result.velocity = world_alignment->block<3, 3>(0, 0) * state->vel_w_i;
        result.accel_bias = state->bias_accel;
        result.gyro_bias = state->bias_gyro;

        const auto& observations = vis->opt_flow_res->observations;
        if (observations.size() == 2)
          for (const auto& [id, point] : observations[0])
            if (observations[1].count(id)) ++result.stereo_tracks;

        result.healthy =
            result.pose.allFinite() && result.velocity.allFinite() &&
            result.accel_bias.allFinite() && result.gyro_bias.allFinite() &&
            result.velocity.norm() <= config.max_velocity &&
            result.accel_bias.norm() <= config.max_accel_bias &&
            result.gyro_bias.norm() <= config.max_gyro_bias &&
            result.stereo_tracks >=
                static_cast<size_t>(config.min_stereo_tracks);
        output(std::move(result));
      } catch (const std::exception& error) {
        failed = true;
        failure(error.what());
      }
    }
  }

  void submit(StereoFrame frame) {
    if (finished) throw std::runtime_error("Basalt input is closed");
    if (frame.timestamp_ns <= last_camera || frame.imu.empty())
      throw std::runtime_error(
          "Basalt requires increasing camera timestamps and IMU packets");
    if (frame.imu.back().timestamp_ns <= frame.timestamp_ns)
      throw std::runtime_error(
          "Basalt requires IMU lookahead beyond the camera timestamp");
    if (frame.imu.front().timestamp_ns > frame.timestamp_ns)
      throw std::runtime_error("IMU packet must bracket the camera timestamp");

    const int64_t max_gap_ns = std::llround(1.5e9 / config.imu_rate);
    for (const auto& sample : frame.imu) {
      if (sample.timestamp_ns <= last_imu || !sample.accel.allFinite() ||
          !sample.gyro.allFinite())
        throw std::runtime_error("Invalid or out-of-order IMU sample");
      if (last_imu >= 0 && sample.timestamp_ns - last_imu > max_gap_ns)
        throw std::runtime_error("Missing IMU samples before stereo frame");
      last_imu = sample.timestamp_ns;
    }

    for (const cv::Mat* image : {&frame.left, &frame.right})
      if (image->type() != CV_8UC3 || image->cols != config.camera.width ||
          image->rows != config.camera.height)
        throw std::runtime_error(
            "Basalt requires calibrated BGR8 stereo images");

    if (!vio) start();

    for (const auto& sample : frame.imu) {
      auto data = std::make_shared<basalt::ImuData<double>>();
      data->t_ns = sample.timestamp_ns;
      const auto interval =
          previous_imu ? preintegrationSample(*previous_imu, sample) : sample;
      data->accel = interval.accel;
      data->gyro = interval.gyro;
      previous_imu = sample;
      if (!vio->imu_data_queue.try_push(std::move(data)))
        throw std::runtime_error(
            "Basalt IMU queue overflow; refusing to drop measurements");
    }

    frame.imu.clear();
    auto images = std::make_shared<basalt::OpticalFlowInput>();
    images->t_ns = frame.timestamp_ns;
    for (const cv::Mat* image : {&frame.left, &frame.right}) {
      cv::Mat gray;
      cv::cvtColor(*image, gray, cv::COLOR_BGR2GRAY);
      basalt::ImageData data;
      data.img = std::make_shared<basalt::ManagedImage<uint16_t>>(gray.cols,
                                                                  gray.rows);
      for (int y = 0; y < gray.rows; ++y)
        for (int x = 0; x < gray.cols; ++x)
          (*data.img)(x, y) = uint16_t(gray.at<uint8_t>(y, x)) << 8;
      images->img_data.push_back(std::move(data));
    }

    last_camera = frame.timestamp_ns;
    {
      std::lock_guard lock(mutex);
      if (pending.size() >= 64)
        throw std::runtime_error("Basalt pose/RGB buffer overflow");
      pending.emplace(frame.timestamp_ns, std::move(frame));
    }
    if (!flow->input_queue.try_push(std::move(images)))
      throw std::runtime_error(
          "Basalt stereo queue overflow; refusing to drop tracking images");
  }

  void finish() {
    if (finished) return;
    finished = true;
    if (!vio) return;

    // Every submitted image has IMU lookahead, so VIO can finish it without
    // waiting for more sensor input. The frontend forwards its EOS to VIO.
    flow->input_queue.push(nullptr);
    flow.reset();
    vio->maybe_join();
    if (consumer.joinable()) consumer.join();
    vio.reset();

    std::lock_guard lock(mutex);
    pending.clear();
  }
};

BasaltTracker::BasaltTracker(const PipelineConfig& config, Output output,
                             Failure failure)
    : impl_(std::make_unique<Impl>(config, std::move(output),
                                   std::move(failure))) {}

BasaltTracker::~BasaltTracker() { finish(); }

void BasaltTracker::submit(StereoFrame frame) {
  impl_->submit(std::move(frame));
}

void BasaltTracker::finish() { impl_->finish(); }

}  // namespace slam_mesh
