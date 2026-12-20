// Simulator and OGRE viewer adapted from KimeraVIOHabitat.cpp (see
// LICENSE.BSD).
#include <Corrade/Containers/Array.h>
#include <Magnum/GL/DefaultFramebuffer.h>
#include <Magnum/GL/Renderer.h>
#include <Magnum/Image.h>
#include <Magnum/ImageView.h>
#include <Magnum/Math/Quaternion.h>
#include <Magnum/PixelFormat.h>
#include <Magnum/Platform/GlfwApplication.h>
#include <Magnum/Timeline.h>
#include <gflags/gflags.h>
#include <glog/logging.h>
#include <unistd.h>
#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <chrono>
#include <climits>
#include <opencv2/imgproc.hpp>

#include "Config.hpp"
#include "Pipeline.hpp"
#include "SceneMotion.hpp"
#include "StartupProgress.hpp"
#include "esp/core/Esp.h"
#include "esp/core/Logging.h"
#include "esp/gfx/LightSetup.h"
#include "esp/gfx/RenderTarget.h"
#include "esp/metadata/MetadataMediator.h"
#include "esp/metadata/attributes/PbrShaderAttributes.h"
#include "esp/scene/SceneNode.h"
#include "esp/sensor/CameraSensor.h"
#include "esp/sensor/VisualSensor.h"
#include "esp/sim/Simulator.h"
#include "viewer/OgreViewer.hpp"

DEFINE_string(config, "", "Pipeline configuration path");
DEFINE_string(habitat_scene, "",
              "Required scene path, absolute or relative to habitat_root");
DEFINE_int32(habitat_max_frames, -1,
             "Exit after this many stereo capture attempts");
DEFINE_string(pose_source, "", "Override basalt or ground_truth");
DEFINE_string(depth_source, "", "Override neural or simulator");
DEFINE_string(depth_provider, "", "Override migraphx or explicit debug cpu");
DEFINE_string(model, "", "Override Fast-FoundationStereo ONNX path");
DEFINE_bool(visualize, true, "Open reconstruction viewer");
DEFINE_bool(require_mesh, false,
            "Exit unsuccessfully if no TSDF frames were integrated");
DEFINE_bool(
    require_tracking, false,
    "Require at least ten tracked frames, no tracking loss, and no map resets");

namespace Cr = Corrade;
namespace Mn = Magnum;
using namespace slam_mesh;

namespace {

constexpr double kPi = 3.14159265358979323846;

bool isFiniteVector(const Mn::Vector3& v) {
  return std::isfinite(v.x()) && std::isfinite(v.y()) && std::isfinite(v.z());
}

double yawDegForForward(const Mn::Vector3& f) {
  return std::atan2(-double(f.x()), -double(f.z())) * 180 / kPi;
}

std::string defaultConfig() {
  char path[PATH_MAX];
  auto n = readlink("/proc/self/exe", path, sizeof(path) - 1);
  if (n > 0) {
    path[n] = 0;
    auto bin = std::filesystem::path(path).parent_path();
    for (auto relative : {"../params/habitat-sim/pipeline.yaml",
                          "../../params/habitat-sim/pipeline.yaml"}) {
      auto candidate = (bin / relative).lexically_normal();
      if (std::filesystem::exists(candidate)) return candidate.string();
    }
  }
  return "params/habitat-sim/pipeline.yaml";
}

struct SharedParams {
  std::string filepath_, root_;
  Camera camera_;
  int image_width_, image_height_;
  double camera_rate_hz_, stereo_baseline_m_, hfov_deg_;
  double near_plane_m_ = 0.1, far_plane_m_ = 1000, sensor_height_m_ = 1.5;
  double move_speed_mps_ = 4.2, look_speed_deg_per_sec_ = 54;
  bool pbr_map_output_to_srgb_ = true, pbr_use_direct_tonemap_ = true;
  double pbr_tonemap_exposure_ = 6, pbr_gamma_ = 2.2;
  std::optional<Mn::Vector3> initial_body_position_m_;
  std::optional<double> initial_yaw_deg_, initial_pitch_deg_;

  std::string resolveHabitatScenePath() const {
    if (FLAGS_habitat_scene.empty())
      throw std::runtime_error("--habitat_scene is required");
    auto p = std::filesystem::path(FLAGS_habitat_scene);
    return (p.is_absolute() ? p : std::filesystem::path(root_) / p)
        .lexically_normal()
        .string();
  }

  SharedParams(const std::string& path, const Camera& c)
      : filepath_(path),
        camera_(c),
        image_width_(c.width),
        image_height_(c.height),
        camera_rate_hz_(c.rate),
        stereo_baseline_m_(c.baseline),
        hfov_deg_(2 * std::atan(c.width / (2 * c.fx)) * 180 / kPi) {
    if (std::abs(c.fx - c.fy) > 1e-6 || c.cx != c.width / 2.0 ||
        c.cy != c.height / 2.0)
      throw std::runtime_error(
          "Habitat camera requires square pixels and centered principal point");

    auto n = YAML::LoadFile(path)["simulator"];
    root_ = (std::filesystem::absolute(path).parent_path() /
             n["habitat_root"].as<std::string>())
                .lexically_normal()
                .string();
    if (auto v = n["initial_position_m"]) {
      initial_body_position_m_ =
          Mn::Vector3(v[0].as<float>(), v[1].as<float>(), v[2].as<float>());
    }
    if (n["initial_yaw_deg"])
      initial_yaw_deg_ = n["initial_yaw_deg"].as<double>();
    if (n["initial_pitch_deg"])
      initial_pitch_deg_ = n["initial_pitch_deg"].as<double>();
  }
};

class DisplayWorker {
 public:
  explicit DisplayWorker(std::function<void()> close)
      : thread_([this, close] {
          try {
            StartupProgress progress("Opening reconstruction viewer");
            OgreViewer viewer(close);
            progress.finish();
            while (!done_) {
              std::unique_ptr<RenderData> data;
              {
                std::lock_guard lock(mutex_);
                data = std::move(latest_);
              }
              viewer.spinOnce(std::move(data));
              std::this_thread::sleep_for(std::chrono::milliseconds(16));
            }
          } catch (const std::exception& e) {
            LOG(ERROR) << e.what();
            close();
          }
        }) {}

  ~DisplayWorker() {
    done_ = true;
    if (thread_.joinable()) thread_.join();
  }

  void submit(std::unique_ptr<RenderData> data) {
    if (!data) return;
    std::lock_guard lock(mutex_);
    latest_ = std::move(data);
  }

 private:
  std::mutex mutex_;
  std::unique_ptr<RenderData> latest_;
  std::atomic_bool done_{false};
  std::thread thread_;
};

class HabitatMeshViewer final : public Mn::Platform::Application {
 public:
  explicit HabitatMeshViewer(const Arguments& args)
      : Mn::Platform::Application(
            args,
            Configuration{}
                .setTitle("Habitat Stereo View")
                .setSize({1600, 720})
                .setWindowFlags(Configuration::WindowFlag::Resizable),
            GLConfiguration{}.setColorBufferSize(Mn::Vector4i(8, 8, 8, 8))),
        config_(readConfig()),
        shared_params_(FLAGS_config, config_.camera) {
    Mn::GL::Renderer::enable(Mn::GL::Renderer::Feature::DepthTest);
    Mn::GL::Renderer::enable(Mn::GL::Renderer::Feature::FaceCulling);
    {
      StartupProgress progress("Loading Habitat scene and stereo cameras");
      setupHabitatSimulator();
      initializeStartupPose();
      syncRigTransforms();
    }

    display_from_habitat_ =
        alignWorld(habitatToZUp() * capturePose()) * habitatToZUp();
    imu_step_ns_ = std::llround(1e9 / config_.imu_rate);
    camera_step_ns_ = std::llround(1e9 / config_.camera.rate);
    next_camera_ns_ = camera_step_ns_;
    imu_ = std::make_unique<SyntheticImu>(imu_step_ns_);
    imu_->sample(0, capturePose());

    // Show the scene before potentially lengthy GPU session initialization.
    {
      StartupProgress progress("Rendering initial stereo preview");
      renderStereoToDefaultFramebuffer();
      Mn::GL::defaultFramebuffer.bind();
      swapBuffers();
    }

    pipeline_ = std::make_unique<Pipeline>(config_);
    if (FLAGS_visualize)
      display_ =
          std::make_unique<DisplayWorker>([this] { exit_requested_ = true; });

    timeline_.start();
    std::osyncstream(std::cout)
        << "[startup] Capture ready; starting live reconstruction."
        << std::endl;
    if (!config_.output_mesh.empty())
      std::osyncstream(std::cout)
          << "[mesh] On normal exit (Esc), save to " << config_.output_mesh
          << " (overwrites the previous file)." << std::endl;

    redraw();
  }

  ~HabitatMeshViewer() {
    display_.reset();
    if (pipeline_) pipeline_->finish();
  }

 private:
  static PipelineConfig readConfig() {
    if (FLAGS_config.empty()) FLAGS_config = defaultConfig();
    std::osyncstream(std::cout)
        << "[startup] Configuration: " << FLAGS_config << std::endl;

    auto p = loadConfig(FLAGS_config);
    if (!FLAGS_pose_source.empty()) p.pose_source = FLAGS_pose_source;
    if (!FLAGS_depth_source.empty()) p.depth_source = FLAGS_depth_source;
    if (!FLAGS_depth_provider.empty()) p.provider = FLAGS_depth_provider;
    if (!FLAGS_model.empty()) p.model = FLAGS_model;
    return p;
  }

  Eigen::Matrix4d capturePose() const {
    const double radians = kPi / 180;
    const Eigen::Matrix3d rig =
        (Eigen::AngleAxisd(yaw_deg_ * radians, Eigen::Vector3d::UnitY()) *
         Eigen::AngleAxisd(pitch_deg_ * radians, Eigen::Vector3d::UnitX()))
            .toRotationMatrix();
    Eigen::Matrix4d out = Eigen::Matrix4d::Identity();
    out.block<3, 3>(0, 0) = rig * Eigen::Vector3d(1, -1, -1).asDiagonal();
    out.block<3, 1>(0, 3) =
        precise_body_position_ +
        Eigen::Vector3d(0, shared_params_.sensor_height_m_, 0) +
        rig * Eigen::Vector3d(-config_.camera.baseline / 2, 0, 0);
    return out;
  }

  void captureFrame() {
    StereoFrame frame;
    if (!readStereoBgrImages(&frame.left, &frame.right))
      throw std::runtime_error("Could not capture calibrated stereo images");
    frame.timestamp_ns = sim_timestamp_ns_;
    frame.ground_truth = display_from_habitat_ * capturePose();

    if (config_.depth_source == "simulator") {
      simulator_->drawObservation("metric_depth");
      auto* target = simulator_->getRenderTarget("metric_depth");
      cv::Mat bottom(config_.camera.height, config_.camera.width, CV_32F);
      Mn::MutableImageView2D view{
          Mn::PixelFormat::R32F,
          {config_.camera.width, config_.camera.height},
          Cr::Containers::ArrayView<char>(reinterpret_cast<char*>(bottom.data),
                                          bottom.total() * sizeof(float))};
      target->readFrameDepth(view);
      cv::flip(bottom, frame.metric_depth, 0);
    }

    pending_capture_ = std::move(frame);
  }

  void drawEvent() override {
    timeline_.nextFrame();

    // Bound catch-up work. Under rendering overload the SIMULATION clock slows;
    // no simulated interval is skipped and no IMU measurement is discarded.
    step_accumulator_ +=
        std::clamp(double(timeline_.previousFrameDuration()), 0.0, 0.1);
    const double dt = imu_step_ns_ * 1e-9;
    while (step_accumulator_ >= dt) {
      step_accumulator_ -= dt;
      sim_timestamp_ns_ += imu_step_ns_;
      applyInteractiveMotion(dt);
      if (auto sample = imu_->sample(sim_timestamp_ns_, capturePose()))
        imu_batch_.push_back(*sample);

      // Central-difference IMU needs one future pose, and Basalt's
      // preintegrator needs a sample beyond the image timestamp. Keep RGB/pose
      // stamped at capture.
      if (pending_capture_ && !imu_batch_.empty() &&
          imu_batch_.back().timestamp_ns > pending_capture_->timestamp_ns) {
        pending_capture_->imu.swap(imu_batch_);
        if (!pipeline_->submit(std::move(*pending_capture_))) break;
        pending_capture_.reset();
        ++published_frame_count_;
        if (FLAGS_habitat_max_frames >= 0 &&
            published_frame_count_ >= size_t(FLAGS_habitat_max_frames))
          break;
      }

      if (sim_timestamp_ns_ >= next_camera_ns_) {
        if (pending_capture_)
          throw std::runtime_error(
              "Camera rate leaves insufficient IMU lookahead");
        renderStereoToDefaultFramebuffer();
        captureFrame();
        next_camera_ns_ += camera_step_ns_;
      }
    }

    renderStereoToDefaultFramebuffer();
    if (display_) display_->submit(pipeline_->latestRender());
    Mn::GL::defaultFramebuffer.bind();
    swapBuffers();

    auto error = pipeline_->error();
    if (!error.empty()) {
      LOG(ERROR) << error;
      exit_requested_ = true;
      exit(1);
      return;
    }

    if (exit_requested_ ||
        (FLAGS_habitat_max_frames >= 0 &&
         published_frame_count_ >= size_t(FLAGS_habitat_max_frames))) {
      pipeline_->finish();
      error = pipeline_->error();
      if (!error.empty()) LOG(ERROR) << error;
      exit(!error.empty() ||
                   (FLAGS_require_mesh && pipeline_->integratedFrames() == 0) ||
                   (FLAGS_require_tracking &&
                    (pipeline_->trackedFrames() < 10 ||
                     pipeline_->lostFrames() > 0 || pipeline_->mapResets() > 0))
               ? 1
               : 0);
      return;
    }

    redraw();
  }

  void viewportEvent(ViewportEvent& event) override {
    Mn::GL::defaultFramebuffer.setViewport({{}, event.framebufferSize()});
  }

  void keyPressEvent(KeyEvent& event) override {
    if (event.key() == Key::Esc) {
      exit_requested_ = true;
      exit(0);
      return;
    }

    if (event.key() == Key::H) {
      LOG(INFO) << "Controls: WASD move, Z/X down/up, arrow keys look, "
                   "left or right mouse drag look, Esc quit.";
      event.setAccepted();
      return;
    }
  }

  void pointerPressEvent(PointerEvent& event) override {
    if (event.pointer() == Pointer::MouseLeft ||
        event.pointer() == Pointer::MouseRight) {
      look_drag_active_ = true;
      previous_mouse_point_ = getMousePosition(event.position());
      event.setAccepted();
    }
  }

  void pointerReleaseEvent(PointerEvent& event) override {
    if (event.pointer() == Pointer::MouseLeft ||
        event.pointer() == Pointer::MouseRight) {
      look_drag_active_ = false;
      event.setAccepted();
    }
  }

  void pointerMoveEvent(PointerMoveEvent& event) override {
    if (!look_drag_active_) {
      return;
    }
    if (!(event.pointers() & Pointer::MouseLeft) &&
        !(event.pointers() & Pointer::MouseRight)) {
      return;
    }
    const Mn::Vector2 delta = event.relativePosition();
    target_yaw_deg_ -= static_cast<double>(delta.x());
    target_pitch_deg_ = std::clamp(
        target_pitch_deg_ - static_cast<double>(delta.y()), -89.0, 89.0);
    previous_mouse_point_ = getMousePosition(event.position());
    event.setAccepted();
  }

  void scrollEvent(ScrollEvent& event) override { event.setAccepted(); }

  void setupHabitatSimulator() {
    esp::sim::SimulatorConfiguration config;
    config.activeSceneName = shared_params_.resolveHabitatScenePath();
    config.sceneDatasetConfigFile = "default";
    config.enablePhysics = true;
    config.physicsConfigFile = (std::filesystem::path(shared_params_.root_) /
                                "data/default.physics_config.json")
                                   .string();
    config.frustumCulling = true;
    config.requiresTextures = true;
    config.overrideSceneLightDefaults = true;
    config.sceneLightSetupKey = esp::DEFAULT_LIGHTING_KEY;

    auto metadata = std::make_shared<esp::metadata::MetadataMediator>(config);
    metadata->setSimulatorConfiguration(config);
    configurePbrOutput(metadata.get());
    simulator_ = esp::sim::Simulator::create_unique(config, metadata);
    if (simulator_->getPhysicsSimulationLibrary() !=
        esp::physics::PhysicsManager::PhysicsSimulationLibrary::Bullet)
      throw std::runtime_error(
          "Bullet collision support is required for floor/ceiling limits");

    installSceneLighting();
    active_scene_graph_ = &simulator_->getActiveSceneGraph();
    agent_body_node_ = &active_scene_graph_->getRootNode().createChild();
    sensor_rig_node_ = &agent_body_node_->createChild();

    esp::sensor::SensorSetup sensor_specs;
    sensor_specs.emplace_back(makeCameraSpec(
        "stereo_left", shared_params_.stereo_baseline_m_ * -0.5));
    sensor_specs.emplace_back(makeCameraSpec(
        "stereo_right", shared_params_.stereo_baseline_m_ * 0.5));

    if (config_.depth_source == "simulator") {
      auto depth = makeCameraSpec("metric_depth", -config_.camera.baseline / 2);
      depth->sensorType = esp::sensor::SensorType::Depth;
      sensor_specs.emplace_back(depth);
    }

    for (const auto& spec : sensor_specs) {
      simulator_->addSensorToObject(esp::RIGID_STAGE_ID, spec);
      auto sensor =
          active_scene_graph_->getRootNode().getNodeSensors().at(spec->uuid);
      sensor.get().node().setParent(sensor_rig_node_);
    }
    bindRenderTargets();
  }

  void configurePbrOutput(esp::metadata::MetadataMediator* metadata) {
    CHECK_NOTNULL(metadata);
    const auto& pbr_manager = metadata->getPbrShaderAttributesManager();
    CHECK(pbr_manager);

    const std::string source_handle =
        metadata->getCurrDefaultPbrAttributesHandle();
    auto pbr_config = pbr_manager->getObjectByHandle(source_handle);
    CHECK(pbr_config) << "Could not load Habitat PBR config: " << source_handle;

    const std::string override_handle = "stereo_mesh_display_pbr";
    pbr_config->setMapOutputToSRGB(shared_params_.pbr_map_output_to_srgb_);
    pbr_config->setUseDirectLightTonemap(
        shared_params_.pbr_use_direct_tonemap_);
    pbr_config->setTonemapExposure(shared_params_.pbr_tonemap_exposure_);
    pbr_config->setGamma(shared_params_.pbr_gamma_);

    const int pbr_id =
        pbr_manager->registerObject(pbr_config, override_handle, true);
    CHECK_NE(pbr_id, esp::ID_UNDEFINED)
        << "Failed to register Habitat display PBR config.";
    CHECK(metadata->setCurrDefaultPbrAttributesHandle(override_handle))
        << "Failed to activate Habitat display PBR config.";

    LOG(INFO) << "Configured Habitat display PBR output: handle="
              << override_handle << " map_output_to_srgb="
              << shared_params_.pbr_map_output_to_srgb_
              << " use_direct_tonemap="
              << shared_params_.pbr_use_direct_tonemap_
              << " tonemap_exposure=" << shared_params_.pbr_tonemap_exposure_
              << " gamma=" << shared_params_.pbr_gamma_;
  }

  void installSceneLighting() {
    CHECK(simulator_);
    const Mn::Range3D scene_aabb = simulator_->getSceneAabb();
    esp::gfx::LightSetup bright_lights =
        esp::gfx::getLightsAtBoxCorners(scene_aabb, Mn::Color3{6.0f});
    // Add a mild overhead directional fill so narrow hallways and wall-adjacent
    // poses do not collapse into near-black views.
    bright_lights.push_back({Mn::Vector4{0.0f, -1.0f, 0.0f, 0.0f},
                             Mn::Color3{1.5f},
                             esp::gfx::LightPositionModel::Global});
    simulator_->setLightSetup(std::move(bright_lights),
                              esp::DEFAULT_LIGHTING_KEY);
    LOG(INFO) << "Installed bright Habitat scene lighting for AABB min=["
              << scene_aabb.min().x() << ", " << scene_aabb.min().y() << ", "
              << scene_aabb.min().z() << "] max=[" << scene_aabb.max().x()
              << ", " << scene_aabb.max().y() << ", " << scene_aabb.max().z()
              << "]";
  }

  void initializeStartupPose() {
    if (shared_params_.initial_body_position_m_) {
      body_position_ = *shared_params_.initial_body_position_m_;
      LOG(INFO) << "Using explicit Habitat initial body position from "
                << shared_params_.filepath_ << ": [" << body_position_.x()
                << ", " << body_position_.y() << ", " << body_position_.z()
                << "]";
    } else {
      throw std::runtime_error(
          "simulator.initial_position_m must specify a scene-space startup "
          "position");
    }

    if (shared_params_.initial_yaw_deg_) {
      yaw_deg_ = *shared_params_.initial_yaw_deg_;
    } else {
      yaw_deg_ = deriveStartupYawDeg(body_position_);
    }
    pitch_deg_ = shared_params_.initial_pitch_deg_.value_or(0.0);
    target_yaw_deg_ = yaw_deg_;
    target_pitch_deg_ = pitch_deg_;
    precise_body_position_ = Eigen::Vector3d(
        body_position_.x(), body_position_.y(), body_position_.z());

    LOG(INFO) << "Habitat initial pose: position=[" << body_position_.x()
              << ", " << body_position_.y() << ", " << body_position_.z()
              << "], yaw_deg=" << yaw_deg_ << ", pitch_deg=" << pitch_deg_;
  }

  double deriveStartupYawDeg(const Mn::Vector3& position) const {
    if (!simulator_) {
      return 0.0;
    }
    Mn::Vector3 look_target = simulator_->getSceneAabb().center();
    look_target.y() = position.y();
    const Mn::Vector3 forward = look_target - position;
    if (!isFiniteVector(forward) || forward.dot() < 1.0e-6f) {
      return 0.0;
    }
    return yawDegForForward(forward);
  }

  esp::sensor::CameraSensorSpec::ptr makeCameraSpec(const std::string& uuid,
                                                    const double x_offset_m) {
    auto spec = esp::sensor::CameraSensorSpec::create();
    spec->uuid = uuid;
    spec->sensorType = esp::sensor::SensorType::Color;
    spec->sensorSubType = esp::sensor::SensorSubType::Pinhole;
    spec->position = Mn::Vector3{static_cast<float>(x_offset_m), 0.0f, 0.0f};
    spec->orientation = Mn::Vector3{0.0f, 0.0f, 0.0f};
    spec->resolution =
        Mn::Vector2i(shared_params_.image_width_, shared_params_.image_height_)
            .flipped();
    spec->hfov = Mn::Deg{static_cast<float>(shared_params_.hfov_deg_)};
    spec->near = static_cast<float>(shared_params_.near_plane_m_);
    spec->far = static_cast<float>(shared_params_.far_plane_m_);
    return spec;
  }

  void bindRenderTargets() {
    for (auto& it : sensor_rig_node_->getSubtreeSensors()) {
      if (!it.second.get().isVisualSensor()) {
        continue;
      }
      auto& visual_sensor =
          static_cast<esp::sensor::VisualSensor&>(it.second.get());
      simulator_->getRenderer()->bindRenderTarget(visual_sensor);
    }
  }

  void applyInteractiveMotion(const double dt_sec) {
    // Give gravity initialization a stationary interval before accepting
    // motion.
    if (sim_timestamp_ns_ < 500000000LL) return;

    const double look_step = shared_params_.look_speed_deg_per_sec_ * dt_sec;
    target_yaw_deg_ += look_step * (int(isKeyPressed(Key::Left)) -
                                    int(isKeyPressed(Key::Right)));
    target_pitch_deg_ = std::clamp(
        target_pitch_deg_ + look_step * (int(isKeyPressed(Key::Up)) -
                                         int(isKeyPressed(Key::Down))),
        -89.0, 89.0);

    auto rotate = [&](double target, double& value, double& speed) {
      const double desired = std::clamp((target - value) / 0.08, -180.0, 180.0);
      speed += std::clamp(desired - speed, -720.0 * dt_sec, 720.0 * dt_sec);
      value += speed * dt_sec;
    };
    rotate(target_yaw_deg_, yaw_deg_, yaw_speed_);
    rotate(target_pitch_deg_, pitch_deg_, pitch_speed_);
    pitch_deg_ = std::clamp(pitch_deg_, -89.0, 89.0);

    const Eigen::Matrix3d yaw =
        Eigen::AngleAxisd(yaw_deg_ * kPi / 180, Eigen::Vector3d::UnitY())
            .matrix();
    Eigen::Vector3d direction =
        yaw * Eigen::Vector3d(
                  int(isKeyPressed(Key::D)) - int(isKeyPressed(Key::A)), 0,
                  int(isKeyPressed(Key::S)) - int(isKeyPressed(Key::W)));
    direction.y() = int(isKeyPressed(Key::X)) - int(isKeyPressed(Key::Z));
    if (direction.norm() > 1) direction.normalize();

    const Eigen::Vector3d desired = direction * shared_params_.move_speed_mps_;
    Eigen::Vector3d change = desired - body_velocity_;
    if (change.norm() > 12 * dt_sec) change *= (12 * dt_sec) / change.norm();
    body_velocity_ += change;

    const Eigen::Vector3d requested = body_velocity_ * dt_sec;
    const Eigen::Vector3d center =
        precise_body_position_ +
        Eigen::Vector3d(0, shared_params_.sensor_height_m_, 0);
    const float radius = float(shared_params_.near_plane_m_ +
                               config_.camera.baseline / 2 + 0.05);
    const auto actual = limitSceneMotion(
        Mn::Vector3(center.x(), center.y(), center.z()),
        Mn::Vector3(requested.x(), requested.y(), requested.z()), radius,
        [this](const Mn::Vector3& origin, const Mn::Vector3& direction,
               float distance,
               float sphere_radius) -> std::optional<SceneMotionHit> {
          const auto hits = simulator_->castSphere(
              esp::geo::Ray{origin, direction}, sphere_radius, distance);
          if (!hits.hasHits()) return std::nullopt;
          const auto& hit = hits.hits.front();
          return SceneMotionHit{float(hit.rayDistance), hit.normal};
        });

    const Eigen::Vector3d displacement(actual.x(), actual.y(), actual.z());
    precise_body_position_ += displacement;
    body_velocity_ = displacement / dt_sec;
    body_position_ =
        Mn::Vector3(precise_body_position_.x(), precise_body_position_.y(),
                    precise_body_position_.z());
    syncRigTransforms();
  }

  void syncRigTransforms() {
    const Mn::Matrix4 body_transform =
        Mn::Matrix4::translation(body_position_) *
        Mn::Matrix4::rotationY(Mn::Deg{static_cast<float>(yaw_deg_)});
    agent_body_node_->setTransformation(body_transform);

    const Mn::Matrix4 rig_transform =
        Mn::Matrix4::translation(Mn::Vector3{
            0.0f, static_cast<float>(shared_params_.sensor_height_m_), 0.0f}) *
        Mn::Matrix4::rotationX(Mn::Deg{static_cast<float>(pitch_deg_)});
    sensor_rig_node_->setTransformation(rig_transform);
  }

  void renderStereoToDefaultFramebuffer() {
    Mn::GL::defaultFramebuffer.clear(Mn::GL::FramebufferClear::Color |
                                     Mn::GL::FramebufferClear::Depth);
    simulator_->drawObservation("stereo_left");
    simulator_->drawObservation("stereo_right");

    auto* left_target = simulator_->getRenderTarget("stereo_left");
    auto* right_target = simulator_->getRenderTarget("stereo_right");
    CHECK(left_target);
    CHECK(right_target);

    const Mn::Vector2i default_size =
        Mn::GL::defaultFramebuffer.viewport().size();
    const Mn::Range2Di left_area{{0, 0},
                                 {default_size.x() / 2, default_size.y()}};
    const Mn::Range2Di right_area{{default_size.x() / 2, 0},
                                  {default_size.x(), default_size.y()}};
    const Mn::Vector2i sensor_size(shared_params_.image_width_,
                                   shared_params_.image_height_);

    left_target->blitRgbaTo(Mn::GL::defaultFramebuffer,
                            aspectFitRect(left_area, sensor_size));
    right_target->blitRgbaTo(Mn::GL::defaultFramebuffer,
                             aspectFitRect(right_area, sensor_size));
  }

  bool readStereoBgrImages(cv::Mat* left_bgr, cv::Mat* right_bgr) {
    CHECK_NOTNULL(left_bgr);
    CHECK_NOTNULL(right_bgr);
    auto* left_target = simulator_->getRenderTarget("stereo_left");
    auto* right_target = simulator_->getRenderTarget("stereo_right");
    CHECK(left_target);
    CHECK(right_target);

    const Mn::Vector2i sensor_size = left_target->framebufferSize();
    const std::size_t rgba_bytes = static_cast<std::size_t>(sensor_size.x()) *
                                   static_cast<std::size_t>(sensor_size.y()) *
                                   4u;
    if (left_rgba_buffer_.size() != rgba_bytes) {
      left_rgba_buffer_ = Cr::Containers::Array<char>{Cr::NoInit, rgba_bytes};
    }
    if (right_rgba_buffer_.size() != rgba_bytes) {
      right_rgba_buffer_ = Cr::Containers::Array<char>{Cr::NoInit, rgba_bytes};
    }

    Mn::MutableImageView2D left_view{Mn::PixelFormat::RGBA8Unorm, sensor_size,
                                     left_rgba_buffer_};
    Mn::MutableImageView2D right_view{Mn::PixelFormat::RGBA8Unorm, sensor_size,
                                      right_rgba_buffer_};
    left_target->readFrameRgba(left_view);
    right_target->readFrameRgba(right_view);

    const cv::Mat left_rgba(sensor_size.y(), sensor_size.x(), CV_8UC4,
                            left_rgba_buffer_.data());
    const cv::Mat right_rgba(sensor_size.y(), sensor_size.x(), CV_8UC4,
                             right_rgba_buffer_.data());
    cv::Mat left_rgba_flipped;
    cv::Mat right_rgba_flipped;
    cv::flip(left_rgba, left_rgba_flipped, 0);
    cv::flip(right_rgba, right_rgba_flipped, 0);
    cv::cvtColor(left_rgba_flipped, *left_bgr, cv::COLOR_RGBA2BGR);
    cv::cvtColor(right_rgba_flipped, *right_bgr, cv::COLOR_RGBA2BGR);

    return !left_bgr->empty() && !right_bgr->empty();
  }

  Mn::Range2Di aspectFitRect(const Mn::Range2Di& area,
                             const Mn::Vector2i& source_size) const {
    const Mn::Vector2i area_size = area.size();
    if (area_size.x() <= 0 || area_size.y() <= 0 || source_size.x() <= 0 ||
        source_size.y() <= 0) {
      return area;
    }

    const double source_aspect =
        static_cast<double>(source_size.x()) / source_size.y();
    const double area_aspect =
        static_cast<double>(area_size.x()) / area_size.y();

    Mn::Vector2i fitted_size = area_size;
    if (area_aspect > source_aspect) {
      fitted_size = {
          static_cast<int>(std::round(area_size.y() * source_aspect)),
          area_size.y()};
    } else {
      fitted_size = {
          area_size.x(),
          static_cast<int>(std::round(area_size.x() / source_aspect))};
    }

    const Mn::Vector2i min_corner = area.min() + (area_size - fitted_size) / 2;
    return {min_corner, min_corner + fitted_size};
  }

  Mn::Vector2i getMousePosition(const Mn::Vector2& mouse_position) const {
    const Mn::Vector2 scaling =
        Mn::Vector2{framebufferSize()} / Mn::Vector2{windowSize()};
    return Mn::Vector2i(mouse_position * scaling);
  }

 private:
  PipelineConfig config_;
  SharedParams shared_params_;
  std::unique_ptr<Pipeline> pipeline_;
  std::unique_ptr<DisplayWorker> display_;

  esp::logging::LoggingContext logging_context_;
  esp::sim::Simulator::ptr simulator_;
  esp::scene::SceneGraph* active_scene_graph_ = nullptr;
  esp::scene::SceneNode* agent_body_node_ = nullptr;
  esp::scene::SceneNode* sensor_rig_node_ = nullptr;
  Cr::Containers::Array<char> left_rgba_buffer_, right_rgba_buffer_;

  Mn::Timeline timeline_;
  int64_t sim_timestamp_ns_ = 0, imu_step_ns_ = 5000000,
          camera_step_ns_ = 50000000;
  int64_t next_camera_ns_ = 50000000;
  double step_accumulator_ = 0;
  std::unique_ptr<SyntheticImu> imu_;
  std::vector<ImuSample> imu_batch_;
  std::optional<StereoFrame> pending_capture_;

  Eigen::Vector3d precise_body_position_ = Eigen::Vector3d::Zero();
  Eigen::Vector3d body_velocity_ = Eigen::Vector3d::Zero();
  double target_yaw_deg_ = 0, target_pitch_deg_ = 0, yaw_speed_ = 0,
         pitch_speed_ = 0;
  Mn::Vector3 body_position_{0, 0, 0};
  double yaw_deg_ = 0, pitch_deg_ = 0;

  bool look_drag_active_ = false;
  Mn::Vector2i previous_mouse_point_;

  size_t published_frame_count_ = 0;
  std::atomic_bool exit_requested_{false};
  Eigen::Matrix4d display_from_habitat_ = Eigen::Matrix4d::Identity();
};

}  // namespace

int main(int argc, char** argv) {
  google::InitGoogleLogging(argv[0]);
  google::ParseCommandLineFlags(&argc, &argv, true);

  try {
    std::osyncstream(std::cout)
        << "[startup] Opening Habitat window..." << std::endl;
    HabitatMeshViewer viewer({argc, argv});
    return viewer.exec();
  } catch (const std::exception& e) {
    LOG(ERROR) << e.what();
    return 1;
  }
}
