/* ----------------------------------------------------------------------------
 * Copyright 2017, Massachusetts Institute of Technology,
 * Cambridge, MA 02139
 * All Rights Reserved
 * Authors: Luca Carlone, et al. (see THANKS for the full author list)
 * See LICENSE for the license information
 * -------------------------------------------------------------------------- */

/**
 * @file   MinimalRvizDisplay.cpp
 * @brief  Minimal RViz-like Ogre display without ROS transport.
 */

#include "kimera-vio/visualizer/MinimalRvizDisplay.h"

#include <glog/logging.h>

#include <OGRE/OgreCamera.h>
#include <OGRE/OgreException.h>
#include <OGRE/OgreImage.h>
#include <OGRE/OgreLight.h>
#include <OGRE/OgreLog.h>
#include <OGRE/OgreLogManager.h>
#include <OGRE/OgreManualObject.h>
#include <OGRE/OgreMaterialManager.h>
#include <OGRE/OgrePass.h>
#include <OGRE/OgreRenderSystem.h>
#include <OGRE/OgreRenderWindow.h>
#include <OGRE/OgreRoot.h>
#include <OGRE/OgreSceneManager.h>
#include <OGRE/OgreSceneNode.h>
#include <OGRE/OgreTechnique.h>
#include <OGRE/OgreTextureManager.h>
#include <OGRE/OgreTextureUnitState.h>
#include <OGRE/OgreViewport.h>
#include <OGRE/Bites/OgreWindowEventUtilities.h>

#include <algorithm>
#include <cmath>
#include <opencv2/imgproc.hpp>
#include <string>

#include "kimera-vio/common/vio_types.h"

namespace VIO {
namespace {

constexpr const char* kMeshMaterial = "MinimalRvizDisplay/Mesh";
constexpr const char* kTexturedMeshMaterial = "MinimalRvizDisplay/TexturedMesh";
constexpr const char* kPointCloudMaterial = "MinimalRvizDisplay/PointCloud";
constexpr const char* kTrajectoryMaterial = "MinimalRvizDisplay/Trajectory";
constexpr const char* kFrustumMaterial = "MinimalRvizDisplay/Frustum";
constexpr const char* kGridMaterial = "MinimalRvizDisplay/Grid";
constexpr const char* kAxisXMaterial = "MinimalRvizDisplay/AxisX";
constexpr const char* kAxisYMaterial = "MinimalRvizDisplay/AxisY";
constexpr const char* kAxisZMaterial = "MinimalRvizDisplay/AxisZ";
constexpr const char* kTextureName = "MinimalRvizDisplay/MeshTexture";
#ifndef KIMERA_OGRE_PLUGIN_DIR
#define KIMERA_OGRE_PLUGIN_DIR "/usr/lib/x86_64-linux-gnu/OGRE"
#endif
constexpr const char* kOgrePluginDir = KIMERA_OGRE_PLUGIN_DIR;

Ogre::ColourValue colourFromBytes(const uint8_t r,
                                  const uint8_t g,
                                  const uint8_t b,
                                  const float a = 1.0f) {
  return Ogre::ColourValue(r / 255.0f, g / 255.0f, b / 255.0f, a);
}

Ogre::Vector3 toOgre(const cv::Vec3d& point) {
  return Ogre::Vector3(static_cast<Ogre::Real>(point[0]),
                       static_cast<Ogre::Real>(point[1]),
                       static_cast<Ogre::Real>(point[2]));
}

Ogre::Vector3 toOgre(const cv::Point3f& point) {
  return Ogre::Vector3(static_cast<Ogre::Real>(point.x),
                       static_cast<Ogre::Real>(point.y),
                       static_cast<Ogre::Real>(point.z));
}

bool getVertex(const cv::Mat& vertices, const int row, cv::Point3f* vertex) {
  CHECK_NOTNULL(vertex);
  if (vertices.empty() || row < 0 || row >= vertices.rows ||
      vertices.channels() != 3) {
    return false;
  }

  if (vertices.depth() == CV_32F) {
    *vertex = vertices.at<cv::Point3f>(row, 0);
    return true;
  }

  if (vertices.depth() == CV_64F) {
    const cv::Vec3d v = vertices.at<cv::Vec3d>(row, 0);
    *vertex = cv::Point3f(static_cast<float>(v[0]),
                          static_cast<float>(v[1]),
                          static_cast<float>(v[2]));
    return true;
  }

  return false;
}

bool getPoint(const cv::Mat& points, const int index, cv::Point3f* point) {
  CHECK_NOTNULL(point);
  if (points.empty() || index < 0 ||
      index >= static_cast<int>(points.total()) || points.channels() != 3) {
    return false;
  }

  if (points.depth() == CV_32F) {
    *point = points.ptr<cv::Point3f>()[index];
    return true;
  }

  if (points.depth() == CV_64F) {
    const cv::Vec3d v = points.ptr<cv::Vec3d>()[index];
    *point = cv::Point3f(static_cast<float>(v[0]),
                         static_cast<float>(v[1]),
                         static_cast<float>(v[2]));
    return true;
  }

  return false;
}

bool getTextureCoord(const cv::Mat& texture_coords,
                     const int row,
                     double* u,
                     double* v) {
  CHECK_NOTNULL(u);
  CHECK_NOTNULL(v);
  if (texture_coords.empty() || row < 0 || row >= texture_coords.rows ||
      texture_coords.channels() != 2) {
    return false;
  }

  if (texture_coords.depth() == CV_64F) {
    const cv::Vec2d tc = texture_coords.at<cv::Vec2d>(row, 0);
    *u = tc[0];
    *v = tc[1];
    return true;
  }

  if (texture_coords.depth() == CV_32F) {
    const cv::Vec2f tc = texture_coords.at<cv::Vec2f>(row, 0);
    *u = tc[0];
    *v = tc[1];
    return true;
  }

  return false;
}

Ogre::Vector3 normalFromTriangle(const Ogre::Vector3& p0,
                                 const Ogre::Vector3& p1,
                                 const Ogre::Vector3& p2) {
  Ogre::Vector3 normal = (p1 - p0).crossProduct(p2 - p0);
  if (normal.squaredLength() < 1e-12f) {
    return Ogre::Vector3::UNIT_Z;
  }
  normal.normalise();
  return normal;
}

cv::Vec3d poseTranslation(const cv::Affine3d& pose) {
  const cv::Vec3d t = pose.translation();
  return cv::Vec3d(t[0], t[1], t[2]);
}

cv::Vec3d transformPoint(const cv::Affine3d& pose, const cv::Vec3d& point) {
  return pose * point;
}

Ogre::MaterialPtr getOrCreateMaterial(const std::string& name) {
  Ogre::MaterialManager& material_manager =
      Ogre::MaterialManager::getSingleton();
  const Ogre::String group =
      Ogre::ResourceGroupManager::DEFAULT_RESOURCE_GROUP_NAME;
  Ogre::MaterialPtr material = material_manager.getByName(name, group);
  if (material.isNull()) {
    material = material_manager.create(name, group);
  }
  return material;
}

void configureUnlitMaterial(const std::string& name,
                            const Ogre::ColourValue& colour,
                            const Ogre::PolygonMode polygon_mode,
                            const Ogre::Real point_size = 1.0f) {
  Ogre::MaterialPtr material = getOrCreateMaterial(name);
  Ogre::Pass* pass = material->getTechnique(0)->getPass(0);
  pass->setLightingEnabled(false);
  pass->setAmbient(colour);
  pass->setDiffuse(colour);
  pass->setSelfIllumination(colour);
  pass->setPolygonMode(polygon_mode);
  pass->setPointSize(point_size);
  pass->setCullingMode(Ogre::CULL_NONE);
  pass->setVertexColourTracking(Ogre::TVC_AMBIENT | Ogre::TVC_DIFFUSE |
                                Ogre::TVC_SPECULAR);
}

}  // namespace

MinimalRvizDisplay::MinimalRvizDisplay(
    DisplayParams::Ptr display_params,
    const ShutdownPipelineCallback& shutdown_pipeline_cb)
    : DisplayBase(CHECK_NOTNULL(display_params)->display_type_),
      shutdown_pipeline_cb_(shutdown_pipeline_cb),
      initialized_(false),
      initialization_failed_(false),
      static_scene_created_(false),
      root_(nullptr),
      render_window_(nullptr),
      scene_manager_(nullptr),
      camera_(nullptr),
      light_(nullptr),
      mesh_object_(nullptr),
      point_cloud_object_(nullptr),
      trajectory_object_(nullptr),
      frustum_object_(nullptr),
      axes_object_(nullptr),
      grid_object_(nullptr),
      texture_cache_() {
  CHECK(display_type_ == DisplayType::kMinimalRviz);
}

MinimalRvizDisplay::~MinimalRvizDisplay() {
  if (root_) {
    root_->shutdown();
  }
}

void MinimalRvizDisplay::spinOnce(DisplayInputBase::UniquePtr&& display_input) {
  if (!initialize()) {
    return;
  }

  pumpWindow();
  if (!render_window_ || render_window_->isClosed()) {
    return;
  }

  if (!display_input) {
    root_->renderOneFrame();
    return;
  }

  VisualizerOutput::UniquePtr viz_output =
      castUnique<VisualizerOutput>(std::move(display_input));
  if (!viz_output || !viz_output->minimal_rviz_data_) {
    root_->renderOneFrame();
    return;
  }

  render(*viz_output->minimal_rviz_data_);
}

bool MinimalRvizDisplay::initialize() {
  if (initialized_) {
    return true;
  }
  if (initialization_failed_) {
    return false;
  }

  try {
    root_ = std::make_unique<Ogre::Root>("", "", "");
    if (Ogre::LogManager::getSingletonPtr()) {
      Ogre::LogManager::getSingleton().setLogDetail(Ogre::LL_LOW);
      Ogre::Log* default_log =
          Ogre::LogManager::getSingleton().getDefaultLog();
      if (default_log) {
        default_log->setDebugOutputEnabled(false);
      }
    }

    root_->loadPlugin(std::string(kOgrePluginDir) + "/RenderSystem_GL");

    Ogre::RenderSystem* render_system =
        root_->getRenderSystemByName("OpenGL Rendering Subsystem");
    if (!render_system) {
      render_system =
          root_->getRenderSystemByName("OpenGL 3+ Rendering Subsystem");
    }
    if (!render_system) {
      LOG(ERROR) << "MinimalRvizDisplay could not find an Ogre OpenGL "
                    "render system.";
      initialization_failed_ = true;
      return false;
    }

    root_->setRenderSystem(render_system);
    if (render_system->getConfigOptions().count("Full Screen")) {
      render_system->setConfigOption("Full Screen", "No");
    }
    if (render_system->getConfigOptions().count("Video Mode")) {
      render_system->setConfigOption("Video Mode", "1280 x 800");
    }
    root_->initialise(false);

    Ogre::NameValuePairList window_params;
    window_params["FSAA"] = "4";
    window_params["vsync"] = "true";
    render_window_ = root_->createRenderWindow(
        "Kimera MinimalRvizDisplay", 1280, 800, false, &window_params);
    CHECK_NOTNULL(render_window_);

    scene_manager_ = root_->createSceneManager(Ogre::ST_GENERIC);
    CHECK_NOTNULL(scene_manager_);
    scene_manager_->setAmbientLight(Ogre::ColourValue(0.45f, 0.48f, 0.52f));

    camera_ = scene_manager_->createCamera("MinimalRvizDisplayCamera");
    CHECK_NOTNULL(camera_);
    camera_->setNearClipDistance(0.05f);
    camera_->setFarClipDistance(500.0f);
    camera_->setAutoAspectRatio(true);
    camera_->setPosition(Ogre::Vector3(-4.0f, -6.0f, 3.0f));
    camera_->lookAt(Ogre::Vector3::ZERO);

    Ogre::Viewport* viewport = render_window_->addViewport(camera_);
    CHECK_NOTNULL(viewport);
    viewport->setBackgroundColour(Ogre::ColourValue(0.015f, 0.018f, 0.022f));

    light_ = scene_manager_->createLight("MinimalRvizDisplayKeyLight");
    CHECK_NOTNULL(light_);
    light_->setType(Ogre::Light::LT_DIRECTIONAL);
    light_->setDirection(Ogre::Vector3(-0.4f, -0.6f, -0.7f));
    light_->setDiffuseColour(Ogre::ColourValue(0.8f, 0.84f, 0.88f));
    light_->setSpecularColour(Ogre::ColourValue(0.35f, 0.38f, 0.42f));

    createMaterials();
    createStaticScene();
    initialized_ = true;
    root_->renderOneFrame();
    return true;
  } catch (const Ogre::Exception& exception) {
    LOG(ERROR) << "MinimalRvizDisplay Ogre initialization failed: "
               << exception.getFullDescription();
  } catch (const std::exception& exception) {
    LOG(ERROR) << "MinimalRvizDisplay initialization failed: "
               << exception.what();
  }

  initialization_failed_ = true;
  return false;
}

void MinimalRvizDisplay::createMaterials() {
  configureUnlitMaterial(
      kMeshMaterial, colourFromBytes(120, 190, 210, 230), Ogre::PM_SOLID);
  configureUnlitMaterial(kTexturedMeshMaterial,
                         Ogre::ColourValue::White,
                         Ogre::PM_SOLID);
  configureUnlitMaterial(
      kPointCloudMaterial, colourFromBytes(240, 246, 252), Ogre::PM_POINTS, 4);
  configureUnlitMaterial(
      kTrajectoryMaterial, colourFromBytes(235, 95, 85), Ogre::PM_SOLID);
  configureUnlitMaterial(
      kFrustumMaterial, colourFromBytes(250, 245, 220), Ogre::PM_SOLID);
  configureUnlitMaterial(
      kGridMaterial, colourFromBytes(78, 86, 98, 120), Ogre::PM_SOLID);
  configureUnlitMaterial(
      kAxisXMaterial, colourFromBytes(220, 60, 65), Ogre::PM_SOLID);
  configureUnlitMaterial(
      kAxisYMaterial, colourFromBytes(80, 190, 115), Ogre::PM_SOLID);
  configureUnlitMaterial(
      kAxisZMaterial, colourFromBytes(95, 145, 235), Ogre::PM_SOLID);

  Ogre::MaterialPtr textured_material = getOrCreateMaterial(kTexturedMeshMaterial);
  Ogre::Pass* pass = textured_material->getTechnique(0)->getPass(0);
  pass->setLightingEnabled(false);
  pass->setCullingMode(Ogre::CULL_NONE);
}

void MinimalRvizDisplay::render(const MinimalRvizRenderData& render_data) {
  updateTexture(render_data);
  updateMesh(render_data);
  updatePointCloud(render_data);
  updateTrajectory(render_data);
  updateCameraFrustum(render_data);
  updateCameraView(render_data);
  root_->renderOneFrame();
  pumpWindow();
}

void MinimalRvizDisplay::pumpWindow() {
  OgreBites::WindowEventUtilities::messagePump();
  if (render_window_ && render_window_->isClosed() && shutdown_pipeline_cb_) {
    shutdown_pipeline_cb_();
  }
}

Ogre::ManualObject* MinimalRvizDisplay::getManualObject(
    const std::string& name) {
  Ogre::ManualObject* object = scene_manager_->createManualObject(name);
  object->setDynamic(true);
  scene_manager_->getRootSceneNode()->attachObject(object);
  return object;
}

void MinimalRvizDisplay::updateMesh(
    const MinimalRvizRenderData& render_data) {
  if (!mesh_object_) {
    mesh_object_ = getManualObject("MinimalRvizDisplayMesh");
  }

  mesh_object_->clear();
  const cv::Mat& vertices = render_data.mesh_vertices_;
  const cv::Mat& polygons = render_data.mesh_polygons_;
  if (vertices.empty() || polygons.empty() || polygons.rows < 4) {
    return;
  }

  const bool use_texture = !render_data.mesh_texture_.empty() &&
                           !render_data.mesh_tcoords_.empty();
  const char* material = use_texture ? kTexturedMeshMaterial : kMeshMaterial;
  mesh_object_->begin(material, Ogre::RenderOperation::OT_TRIANGLE_LIST);

  for (int row = 0; row + 3 < polygons.rows; row += 4) {
    const int vertices_in_polygon = polygons.at<int32_t>(row, 0);
    if (vertices_in_polygon != 3) {
      continue;
    }

    const int i0 = polygons.at<int32_t>(row + 1, 0);
    const int i1 = polygons.at<int32_t>(row + 2, 0);
    const int i2 = polygons.at<int32_t>(row + 3, 0);

    cv::Point3f v0_cv;
    cv::Point3f v1_cv;
    cv::Point3f v2_cv;
    if (!getVertex(vertices, i0, &v0_cv) || !getVertex(vertices, i1, &v1_cv) ||
        !getVertex(vertices, i2, &v2_cv)) {
      continue;
    }

    const Ogre::Vector3 v0 = toOgre(v0_cv);
    const Ogre::Vector3 v1 = toOgre(v1_cv);
    const Ogre::Vector3 v2 = toOgre(v2_cv);
    const Ogre::Vector3 normal = normalFromTriangle(v0, v1, v2);
    const int indices[3] = {i0, i1, i2};
    const Ogre::Vector3 points[3] = {v0, v1, v2};

    for (int local = 0; local < 3; ++local) {
      const int vertex_index = indices[local];
      mesh_object_->position(points[local]);
      mesh_object_->normal(normal);
      if (use_texture) {
        double u = 0.0;
        double v = 0.0;
        if (getTextureCoord(render_data.mesh_tcoords_, vertex_index, &u, &v)) {
          mesh_object_->textureCoord(u, 1.0 - v);
        }
      } else {
        const float z_colour =
            std::clamp(0.45f + 0.07f * points[local].z, 0.25f, 0.95f);
        mesh_object_->colour(
            Ogre::ColourValue(0.24f, z_colour, 0.82f, 0.92f));
      }
    }
  }

  mesh_object_->end();
}

void MinimalRvizDisplay::updatePointCloud(
    const MinimalRvizRenderData& render_data) {
  if (!point_cloud_object_) {
    point_cloud_object_ = getManualObject("MinimalRvizDisplayPointCloud");
  }

  point_cloud_object_->clear();
  const cv::Mat& point_cloud = render_data.point_cloud_;
  if (point_cloud.empty()) {
    return;
  }

  point_cloud_object_->begin(kPointCloudMaterial,
                             Ogre::RenderOperation::OT_POINT_LIST);
  const int point_count = static_cast<int>(point_cloud.total());
  for (int i = 0; i < point_count; ++i) {
    cv::Point3f point;
    if (!getPoint(point_cloud, i, &point)) {
      continue;
    }
    point_cloud_object_->position(toOgre(point));
    point_cloud_object_->colour(Ogre::ColourValue(0.92f, 0.96f, 1.0f, 0.8f));
  }
  point_cloud_object_->end();
}

void MinimalRvizDisplay::updateTrajectory(
    const MinimalRvizRenderData& render_data) {
  if (!trajectory_object_) {
    trajectory_object_ = getManualObject("MinimalRvizDisplayTrajectory");
  }

  trajectory_object_->clear();
  if (render_data.trajectory_poses_.size() < 2u) {
    return;
  }

  trajectory_object_->begin(kTrajectoryMaterial,
                            Ogre::RenderOperation::OT_LINE_STRIP);
  for (const cv::Affine3d& pose : render_data.trajectory_poses_) {
    trajectory_object_->position(toOgre(poseTranslation(pose)));
  }
  trajectory_object_->end();
}

void MinimalRvizDisplay::updateCameraFrustum(
    const MinimalRvizRenderData& render_data) {
  if (!frustum_object_) {
    frustum_object_ = getManualObject("MinimalRvizDisplayCameraFrustum");
  }

  frustum_object_->clear();
  if (render_data.trajectory_poses_.empty()) {
    return;
  }

  const cv::Affine3d& pose = render_data.camera_pose_;
  const cv::Vec3d origin = poseTranslation(pose);
  const double depth = 0.55;
  const double half_width = 0.36;
  const double half_height = 0.24;
  const cv::Vec3d corners[4] = {
      transformPoint(pose, cv::Vec3d(-half_width, -half_height, depth)),
      transformPoint(pose, cv::Vec3d(half_width, -half_height, depth)),
      transformPoint(pose, cv::Vec3d(half_width, half_height, depth)),
      transformPoint(pose, cv::Vec3d(-half_width, half_height, depth))};

  frustum_object_->begin(kFrustumMaterial, Ogre::RenderOperation::OT_LINE_LIST);
  for (const cv::Vec3d& corner : corners) {
    frustum_object_->position(toOgre(origin));
    frustum_object_->position(toOgre(corner));
  }
  for (int i = 0; i < 4; ++i) {
    frustum_object_->position(toOgre(corners[i]));
    frustum_object_->position(toOgre(corners[(i + 1) % 4]));
  }
  frustum_object_->end();
}

void MinimalRvizDisplay::updateCameraView(
    const MinimalRvizRenderData& render_data) {
  if (render_data.trajectory_poses_.empty()) {
    return;
  }

  const Ogre::Vector3 target = toOgre(poseTranslation(render_data.camera_pose_));
  const Ogre::Vector3 eye = target + Ogre::Vector3(-4.5f, -6.5f, 3.2f);
  camera_->setPosition(eye);
  camera_->lookAt(target);
}

void MinimalRvizDisplay::createStaticScene() {
  if (static_scene_created_) {
    return;
  }

  axes_object_ = getManualObject("MinimalRvizDisplayAxes");
  axes_object_->begin(kAxisXMaterial, Ogre::RenderOperation::OT_LINE_LIST);
  axes_object_->position(Ogre::Vector3::ZERO);
  axes_object_->position(Ogre::Vector3(1.2f, 0.0f, 0.0f));
  axes_object_->end();
  axes_object_->begin(kAxisYMaterial, Ogre::RenderOperation::OT_LINE_LIST);
  axes_object_->position(Ogre::Vector3::ZERO);
  axes_object_->position(Ogre::Vector3(0.0f, 1.2f, 0.0f));
  axes_object_->end();
  axes_object_->begin(kAxisZMaterial, Ogre::RenderOperation::OT_LINE_LIST);
  axes_object_->position(Ogre::Vector3::ZERO);
  axes_object_->position(Ogre::Vector3(0.0f, 0.0f, 1.2f));
  axes_object_->end();

  grid_object_ = getManualObject("MinimalRvizDisplayGrid");
  grid_object_->begin(kGridMaterial, Ogre::RenderOperation::OT_LINE_LIST);
  constexpr int kGridExtent = 12;
  constexpr float kGridStep = 0.5f;
  for (int i = -kGridExtent; i <= kGridExtent; ++i) {
    const float x = i * kGridStep;
    const float min = -kGridExtent * kGridStep;
    const float max = kGridExtent * kGridStep;
    grid_object_->position(Ogre::Vector3(x, min, 0.0f));
    grid_object_->position(Ogre::Vector3(x, max, 0.0f));
    grid_object_->position(Ogre::Vector3(min, x, 0.0f));
    grid_object_->position(Ogre::Vector3(max, x, 0.0f));
  }
  grid_object_->end();

  static_scene_created_ = true;
}

void MinimalRvizDisplay::updateTexture(
    const MinimalRvizRenderData& render_data) {
  if (render_data.mesh_texture_.empty()) {
    return;
  }

  if (render_data.mesh_texture_.channels() == 1) {
    cv::cvtColor(render_data.mesh_texture_, texture_cache_, cv::COLOR_GRAY2BGR);
  } else if (render_data.mesh_texture_.channels() == 4) {
    cv::cvtColor(render_data.mesh_texture_, texture_cache_, cv::COLOR_BGRA2BGR);
  } else {
    texture_cache_ = render_data.mesh_texture_.clone();
  }

  if (texture_cache_.empty() || texture_cache_.depth() != CV_8U ||
      texture_cache_.channels() != 3) {
    return;
  }

  Ogre::Image ogre_image;
  ogre_image.loadDynamicImage(texture_cache_.data,
                              texture_cache_.cols,
                              texture_cache_.rows,
                              Ogre::PF_B8G8R8);

  const Ogre::String group =
      Ogre::ResourceGroupManager::DEFAULT_RESOURCE_GROUP_NAME;
  Ogre::TextureManager& texture_manager = Ogre::TextureManager::getSingleton();
  if (!texture_manager.getByName(kTextureName, group).isNull()) {
    texture_manager.remove(kTextureName, group);
  }
  Ogre::TexturePtr texture =
      texture_manager.loadImage(kTextureName, group, ogre_image);

  Ogre::MaterialPtr material = getOrCreateMaterial(kTexturedMeshMaterial);
  Ogre::Pass* pass = material->getTechnique(0)->getPass(0);
  Ogre::TextureUnitState* texture_unit = nullptr;
  if (pass->getNumTextureUnitStates() == 0) {
    texture_unit = pass->createTextureUnitState();
  } else {
    texture_unit = pass->getTextureUnitState(0);
  }
  texture_unit->setTexture(texture);
}

}  // namespace VIO
