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
#include <OGRE/OgreRenderQueue.h>
#include <OGRE/OgreRoot.h>
#include <OGRE/OgreSceneManager.h>
#include <OGRE/OgreSceneNode.h>
#include <OGRE/OgreTechnique.h>
#include <OGRE/OgreTextureManager.h>
#include <OGRE/OgreTextureUnitState.h>
#include <OGRE/OgreViewport.h>
#include <OGRE/Bites/OgreWindowEventUtilities.h>

#ifdef KIMERA_HAVE_X11
#include <X11/Xlib.h>
#include <X11/keysym.h>
#endif

#include <algorithm>
#include <cmath>
#include <limits>
#include <opencv2/imgproc.hpp>
#include <string>
#include <vector>

#include "kimera-vio/common/vio_types.h"

namespace VIO {
namespace {

constexpr const char* kMeshMaterial = "MinimalRvizDisplay/Mesh";
constexpr const char* kTexturedMeshMaterial = "MinimalRvizDisplay/TexturedMesh";
constexpr const char* kMeshWireMaterial = "MinimalRvizDisplay/MeshWire";
constexpr const char* kOverlayMeshMaterial = "MinimalRvizDisplay/OverlayMesh";
constexpr const char* kOverlayMeshWireMaterial =
    "MinimalRvizDisplay/OverlayMeshWire";
constexpr const char* kPointCloudMaterial = "MinimalRvizDisplay/PointCloud";
constexpr const char* kTrajectoryMaterial = "MinimalRvizDisplay/Trajectory";
constexpr const char* kFrustumMaterial = "MinimalRvizDisplay/Frustum";
constexpr const char* kOriginMaterial = "MinimalRvizDisplay/Origin";
constexpr const char* kGroundPlaneMaterial = "MinimalRvizDisplay/GroundPlane";
constexpr const char* kGridMaterial = "MinimalRvizDisplay/Grid";
constexpr const char* kAxisXMaterial = "MinimalRvizDisplay/AxisX";
constexpr const char* kAxisYMaterial = "MinimalRvizDisplay/AxisY";
constexpr const char* kAxisZMaterial = "MinimalRvizDisplay/AxisZ";
constexpr const char* kInsetMaterial = "MinimalRvizDisplay/CameraInset";
constexpr const char* kInsetRightMaterial = "MinimalRvizDisplay/CameraInsetRight";
constexpr const char* kTextureName = "MinimalRvizDisplay/MeshTexture";
constexpr const char* kInsetTextureName = "MinimalRvizDisplay/CameraInsetTexture";
constexpr const char* kInsetRightTextureName =
    "MinimalRvizDisplay/CameraInsetRightTexture";
constexpr unsigned int kInsetWidthPixels = 397u;
constexpr unsigned int kInsetHeightPixels = 256u;
constexpr bool kUseMainViewTexture = true;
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

bool getClampedTextureCoord(const cv::Mat& texture_coords,
                            const int row,
                            double* u,
                            double* v) {
  CHECK_NOTNULL(u);
  CHECK_NOTNULL(v);
  if (!getTextureCoord(texture_coords, row, u, v) || !std::isfinite(*u) ||
      !std::isfinite(*v)) {
    return false;
  }

  *u = std::clamp(*u, 0.0, 1.0);
  *v = std::clamp(*v, 0.0, 1.0);
  return true;
}

bool isFiniteVector(const Ogre::Vector3& point) {
  return std::isfinite(point.x) && std::isfinite(point.y) &&
         std::isfinite(point.z);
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

struct RenderTriangle {
  Ogre::Vector3 points[3];
  double texture_u[3] = {0.0, 0.0, 0.0};
  double texture_v[3] = {0.0, 0.0, 0.0};
  Ogre::Vector3 normal = Ogre::Vector3::UNIT_Z;
};

void appendLine(Ogre::ManualObject* object,
                const Ogre::Vector3& start,
                const Ogre::Vector3& end,
                const Ogre::ColourValue& colour);
Ogre::MaterialPtr getOrCreateMaterial(const std::string& name);

void updateInsetQuad(Ogre::SceneManager* scene_manager,
                     const cv::Mat& image,
                     const char* material_name,
                     const char* texture_name,
                     cv::Mat* texture_cache,
                     Ogre::ManualObject** inset_object) {
  CHECK_NOTNULL(texture_cache);
  CHECK_NOTNULL(inset_object);
  if (!scene_manager) {
    return;
  }

  if (*inset_object) {
    (*inset_object)->clear();
  }
  if (image.empty()) {
    return;
  }

  if (image.channels() == 1) {
    cv::cvtColor(image, *texture_cache, cv::COLOR_GRAY2BGR);
  } else if (image.channels() == 4) {
    cv::cvtColor(image, *texture_cache, cv::COLOR_BGRA2BGR);
  } else {
    *texture_cache = image.clone();
  }

  if (texture_cache->empty() || texture_cache->depth() != CV_8U ||
      texture_cache->channels() != 3) {
    return;
  }

  Ogre::Image ogre_image;
  ogre_image.loadDynamicImage(texture_cache->data,
                              texture_cache->cols,
                              texture_cache->rows,
                              Ogre::PF_B8G8R8);
  const Ogre::String group =
      Ogre::ResourceGroupManager::DEFAULT_RESOURCE_GROUP_NAME;
  Ogre::TextureManager& texture_manager = Ogre::TextureManager::getSingleton();
  if (!texture_manager.getByName(texture_name, group).isNull()) {
    texture_manager.remove(texture_name, group);
  }
  Ogre::TexturePtr texture =
      texture_manager.loadImage(texture_name, group, ogre_image);

  Ogre::MaterialPtr material = getOrCreateMaterial(material_name);
  Ogre::Pass* pass = material->getTechnique(0)->getPass(0);
  Ogre::TextureUnitState* texture_unit = nullptr;
  if (pass->getNumTextureUnitStates() == 0) {
    texture_unit = pass->createTextureUnitState();
  } else {
    texture_unit = pass->getTextureUnitState(0);
  }
  texture_unit->setTexture(texture);
  texture_unit->setTextureAddressingMode(Ogre::TextureUnitState::TAM_CLAMP);

  if (!*inset_object) {
    *inset_object = scene_manager->createManualObject(material_name);
    (*inset_object)->setDynamic(true);
    scene_manager->getRootSceneNode()->attachObject(*inset_object);
  }

  (*inset_object)->begin(material_name, Ogre::RenderOperation::OT_TRIANGLE_LIST);
  (*inset_object)->position(Ogre::Vector3(-1.0f, -1.0f, 0.0f));
  (*inset_object)->textureCoord(0.0f, 1.0f);
  (*inset_object)->position(Ogre::Vector3(1.0f, -1.0f, 0.0f));
  (*inset_object)->textureCoord(1.0f, 1.0f);
  (*inset_object)->position(Ogre::Vector3(1.0f, 1.0f, 0.0f));
  (*inset_object)->textureCoord(1.0f, 0.0f);
  (*inset_object)->position(Ogre::Vector3(-1.0f, -1.0f, 0.0f));
  (*inset_object)->textureCoord(0.0f, 1.0f);
  (*inset_object)->position(Ogre::Vector3(1.0f, 1.0f, 0.0f));
  (*inset_object)->textureCoord(1.0f, 0.0f);
  (*inset_object)->position(Ogre::Vector3(-1.0f, 1.0f, 0.0f));
  (*inset_object)->textureCoord(0.0f, 0.0f);
  (*inset_object)->end();
}

std::vector<RenderTriangle> collectRenderableMeshTriangles(
    const cv::Mat& vertices,
    const cv::Mat& polygons,
    const cv::Mat& texture_coords,
    const bool use_texture) {
  std::vector<RenderTriangle> triangles;
  if (vertices.empty() || polygons.empty() || polygons.rows < 4) {
    return triangles;
  }

  triangles.reserve(static_cast<size_t>(polygons.rows / 4));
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
    if (!isFiniteVector(v0) || !isFiniteVector(v1) || !isFiniteVector(v2) ||
        (v1 - v0).crossProduct(v2 - v0).squaredLength() < 1e-10f) {
      continue;
    }

    RenderTriangle triangle;
    triangle.points[0] = v0;
    triangle.points[1] = v1;
    triangle.points[2] = v2;
    triangle.normal = normalFromTriangle(v0, v1, v2);
    if (use_texture &&
        (!getClampedTextureCoord(texture_coords,
                                 i0,
                                 &triangle.texture_u[0],
                                 &triangle.texture_v[0]) ||
         !getClampedTextureCoord(texture_coords,
                                 i1,
                                 &triangle.texture_u[1],
                                 &triangle.texture_v[1]) ||
         !getClampedTextureCoord(texture_coords,
                                 i2,
                                 &triangle.texture_u[2],
                                 &triangle.texture_v[2]))) {
      continue;
    }

    triangles.push_back(triangle);
  }

  return triangles;
}

void renderMeshTriangles(Ogre::ManualObject* mesh_object,
                         Ogre::ManualObject* mesh_wire_object,
                         const std::vector<RenderTriangle>& triangles,
                         const char* mesh_material,
                         const char* mesh_wire_material,
                         const bool use_texture,
                         const bool shade_by_height,
                         const Ogre::ColourValue& fill_colour,
                         const Ogre::ColourValue& wire_colour) {
  CHECK_NOTNULL(mesh_object);
  CHECK_NOTNULL(mesh_wire_object);
  if (triangles.empty()) {
    return;
  }

  mesh_object->begin(mesh_material, Ogre::RenderOperation::OT_TRIANGLE_LIST);
  mesh_wire_object->begin(mesh_wire_material,
                          Ogre::RenderOperation::OT_LINE_LIST);

  for (const RenderTriangle& triangle : triangles) {
    for (int local = 0; local < 3; ++local) {
      mesh_object->position(triangle.points[local]);
      mesh_object->normal(triangle.normal);
      if (use_texture) {
        mesh_object->textureCoord(triangle.texture_u[local],
                                  1.0 - triangle.texture_v[local]);
      } else if (shade_by_height) {
        const float z_colour =
            std::clamp(0.45f + 0.07f * triangle.points[local].z, 0.25f, 0.95f);
        mesh_object->colour(
            Ogre::ColourValue(z_colour, z_colour, z_colour, 0.18f));
      } else {
        mesh_object->colour(fill_colour);
      }
    }

    appendLine(
        mesh_wire_object, triangle.points[0], triangle.points[1], wire_colour);
    appendLine(
        mesh_wire_object, triangle.points[1], triangle.points[2], wire_colour);
    appendLine(
        mesh_wire_object, triangle.points[2], triangle.points[0], wire_colour);
  }

  mesh_object->end();
  mesh_wire_object->end();
}

void appendLine(Ogre::ManualObject* object,
                const Ogre::Vector3& start,
                const Ogre::Vector3& end,
                const Ogre::ColourValue& colour) {
  CHECK_NOTNULL(object);
  object->position(start);
  object->colour(colour);
  object->position(end);
  object->colour(colour);
}

void includeBoundsPoint(const Ogre::Vector3& point,
                        Ogre::Vector3* min_point,
                        Ogre::Vector3* max_point,
                        bool* has_point) {
  CHECK_NOTNULL(min_point);
  CHECK_NOTNULL(max_point);
  CHECK_NOTNULL(has_point);
  if (!*has_point) {
    *min_point = point;
    *max_point = point;
    *has_point = true;
    return;
  }

  min_point->x = std::min(min_point->x, point.x);
  min_point->y = std::min(min_point->y, point.y);
  min_point->z = std::min(min_point->z, point.z);
  max_point->x = std::max(max_point->x, point.x);
  max_point->y = std::max(max_point->y, point.y);
  max_point->z = std::max(max_point->z, point.z);
}

void includeBoundsPointAndGroundProjection(const Ogre::Vector3& point,
                                           Ogre::Vector3* min_point,
                                           Ogre::Vector3* max_point,
                                           bool* has_point) {
  includeBoundsPoint(point, min_point, max_point, has_point);
  includeBoundsPoint(Ogre::Vector3(point.x, point.y, 0.0f),
                     min_point,
                     max_point,
                     has_point);
}

bool computeSceneBounds(const MinimalRvizRenderData& render_data,
                        Ogre::Vector3* center,
                        Ogre::Real* radius) {
  CHECK_NOTNULL(center);
  CHECK_NOTNULL(radius);
  Ogre::Vector3 min_point(std::numeric_limits<Ogre::Real>::max(),
                          std::numeric_limits<Ogre::Real>::max(),
                          std::numeric_limits<Ogre::Real>::max());
  Ogre::Vector3 max_point(std::numeric_limits<Ogre::Real>::lowest(),
                          std::numeric_limits<Ogre::Real>::lowest(),
                          std::numeric_limits<Ogre::Real>::lowest());
  bool has_point = false;

  includeBoundsPoint(Ogre::Vector3::ZERO, &min_point, &max_point, &has_point);
  includeBoundsPointAndGroundProjection(
      toOgre(poseTranslation(render_data.camera_pose_)),
      &min_point,
      &max_point,
      &has_point);

  const bool use_texture = kUseMainViewTexture &&
                           !render_data.mesh_texture_.empty() &&
                           !render_data.mesh_tcoords_.empty();
  const std::vector<RenderTriangle> mesh_triangles =
      collectRenderableMeshTriangles(render_data.mesh_vertices_,
                                     render_data.mesh_polygons_,
                                     render_data.mesh_tcoords_,
                                     use_texture);
  for (const RenderTriangle& triangle : mesh_triangles) {
    for (const Ogre::Vector3& point : triangle.points) {
      includeBoundsPointAndGroundProjection(
          point, &min_point, &max_point, &has_point);
    }
  }

  const std::vector<RenderTriangle> overlay_mesh_triangles =
      collectRenderableMeshTriangles(render_data.overlay_mesh_vertices_,
                                     render_data.overlay_mesh_polygons_,
                                     cv::Mat(),
                                     false);
  for (const RenderTriangle& triangle : overlay_mesh_triangles) {
    for (const Ogre::Vector3& point : triangle.points) {
      includeBoundsPointAndGroundProjection(
          point, &min_point, &max_point, &has_point);
    }
  }

  const int point_count = static_cast<int>(render_data.point_cloud_.total());
  for (int i = 0; i < point_count; ++i) {
    cv::Point3f point;
    if (getPoint(render_data.point_cloud_, i, &point)) {
      includeBoundsPointAndGroundProjection(
          toOgre(point), &min_point, &max_point, &has_point);
    }
  }

  for (const cv::Affine3d& pose : render_data.trajectory_poses_) {
    includeBoundsPointAndGroundProjection(toOgre(poseTranslation(pose)),
                                          &min_point,
                                          &max_point,
                                          &has_point);
  }

  if (!has_point) {
    return false;
  }

  *center = (min_point + max_point) * 0.5f;
  *radius = std::max((max_point - min_point).length() * 0.5f, 1.5f);
  return true;
}

bool hasBootstrapSceneGeometry(const MinimalRvizRenderData& render_data,
                               const Ogre::Real radius) {
  constexpr size_t kMinPointCloudPoints = 64u;
  constexpr size_t kMinTrajectoryPoses = 12u;
  constexpr Ogre::Real kMinTrajectoryRadius = 2.0f;

  if (!render_data.overlay_mesh_polygons_.empty() &&
      render_data.overlay_mesh_polygons_.rows >= 4) {
    return true;
  }
  if (!render_data.mesh_polygons_.empty() &&
      render_data.mesh_polygons_.rows >= 4) {
    return true;
  }
  if (render_data.point_cloud_.total() >= kMinPointCloudPoints) {
    return true;
  }
  if (render_data.trajectory_poses_.size() >= kMinTrajectoryPoses &&
      radius >= kMinTrajectoryRadius) {
    return true;
  }
  return false;
}

double clampPitch(const double pitch) {
  constexpr double kMinPitch = -1.25;
  constexpr double kMaxPitch = 1.25;
  return std::clamp(pitch, kMinPitch, kMaxPitch);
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
  pass->setVertexColourTracking(Ogre::TVC_NONE);
}

void configureTransparentUnlitMaterial(const std::string& name,
                                       const Ogre::ColourValue& colour,
                                       const Ogre::PolygonMode polygon_mode) {
  configureUnlitMaterial(name, colour, polygon_mode);
  Ogre::MaterialPtr material = getOrCreateMaterial(name);
  Ogre::Pass* pass = material->getTechnique(0)->getPass(0);
  pass->setSceneBlending(Ogre::SBT_TRANSPARENT_ALPHA);
  pass->setDepthWriteEnabled(false);
}

void disableMaterialDepth(const std::string& name) {
  Ogre::MaterialPtr material = getOrCreateMaterial(name);
  Ogre::Pass* pass = material->getTechnique(0)->getPass(0);
  pass->setDepthCheckEnabled(false);
  pass->setDepthWriteEnabled(false);
}

void enableMaterialVertexColours(const std::string& name) {
  Ogre::MaterialPtr material = getOrCreateMaterial(name);
  Ogre::Pass* pass = material->getTechnique(0)->getPass(0);
  pass->setVertexColourTracking(Ogre::TVC_AMBIENT |
                                Ogre::TVC_DIFFUSE |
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
      camera_view_initialized_(false),
      view_target_x_(0.0),
      view_target_y_(0.0),
      view_target_z_(0.0),
      view_distance_(8.0),
      view_yaw_(0.0),
      view_pitch_(0.0),
      mouse_dragging_(false),
      mouse_drag_button_(0u),
      last_mouse_x_(0),
      last_mouse_y_(0),
      root_(nullptr),
      render_window_(nullptr),
      scene_manager_(nullptr),
      inset_scene_manager_(nullptr),
      inset_scene_manager_right_(nullptr),
      camera_(nullptr),
      inset_camera_(nullptr),
      inset_camera_right_(nullptr),
      inset_viewport_(nullptr),
      inset_viewport_right_(nullptr),
      light_(nullptr),
      mesh_object_(nullptr),
      mesh_wire_object_(nullptr),
      overlay_mesh_object_(nullptr),
      overlay_mesh_wire_object_(nullptr),
      point_cloud_object_(nullptr),
      trajectory_object_(nullptr),
      frustum_object_(nullptr),
      axes_object_(nullptr),
      ground_plane_object_(nullptr),
      grid_object_(nullptr),
      inset_object_(nullptr),
      inset_object_right_(nullptr),
      texture_cache_(),
      inset_texture_cache_(),
      inset_texture_cache_right_(),
      x_display_(nullptr),
      x_window_(0) {
  CHECK(display_type_ == DisplayType::kMinimalRviz);
}

MinimalRvizDisplay::~MinimalRvizDisplay() {
#ifdef KIMERA_HAVE_X11
  if (x_display_) {
    XCloseDisplay(static_cast<::Display*>(x_display_));
    x_display_ = nullptr;
  }
#endif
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

  if (mouse_dragging_) {
    root_->renderOneFrame();
    return;
  }

  RvizVisualizerOutput::UniquePtr viz_output =
      castUnique<RvizVisualizerOutput>(std::move(display_input));
  if (!viz_output) {
    root_->renderOneFrame();
    return;
  }

  render(viz_output->render_data_);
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

#ifdef KIMERA_HAVE_X11
    render_window_->getCustomAttribute("WINDOW", &x_window_);
    x_display_ = XOpenDisplay(nullptr);
    if (x_display_ && x_window_ != 0) {
      XSelectInput(static_cast<::Display*>(x_display_),
                   static_cast<::Window>(x_window_),
                   KeyPressMask | ButtonPressMask | ButtonReleaseMask |
                       PointerMotionMask | StructureNotifyMask | ExposureMask);
      XFlush(static_cast<::Display*>(x_display_));
    }
#endif

    scene_manager_ = root_->createSceneManager(Ogre::ST_GENERIC);
    CHECK_NOTNULL(scene_manager_);
    scene_manager_->setAmbientLight(Ogre::ColourValue(0.82f, 0.84f, 0.86f));

    inset_scene_manager_ = root_->createSceneManager(Ogre::ST_GENERIC);
    CHECK_NOTNULL(inset_scene_manager_);
    inset_scene_manager_->setAmbientLight(Ogre::ColourValue::White);
    inset_scene_manager_right_ = root_->createSceneManager(Ogre::ST_GENERIC);
    CHECK_NOTNULL(inset_scene_manager_right_);
    inset_scene_manager_right_->setAmbientLight(Ogre::ColourValue::White);

    camera_ = scene_manager_->createCamera("MinimalRvizDisplayCamera");
    CHECK_NOTNULL(camera_);
    camera_->setNearClipDistance(0.05f);
    camera_->setFarClipDistance(500.0f);
    camera_->setAutoAspectRatio(true);
    camera_->setFixedYawAxis(true, Ogre::Vector3::UNIT_Z);
    camera_->setPosition(Ogre::Vector3(-6.0f, -7.0f, 3.5f));
    camera_->lookAt(Ogre::Vector3::ZERO);

    Ogre::Viewport* viewport = render_window_->addViewport(camera_);
    CHECK_NOTNULL(viewport);
    viewport->setBackgroundColour(Ogre::ColourValue::White);

    inset_camera_ = inset_scene_manager_->createCamera(
        "MinimalRvizDisplayInsetCamera");
    CHECK_NOTNULL(inset_camera_);
    inset_camera_->setProjectionType(Ogre::PT_ORTHOGRAPHIC);
    inset_camera_->setOrthoWindow(2.0f, 2.0f);
    inset_camera_->setNearClipDistance(0.1f);
    inset_camera_->setFarClipDistance(10.0f);
    inset_camera_->setPosition(Ogre::Vector3(0.0f, 0.0f, 1.0f));
    inset_camera_->lookAt(Ogre::Vector3::ZERO);

    inset_viewport_ = render_window_->addViewport(inset_camera_, 1);
    CHECK_NOTNULL(inset_viewport_);
    inset_viewport_->setBackgroundColour(Ogre::ColourValue::Black);

    inset_camera_right_ = inset_scene_manager_right_->createCamera(
        "MinimalRvizDisplayInsetRightCamera");
    CHECK_NOTNULL(inset_camera_right_);
    inset_camera_right_->setProjectionType(Ogre::PT_ORTHOGRAPHIC);
    inset_camera_right_->setOrthoWindow(2.0f, 2.0f);
    inset_camera_right_->setNearClipDistance(0.1f);
    inset_camera_right_->setFarClipDistance(10.0f);
    inset_camera_right_->setPosition(Ogre::Vector3(0.0f, 0.0f, 1.0f));
    inset_camera_right_->lookAt(Ogre::Vector3::ZERO);

    inset_viewport_right_ = render_window_->addViewport(inset_camera_right_, 2);
    CHECK_NOTNULL(inset_viewport_right_);
    inset_viewport_right_->setBackgroundColour(Ogre::ColourValue::Black);
    updateInsetViewportLayout();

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
  configureTransparentUnlitMaterial(
      kMeshMaterial, colourFromBytes(165, 165, 165, 0.18f), Ogre::PM_SOLID);
  configureUnlitMaterial(kTexturedMeshMaterial,
                         Ogre::ColourValue::White,
                         Ogre::PM_SOLID);
  configureUnlitMaterial(
      kMeshWireMaterial, colourFromBytes(150, 150, 150, 220), Ogre::PM_SOLID);
  configureTransparentUnlitMaterial(
      kOverlayMeshMaterial, colourFromBytes(225, 165, 96, 0.08f), Ogre::PM_SOLID);
  configureUnlitMaterial(kOverlayMeshWireMaterial,
                         colourFromBytes(230, 150, 80),
                         Ogre::PM_SOLID);
  configureUnlitMaterial(
      kPointCloudMaterial, colourFromBytes(0, 230, 20), Ogre::PM_POINTS, 4);
  configureUnlitMaterial(
      kTrajectoryMaterial, colourFromBytes(70, 110, 230), Ogre::PM_SOLID);
  configureUnlitMaterial(kFrustumMaterial,
                         colourFromBytes(20, 60, 210),
                         Ogre::PM_SOLID,
                         8);
  configureUnlitMaterial(kOriginMaterial,
                         colourFromBytes(30, 30, 30),
                         Ogre::PM_SOLID,
                         9);
  configureTransparentUnlitMaterial(
      kGroundPlaneMaterial, colourFromBytes(214, 214, 214, 115), Ogre::PM_SOLID);
  configureUnlitMaterial(
      kGridMaterial, colourFromBytes(180, 180, 180), Ogre::PM_SOLID);
  configureUnlitMaterial(
      kAxisXMaterial, colourFromBytes(220, 60, 65), Ogre::PM_SOLID);
  configureUnlitMaterial(
      kAxisYMaterial, colourFromBytes(80, 190, 115), Ogre::PM_SOLID);
  configureUnlitMaterial(
      kAxisZMaterial, colourFromBytes(95, 145, 235), Ogre::PM_SOLID);
  configureUnlitMaterial(kInsetMaterial, Ogre::ColourValue::White, Ogre::PM_SOLID);
  configureUnlitMaterial(
      kInsetRightMaterial, Ogre::ColourValue::White, Ogre::PM_SOLID);

  Ogre::MaterialPtr textured_material = getOrCreateMaterial(kTexturedMeshMaterial);
  Ogre::Pass* pass = textured_material->getTechnique(0)->getPass(0);
  pass->setLightingEnabled(false);
  pass->setCullingMode(Ogre::CULL_NONE);

  Ogre::MaterialPtr wire_material = getOrCreateMaterial(kMeshWireMaterial);
  Ogre::Pass* wire_pass = wire_material->getTechnique(0)->getPass(0);
  wire_pass->setAmbient(colourFromBytes(150, 150, 150));
  wire_pass->setDiffuse(colourFromBytes(150, 150, 150));
  wire_pass->setSelfIllumination(colourFromBytes(150, 150, 150));
  wire_pass->setDepthCheckEnabled(true);
  wire_pass->setDepthWriteEnabled(false);
  wire_pass->setVertexColourTracking(Ogre::TVC_AMBIENT |
                                     Ogre::TVC_DIFFUSE |
                                     Ogre::TVC_SPECULAR);

  Ogre::MaterialPtr overlay_wire_material =
      getOrCreateMaterial(kOverlayMeshWireMaterial);
  Ogre::Pass* overlay_wire_pass =
      overlay_wire_material->getTechnique(0)->getPass(0);
  overlay_wire_pass->setAmbient(colourFromBytes(230, 150, 80));
  overlay_wire_pass->setDiffuse(colourFromBytes(230, 150, 80));
  overlay_wire_pass->setSelfIllumination(colourFromBytes(230, 150, 80));
  overlay_wire_pass->setDepthCheckEnabled(true);
  overlay_wire_pass->setDepthWriteEnabled(false);
  overlay_wire_pass->setVertexColourTracking(Ogre::TVC_AMBIENT |
                                             Ogre::TVC_DIFFUSE |
                                             Ogre::TVC_SPECULAR);

  Ogre::MaterialPtr points_material = getOrCreateMaterial(kPointCloudMaterial);
  Ogre::Pass* points_pass = points_material->getTechnique(0)->getPass(0);
  points_pass->setDepthCheckEnabled(false);
  points_pass->setDepthWriteEnabled(false);

  Ogre::MaterialPtr inset_material = getOrCreateMaterial(kInsetMaterial);
  Ogre::Pass* inset_pass = inset_material->getTechnique(0)->getPass(0);
  inset_pass->setDepthCheckEnabled(false);
  inset_pass->setDepthWriteEnabled(false);
  Ogre::MaterialPtr inset_right_material = getOrCreateMaterial(kInsetRightMaterial);
  Ogre::Pass* inset_right_pass = inset_right_material->getTechnique(0)->getPass(0);
  inset_right_pass->setDepthCheckEnabled(false);
  inset_right_pass->setDepthWriteEnabled(false);

  disableMaterialDepth(kTrajectoryMaterial);
  disableMaterialDepth(kFrustumMaterial);
  disableMaterialDepth(kOriginMaterial);
  disableMaterialDepth(kGridMaterial);
  disableMaterialDepth(kAxisXMaterial);
  disableMaterialDepth(kAxisYMaterial);
  disableMaterialDepth(kAxisZMaterial);
  enableMaterialVertexColours(kFrustumMaterial);
  enableMaterialVertexColours(kOriginMaterial);
  enableMaterialVertexColours(kGroundPlaneMaterial);
  enableMaterialVertexColours(kGridMaterial);
  enableMaterialVertexColours(kAxisXMaterial);
  enableMaterialVertexColours(kAxisYMaterial);
  enableMaterialVertexColours(kAxisZMaterial);
}

void MinimalRvizDisplay::render(const MinimalRvizRenderData& render_data) {
  updateTexture(render_data);
  updateMesh(render_data);
  updatePointCloud(render_data);
  updateTrajectory(render_data);
  updateCameraFrustum(render_data);
  updateCameraView(render_data);
  updateCameraInset(render_data);
  root_->renderOneFrame();
  pumpWindow();
}

void MinimalRvizDisplay::updateInsetViewportLayout() {
  if (!render_window_ || !inset_viewport_ || !inset_viewport_right_) {
    return;
  }

  const unsigned int window_width = std::max(render_window_->getWidth(), 1u);
  const unsigned int window_height = std::max(render_window_->getHeight(), 1u);
  const unsigned int inset_width = std::min(kInsetWidthPixels, window_width);
  const unsigned int inset_height = std::min(kInsetHeightPixels, window_height);
  const unsigned int right_left_px = window_width - inset_width;
  const unsigned int left_left_px =
      window_width > inset_width * 2u ? window_width - inset_width * 2u : 0u;
  const unsigned int top_px = window_height - inset_height;

  const Ogre::Real window_width_real =
      static_cast<Ogre::Real>(window_width);
  const Ogre::Real window_height_real =
      static_cast<Ogre::Real>(window_height);
  const Ogre::Real inset_width_norm =
      static_cast<Ogre::Real>(inset_width) / window_width_real;
  const Ogre::Real inset_height_norm =
      static_cast<Ogre::Real>(inset_height) / window_height_real;
  const Ogre::Real right_left_norm =
      static_cast<Ogre::Real>(right_left_px) / window_width_real;
  const Ogre::Real left_left_norm =
      static_cast<Ogre::Real>(left_left_px) / window_width_real;
  const Ogre::Real top_norm =
      static_cast<Ogre::Real>(top_px) / window_height_real;

  inset_viewport_->setDimensions(
      right_left_norm, top_norm, inset_width_norm, inset_height_norm);
  inset_viewport_right_->setDimensions(
      left_left_norm, top_norm, inset_width_norm, inset_height_norm);
}

void MinimalRvizDisplay::pumpWindow() {
  OgreBites::WindowEventUtilities::messagePump();
  handleViewerInput();
  if (render_window_ && render_window_->isClosed() && shutdown_pipeline_cb_) {
    shutdown_pipeline_cb_();
  }
}

void MinimalRvizDisplay::applyCameraView() {
  if (!camera_) {
    return;
  }

  view_pitch_ = clampPitch(view_pitch_);
  view_distance_ = std::clamp(view_distance_, 0.5, 250.0);
  const double horizontal = std::cos(view_pitch_);
  const Ogre::Vector3 target(static_cast<Ogre::Real>(view_target_x_),
                             static_cast<Ogre::Real>(view_target_y_),
                             static_cast<Ogre::Real>(view_target_z_));
  const Ogre::Vector3 offset(
      static_cast<Ogre::Real>(view_distance_ * horizontal * std::cos(view_yaw_)),
      static_cast<Ogre::Real>(view_distance_ * horizontal * std::sin(view_yaw_)),
      static_cast<Ogre::Real>(view_distance_ * std::sin(view_pitch_)));
  camera_->setPosition(target + offset);
  camera_->lookAt(target);
}

void MinimalRvizDisplay::panCameraTarget(const double right_delta,
                                         const double up_delta) {
  const double horizontal = std::cos(view_pitch_);
  Ogre::Vector3 offset(
      static_cast<Ogre::Real>(view_distance_ * horizontal * std::cos(view_yaw_)),
      static_cast<Ogre::Real>(view_distance_ * horizontal * std::sin(view_yaw_)),
      static_cast<Ogre::Real>(view_distance_ * std::sin(view_pitch_)));
  if (offset.squaredLength() < 1e-8f) {
    return;
  }

  Ogre::Vector3 forward = -offset;
  forward.normalise();
  Ogre::Vector3 right = forward.crossProduct(Ogre::Vector3::UNIT_Z);
  if (right.squaredLength() < 1e-8f) {
    right = Ogre::Vector3::UNIT_X;
  } else {
    right.normalise();
  }
  Ogre::Vector3 up = right.crossProduct(forward);
  if (up.squaredLength() < 1e-8f) {
    up = Ogre::Vector3::UNIT_Z;
  } else {
    up.normalise();
  }

  const Ogre::Vector3 delta =
      static_cast<Ogre::Real>(right_delta) * right +
      static_cast<Ogre::Real>(up_delta) * up;
  view_target_x_ += delta.x;
  view_target_y_ += delta.y;
  view_target_z_ += delta.z;
}

void MinimalRvizDisplay::handleViewerInput() {
#ifdef KIMERA_HAVE_X11
  if (!x_display_ || x_window_ == 0 || !camera_view_initialized_) {
    return;
  }

  ::Display* display = static_cast<::Display*>(x_display_);
  bool camera_changed = false;
  while (XPending(display) > 0) {
    XEvent event;
    XNextEvent(display, &event);
    switch (event.type) {
      case ButtonPress: {
        if (event.xbutton.button == Button1 ||
            event.xbutton.button == Button3) {
          mouse_dragging_ = true;
          mouse_drag_button_ = event.xbutton.button;
          last_mouse_x_ = event.xbutton.x;
          last_mouse_y_ = event.xbutton.y;
        } else if (event.xbutton.button == Button4) {
          view_distance_ *= 0.9;
          camera_changed = true;
        } else if (event.xbutton.button == Button5) {
          view_distance_ *= 1.1;
          camera_changed = true;
        }
        break;
      }
      case ButtonRelease: {
        if (event.xbutton.button == mouse_drag_button_) {
          mouse_dragging_ = false;
          mouse_drag_button_ = 0;
        }
        break;
      }
      case MotionNotify: {
        if (!mouse_dragging_) {
          break;
        }
        const int dx = event.xmotion.x - last_mouse_x_;
        const int dy = event.xmotion.y - last_mouse_y_;
        last_mouse_x_ = event.xmotion.x;
        last_mouse_y_ = event.xmotion.y;
        if (mouse_drag_button_ == Button1) {
          view_yaw_ -= static_cast<double>(dx) * 0.005;
          view_pitch_ -= static_cast<double>(dy) * 0.005;
        } else if (mouse_drag_button_ == Button3) {
          const double pan_scale = std::max(view_distance_ * 0.0015, 0.002);
          panCameraTarget(-static_cast<double>(dx) * pan_scale,
                          static_cast<double>(dy) * pan_scale);
        }
        camera_changed = true;
        break;
      }
      case KeyPress: {
        const KeySym key = XLookupKeysym(&event.xkey, 0);
        switch (key) {
          case XK_Left:
            view_yaw_ += 0.08;
            camera_changed = true;
            break;
          case XK_Right:
            view_yaw_ -= 0.08;
            camera_changed = true;
            break;
          case XK_Up:
            view_pitch_ += 0.06;
            camera_changed = true;
            break;
          case XK_Down:
            view_pitch_ -= 0.06;
            camera_changed = true;
            break;
          case XK_a:
          case XK_A:
            panCameraTarget(-std::max(view_distance_ * 0.04, 0.05), 0.0);
            camera_changed = true;
            break;
          case XK_d:
          case XK_D:
            panCameraTarget(std::max(view_distance_ * 0.04, 0.05), 0.0);
            camera_changed = true;
            break;
          case XK_w:
          case XK_W:
            panCameraTarget(0.0, std::max(view_distance_ * 0.04, 0.05));
            camera_changed = true;
            break;
          case XK_s:
          case XK_S:
            panCameraTarget(0.0, -std::max(view_distance_ * 0.04, 0.05));
            camera_changed = true;
            break;
          case XK_plus:
          case XK_equal:
          case XK_KP_Add:
            view_distance_ *= 0.9;
            camera_changed = true;
            break;
          case XK_minus:
          case XK_underscore:
          case XK_KP_Subtract:
            view_distance_ *= 1.1;
            camera_changed = true;
            break;
          default:
            break;
        }
        break;
      }
      case ConfigureNotify: {
        if (render_window_) {
          const unsigned int width =
              static_cast<unsigned int>(std::max(event.xconfigure.width, 1));
          const unsigned int height =
              static_cast<unsigned int>(std::max(event.xconfigure.height, 1));
          render_window_->resize(width, height);
          render_window_->windowMovedOrResized();
          updateInsetViewportLayout();
        }
        break;
      }
      default:
        break;
    }
  }

  if (camera_changed) {
    applyCameraView();
  }
#endif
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
  if (!mesh_wire_object_) {
    mesh_wire_object_ = getManualObject("MinimalRvizDisplayMeshWire");
    mesh_wire_object_->setRenderQueueGroup(Ogre::RENDER_QUEUE_OVERLAY);
  }
  if (!overlay_mesh_object_) {
    overlay_mesh_object_ = getManualObject("MinimalRvizDisplayOverlayMesh");
  }
  if (!overlay_mesh_wire_object_) {
    overlay_mesh_wire_object_ =
        getManualObject("MinimalRvizDisplayOverlayMeshWire");
    overlay_mesh_wire_object_->setRenderQueueGroup(Ogre::RENDER_QUEUE_OVERLAY);
  }

  mesh_object_->clear();
  mesh_wire_object_->clear();
  overlay_mesh_object_->clear();
  overlay_mesh_wire_object_->clear();
  const cv::Mat& vertices = render_data.mesh_vertices_;
  const cv::Mat& polygons = render_data.mesh_polygons_;
  const bool use_texture = kUseMainViewTexture &&
                           !render_data.mesh_texture_.empty() &&
                           !render_data.mesh_tcoords_.empty();
  const Ogre::ColourValue wire_colour = colourFromBytes(150, 150, 150);
  const std::vector<RenderTriangle> triangles =
      collectRenderableMeshTriangles(vertices,
                                     polygons,
                                     render_data.mesh_tcoords_,
                                     use_texture);
  renderMeshTriangles(mesh_object_,
                      mesh_wire_object_,
                      triangles,
                      use_texture ? kTexturedMeshMaterial : kMeshMaterial,
                      kMeshWireMaterial,
                      use_texture,
                      !use_texture,
                      Ogre::ColourValue::White,
                      wire_colour);

  const std::vector<RenderTriangle> overlay_triangles =
      collectRenderableMeshTriangles(render_data.overlay_mesh_vertices_,
                                     render_data.overlay_mesh_polygons_,
                                     cv::Mat(),
                                     false);
  renderMeshTriangles(overlay_mesh_object_,
                      overlay_mesh_wire_object_,
                      overlay_triangles,
                      kOverlayMeshMaterial,
                      kOverlayMeshWireMaterial,
                      false,
                      false,
                      colourFromBytes(225, 165, 96, 0.08f),
                      colourFromBytes(230, 150, 80));
}

void MinimalRvizDisplay::updatePointCloud(
    const MinimalRvizRenderData& render_data) {
  if (!point_cloud_object_) {
    point_cloud_object_ = getManualObject("MinimalRvizDisplayPointCloud");
    point_cloud_object_->setRenderQueueGroup(Ogre::RENDER_QUEUE_OVERLAY);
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
    point_cloud_object_->colour(Ogre::ColourValue(0.0f, 0.85f, 0.05f, 1.0f));
  }
  point_cloud_object_->end();
}

void MinimalRvizDisplay::updateTrajectory(
    const MinimalRvizRenderData& render_data) {
  if (!trajectory_object_) {
    trajectory_object_ = getManualObject("MinimalRvizDisplayTrajectory");
    trajectory_object_->setRenderQueueGroup(Ogre::RENDER_QUEUE_OVERLAY);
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
    frustum_object_->setRenderQueueGroup(Ogre::RENDER_QUEUE_OVERLAY);
  }

  frustum_object_->clear();
  const cv::Affine3d& pose = render_data.camera_pose_;
  const cv::Vec3d origin = poseTranslation(pose);
  const double depth = 1.0;
  const double half_width = 0.64;
  const double half_height = 0.42;
  const cv::Vec3d corners[4] = {
      transformPoint(pose, cv::Vec3d(-half_width, -half_height, depth)),
      transformPoint(pose, cv::Vec3d(half_width, -half_height, depth)),
      transformPoint(pose, cv::Vec3d(half_width, half_height, depth)),
      transformPoint(pose, cv::Vec3d(-half_width, half_height, depth))};
  const Ogre::ColourValue frustum_colour = colourFromBytes(20, 60, 210);
  const Ogre::ColourValue x_colour = colourFromBytes(220, 60, 65);
  const Ogre::ColourValue y_colour = colourFromBytes(80, 190, 115);
  const Ogre::ColourValue z_colour = colourFromBytes(95, 145, 235);

  frustum_object_->begin(kFrustumMaterial, Ogre::RenderOperation::OT_LINE_LIST);
  for (const cv::Vec3d& corner : corners) {
    appendLine(frustum_object_, toOgre(origin), toOgre(corner), frustum_colour);
  }
  for (int i = 0; i < 4; ++i) {
    appendLine(frustum_object_,
               toOgre(corners[i]),
               toOgre(corners[(i + 1) % 4]),
               frustum_colour);
  }
  frustum_object_->end();
  frustum_object_->begin(kFrustumMaterial, Ogre::RenderOperation::OT_POINT_LIST);
  frustum_object_->position(toOgre(origin));
  frustum_object_->colour(frustum_colour);
  frustum_object_->end();

  constexpr double kCameraAxisLength = 0.75;
  frustum_object_->begin(kAxisXMaterial, Ogre::RenderOperation::OT_LINE_LIST);
  appendLine(frustum_object_,
             toOgre(origin),
             toOgre(transformPoint(pose,
                                   cv::Vec3d(kCameraAxisLength, 0.0, 0.0))),
             x_colour);
  frustum_object_->end();
  frustum_object_->begin(kAxisYMaterial, Ogre::RenderOperation::OT_LINE_LIST);
  appendLine(frustum_object_,
             toOgre(origin),
             toOgre(transformPoint(pose,
                                   cv::Vec3d(0.0, kCameraAxisLength, 0.0))),
             y_colour);
  frustum_object_->end();
  frustum_object_->begin(kAxisZMaterial, Ogre::RenderOperation::OT_LINE_LIST);
  appendLine(frustum_object_,
             toOgre(origin),
             toOgre(transformPoint(pose,
                                   cv::Vec3d(0.0, 0.0, kCameraAxisLength))),
             z_colour);
  frustum_object_->end();
}

void MinimalRvizDisplay::updateCameraView(
    const MinimalRvizRenderData& render_data) {
  if (camera_view_initialized_) {
    return;
  }

  Ogre::Vector3 target;
  Ogre::Real radius = 4.0f;
  if (!computeSceneBounds(render_data, &target, &radius) ||
      !hasBootstrapSceneGeometry(render_data, radius)) {
    return;
  }

  Ogre::Vector3 view_direction(-0.85f, -1.0f, 0.42f);
  view_direction.normalise();
  const Ogre::Real distance = std::max<Ogre::Real>(radius * 2.75f, 5.0f);
  view_target_x_ = target.x;
  view_target_y_ = target.y;
  view_target_z_ = target.z;
  view_distance_ = distance;
  view_yaw_ = std::atan2(view_direction.y, view_direction.x);
  view_pitch_ = std::asin(view_direction.z);
  camera_view_initialized_ = true;
  applyCameraView();
}

void MinimalRvizDisplay::updateCameraInset(
    const MinimalRvizRenderData& render_data) {
  if (!inset_scene_manager_ || !inset_camera_) {
    return;
  }
  updateInsetQuad(inset_scene_manager_right_,
                  render_data.camera_image_right_,
                  kInsetRightMaterial,
                  kInsetRightTextureName,
                  &inset_texture_cache_right_,
                  &inset_object_right_);
  updateInsetQuad(inset_scene_manager_,
                  render_data.camera_image_,
                  kInsetMaterial,
                  kInsetTextureName,
                  &inset_texture_cache_,
                  &inset_object_);
}

void MinimalRvizDisplay::createStaticScene() {
  if (static_scene_created_) {
    return;
  }

  axes_object_ = getManualObject("MinimalRvizDisplayAxes");
  axes_object_->setRenderQueueGroup(Ogre::RENDER_QUEUE_OVERLAY);
  constexpr float kAxisLength = 3.0f;
  const Ogre::ColourValue x_colour = colourFromBytes(220, 60, 65);
  const Ogre::ColourValue y_colour = colourFromBytes(80, 190, 115);
  const Ogre::ColourValue z_colour = colourFromBytes(95, 145, 235);
  const Ogre::ColourValue origin_colour = colourFromBytes(30, 30, 30);
  const Ogre::ColourValue grid_colour = colourFromBytes(180, 180, 180);
  const Ogre::ColourValue ground_colour = colourFromBytes(214, 214, 214, 115);
  axes_object_->begin(kAxisXMaterial, Ogre::RenderOperation::OT_LINE_LIST);
  appendLine(axes_object_,
             Ogre::Vector3::ZERO,
             Ogre::Vector3(kAxisLength, 0.0f, 0.0f),
             x_colour);
  axes_object_->end();
  axes_object_->begin(kAxisYMaterial, Ogre::RenderOperation::OT_LINE_LIST);
  appendLine(axes_object_,
             Ogre::Vector3::ZERO,
             Ogre::Vector3(0.0f, kAxisLength, 0.0f),
             y_colour);
  axes_object_->end();
  axes_object_->begin(kAxisZMaterial, Ogre::RenderOperation::OT_LINE_LIST);
  appendLine(axes_object_,
             Ogre::Vector3::ZERO,
             Ogre::Vector3(0.0f, 0.0f, kAxisLength),
             z_colour);
  axes_object_->end();
  axes_object_->begin(kOriginMaterial, Ogre::RenderOperation::OT_LINE_LIST);
  constexpr float kOriginMarkerSize = 0.25f;
  const Ogre::Vector3 origin_corners[8] = {
      Ogre::Vector3(-kOriginMarkerSize, -kOriginMarkerSize, -kOriginMarkerSize),
      Ogre::Vector3(kOriginMarkerSize, -kOriginMarkerSize, -kOriginMarkerSize),
      Ogre::Vector3(kOriginMarkerSize, kOriginMarkerSize, -kOriginMarkerSize),
      Ogre::Vector3(-kOriginMarkerSize, kOriginMarkerSize, -kOriginMarkerSize),
      Ogre::Vector3(-kOriginMarkerSize, -kOriginMarkerSize, kOriginMarkerSize),
      Ogre::Vector3(kOriginMarkerSize, -kOriginMarkerSize, kOriginMarkerSize),
      Ogre::Vector3(kOriginMarkerSize, kOriginMarkerSize, kOriginMarkerSize),
      Ogre::Vector3(-kOriginMarkerSize, kOriginMarkerSize, kOriginMarkerSize)};
  const int origin_edges[12][2] = {{0, 1},
                                   {1, 2},
                                   {2, 3},
                                   {3, 0},
                                   {4, 5},
                                   {5, 6},
                                   {6, 7},
                                   {7, 4},
                                   {0, 4},
                                   {1, 5},
                                   {2, 6},
                                   {3, 7}};
  for (const auto& edge : origin_edges) {
    appendLine(axes_object_,
               origin_corners[edge[0]],
               origin_corners[edge[1]],
               origin_colour);
  }
  axes_object_->end();
  axes_object_->begin(kOriginMaterial, Ogre::RenderOperation::OT_POINT_LIST);
  axes_object_->position(Ogre::Vector3::ZERO);
  axes_object_->colour(origin_colour);
  axes_object_->end();

  constexpr int kGridExtent = 30;
  constexpr float kGridStep = 1.0f;
  const float grid_min = -kGridExtent * kGridStep;
  const float grid_max = kGridExtent * kGridStep;
  constexpr float kGroundPlaneZ = -0.003f;
  ground_plane_object_ = getManualObject("MinimalRvizDisplayGroundPlane");
  ground_plane_object_->begin(kGroundPlaneMaterial,
                              Ogre::RenderOperation::OT_TRIANGLE_LIST);
  ground_plane_object_->position(Ogre::Vector3(grid_min, grid_min, kGroundPlaneZ));
  ground_plane_object_->colour(ground_colour);
  ground_plane_object_->position(Ogre::Vector3(grid_max, grid_min, kGroundPlaneZ));
  ground_plane_object_->colour(ground_colour);
  ground_plane_object_->position(Ogre::Vector3(grid_max, grid_max, kGroundPlaneZ));
  ground_plane_object_->colour(ground_colour);
  ground_plane_object_->position(Ogre::Vector3(grid_min, grid_min, kGroundPlaneZ));
  ground_plane_object_->colour(ground_colour);
  ground_plane_object_->position(Ogre::Vector3(grid_max, grid_max, kGroundPlaneZ));
  ground_plane_object_->colour(ground_colour);
  ground_plane_object_->position(Ogre::Vector3(grid_min, grid_max, kGroundPlaneZ));
  ground_plane_object_->colour(ground_colour);
  ground_plane_object_->end();

  grid_object_ = getManualObject("MinimalRvizDisplayGrid");
  grid_object_->setRenderQueueGroup(Ogre::RENDER_QUEUE_OVERLAY);
  grid_object_->begin(kGridMaterial, Ogre::RenderOperation::OT_LINE_LIST);
  for (int i = -kGridExtent; i <= kGridExtent; ++i) {
    const float x = i * kGridStep;
    appendLine(grid_object_,
               Ogre::Vector3(x, grid_min, 0.0f),
               Ogre::Vector3(x, grid_max, 0.0f),
               grid_colour);
    appendLine(grid_object_,
               Ogre::Vector3(grid_min, x, 0.0f),
               Ogre::Vector3(grid_max, x, 0.0f),
               grid_colour);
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
  texture_unit->setTextureAddressingMode(Ogre::TextureUnitState::TAM_CLAMP);
}

}  // namespace VIO
