/* ----------------------------------------------------------------------------
 * Copyright 2017, Massachusetts Institute of Technology,
 * Cambridge, MA 02139
 * All Rights Reserved
 * Authors: Luca Carlone, et al. (see THANKS for the full author list)
 * See LICENSE for the license information
 * -------------------------------------------------------------------------- */

/**
 * @file   MinimalRvizDisplay.h
 * @brief  Minimal RViz-like Ogre display without ROS transport.
 */

#pragma once

#include <memory>
#include <string>

#include <opencv2/core.hpp>

#include "kimera-vio/pipeline/Pipeline-definitions.h"
#include "kimera-vio/utils/Macros.h"
#include "kimera-vio/visualizer/Display.h"
#include "kimera-vio/visualizer/Visualizer3D-definitions.h"

namespace Ogre {
class Camera;
class Light;
class ManualObject;
class RenderWindow;
class Root;
class SceneManager;
class Viewport;
}  // namespace Ogre

namespace VIO {

class MinimalRvizDisplay final : public DisplayBase {
 public:
  KIMERA_POINTER_TYPEDEFS(MinimalRvizDisplay);
  KIMERA_DELETE_COPY_CONSTRUCTORS(MinimalRvizDisplay);

  MinimalRvizDisplay(DisplayParams::Ptr display_params,
                     const ShutdownPipelineCallback& shutdown_pipeline_cb);
  ~MinimalRvizDisplay() override;

  void spinOnce(DisplayInputBase::UniquePtr&& display_input) override;

 private:
  bool initialize();
  void createMaterials();
  void render(const MinimalRvizRenderData& render_data);
  void pumpWindow();

  Ogre::ManualObject* getManualObject(const std::string& name);
  void updateMesh(const MinimalRvizRenderData& render_data);
  void updatePointCloud(const MinimalRvizRenderData& render_data);
  void updateTrajectory(const MinimalRvizRenderData& render_data);
  void updateCameraFrustum(const MinimalRvizRenderData& render_data);
  void updateCameraView(const MinimalRvizRenderData& render_data);
  void updateCameraInset(const MinimalRvizRenderData& render_data);
  void applyCameraView();
  void panCameraTarget(double right_delta, double up_delta);
  void handleViewerInput();
  void createStaticScene();
  void updateTexture(const MinimalRvizRenderData& render_data);
  void updateInsetViewportLayout();

 private:
  ShutdownPipelineCallback shutdown_pipeline_cb_;
  bool initialized_;
  bool initialization_failed_;
  bool static_scene_created_;
  bool camera_view_initialized_;
  double view_target_x_;
  double view_target_y_;
  double view_target_z_;
  double view_distance_;
  double view_yaw_;
  double view_pitch_;
  bool mouse_dragging_;
  unsigned int mouse_drag_button_;
  int last_mouse_x_;
  int last_mouse_y_;

  std::unique_ptr<Ogre::Root> root_;
  Ogre::RenderWindow* render_window_;
  Ogre::SceneManager* scene_manager_;
  Ogre::SceneManager* inset_scene_manager_;
  Ogre::SceneManager* inset_scene_manager_right_;
  Ogre::Camera* camera_;
  Ogre::Camera* inset_camera_;
  Ogre::Camera* inset_camera_right_;
  Ogre::Viewport* inset_viewport_;
  Ogre::Viewport* inset_viewport_right_;
  Ogre::Light* light_;
  Ogre::ManualObject* mesh_object_;
  Ogre::ManualObject* mesh_wire_object_;
  Ogre::ManualObject* overlay_mesh_object_;
  Ogre::ManualObject* overlay_mesh_wire_object_;
  Ogre::ManualObject* point_cloud_object_;
  Ogre::ManualObject* trajectory_object_;
  Ogre::ManualObject* frustum_object_;
  Ogre::ManualObject* axes_object_;
  Ogre::ManualObject* ground_plane_object_;
  Ogre::ManualObject* grid_object_;
  Ogre::ManualObject* inset_object_;
  Ogre::ManualObject* inset_object_right_;

  cv::Mat texture_cache_;
  cv::Mat inset_texture_cache_;
  cv::Mat inset_texture_cache_right_;
  void* x_display_;
  unsigned long x_window_;
};

}  // namespace VIO
