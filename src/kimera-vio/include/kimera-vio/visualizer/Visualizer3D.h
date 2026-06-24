/* ----------------------------------------------------------------------------
 * Copyright 2017, Massachusetts Institute of Technology,
 * Cambridge, MA 02139
 * All Rights Reserved
 * Authors: Luca Carlone, et al. (see THANKS for the full author list)
 * See LICENSE for the license information
 * -------------------------------------------------------------------------- */

/**
 * @file   Visualizer3D.h
 * @brief  Build and visualize 3D data: 2D mesh from frame for example.
 * @author Antoni Rosinol
 */

#pragma once

#include <deque>

#include <opencv2/core.hpp>

#include "kimera-vio/mesh/Mesher-definitions.h"
#include "kimera-vio/utils/Macros.h"
#include "kimera-vio/visualizer/Visualizer3D-definitions.h"

namespace VIO {

class Visualizer3D {
 public:
  KIMERA_DELETE_COPY_CONSTRUCTORS(Visualizer3D);
  KIMERA_POINTER_TYPEDEFS(Visualizer3D);
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  /**
   * @brief Visualizer3D base constructor
   * @param viz_type: type of 3D visualization
   */
  Visualizer3D(const VisualizationType& viz_type);
  virtual ~Visualizer3D() = default;

 public:
  /**
   * @brief spinOnce Build a renderable representation of the VIO output.
   * The concrete return type is a DisplayInputBase subclass tailored to the
   * Display this visualizer is paired with (e.g. OpenCvVisualizer3D returns a
   * VisualizerOutput consumed by OpenCv3dDisplay, MinimalRvizVisualizer3D
   * returns a RvizVisualizerOutput consumed by MinimalRvizDisplay).
   */
  virtual DisplayInputBase::UniquePtr spinOnce(const VisualizerInput& input) = 0;

  /**
   * @brief registerMesh3dVizProperties (Legacy) this was used to paint the
   * mesh with semantic labels if sent by third-party.
   * @param cb callback
   */
  inline void registerMesh3dVizProperties(Mesh3dVizPropertiesSetterCallback cb) {
    mesh3d_viz_properties_callback_ = cb;
  }

  /**
   * @brief addPoseToTrajectory Add pose to the accumulated trajectory.
   * @param pose Pose to be added.
   */
  void addPoseToTrajectory(const cv::Affine3d& pose);

  //! Build texture/color viz properties for a 3D mesh from its source image.
  static Mesh3DVizProperties texturizeMesh3D(const Timestamp& image_timestamp,
                                             const cv::Mat& texture_image,
                                             const Mesh2D& mesh_2d,
                                             const Mesh3D& mesh_3d);

 protected:
  //! Build the subset of a 3D mesh whose polygons have a 2D counterpart.
  static Mesh3D buildMesh3dFromMesh2d(const Mesh2D& mesh_2d,
                                      const Mesh3D& mesh_3d);

 public:
  VisualizationType visualization_type_;

 protected:
  //! Mesh 3d visualization properties setter callback (shared prep).
  Mesh3dVizPropertiesSetterCallback mesh3d_viz_properties_callback_;

  //! Accumulated camera trajectory (shared prep).
  std::deque<cv::Affine3d> trajectory_poses_3d_;
};

}  // namespace VIO
