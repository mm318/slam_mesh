/* ----------------------------------------------------------------------------
 * Copyright 2017, Massachusetts Institute of Technology,
 * Cambridge, MA 02139
 * All Rights Reserved
 * Authors: Luca Carlone, et al. (see THANKS for the full author list)
 * See LICENSE for the license information
 * -------------------------------------------------------------------------- */

/**
 * @file   MinimalRvizVisualizer3D.h
 * @brief  Build the render data consumed by MinimalRvizDisplay (Ogre).
 *         This is the RViz-like counterpart to OpenCvVisualizer3D: it produces
 *         a RvizVisualizerOutput instead of cv::viz widgets, keeping the
 *         Ogre rendering path fully decoupled from the OpenCV viz path.
 */

#pragma once

#include "kimera-vio/backend/VioBackend-definitions.h"
#include "kimera-vio/utils/Macros.h"
#include "kimera-vio/visualizer/Visualizer3D-definitions.h"
#include "kimera-vio/visualizer/Visualizer3D.h"

namespace VIO {

class MinimalRvizVisualizer3D : public Visualizer3D {
 public:
  KIMERA_DELETE_COPY_CONSTRUCTORS(MinimalRvizVisualizer3D);
  KIMERA_POINTER_TYPEDEFS(MinimalRvizVisualizer3D);
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  MinimalRvizVisualizer3D(const VisualizationType& viz_type,
                          const BackendType& backend_type);
  virtual ~MinimalRvizVisualizer3D() = default;

  /**
   * @brief spinOnce Build a RvizVisualizerOutput (mesh, point cloud,
   * trajectory, camera pose and inset image) for the MinimalRvizDisplay.
   */
  DisplayInputBase::UniquePtr spinOnce(const VisualizerInput& input) override;

 private:
  const BackendType backend_type_;
};

}  // namespace VIO
