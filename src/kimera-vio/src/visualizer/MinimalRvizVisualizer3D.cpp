/* ----------------------------------------------------------------------------
 * Copyright 2017, Massachusetts Institute of Technology,
 * Cambridge, MA 02139
 * All Rights Reserved
 * Authors: Luca Carlone, et al. (see THANKS for the full author list)
 * See LICENSE for the license information
 * -------------------------------------------------------------------------- */

/**
 * @file   MinimalRvizVisualizer3D.cpp
 * @brief  Build the render data consumed by MinimalRvizDisplay (Ogre).
 */

#include "kimera-vio/visualizer/MinimalRvizVisualizer3D.h"

#include <memory>
#include <vector>

#include <gflags/gflags.h>
#include <glog/logging.h>

#include <gtsam/geometry/Point3.h>

#include <opencv2/imgproc.hpp>

#include "kimera-vio/utils/UtilsOpenCV.h"

//! Defined in OpenCvVisualizer3D.cpp; reused here to keep mesh texturing
//! behaviour consistent across both visualizers.
DECLARE_bool(texturize_3d_mesh);

namespace VIO {
namespace {

cv::Mat createMinimalRvizPointCloud(const PointsWithIdMap& points_with_id) {
  if (points_with_id.empty()) {
    return cv::Mat();
  }

  cv::Mat point_cloud(1, points_with_id.size(), CV_32FC3);
  cv::Point3f* data = point_cloud.ptr<cv::Point3f>();
  size_t i = 0;
  for (const auto& id_point : points_with_id) {
    const gtsam::Point3& point_3d = id_point.second;
    data[i].x = static_cast<float>(point_3d.x());
    data[i].y = static_cast<float>(point_3d.y());
    data[i].z = static_cast<float>(point_3d.z());
    ++i;
  }

  return point_cloud;
}

std::vector<cv::Vec6f> mesh2dToTriangleList(const Mesh2D& mesh_2d) {
  std::vector<cv::Vec6f> triangles;
  triangles.reserve(mesh_2d.getNumberOfPolygons());
  Mesh2D::Polygon polygon;
  for (size_t polygon_index = 0; polygon_index < mesh_2d.getNumberOfPolygons();
       ++polygon_index) {
    if (!mesh_2d.getPolygon(polygon_index, &polygon) || polygon.size() != 3u) {
      continue;
    }

    const auto& p0 = polygon.at(0).getVertexPosition();
    const auto& p1 = polygon.at(1).getVertexPosition();
    const auto& p2 = polygon.at(2).getVertexPosition();
    triangles.emplace_back(p0.x, p0.y, p1.x, p1.y, p2.x, p2.y);
  }
  return triangles;
}

cv::Mat createMinimalRvizCameraInset(const Frame& ref_frame,
                                     const Mesh2D& mesh_2d) {
  cv::Mat inset_image = ref_frame.img_.clone();
  if (inset_image.empty()) {
    return inset_image;
  }

  if (inset_image.channels() == 1) {
    cv::cvtColor(inset_image, inset_image, cv::COLOR_GRAY2BGR);
  } else if (inset_image.channels() == 4) {
    cv::cvtColor(inset_image, inset_image, cv::COLOR_BGRA2BGR);
  }

  static const cv::Scalar kMeshLineColor(0, 255, 0);
  for (const cv::Vec6f& triangle : mesh2dToTriangleList(mesh_2d)) {
    const cv::Point p0(cvRound(triangle[0]), cvRound(triangle[1]));
    const cv::Point p1(cvRound(triangle[2]), cvRound(triangle[3]));
    const cv::Point p2(cvRound(triangle[4]), cvRound(triangle[5]));
    cv::line(inset_image, p0, p1, kMeshLineColor, 1, cv::LINE_AA, 0);
    cv::line(inset_image, p1, p2, kMeshLineColor, 1, cv::LINE_AA, 0);
    cv::line(inset_image, p2, p0, kMeshLineColor, 1, cv::LINE_AA, 0);
  }

  return inset_image;
}

}  // namespace

MinimalRvizVisualizer3D::MinimalRvizVisualizer3D(
    const VisualizationType& viz_type,
    const BackendType& backend_type)
    : Visualizer3D(viz_type), backend_type_(backend_type) {}

DisplayInputBase::UniquePtr MinimalRvizVisualizer3D::spinOnce(
    const VisualizerInput& input) {
  if (!input.frontend_output_ || !input.backend_output_) {
    return nullptr;
  }

  auto output = std::make_unique<RvizVisualizerOutput>();
  output->timestamp_ = input.timestamp_;
  MinimalRvizRenderData& render_data = output->render_data_;

  const Frame* left_stereo_keyframe =
      input.frontend_output_->getTrackingFrame();
  CHECK(left_stereo_keyframe)
      << "Attempting to retrieve frame from malformed frontend output";

  // Ensure we have mesher output if the user requested mesh visualization,
  // otherwise fall back to point cloud only.
  VisualizationType viz_type = visualization_type_;
  if (viz_type == VisualizationType::kMesh2dTo3dSparse &&
      !input.mesher_output_) {
    LOG(ERROR) << "Mesh visualization requested, but no mesher output "
                  "available. Switching to Pointcloud visualization only.";
    viz_type = VisualizationType::kPointcloud;
  }

  // Build mesh render data when in mesh mode.
  if (viz_type == VisualizationType::kMesh2dTo3dSparse) {
    CHECK(input.mesher_output_);
    const Mesh3D rviz_mesh = buildMesh3dFromMesh2d(
        input.mesher_output_->mesh_2d_, input.mesher_output_->mesh_3d_);
    const Mesh3DVizProperties rviz_mesh_viz_props =
        mesh3d_viz_properties_callback_
            ? mesh3d_viz_properties_callback_(left_stereo_keyframe->timestamp_,
                                              left_stereo_keyframe->img_,
                                              input.mesher_output_->mesh_2d_,
                                              rviz_mesh)
            : (FLAGS_texturize_3d_mesh
                   ? texturizeMesh3D(left_stereo_keyframe->timestamp_,
                                     left_stereo_keyframe->img_,
                                     input.mesher_output_->mesh_2d_,
                                     rviz_mesh)
                   : Mesh3DVizProperties());
    rviz_mesh.getVerticesMeshToMat(&render_data.mesh_vertices_);
    rviz_mesh.getPolygonsMeshToMat(&render_data.mesh_polygons_);
    render_data.mesh_colors_ = rviz_mesh_viz_props.colors_.clone();
    render_data.mesh_tcoords_ = rviz_mesh_viz_props.tcoords_.clone();
    render_data.mesh_texture_ = rviz_mesh_viz_props.texture_.clone();
    render_data.camera_image_ = createMinimalRvizCameraInset(
        *left_stereo_keyframe, input.mesher_output_->mesh_2d_);
  }

  // Accumulate trajectory and fill camera pose / point cloud / inset image.
  const gtsam::Pose3& b_Pose_cam_Lrect =
      *CHECK_NOTNULL(input.frontend_output_->getBodyPoseCam());
  addPoseToTrajectory(UtilsOpenCV::gtsamPose3ToCvAffine3d(
      input.backend_output_->W_State_Blkf_.pose_.compose(b_Pose_cam_Lrect)));

  render_data.point_cloud_ =
      createMinimalRvizPointCloud(input.backend_output_->landmarks_with_id_map_);
  render_data.trajectory_poses_.assign(trajectory_poses_3d_.begin(),
                                       trajectory_poses_3d_.end());
  render_data.camera_pose_ = trajectory_poses_3d_.back();
  if (render_data.camera_image_.empty()) {
    render_data.camera_image_ =
        CHECK_NOTNULL(input.frontend_output_->getTrackingImage())->clone();
  }

  return output;
}

}  // namespace VIO
