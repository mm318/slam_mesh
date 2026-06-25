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

#include <cmath>
#include <memory>
#include <vector>

#include <gflags/gflags.h>
#include <glog/logging.h>

#include <gtsam/geometry/Point3.h>

#include <opencv2/imgproc.hpp>

#include "kimera-vio/frontend/StereoVisionImuFrontend-definitions.h"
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

bool getCvMeshVertex(const cv::Mat& vertices,
                     const int row,
                     cv::Point3f* vertex) {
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
    const cv::Vec3d point = vertices.at<cv::Vec3d>(row, 0);
    *vertex = cv::Point3f(static_cast<float>(point[0]),
                          static_cast<float>(point[1]),
                          static_cast<float>(point[2]));
    return true;
  }

  return false;
}

double getCvMatEntryAsDouble(const cv::Mat& matrix, const int row, const int col) {
  CHECK_GE(row, 0);
  CHECK_GE(col, 0);
  CHECK_LT(row, matrix.rows);
  CHECK_LT(col, matrix.cols);
  if (matrix.depth() == CV_64F) {
    return matrix.at<double>(row, col);
  }
  if (matrix.depth() == CV_32F) {
    return static_cast<double>(matrix.at<float>(row, col));
  }
  LOG(FATAL) << "Unsupported matrix depth for camera projection: "
             << matrix.depth();
  return 0.0;
}

bool projectWorldPointToInset(const cv::Affine3d& W_Pose_C,
                              const cv::Mat& projection_matrix,
                              const cv::Point3f& point_W,
                              cv::Point2f* point_px) {
  CHECK_NOTNULL(point_px);
  if (projection_matrix.empty() || projection_matrix.rows < 3 ||
      projection_matrix.cols < 3) {
    return false;
  }

  const cv::Affine3d C_Pose_W = W_Pose_C.inv();
  const cv::Vec3d point_C =
      C_Pose_W * cv::Vec3d(point_W.x, point_W.y, point_W.z);
  if (!std::isfinite(point_C[0]) || !std::isfinite(point_C[1]) ||
      !std::isfinite(point_C[2]) || point_C[2] <= 1e-4) {
    return false;
  }

  const double fx = getCvMatEntryAsDouble(projection_matrix, 0, 0);
  const double fy = getCvMatEntryAsDouble(projection_matrix, 1, 1);
  const double cx = getCvMatEntryAsDouble(projection_matrix, 0, 2);
  const double cy = getCvMatEntryAsDouble(projection_matrix, 1, 2);
  point_px->x = static_cast<float>(fx * point_C[0] / point_C[2] + cx);
  point_px->y = static_cast<float>(fy * point_C[1] / point_C[2] + cy);
  return std::isfinite(point_px->x) && std::isfinite(point_px->y);
}

void drawProjectedMeshInset(const cv::Mat& vertices,
                            const cv::Mat& polygons,
                            const cv::Affine3d& camera_pose,
                            const cv::Mat& projection_matrix,
                            const cv::Scalar& line_color,
                            cv::Mat* inset_image) {
  CHECK_NOTNULL(inset_image);
  if (inset_image->empty() || vertices.empty() || polygons.empty() ||
      polygons.rows < 4) {
    return;
  }

  if (inset_image->channels() == 1) {
    cv::cvtColor(*inset_image, *inset_image, cv::COLOR_GRAY2BGR);
  } else if (inset_image->channels() == 4) {
    cv::cvtColor(*inset_image, *inset_image, cv::COLOR_BGRA2BGR);
  }

  const int image_width = inset_image->cols;
  const int image_height = inset_image->rows;
  if (image_width <= 0 || image_height <= 0) {
    return;
  }

  const size_t triangle_count = static_cast<size_t>(polygons.rows / 4);
  for (size_t triangle_index = 0; triangle_index < triangle_count;
       ++triangle_index) {
    const int row = static_cast<int>(triangle_index * 4u);
    if (polygons.at<int32_t>(row, 0) != 3) {
      continue;
    }

    const int i0 = polygons.at<int32_t>(row + 1, 0);
    const int i1 = polygons.at<int32_t>(row + 2, 0);
    const int i2 = polygons.at<int32_t>(row + 3, 0);
    cv::Point3f v0_W;
    cv::Point3f v1_W;
    cv::Point3f v2_W;
    if (!getCvMeshVertex(vertices, i0, &v0_W) ||
        !getCvMeshVertex(vertices, i1, &v1_W) ||
        !getCvMeshVertex(vertices, i2, &v2_W)) {
      continue;
    }

    cv::Point2f p0;
    cv::Point2f p1;
    cv::Point2f p2;
    if (!projectWorldPointToInset(camera_pose, projection_matrix, v0_W, &p0) ||
        !projectWorldPointToInset(camera_pose, projection_matrix, v1_W, &p1) ||
        !projectWorldPointToInset(camera_pose, projection_matrix, v2_W, &p2)) {
      continue;
    }

    const float min_x = std::min({p0.x, p1.x, p2.x});
    const float max_x = std::max({p0.x, p1.x, p2.x});
    const float min_y = std::min({p0.y, p1.y, p2.y});
    const float max_y = std::max({p0.y, p1.y, p2.y});
    if (max_x < 0.0f || max_y < 0.0f || min_x >= image_width ||
        min_y >= image_height) {
      continue;
    }

    cv::line(*inset_image, p0, p1, line_color, 1, cv::LINE_AA, 0);
    cv::line(*inset_image, p1, p2, line_color, 1, cv::LINE_AA, 0);
    cv::line(*inset_image, p2, p0, line_color, 1, cv::LINE_AA, 0);
  }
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

  const auto stereo_output =
      std::dynamic_pointer_cast<const StereoFrontendOutput>(
          input.frontend_output_);
  if (stereo_output && !render_data.mesh_vertices_.empty() &&
      !render_data.mesh_polygons_.empty()) {
    const cv::Affine3d right_camera_pose =
        UtilsOpenCV::gtsamPose3ToCvAffine3d(
            input.backend_output_->W_State_Blkf_.pose_.compose(
                stereo_output->b_Pose_camR_rect_));
    render_data.camera_pose_right_ = right_camera_pose;
    const cv::Mat right_rectified =
        stereo_output->stereo_frame_lkf_.isRectified()
            ? stereo_output->stereo_frame_lkf_.getRightImgRectified()
            : stereo_output->stereo_frame_lkf_.right_frame_.img_;
    render_data.camera_image_right_ = right_rectified.clone();
    static const cv::Scalar kMeshLineColor(0, 255, 0);
    drawProjectedMeshInset(render_data.mesh_vertices_,
                           render_data.mesh_polygons_,
                           right_camera_pose,
                           stereo_output->stereo_frame_lkf_.right_frame_
                               .cam_param_.K_,
                           kMeshLineColor,
                           &render_data.camera_image_right_);
  }

  return output;
}

}  // namespace VIO
