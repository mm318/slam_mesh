#pragma once

#include <opencv2/core.hpp>
#include <opencv2/core/affine.hpp>
#include <vector>

namespace slam_mesh {

enum class TrackingStatus { Initializing, Tracking, Lost, GroundTruth };

struct RenderData {
  TrackingStatus tracking_status_ = TrackingStatus::Initializing;
  bool camera_pose_valid_ = false;

  cv::Mat mesh_vertices_;
  cv::Mat mesh_polygons_;
  cv::Mat mesh_colors_;
  cv::Mat mesh_tcoords_;
  cv::Mat mesh_texture_;

  cv::Mat overlay_mesh_vertices_;
  cv::Mat overlay_mesh_polygons_;

  cv::Mat point_cloud_;
  cv::Mat point_colors_;

  std::vector<cv::Affine3d> trajectory_poses_;
  cv::Affine3d camera_pose_ = cv::Affine3d::Identity();
  cv::Affine3d camera_pose_right_ = cv::Affine3d::Identity();

  cv::Mat camera_image_;
  cv::Mat camera_image_right_;
};

}  // namespace slam_mesh
