/* ----------------------------------------------------------------------------
 * Copyright 2017, Massachusetts Institute of Technology,
 * Cambridge, MA 02139
 * All Rights Reserved
 * Authors: Luca Carlone, et al. (see THANKS for the full author list)
 * See LICENSE for the license information
 * -------------------------------------------------------------------------- */

/**
 * @file   KimeraVIODenseTsdf.cpp
 * @brief  Stereo Kimera-VIO example with direct dense TSDF reconstruction.
 */

#include <gflags/gflags.h>
#include <glog/logging.h>

#include <limits.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <future>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <voxblox/core/tsdf_map.h>
#include <voxblox/integrator/tsdf_integrator.h>
#include <voxblox/io/mesh_ply.h>
#include <voxblox/mesh/mesh_integrator.h>

#include "kimera-vio/backend/VioBackend-definitions.h"
#include "kimera-vio/dataprovider/EurocDataProvider.h"
#include "kimera-vio/dataprovider/KittiDataProvider.h"
#include "kimera-vio/frontend/StereoImuSyncPacket.h"
#include "kimera-vio/frontend/StereoVisionImuFrontend-definitions.h"
#include "kimera-vio/logging/Logger.h"
#include "kimera-vio/pipeline/Pipeline.h"
#include "kimera-vio/pipeline/StereoImuPipeline.h"
#include "kimera-vio/utils/Statistics.h"
#include "kimera-vio/utils/Timer.h"
#include "kimera-vio/utils/UtilsOpenCV.h"
#include "kimera-vio/visualizer/MinimalRvizVisualizer3D.h"

DEFINE_int32(dataset_type,
             0,
             "Type of parser to use:\n "
             "0: Euroc \n 1: Kitti (not supported).");
DEFINE_string(
    params_folder_path,
    "../params/Euroc",
    "Path to the folder containing the yaml files with the VIO parameters.");
DECLARE_string(vocabulary_path);
DECLARE_string(dataset_path);

DEFINE_string(dense_tsdf_mesh_output,
              "/tmp/kimera_dense_tsdf_mesh.ply",
              "Output PLY file for direct dense TSDF mesh.");
DEFINE_double(dense_tsdf_voxel_size,
              0.05,
              "TSDF voxel size in meters for direct dense reconstruction.");
DEFINE_int32(dense_tsdf_voxels_per_side,
             16,
             "Number of voxels per TSDF block side.");
DEFINE_double(dense_tsdf_truncation_distance,
              -1.0,
              "TSDF truncation distance in meters. If <= 0, use 4 * voxel size.");
DEFINE_string(dense_tsdf_method,
              "fast",
              "TSDF integrator: simple, merged, or fast.");
DEFINE_int32(dense_tsdf_pixel_stride,
             2,
             "Pixel stride used when converting dense stereo depth to TSDF points.");
DEFINE_double(dense_tsdf_max_depth_m,
              10.0,
              "Maximum valid dense stereo depth integrated into TSDF.");
DEFINE_int32(dense_tsdf_threads,
             4,
             "Thread count for direct TSDF integration and meshing.");

namespace {

void clearCvMesh(cv::Mat* vertices, cv::Mat* polygons) {
  CHECK_NOTNULL(vertices);
  CHECK_NOTNULL(polygons);
  vertices->release();
  polygons->release();
}

void convertVoxbloxMeshToCvMat(const voxblox::Mesh& mesh,
                               cv::Mat* vertices,
                               cv::Mat* polygons) {
  CHECK_NOTNULL(vertices);
  CHECK_NOTNULL(polygons);
  if (mesh.vertices.empty() || mesh.indices.size() < 3u) {
    clearCvMesh(vertices, polygons);
    return;
  }

  CHECK_LE(mesh.vertices.size(), static_cast<size_t>(INT_MAX));
  CHECK_EQ(mesh.indices.size() % 3u, 0u);
  const size_t triangle_count = mesh.indices.size() / 3u;
  CHECK_LE(triangle_count * 4u, static_cast<size_t>(INT_MAX));

  *vertices = cv::Mat(static_cast<int>(mesh.vertices.size()), 1, CV_32FC3);
  for (size_t i = 0; i < mesh.vertices.size(); ++i) {
    const voxblox::Point& point = mesh.vertices[i];
    vertices->at<cv::Point3f>(static_cast<int>(i), 0) =
        cv::Point3f(point.x(), point.y(), point.z());
  }

  *polygons = cv::Mat(static_cast<int>(triangle_count * 4u), 1, CV_32S);
  for (size_t triangle_index = 0; triangle_index < triangle_count;
       ++triangle_index) {
    const int row = static_cast<int>(triangle_index * 4u);
    polygons->at<int32_t>(row + 0, 0) = 3;
    polygons->at<int32_t>(row + 1, 0) =
        static_cast<int32_t>(mesh.indices[triangle_index * 3u + 0u]);
    polygons->at<int32_t>(row + 2, 0) =
        static_cast<int32_t>(mesh.indices[triangle_index * 3u + 1u]);
    polygons->at<int32_t>(row + 3, 0) =
        static_cast<int32_t>(mesh.indices[triangle_index * 3u + 2u]);
  }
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
    *vertex = cv::Point3f(
        static_cast<float>(point[0]),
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
      projection_matrix.cols < 4) {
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
  point_px->x =
      static_cast<float>(fx * point_C[0] / point_C[2] + cx);
  point_px->y =
      static_cast<float>(fy * point_C[1] / point_C[2] + cy);
  return std::isfinite(point_px->x) && std::isfinite(point_px->y);
}

void drawProjectedMeshInset(const cv::Mat& vertices,
                            const cv::Mat& polygons,
                            const cv::Affine3d& camera_pose,
                            const cv::Mat& projection_matrix,
                            const size_t max_triangles,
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
  const size_t triangle_stride = max_triangles > 0u
                                     ? std::max<size_t>(1u,
                                                        triangle_count /
                                                            max_triangles)
                                     : 1u;

  for (size_t triangle_index = 0; triangle_index < triangle_count;
       triangle_index += triangle_stride) {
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

std::string getExecutableDirectory() {
  char executable_path[PATH_MAX];
  const ssize_t length =
      readlink("/proc/self/exe", executable_path, sizeof(executable_path) - 1);
  if (length <= 0) {
    return ".";
  }

  executable_path[length] = '\0';
  const std::string path(executable_path);
  const auto last_separator = path.find_last_of('/');
  if (last_separator == std::string::npos) {
    return ".";
  }
  return path.substr(0, last_separator);
}

std::string getPathRelativeToExecutable(const std::string& relative_path) {
  return getExecutableDirectory() + "/" + relative_path;
}

void setInstalledAssetDefaults() {
  FLAGS_params_folder_path = getPathRelativeToExecutable("../params/Euroc");
  FLAGS_vocabulary_path =
      getPathRelativeToExecutable("../vocabulary/ORBvoc.yml");
  FLAGS_dataset_path =
      getPathRelativeToExecutable("../datasets/Euroc/V1_01_easy");
}

bool hasCommandLineFlag(const int argc, char* argv[], const std::string& name) {
  const std::string long_name = "--" + name;
  for (int i = 1; i < argc; ++i) {
    const std::string arg(argv[i]);
    if (arg == long_name || arg.rfind(long_name + "=", 0) == 0) {
      return true;
    }
  }
  return false;
}

std::string getCommandLineStringFlag(const int argc,
                                     char* argv[],
                                     const std::string& name,
                                     const std::string& fallback) {
  const std::string long_name = "--" + name;
  for (int i = 1; i < argc; ++i) {
    const std::string arg(argv[i]);
    if (arg.rfind(long_name + "=", 0) == 0) {
      return arg.substr(long_name.size() + 1);
    }
    if (arg == long_name && i + 1 < argc) {
      return argv[i + 1];
    }
  }
  return fallback;
}

void readDefaultEurocFlagfilesIfNeeded(const int argc, char* argv[]) {
  if (hasCommandLineFlag(argc, argv, "flagfile")) {
    return;
  }

  const std::string params_folder = getCommandLineStringFlag(
      argc, argv, "params_folder_path", FLAGS_params_folder_path);
  const std::vector<std::string> flagfiles = {
      "Mesher.flags",
      "RegularVioBackend.flags",
      "VioBackend.flags",
      "Visualizer3D.flags",
      "stereoVIOEuroc.flags"};
  for (const std::string& flagfile : flagfiles) {
    const std::string flagfile_path = params_folder + "/flags/" + flagfile;
    if (!google::ReadFromFlagsFile(flagfile_path, argv[0], false)) {
      std::cerr << "Warning: could not read default Kimera-VIO flagfile: "
                << flagfile_path << std::endl;
    }
  }
}

voxblox::Transformation gtsamPoseToVoxblox(const gtsam::Pose3& pose) {
  Eigen::Matrix4f transform = Eigen::Matrix4f::Identity();
  transform.block<3, 3>(0, 0) = pose.rotation().matrix().cast<float>();
  const gtsam::Point3 translation = pose.translation();
  transform(0, 3) = static_cast<float>(translation.x());
  transform(1, 3) = static_cast<float>(translation.y());
  transform(2, 3) = static_cast<float>(translation.z());
  return voxblox::Transformation::constructAndRenormalizeRotation(transform);
}

class DenseStereoTsdfReconstructor {
 public:
  explicit DenseStereoTsdfReconstructor(
      const VIO::StereoCamera::ConstPtr& stereo_camera,
      const VIO::StereoMatchingParams& stereo_matching_params)
      : stereo_camera_(CHECK_NOTNULL(stereo_camera)),
        stereo_matcher_(stereo_camera_, stereo_matching_params),
        tsdf_map_(nullptr),
        tsdf_integrator_(nullptr),
        mesh_layer_(nullptr),
        integrated_keyframes_(0u),
        integrated_points_(0u) {
    CHECK_GT(FLAGS_dense_tsdf_voxel_size, 0.0);
    CHECK_GT(FLAGS_dense_tsdf_voxels_per_side, 0);
    CHECK_GT(FLAGS_dense_tsdf_pixel_stride, 0);
    CHECK_GT(FLAGS_dense_tsdf_max_depth_m, 0.0);

    voxblox::TsdfMap::Config map_config;
    map_config.tsdf_voxel_size =
        static_cast<float>(FLAGS_dense_tsdf_voxel_size);
    map_config.tsdf_voxels_per_side =
        static_cast<size_t>(FLAGS_dense_tsdf_voxels_per_side);
    tsdf_map_ = std::make_unique<voxblox::TsdfMap>(map_config);

    voxblox::TsdfIntegratorBase::Config integrator_config;
    integrator_config.default_truncation_distance =
        FLAGS_dense_tsdf_truncation_distance > 0.0
            ? static_cast<float>(FLAGS_dense_tsdf_truncation_distance)
            : static_cast<float>(4.0 * FLAGS_dense_tsdf_voxel_size);
    integrator_config.integrator_threads =
        static_cast<size_t>(std::max(1, FLAGS_dense_tsdf_threads));
    integrator_config.max_ray_length_m =
        static_cast<float>(FLAGS_dense_tsdf_max_depth_m);

    if (FLAGS_dense_tsdf_method == "simple") {
      tsdf_integrator_ = std::make_unique<voxblox::SimpleTsdfIntegrator>(
          integrator_config, tsdf_map_->getTsdfLayerPtr());
    } else if (FLAGS_dense_tsdf_method == "merged") {
      tsdf_integrator_ = std::make_unique<voxblox::MergedTsdfIntegrator>(
          integrator_config, tsdf_map_->getTsdfLayerPtr());
    } else if (FLAGS_dense_tsdf_method == "fast") {
      tsdf_integrator_ = std::make_unique<voxblox::FastTsdfIntegrator>(
          integrator_config, tsdf_map_->getTsdfLayerPtr());
    } else {
      LOG(FATAL) << "Unsupported dense TSDF method: "
                 << FLAGS_dense_tsdf_method;
    }

    mesh_layer_ = std::make_unique<voxblox::MeshLayer>(tsdf_map_->block_size());
    voxblox::MeshIntegratorConfig mesh_config;
    mesh_config.use_color = true;
    mesh_config.integrator_threads =
        static_cast<size_t>(std::max(1, FLAGS_dense_tsdf_threads));
    mesh_integrator_ =
        std::make_unique<voxblox::MeshIntegrator<voxblox::TsdfVoxel>>(
            mesh_config, tsdf_map_->getTsdfLayerPtr(), mesh_layer_.get());
  }

  void enqueueFrontendOutput(const VIO::FrontendOutputPacketBase::Ptr& output) {
    auto stereo_output = std::dynamic_pointer_cast<const VIO::StereoFrontendOutput>(output);
    if (!stereo_output || !stereo_output->is_keyframe_) {
      return;
    }
    handlePairing(stereo_output, nullptr);
  }

  void enqueueBackendOutput(const VIO::BackendOutput::Ptr& output) {
    handlePairing(nullptr, output);
  }

  bool finalize() {
    processPendingPairs();

    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (!frontend_outputs_.empty() || !backend_outputs_.empty()) {
        LOG(WARNING) << "Dense TSDF finalization saw unmatched packets. "
                     << "frontend=" << frontend_outputs_.size()
                     << " backend=" << backend_outputs_.size();
      }
    }

    bool ok = false;
    size_t integrated_keyframes = 0u;
    size_t integrated_points = 0u;
    size_t allocated_blocks = 0u;
    {
      std::lock_guard<std::mutex> state_lock(state_mutex_);
      mesh_integrator_->generateMesh(false, false);
      updateRenderMeshCacheLocked();
      ok = voxblox::outputMeshLayerAsPly(FLAGS_dense_tsdf_mesh_output,
                                         *mesh_layer_);
      integrated_keyframes = integrated_keyframes_;
      integrated_points = integrated_points_;
      allocated_blocks = tsdf_map_->getTsdfLayer().getNumberOfAllocatedBlocks();
    }

    LOG(INFO) << "Dense TSDF integrated keyframes: " << integrated_keyframes
              << ", points: " << integrated_points
              << ", blocks: " << allocated_blocks
              << ", mesh file: " << FLAGS_dense_tsdf_mesh_output;
    return ok;
  }

  void copyLatestRenderMesh(cv::Mat* vertices, cv::Mat* polygons) const {
    CHECK_NOTNULL(vertices);
    CHECK_NOTNULL(polygons);
    std::lock_guard<std::mutex> state_lock(state_mutex_);
    *vertices = render_mesh_vertices_.clone();
    *polygons = render_mesh_polygons_.clone();
  }

 private:
  void handlePairing(const VIO::StereoFrontendOutput::ConstPtr& frontend_output,
                     const VIO::BackendOutput::ConstPtr& backend_output) {
    VIO::StereoFrontendOutput::ConstPtr matched_frontend;
    VIO::BackendOutput::ConstPtr matched_backend;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (frontend_output) {
        frontend_outputs_[frontend_output->timestamp_] = frontend_output;
      }
      if (backend_output) {
        backend_outputs_[backend_output->timestamp_] = backend_output;
      }

      const VIO::Timestamp timestamp =
          frontend_output ? frontend_output->timestamp_ : backend_output->timestamp_;
      auto frontend_it = frontend_outputs_.find(timestamp);
      auto backend_it = backend_outputs_.find(timestamp);
      if (frontend_it == frontend_outputs_.end() ||
          backend_it == backend_outputs_.end()) {
        return;
      }

      matched_frontend = frontend_it->second;
      matched_backend = backend_it->second;
      frontend_outputs_.erase(frontend_it);
      backend_outputs_.erase(backend_it);
    }

    integrateKeyframe(*CHECK_NOTNULL(matched_frontend.get()),
                      *CHECK_NOTNULL(matched_backend.get()));
  }

  void processPendingPairs() {
    std::vector<std::pair<VIO::StereoFrontendOutput::ConstPtr,
                          VIO::BackendOutput::ConstPtr>>
        pairs;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      for (auto frontend_it = frontend_outputs_.begin();
           frontend_it != frontend_outputs_.end();) {
        auto backend_it = backend_outputs_.find(frontend_it->first);
        if (backend_it == backend_outputs_.end()) {
          ++frontend_it;
          continue;
        }
        pairs.emplace_back(frontend_it->second, backend_it->second);
        backend_outputs_.erase(backend_it);
        frontend_it = frontend_outputs_.erase(frontend_it);
      }
    }

    for (const auto& pair : pairs) {
      integrateKeyframe(*CHECK_NOTNULL(pair.first.get()),
                        *CHECK_NOTNULL(pair.second.get()));
    }
  }

  bool buildDensePointCloud(const VIO::StereoFrame& stereo_frame,
                            voxblox::Pointcloud* pointcloud,
                            voxblox::Colors* colors) {
    CHECK_NOTNULL(pointcloud);
    CHECK_NOTNULL(colors);
    pointcloud->clear();
    colors->clear();

    if (!stereo_frame.isRectified()) {
      LOG(WARNING) << "Skipping dense TSDF integration: stereo frame is not "
                      "rectified.";
      return false;
    }

    const cv::Mat left_rectified = stereo_frame.getLeftImgRectified();
    const cv::Mat right_rectified = stereo_frame.getRightImgRectified();
    if (left_rectified.empty() || right_rectified.empty()) {
      LOG(WARNING) << "Skipping dense TSDF integration: missing rectified "
                      "stereo images.";
      return false;
    }

    cv::Mat disparity(left_rectified.rows, left_rectified.cols, CV_32F);
    stereo_matcher_.denseStereoReconstruction(
        left_rectified, right_rectified, &disparity);

    cv::Mat disparity_float;
    if (disparity.type() == CV_16S) {
      disparity.convertTo(disparity_float, CV_32F, 1.0f / 16.0f);
    } else if (disparity.type() == CV_32F) {
      disparity_float = disparity;
    } else {
      LOG(WARNING) << "Skipping dense TSDF integration: unsupported disparity "
                   << "type " << disparity.type();
      return false;
    }

    cv::Mat depth_map;
    stereo_camera_->backProjectDisparityTo3D(disparity_float, &depth_map);
    CHECK_EQ(depth_map.type(), CV_32FC3);

    const int stride = std::max(1, FLAGS_dense_tsdf_pixel_stride);
    pointcloud->reserve(static_cast<size_t>(depth_map.rows / stride) *
                        static_cast<size_t>(depth_map.cols / stride));
    colors->reserve(pointcloud->capacity());

    for (int v = 0; v < depth_map.rows; v += stride) {
      for (int u = 0; u < depth_map.cols; u += stride) {
        const cv::Point3f& xyz = depth_map.at<cv::Point3f>(v, u);
        if (!std::isfinite(xyz.x) || !std::isfinite(xyz.y) ||
            !std::isfinite(xyz.z) || xyz.z <= 0.0f ||
            xyz.z > FLAGS_dense_tsdf_max_depth_m) {
          continue;
        }

        pointcloud->emplace_back(xyz.x, xyz.y, xyz.z);
        if (left_rectified.channels() == 1) {
          const uint8_t intensity = left_rectified.at<uint8_t>(v, u);
          colors->emplace_back(intensity, intensity, intensity, 255u);
        } else {
          const cv::Vec3b& bgr = left_rectified.at<cv::Vec3b>(v, u);
          colors->emplace_back(bgr[2], bgr[1], bgr[0], 255u);
        }
      }
    }

    return !pointcloud->empty();
  }

  void integrateKeyframe(const VIO::StereoFrontendOutput& frontend_output,
                         const VIO::BackendOutput& backend_output) {
    voxblox::Pointcloud pointcloud_C;
    voxblox::Colors colors;
    if (!buildDensePointCloud(frontend_output.stereo_frame_lkf_,
                              &pointcloud_C,
                              &colors)) {
      LOG(WARNING) << "Dense TSDF integration skipped keyframe at timestamp "
                   << frontend_output.timestamp_ << ": no valid dense points.";
      return;
    }

    const gtsam::Pose3 W_Pose_C =
        backend_output.W_State_Blkf_.pose_.compose(frontend_output.b_Pose_camL_rect_);
    {
      std::lock_guard<std::mutex> state_lock(state_mutex_);
      tsdf_integrator_->integratePointCloud(
          gtsamPoseToVoxblox(W_Pose_C), pointcloud_C, colors);
      mesh_integrator_->generateMesh(true, true);
      updateRenderMeshCacheLocked();
      ++integrated_keyframes_;
      integrated_points_ += pointcloud_C.size();
    }

    LOG(INFO) << "Dense TSDF integrated keyframe ts="
              << frontend_output.timestamp_ << " points=" << pointcloud_C.size();
  }

  void updateRenderMeshCacheLocked() {
    DCHECK(mesh_layer_);
    voxblox::Mesh combined_mesh(mesh_layer_->block_size(), voxblox::Point::Zero());
    if (!voxblox::convertMeshLayerToMesh(*mesh_layer_, &combined_mesh, true)) {
      clearCvMesh(&render_mesh_vertices_, &render_mesh_polygons_);
      return;
    }
    convertVoxbloxMeshToCvMat(
        combined_mesh, &render_mesh_vertices_, &render_mesh_polygons_);
  }

 private:
  VIO::StereoCamera::ConstPtr stereo_camera_;
  VIO::StereoMatcher stereo_matcher_;
  std::unique_ptr<voxblox::TsdfMap> tsdf_map_;
  std::unique_ptr<voxblox::TsdfIntegratorBase> tsdf_integrator_;
  std::unique_ptr<voxblox::MeshLayer> mesh_layer_;
  std::unique_ptr<voxblox::MeshIntegrator<voxblox::TsdfVoxel>>
      mesh_integrator_;

  std::mutex mutex_;
  mutable std::mutex state_mutex_;
  std::unordered_map<VIO::Timestamp, VIO::StereoFrontendOutput::ConstPtr>
      frontend_outputs_;
  std::unordered_map<VIO::Timestamp, VIO::BackendOutput::ConstPtr>
      backend_outputs_;
  cv::Mat render_mesh_vertices_;
  cv::Mat render_mesh_polygons_;

  size_t integrated_keyframes_;
  size_t integrated_points_;
};

class DenseTsdfMinimalRvizVisualizer3D final
    : public VIO::MinimalRvizVisualizer3D {
 public:
  DenseTsdfMinimalRvizVisualizer3D(
      const VIO::VisualizationType& viz_type,
      const VIO::BackendType& backend_type,
      std::shared_ptr<DenseStereoTsdfReconstructor> tsdf_reconstructor,
      VIO::StereoCamera::ConstPtr stereo_camera)
      : VIO::MinimalRvizVisualizer3D(viz_type, backend_type),
        tsdf_reconstructor_(std::move(tsdf_reconstructor)),
        stereo_camera_(std::move(stereo_camera)) {}

  VIO::DisplayInputBase::UniquePtr spinOnce(
      const VIO::VisualizerInput& input) override {
    VIO::DisplayInputBase::UniquePtr output =
        VIO::MinimalRvizVisualizer3D::spinOnce(input);
    auto* rviz_output = dynamic_cast<VIO::RvizVisualizerOutput*>(output.get());
    const auto stereo_output =
        std::dynamic_pointer_cast<const VIO::StereoFrontendOutput>(
            input.frontend_output_);
    if (!rviz_output || !tsdf_reconstructor_ || !stereo_output ||
        !stereo_camera_) {
      return output;
    }

    const cv::Affine3d right_camera_pose =
        VIO::UtilsOpenCV::gtsamPose3ToCvAffine3d(
            input.backend_output_->W_State_Blkf_.pose_.compose(
                stereo_output->b_Pose_camR_rect_));
    rviz_output->render_data_.camera_pose_right_ = right_camera_pose;

    tsdf_reconstructor_->copyLatestRenderMesh(
        &rviz_output->render_data_.overlay_mesh_vertices_,
        &rviz_output->render_data_.overlay_mesh_polygons_);

    static const cv::Scalar kSparseInsetColor(0, 255, 0);
    static const cv::Scalar kDenseInsetColor(0, 170, 255);
    static constexpr size_t kMaxDenseInsetTriangles = 30000u;

    drawProjectedMeshInset(rviz_output->render_data_.overlay_mesh_vertices_,
                           rviz_output->render_data_.overlay_mesh_polygons_,
                           rviz_output->render_data_.camera_pose_,
                           stereo_camera_->getP1(),
                           kMaxDenseInsetTriangles,
                           kDenseInsetColor,
                           &rviz_output->render_data_.camera_image_);

    const cv::Mat right_rectified =
        stereo_output->stereo_frame_lkf_.isRectified()
            ? stereo_output->stereo_frame_lkf_.getRightImgRectified()
            : stereo_output->stereo_frame_lkf_.right_frame_.img_;
    rviz_output->render_data_.camera_image_right_ = right_rectified.clone();
    drawProjectedMeshInset(rviz_output->render_data_.mesh_vertices_,
                           rviz_output->render_data_.mesh_polygons_,
                           right_camera_pose,
                           stereo_camera_->getP2(),
                           0u,
                           kSparseInsetColor,
                           &rviz_output->render_data_.camera_image_right_);
    drawProjectedMeshInset(rviz_output->render_data_.overlay_mesh_vertices_,
                           rviz_output->render_data_.overlay_mesh_polygons_,
                           right_camera_pose,
                           stereo_camera_->getP2(),
                           kMaxDenseInsetTriangles,
                           kDenseInsetColor,
                           &rviz_output->render_data_.camera_image_right_);
    return output;
  }

 private:
  std::shared_ptr<DenseStereoTsdfReconstructor> tsdf_reconstructor_;
  VIO::StereoCamera::ConstPtr stereo_camera_;
};

class StereoImuPipelineDenseTsdf : public VIO::StereoImuPipeline {
 public:
  explicit StereoImuPipelineDenseTsdf(const VIO::VioParams& params)
      : StereoImuPipelineDenseTsdf(params, makeConstructionState(params)) {}

  bool saveDenseTsdfMesh() { return tsdf_reconstructor_->finalize(); }

 private:
  struct ConstructionState {
    std::shared_ptr<DenseStereoTsdfReconstructor> tsdf_reconstructor;
    VIO::StereoCamera::ConstPtr stereo_camera;
    VIO::Visualizer3D::UniquePtr visualizer;
  };

  static ConstructionState makeConstructionState(const VIO::VioParams& params) {
    ConstructionState state;
    state.stereo_camera = std::make_shared<VIO::StereoCamera>(
        params.camera_params_.at(0), params.camera_params_.at(1));
    state.tsdf_reconstructor =
        std::make_shared<DenseStereoTsdfReconstructor>(
            state.stereo_camera, params.frontend_params_.stereo_matching_params_);
    if (FLAGS_visualize &&
        params.display_params_ &&
        params.display_params_->display_type_ == VIO::DisplayType::kMinimalRviz) {
      state.visualizer = std::make_unique<DenseTsdfMinimalRvizVisualizer3D>(
          static_cast<VIO::VisualizationType>(FLAGS_viz_type),
          static_cast<VIO::BackendType>(params.backend_type_),
          state.tsdf_reconstructor,
          state.stereo_camera);
    }
    return state;
  }

  StereoImuPipelineDenseTsdf(const VIO::VioParams& params,
                             ConstructionState construction_state)
      : VIO::StereoImuPipeline(params,
                               std::move(construction_state.visualizer)),
        tsdf_reconstructor_(
            std::move(construction_state.tsdf_reconstructor)) {
    registerFrontendOutputCallback(
        [this](const VIO::FrontendOutputPacketBase::Ptr& output) {
          tsdf_reconstructor_->enqueueFrontendOutput(output);
        });
    registerBackendOutputCallback(
        [this](const VIO::BackendOutput::Ptr& output) {
          tsdf_reconstructor_->enqueueBackendOutput(output);
        });
  }

  std::shared_ptr<DenseStereoTsdfReconstructor> tsdf_reconstructor_;
};

}  // namespace

int main(int argc, char* argv[]) {
  setInstalledAssetDefaults();
  readDefaultEurocFlagfilesIfNeeded(argc, argv);

  google::ParseCommandLineFlags(&argc, &argv, true);
  google::InitGoogleLogging(argv[0]);

  VIO::VioParams vio_params(FLAGS_params_folder_path);

  VIO::DataProviderInterface::Ptr dataset_parser = nullptr;
  switch (FLAGS_dataset_type) {
    case 0: {
      switch (vio_params.frontend_type_) {
        case VIO::FrontendType::kStereoImu: {
          dataset_parser = std::make_unique<VIO::EurocDataProvider>(vio_params);
        } break;
        default: {
          LOG(FATAL) << "Dense TSDF example requires stereo frontend.";
        }
      }
    } break;
    case 1: {
      dataset_parser = std::make_unique<VIO::KittiDataProvider>();
    } break;
    default: {
      LOG(FATAL) << "Unrecognized dataset type: " << FLAGS_dataset_type << "."
                 << " 0: EuRoC, 1: Kitti.";
    }
  }
  CHECK(dataset_parser);

  auto vio_pipeline = std::make_shared<StereoImuPipelineDenseTsdf>(vio_params);

  vio_pipeline->registerShutdownCallback(
      std::bind(&VIO::DataProviderInterface::shutdown, dataset_parser));

  dataset_parser->registerImuSingleCallback(
      std::bind(&VIO::Pipeline::fillSingleImuQueue,
                vio_pipeline,
                std::placeholders::_1));
  dataset_parser->registerLeftFrameCallback(
      std::bind(&VIO::Pipeline::fillLeftFrameQueue,
                vio_pipeline,
                std::placeholders::_1));
  dataset_parser->registerRightFrameCallback(
      std::bind(&VIO::StereoImuPipeline::fillRightFrameQueue,
                vio_pipeline,
                std::placeholders::_1));

  auto tic = VIO::utils::Timer::tic();
  bool is_pipeline_successful = false;
  if (vio_params.parallel_run_) {
    auto handle = std::async(
        std::launch::async, &VIO::DataProviderInterface::spin, dataset_parser);
    auto handle_pipeline =
        std::async(std::launch::async, &VIO::Pipeline::spin, vio_pipeline);
    auto handle_shutdown = std::async(
        std::launch::async,
        &VIO::Pipeline::waitForShutdown,
        vio_pipeline,
        [&dataset_parser]() -> bool { return !dataset_parser->hasData(); },
        500,
        true);
    vio_pipeline->spinViz();
    is_pipeline_successful = !handle.get();
    handle_shutdown.get();
    handle_pipeline.get();
  } else {
    while (dataset_parser->spin() && vio_pipeline->spin()) {
      continue;
    }
    vio_pipeline->shutdown();
    is_pipeline_successful = true;
  }

  const bool mesh_saved = vio_pipeline->saveDenseTsdfMesh();

  auto spin_duration = VIO::utils::Timer::toc(tic);
  LOG(WARNING) << "Spin took: " << spin_duration.count() << " ms.";
  LOG(INFO) << "Pipeline successful? "
            << (is_pipeline_successful ? "Yes!" : "No!");
  LOG(INFO) << "Dense TSDF mesh saved? " << (mesh_saved ? "Yes!" : "No!");

  if (is_pipeline_successful) {
    VIO::PipelineLogger logger;
    logger.logPipelineOverallTiming(spin_duration);
  }

  return (is_pipeline_successful && mesh_saved) ? EXIT_SUCCESS : EXIT_FAILURE;
}
