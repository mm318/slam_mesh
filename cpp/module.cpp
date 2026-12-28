#include <pybind11/eigen.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cmath>
#include <cstring>

#include "tsdf_volume.hpp"
#ifdef WITH_SLAM
#include "Depth.hpp"
#include "slam_session.hpp"
#endif

namespace py = pybind11;
using namespace py::literals;
using slam_bridge::GridSpec;
using slam_bridge::TsdfVolume;

namespace {

using DepthImage = py::array_t<float, py::array::c_style | py::array::forcecast>;

template <class Scalar, class Row>
py::array_t<Scalar> toArray(const std::vector<Row>& rows) {
  py::array_t<Scalar> out({py::ssize_t(rows.size()), py::ssize_t(3)});
  auto view = out.template mutable_unchecked<2>();
  for (size_t i = 0; i < rows.size(); ++i)
    for (int j = 0; j < 3; ++j) view(i, j) = Scalar(rows[i][j]);
  return out;
}

struct Rays {
  std::vector<Eigen::Vector3d> points;     // On surfaces within range.
  std::vector<Eigen::Vector3d> free_ends;  // Towards surfaces beyond it.
};

// Unproject every `stride`-th pixel, starting at `offset`, into the world.
// Surfaces beyond `z_max` are too uncertain to map, but still show that the way
// there is empty; such rays end at depth `carve_to`, or are dropped if it is 0.
Rays worldRays(const py::detail::unchecked_reference<float, 2>& depth,
               const Eigen::Matrix3d& K, const Eigen::Matrix4d& pose,
               double z_min, double z_max, int stride,
               std::pair<int, int> offset, double carve_to) {
  Rays rays;
  const Eigen::Matrix3d R = pose.block<3, 3>(0, 0);
  const Eigen::Vector3d t = pose.block<3, 1>(0, 3);
  for (py::ssize_t v = offset.first; v < depth.shape(0); v += stride)
    for (py::ssize_t u = offset.second; u < depth.shape(1); u += stride) {
      double z = depth(v, u);
      if (!std::isfinite(z) || z < z_min) continue;
      const bool beyond = z > z_max;
      if (beyond && carve_to <= 0) continue;
      if (beyond) z = carve_to;
      (beyond ? rays.free_ends : rays.points)
          .push_back(R * Eigen::Vector3d((u - K(0, 2)) * z / K(0, 0),
                                         (v - K(1, 2)) * z / K(1, 1), z) +
                     t);
    }
  return rays;
}

#ifdef WITH_SLAM
using ColorImage =
    py::array_t<uint8_t, py::array::c_style | py::array::forcecast>;

cv::Mat toMat(const ColorImage& image) {
  if (image.ndim() != 3 || image.shape(2) != 3)
    throw std::invalid_argument("Expected an HxWx3 uint8 BGR image");
  cv::Mat out(int(image.shape(0)), int(image.shape(1)), CV_8UC3);
  std::memcpy(out.data, image.data(), size_t(image.nbytes()));
  return out;
}
#endif

}  // namespace

PYBIND11_MODULE(_slam_bridge, m) {
  py::class_<TsdfVolume>(m, "TsdfVolume")
      .def(py::init<float, float, bool, float>(), "voxel_size"_a = 0.04f,
           "sdf_trunc"_a = 0.12f, "space_carving"_a = true,
           "max_weight"_a = 20.0f)
      .def(
          "integrate",
          [](TsdfVolume& self, const DepthImage& depth,
             const Eigen::Matrix3d& K, const Eigen::Matrix4d& pose,
             double z_min, double z_max, int stride,
             std::pair<int, int> offset, double carve_to) {
            if (carve_to > z_max)
              throw std::invalid_argument("carve_to must not exceed z_max");
            if (stride < 1 || offset.first < 0 || offset.second < 0)
              throw std::invalid_argument("Invalid pixel sampling");
            if (!pose.allFinite())
              throw std::invalid_argument("Camera pose is not finite");
            const auto view = depth.unchecked<2>();
            py::gil_scoped_release release;
            const auto rays = worldRays(view, K, pose, z_min, z_max, stride,
                                        offset, carve_to);
            self.integrate(rays.points, rays.free_ends, pose.block<3, 1>(0, 3));
            return rays.points.size();
          },
          "depth"_a, "intrinsics"_a, "pose"_a, "z_min"_a, "z_max"_a,
          "stride"_a = 1, "offset"_a = std::pair<int, int>(0, 0),
          "carve_to"_a = 0.0)
      .def(
          "occupancy",
          [](const TsdfVolume& self, const Eigen::Vector3d& origin,
             double cell_size, const Eigen::Vector3i& shape, float min_weight,
             float obstacle_band, int min_obstacle_voxels,
             int min_observed_voxels) {
            const GridSpec spec{origin,        cell_size,
                                shape,         min_weight,
                                obstacle_band, min_obstacle_voxels,
                                min_observed_voxels};
            py::array_t<int8_t> out({shape.x(), shape.y(), shape.z()});
            auto* cells = out.mutable_data();
            {
              py::gil_scoped_release release;
              self.occupancy(spec, cells);
            }
            return out;
          },
          "origin"_a, "cell_size"_a, "shape"_a, "min_weight"_a,
          "obstacle_band"_a, "min_obstacle_voxels"_a = 1,
          "min_observed_voxels"_a = 1)
      .def(
          "mesh",
          [](const TsdfVolume& self, float min_weight) {
            const auto [vertices, triangles] = self.mesh(min_weight);
            return py::make_tuple(toArray<float>(vertices),
                                  toArray<uint32_t>(triangles));
          },
          "min_weight"_a = 3.0f)
      .def("clear", &TsdfVolume::clear)
      .def_property_readonly("active_voxels", &TsdfVolume::activeVoxels);

#ifdef WITH_SLAM
  using slam_bridge::PoseEstimate;
  using slam_bridge::SlamSession;
  using slam_mesh::Camera;
  using slam_mesh::PipelineConfig;

  py::class_<Camera>(m, "Camera")
      .def_readwrite("width", &Camera::width)
      .def_readwrite("height", &Camera::height)
      .def_readwrite("fx", &Camera::fx)
      .def_readwrite("fy", &Camera::fy)
      .def_readwrite("cx", &Camera::cx)
      .def_readwrite("cy", &Camera::cy)
      .def_readwrite("baseline", &Camera::baseline)
      .def_readwrite("rate", &Camera::rate)
      .def_readwrite("z_min", &Camera::z_min)
      .def_readwrite("z_max", &Camera::z_max);

  py::class_<PipelineConfig>(m, "PipelineConfig")
      .def_static("load", &slam_mesh::loadConfig, "path"_a)
      .def("validate", &PipelineConfig::validate)
      .def_readwrite("camera", &PipelineConfig::camera)
      .def_readwrite("provider", &PipelineConfig::provider)
      .def_readwrite("model", &PipelineConfig::model)
      .def_readwrite("cache_dir", &PipelineConfig::cache_dir)
      .def_readwrite("imu_rate", &PipelineConfig::imu_rate)
      .def_readwrite("worker_threads", &PipelineConfig::worker_threads)
      .def_readwrite("min_stereo_tracks", &PipelineConfig::min_stereo_tracks);

  py::class_<PoseEstimate>(m, "PoseEstimate")
      .def_readonly("timestamp_ns", &PoseEstimate::timestamp_ns)
      .def_readonly("pose", &PoseEstimate::pose)
      .def_readonly("healthy", &PoseEstimate::healthy)
      .def_readonly("stereo_tracks", &PoseEstimate::stereo_tracks)
      .def_readonly("speed", &PoseEstimate::speed);

  py::class_<SlamSession>(m, "SlamSession")
      .def(py::init<const PipelineConfig&>(), "config"_a)
      .def("add_pose", &SlamSession::addPose, "timestamp_ns"_a, "pose_y_up"_a,
           py::call_guard<py::gil_scoped_release>())
      .def(
          "add_stereo",
          [](SlamSession& self, int64_t timestamp_ns, const ColorImage& left,
             const ColorImage& right) {
            auto l = toMat(left), r = toMat(right);
            py::gil_scoped_release release;
            self.addStereo(timestamp_ns, std::move(l), std::move(r));
          },
          "timestamp_ns"_a, "left_bgr"_a, "right_bgr"_a)
      .def(
          "wait_pose",
          [](SlamSession& self, int64_t timestamp_ns, int timeout_ms) {
            return self.waitPose(timestamp_ns,
                                 std::chrono::milliseconds(timeout_ms));
          },
          "timestamp_ns"_a, "timeout_ms"_a,
          py::call_guard<py::gil_scoped_release>())
      .def("finish", &SlamSession::finish,
           py::call_guard<py::gil_scoped_release>());

  py::class_<slam_mesh::NeuralDepth>(m, "NeuralDepth")
      .def(py::init<const PipelineConfig&>(), "config"_a,
           py::call_guard<py::gil_scoped_release>())
      .def(
          "estimate",
          [](slam_mesh::NeuralDepth& self, const ColorImage& left,
             const ColorImage& right) {
            const auto l = toMat(left), r = toMat(right);
            cv::Mat depth;
            {
              py::gil_scoped_release release;
              depth = self.estimate(l, r);
            }
            py::array_t<float> out({depth.rows, depth.cols});
            std::memcpy(out.mutable_data(), depth.data,
                        depth.total() * sizeof(float));
            return out;
          },
          "left_bgr"_a, "right_bgr"_a,
          "Metric depth in metres; 0 marks invalid or out-of-range pixels.");
#endif
}
