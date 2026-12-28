#pragma once

#include <vdbfusion/VDBVolume.h>

#include <Eigen/Core>
#include <cstdint>
#include <memory>
#include <tuple>
#include <vector>

namespace slam_bridge {

struct GridSpec {
  Eigen::Vector3d origin = Eigen::Vector3d::Zero();  // Center of cell (0, 0, 0).
  double cell_size = 0.12;
  Eigen::Vector3i shape = Eigen::Vector3i::Zero();
  float min_weight = 3, obstacle_band = 0.04f;
  // Voxels per cell: solid ones to call it an obstacle (rejects flying
  // pixels), observed ones to call it known at all.
  int min_obstacle_voxels = 1, min_observed_voxels = 1;
};

// VDBFusion volume plus the two queries navigation needs. World frame is Z-up.
class TsdfVolume {
 public:
  TsdfVolume(float voxel_size, float sdf_trunc, bool space_carving,
             float max_weight);

  // `free_ends` close rays known to be empty that far, without a surface there.
  void integrate(const std::vector<Eigen::Vector3d>& points,
                 const std::vector<Eigen::Vector3d>& free_ends,
                 const Eigen::Vector3d& origin);

  // Writes one state per cell, x-major: -1 unknown, 0 free, 1 obstacle.
  void occupancy(const GridSpec& spec, int8_t* cells) const;

  std::tuple<std::vector<Eigen::Vector3d>, std::vector<Eigen::Vector3i>> mesh(
      float min_weight) const;

  void clear();
  size_t activeVoxels() const { return volume_->tsdf_->activeVoxelCount(); }

 private:
  void carve(const std::vector<Eigen::Vector3d>& free_ends,
             const Eigen::Vector3d& origin);

  float voxel_size_, sdf_trunc_;
  bool space_carving_;
  float max_weight_;
  std::unique_ptr<vdbfusion::VDBVolume> volume_;
};

}  // namespace slam_bridge
