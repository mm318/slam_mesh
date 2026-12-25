#pragma once

#include <vdbfusion/VDBVolume.h>

#include <Eigen/Core>
#include <cstdint>
#include <memory>
#include <tuple>
#include <vector>

namespace slam_bridge {

struct SliceSpec {
  double z_min = 0.15, z_max = 1.35;    // Slab above the floor, metres.
  double origin_x = 0, origin_y = 0;    // World position of cell (0, 0)'s center.
  double cell_size = 0.05;
  int width = 0, height = 0;
  float min_weight = 3, obstacle_band = 0.04f;
  int min_obstacle_voxels = 1;          // Per column, to reject flying pixels.
};

// VDBFusion volume plus the two queries navigation needs. World frame is Z-up.
class TsdfVolume {
 public:
  TsdfVolume(float voxel_size, float sdf_trunc, bool space_carving,
             float max_weight);

  void integrate(const std::vector<Eigen::Vector3d>& points,
                 const Eigen::Vector3d& origin);

  // Column states, x-major: -1 unknown, 0 free, 1 obstacle.
  std::vector<int8_t> slice(const SliceSpec& spec) const;

  std::tuple<std::vector<Eigen::Vector3d>, std::vector<Eigen::Vector3i>> mesh(
      float min_weight) const;

  void clear();
  size_t activeVoxels() const { return volume_->tsdf_->activeVoxelCount(); }

 private:
  float voxel_size_, sdf_trunc_;
  bool space_carving_;
  float max_weight_;
  std::unique_ptr<vdbfusion::VDBVolume> volume_;
};

}  // namespace slam_bridge
