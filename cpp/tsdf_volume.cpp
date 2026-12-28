#include "tsdf_volume.hpp"

#include <openvdb/math/DDA.h>
#include <openvdb/math/Ray.h>
#include <openvdb/tree/LeafManager.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace slam_bridge {

TsdfVolume::TsdfVolume(float voxel_size, float sdf_trunc, bool space_carving,
                       float max_weight)
    : voxel_size_(voxel_size),
      sdf_trunc_(sdf_trunc),
      space_carving_(space_carving),
      max_weight_(max_weight) {
  if (voxel_size <= 0 || sdf_trunc < voxel_size || max_weight <= 0)
    throw std::invalid_argument("Invalid TSDF parameters");
  openvdb::initialize();
  clear();
}

void TsdfVolume::clear() {
  volume_ = std::make_unique<vdbfusion::VDBVolume>(voxel_size_, sdf_trunc_,
                                                   space_carving_);
}

void TsdfVolume::carve(const std::vector<Eigen::Vector3d>& free_ends,
                       const Eigen::Vector3d& origin) {
  auto& tsdf = *volume_->tsdf_;
  auto distances = tsdf.getUnsafeAccessor();
  auto weights = volume_->weights_->getUnsafeAccessor();
  const openvdb::Vec3R eye(origin.x(), origin.y(), origin.z());

  for (const auto& end : free_ends) {
    const Eigen::Vector3d along = end - origin;
    openvdb::Vec3R direction(along.x(), along.y(), along.z());
    direction.normalize();
    const auto ray = openvdb::math::Ray<float>(eye, direction, 0.0f,
                                               float(along.norm()))
                         .worldToIndex(tsdf);
    openvdb::math::DDA<decltype(ray)> dda(ray);
    do {
      const auto voxel = dda.voxel();
      const float weight = weights.getValue(voxel);
      const float mean = distances.getValue(voxel);
      distances.setValue(voxel, (mean * weight + sdf_trunc_) / (weight + 1));
      weights.setValue(voxel, weight + 1);
    } while (dda.step());
  }
}

void TsdfVolume::integrate(const std::vector<Eigen::Vector3d>& points,
                           const std::vector<Eigen::Vector3d>& free_ends,
                           const Eigen::Vector3d& origin) {
  if (points.empty() && free_ends.empty()) return;
  if (!points.empty())
    volume_->Integrate(points, origin, [](float) { return 1.0f; });
  carve(free_ends, origin);

  // VDBFusion averages without bound, so a long-observed door would take as
  // many frames to disappear as it was visible. Capping the weight turns the
  // average into a moving one and lets carving forget removed geometry.
  openvdb::tree::LeafManager<openvdb::FloatTree> leaves(
      volume_->weights_->tree());
  leaves.foreach([cap = max_weight_](auto& leaf, size_t) {
    for (auto value = leaf.beginValueOn(); value; ++value)
      if (*value > cap) value.setValue(cap);
  });
}

void TsdfVolume::occupancy(const GridSpec& spec, int8_t* cells) const {
  if (spec.shape.minCoeff() <= 0 || spec.cell_size < voxel_size_)
    throw std::invalid_argument("Invalid occupancy grid specification");

  const size_t depth = spec.shape.z(), layer = spec.shape.y() * depth;
  std::vector<uint16_t> observed(spec.shape.x() * layer), solid(observed.size());
  // Voxel (i, j, k) is centered at (index + 0.5) * voxel_size.
  const auto toCell = [&](int index, int axis) {
    const double offset = (index + 0.5) * voxel_size_ - spec.origin[axis];
    return int(std::floor(offset / spec.cell_size + 0.5));
  };

  const auto weights = volume_->weights_->getConstAccessor();
  for (auto leaf = volume_->tsdf_->tree().cbeginLeaf(); leaf; ++leaf) {
    const auto* weight_leaf = weights.probeConstLeaf(leaf->origin());
    if (!weight_leaf) continue;

    // Cell index per voxel layer of this leaf, or -1 outside the grid.
    constexpr int kSide = openvdb::FloatTree::LeafNodeType::DIM;
    int lookup[3][kSide];
    for (int axis = 0; axis < 3; ++axis)
      for (int i = 0; i < kSide; ++i) {
        const int cell = toCell(leaf->origin()[axis] + i, axis);
        lookup[axis][i] = cell < spec.shape[axis] ? cell : -1;
      }

    for (auto value = leaf->cbeginValueOn(); value; ++value) {
      if (weight_leaf->getValue(value.pos()) < spec.min_weight) continue;

      const auto local = leaf->offsetToLocalCoord(value.pos());
      const int x = lookup[0][local.x()], y = lookup[1][local.y()],
                z = lookup[2][local.z()];
      if (x < 0 || y < 0 || z < 0) continue;

      const size_t cell = x * layer + y * depth + z;
      ++observed[cell];
      solid[cell] += *value <= spec.obstacle_band;
    }
  }

  for (size_t i = 0; i < observed.size(); ++i) {
    if (solid[i] >= spec.min_obstacle_voxels)
      cells[i] = 1;
    else
      cells[i] = observed[i] >= spec.min_observed_voxels ? 0 : -1;
  }
}

std::tuple<std::vector<Eigen::Vector3d>, std::vector<Eigen::Vector3i>>
TsdfVolume::mesh(float min_weight) const {
  return volume_->ExtractTriangleMesh(false, min_weight);
}

}  // namespace slam_bridge
