#include "tsdf_volume.hpp"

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

void TsdfVolume::integrate(const std::vector<Eigen::Vector3d>& points,
                           const Eigen::Vector3d& origin) {
  if (points.empty()) return;
  volume_->Integrate(points, origin, [](float) { return 1.0f; });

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

std::vector<int8_t> TsdfVolume::slice(const SliceSpec& spec) const {
  if (spec.width <= 0 || spec.height <= 0 || spec.cell_size <= 0 ||
      spec.z_max <= spec.z_min)
    throw std::invalid_argument("Invalid slice specification");

  // Obstacle voxels seen per column; -1 until any voxel is observed.
  std::vector<int16_t> counts(size_t(spec.width) * spec.height, -1);
  // Voxel (i, j, k) is centered at (index + 0.5) * voxel_size.
  auto toIndex = [&](double z) {
    return int(std::ceil(z / voxel_size_ - 0.5));
  };
  const openvdb::CoordBBox slab(
      openvdb::Coord(openvdb::Int32(-1e6), openvdb::Int32(-1e6),
                     toIndex(spec.z_min)),
      openvdb::Coord(openvdb::Int32(1e6), openvdb::Int32(1e6),
                     toIndex(spec.z_max) - 1));

  const auto weights = volume_->weights_->getConstAccessor();
  for (auto leaf = volume_->tsdf_->tree().cbeginLeaf(); leaf; ++leaf) {
    if (!slab.hasOverlap(leaf->getNodeBoundingBox())) continue;

    const auto* weight_leaf = weights.probeConstLeaf(leaf->origin());
    if (!weight_leaf) continue;

    for (auto value = leaf->cbeginValueOn(); value; ++value) {
      const auto coord = value.getCoord();
      if (coord.z() < slab.min().z() || coord.z() > slab.max().z()) continue;
      if (weight_leaf->getValue(value.pos()) < spec.min_weight) continue;

      const double x = (coord.x() + 0.5) * voxel_size_ - spec.origin_x;
      const double y = (coord.y() + 0.5) * voxel_size_ - spec.origin_y;
      const int gx = int(std::floor(x / spec.cell_size + 0.5));
      const int gy = int(std::floor(y / spec.cell_size + 0.5));
      if (gx < 0 || gy < 0 || gx >= spec.width || gy >= spec.height) continue;

      auto& count = counts[size_t(gx) * spec.height + gy];
      count = int16_t(std::max<int>(count, 0) + (*value <= spec.obstacle_band));
    }
  }

  std::vector<int8_t> cells(counts.size());
  std::transform(counts.begin(), counts.end(), cells.begin(), [&](int count) {
    return int8_t(count < 0 ? -1 : count >= spec.min_obstacle_voxels);
  });
  return cells;
}

std::tuple<std::vector<Eigen::Vector3d>, std::vector<Eigen::Vector3i>>
TsdfVolume::mesh(float min_weight) const {
  return volume_->ExtractTriangleMesh(false, min_weight);
}

}  // namespace slam_bridge
