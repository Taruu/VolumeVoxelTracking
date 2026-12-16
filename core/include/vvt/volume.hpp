#pragma once
#include "tracker.hpp"

namespace vvt {
// Track independent regions of a fresh voxel snapshot. No links or pose constraints.
// Selections are offsets from the initial cloud location in world-axis metres.
class VolumeMarkers {
  struct Patch {
    double radius;
    double last = -INFINITY;
    Vec bias{}, context{};
    std::vector<std::pair<uint64_t, Vec>> samples;
  };
  std::vector<Selection> selections;
  std::vector<Patch> patches;
  std::vector<VirtualTracker> markers;
  size_t automatic, placed = 0;
  bool initialized = false;
  double previous = -INFINITY;
  using Cloud = std::vector<const VoxelSnapshot *>;
  void initialize(const Cloud &cloud);

public:
  // Returned markers are in automatic selection order followed by the supplied regions.
  explicit VolumeMarkers(size_t count, std::vector<Selection> regions = {});
  const std::vector<VirtualTracker> &update(double time,
                                            const std::vector<VoxelSnapshot> &snapshot);
};
} // namespace vvt
