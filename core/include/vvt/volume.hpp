#pragma once
#include "tracker.hpp"
#include <deque>
#include <optional>

namespace vvt {
enum class VolumeMode { V1, V2, V3, V4 };
enum class CalibrationState { Disabled, Collecting, Accepted, Rejected };
struct MarkerOptions {
  VolumeMode mode = VolumeMode::V1;
  int standingFrames = 0;
  bool recovery = true;
  // Optional one-time picks from the first fresh cloud. Null means unavailable.
  std::vector<std::optional<uint64_t>> regionVoxels{};
};

struct VolumeEvidence {
  Vec idMotion{}, centroidMotion{};
  double bestCost = 1, alternateCost = 1;
  bool ambiguous = false, updated = false;
};

// Independent selections are offsets from the initial cloud location in world-axis metres.
class VolumeMarkers {
  using Cloud = std::vector<const VoxelSnapshot *>;
  struct Feature {
    uint64_t id;
    Vec offset, normal;
    Appearance color;
  };
  using Template = std::vector<Feature>;
  struct History {
    Vec position, velocity;
    double confidence;
  };
  struct Patch {
    double radius;
    double last = -INFINITY;
    Vec bias{}, context{};
    std::vector<std::pair<uint64_t, Vec>> samples;
    Template original, recent;
    Appearance seed;
    std::deque<History> history;
    Vec pending{}, calibrated{}, pendingStep{}, initialBias{};
    double extent = .85;
    VolumeEvidence evidence;
    int confirm = 0, stable = 0;
    bool recovered = false, interrupted = false;
    explicit Patch(double r) : radius(r) {}
  };
  struct Fit {
    Vec shift{};
    double score = 0, residual = 0;
    int pairs = 0;
    std::optional<Mat> rotation;
  };
  MarkerOptions options;
  std::vector<Selection> selections;
  std::vector<Patch> patches;
  std::vector<VirtualTracker> markers;
  size_t automatic, placed = 0;
  bool initialized = false;
  double previous = -INFINITY;
  int collected = 0;
  CalibrationState calibration;
  void initialize(const Cloud &cloud);
  bool calibrate(const Cloud &cloud);
  static Template capture(const Cloud &cloud, Vec point);
  static Fit fit(const Template &model, const Cloud &cloud, Vec point, double gate, bool rotate);
  double refine(size_t i, const Cloud &cloud, Vec &point, double dt, double gap);

public:
  explicit VolumeMarkers(size_t count, std::vector<Selection> regions = {},
                         MarkerOptions options = {});
  const std::vector<VirtualTracker> &update(double time,
                                            const std::vector<VoxelSnapshot> &snapshot);
  CalibrationState status() const { return calibration; }
  const VolumeEvidence &evidence(size_t i) const { return patches.at(i).evidence; }
  bool recovered(size_t i) const { return patches.at(i).recovered; }
};
} // namespace vvt
