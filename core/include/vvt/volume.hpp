#pragma once
#include "tracker.hpp"
#include <deque>
#include <optional>

namespace vvt {
enum class VolumeMode { V1, V2, V3, V4, V5 };
enum class CalibrationState { Disabled, Collecting, Accepted, Rejected };
struct MarkerOptions {
  VolumeMode mode = VolumeMode::V1;
  int standingFrames = 0;
  bool recovery = true;
  // Optional one-time picks from the first fresh cloud. Null means unavailable.
  std::vector<std::optional<uint64_t>> regionVoxels{};
  // Cumulative V5 experiments: memory, local motion, recovery, cameras, calibration, cooperation.
  int stage = 5;
  bool cooperation = true; // Stage six ablation: keep voxel admission, disable links.
};

struct VolumeEvidence {
  Vec idMotion{}, centroidMotion{};
  double bestCost = 1, alternateCost = 1;
  bool ambiguous = false, updated = false;
  bool drift = false;
  int links = 0, provisional = 0, rejected = 0, admitted = 0;
  std::vector<uint64_t> neighbors;
  Vec correction{};
  int cells = 0, groups = 0, hypotheses = 0, views = 0;
  double agreement = 0, original = 0, rawConfidence = 0, extent = 0, elapsed = 0;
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
  struct Cell {
    Feature material;
    Vec velocity{};
    double reliability = .5, last = 0;
    int observations = 1;
  };
  struct Hypothesis {
    Vec position, step;
    double score;
    int observations;
  };
  struct Memory {
    std::vector<Cell> cells;
    Template working, observed;
    std::vector<Hypothesis> hypotheses;
    int consistent = 0;
    double age = 0;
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
    Memory memory;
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
  struct Link {
    double distance = 0, deviation = 0, strength = 0;
  };
  std::vector<Link> links;
  std::vector<double> assistedUntil;
  static bool compatible(const Patch &p, const VoxelSnapshot &v, Vec point);
  static Cloud confirmed(Patch &p, const Cloud &cloud, Vec point);
  void cooperate(const Cloud &cloud, double time, double elapsed);
  std::vector<cv::Mat> previousViews;
  void remember(Patch &p, const Cloud &cloud, Vec point, double time);
  Vec localMotion(Patch &p, const Cloud &cloud, Vec point, double time);
  Vec cameraMotion(Patch &p, Vec from, Vec predicted, const CameraRig &rig, const FrameSet &frames);
  static double calibratedConfidence(const Patch &p, double support);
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
  const std::vector<VirtualTracker> &update(double time, const std::vector<VoxelSnapshot> &snapshot,
                                            const CameraRig *rig = nullptr,
                                            const FrameSet *frames = nullptr);
  CalibrationState status() const { return calibration; }
  const VolumeEvidence &evidence(size_t i) const { return patches.at(i).evidence; }
  bool recovered(size_t i) const { return patches.at(i).recovered; }
};
} // namespace vvt
