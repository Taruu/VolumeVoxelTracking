#pragma once
#include "tracker.hpp"
#include <deque>
#include <optional>
#include <unordered_set>

namespace vvt {
enum class VolumeMode { V1, V2, V3, V4, V5, V6, V7, V8, V9 };
enum class PeerPolicy { Independent, Search, Output, Persistent };
enum class MaterialState { Trusted, Uncertain, Predicting, Searching, Confirming };
enum class CalibrationState { Disabled, Collecting, Accepted, Rejected };
struct MarkerOptions {
  VolumeMode mode = VolumeMode::V1;
  int standingFrames = 0;
  bool recovery = true;
  // Optional one-time picks from the first fresh cloud. Null means unavailable.
  std::vector<std::optional<uint64_t>> regionVoxels{};
  // Cumulative V5 experiments: memory, local motion, recovery, cameras,
  // calibration, cooperation.
  int stage = 5;
  bool cooperation = true; // Stage six ablation: keep voxel admission, disable links.
  int experiment = 6;
  PeerPolicy peers = PeerPolicy::Search;
  bool cameraRecovery = true;
  std::optional<bool> supportedCalibration;
};

struct VolumeEvidence {
  Vec idMotion{}, centroidMotion{}, arrivalMotion{}, protectedMotion{}, proposedMotion{};
  int arrivals = 0, agreeing = 0;
  bool protectedValid = false, conflict = false, promoted = false;
  double trustedAge = -1;
  double bestCost = 1, alternateCost = 1;
  bool ambiguous = false, updated = false;
  bool drift = false;
  int links = 0, provisional = 0, rejected = 0, admitted = 0;
  std::vector<uint64_t> neighbors;
  Vec correction{};
  MaterialState materialState = MaterialState::Searching;
  bool rigidSupport = false, returnRejected = false;
  double driftRisk = 0, anchorResidual = 0;
  int referenceRejected = 0;
  double idAgreement = 0, identity = 0, recovery = 0, measurement = 0, uncertainty = 1, trend = 0;
  bool rollback = false, rotationObserved = false;
  int keyframes = 0, candidates = 0;
  std::vector<uint64_t> learned;
  double registrationMs = 0, recoveryMs = 0, cooperationMs = 0;
  int cells = 0, groups = 0, hypotheses = 0, views = 0;
  double agreement = 0, original = 0, rawConfidence = 0, extent = 0, elapsed = 0;
};

// Independent selections are offsets from the initial cloud location in
// world-axis metres.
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
  struct Checkpoint {
    std::vector<Cell> cells;
    Template recent;
    Appearance color;
  };
  struct Hypothesis {
    Vec position, step;
    double score;
    int observations;
  };
  struct Memory {
    std::vector<Cell> cells;
    Template working, observed, earlier;
    // Separate from the rolling provisional trajectory. Never propagated by coasting.
    History trusted{};
    Template trustedView;
    double trustedTime = -INFINITY;
    int reliable = 0;
    std::vector<Template> references;
    Checkpoint backup;
    double suspicion = 0, checkpointTime = -INFINITY;
    int quarantine = 0, streak = 0;
    Vec acceleration{}, proposal{}, priorProposal{};
    int proposals = 0;
    Mat orientation = Mat::eye();
    std::vector<Hypothesis> hypotheses;
    int consistent = 0;
    std::array<double, 9> averages{};
    double peakRisk = 0;
    bool averaging = false;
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
    std::optional<Vec> anchor;
    Vec pending{}, calibrated{}, pendingStep{}, initialBias{};
    double extent = .85;
    VolumeEvidence evidence;
    Memory memory;
    int confirm = 0, stable = 0;
    bool recovered = false, interrupted = false, boundary = false;
    explicit Patch(double r) : radius(r) {}
  };
  struct Fit {
    Vec shift{};
    double score = 0, residual = 0;
    int pairs = 0;
    std::optional<Mat> rotation;
  };
  struct Link {
    double distance = 0, deviation = 0, strength = 0, coherence = 0;
  };
  std::vector<Link> links;
  std::vector<double> assistedUntil;
  static bool compatible(const Patch &p, const VoxelSnapshot &v, Vec point);
  static Cloud confirmed(Patch &p, const Cloud &cloud, Vec point);
  void cooperate(const Cloud &cloud, double time, double elapsed);
  std::vector<cv::Mat> previousViews;
  std::array<std::vector<cv::Mat>, 2> oldLevels, levels;
  std::vector<VirtualTracker> published;
  Cloud spatial;
  Cloud neighborhood(Vec point, double radius) const;
  static Cloud spread(const Cloud &cloud, Vec point, size_t count);
  Cloud verify(Patch &p, const Cloud &cloud, Vec point);
  bool protect(Patch &p, VirtualTracker &m, Vec point, double score, double time);
  void checkpoint(Patch &p, VirtualTracker &m, double time);
  void pyramid(const FrameSet &frames);
  struct Envelope {
    Vec center{}, span{};
    Mat axes = Mat::eye();
    double last = -INFINITY;
    bool valid = false, translationOnly = false;
  };
  Envelope envelope;
  void registerEnvelope(const Cloud &cloud, double time, bool first);
  static double temporalRisk(Patch &p, bool region, double score);
  std::unordered_set<uint64_t> previousIds;
  Vec transport(Patch &p, const VirtualTracker &m, Vec candidate, double time);
  bool ninth() const { return options.mode == VolumeMode::V9; }
  bool eighth() const { return ninth() || options.mode == VolumeMode::V8; }
  bool seventh() const { return eighth() || options.mode == VolumeMode::V7; }
  static double alarm(const Patch &p, bool region, double score);
  bool sixth(int stage = 1) const {
    return (seventh() || options.mode == VolumeMode::V6) && options.experiment >= stage;
  }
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
  static Template capture(const Cloud &cloud, Vec point, size_t capacity = 16);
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
