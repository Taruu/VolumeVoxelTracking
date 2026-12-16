#pragma once
#include "tracker.hpp"
#include <string>
namespace vvt {
struct SphereSeed {
  std::string name;
  Vec center;
  double radius;
};
struct SphereSetup {
  std::vector<SphereSeed> nodes;
  std::vector<std::pair<int, int>> links, braces;
  Vec excludeDirection{}; // Optional unit normal, relative to the first marker.
  Vec extentOffset{};     // Calibration center of full subject relative to selected markers.
};
struct SpherePose {
  Vec position, velocity{};
  double last = -INFINITY;
  int support = 0;
  State state = State::Lost;
  Appearance appearance{};
};
struct SphereDiagnostics {
  size_t fresh = 0, kept = 0;
  const char *reset = "none";
  bool attempted = false;
  std::vector<double> weight, residual; // Last assignment, mean absolute surface error in metres.
};
// Shape-agnostic marker graph. All placements and connectivity are supplied at calibration.
class FloatingSpheres {
  SphereSetup setup;
  std::vector<SpherePose> poses;
  std::vector<double> lengths;
  double previous = -INFINITY;
  double lastCloud = -INFINITY;
  double poorSince = INFINITY, lastAttempt = -INFINITY;
  bool initialized = false;

  std::vector<SpherePose> seed(const std::vector<VoxelSnapshot> &samples, bool recovery) const;
  double fit(double time, double dt, const std::vector<VoxelSnapshot> &samples,
             std::vector<SpherePose> &poses, bool reset, SphereDiagnostics *diagnostics) const;

public:
  explicit FloatingSpheres(SphereSetup calibration);
  const std::vector<SpherePose> &update(double time,
                                        const std::vector<VoxelSnapshot> &observations,
                                        SphereDiagnostics *diagnostics = nullptr);
};
} // namespace vvt
