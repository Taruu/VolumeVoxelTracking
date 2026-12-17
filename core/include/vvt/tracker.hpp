#pragma once
#include <array>
#include <cstdint>
#include <memory>
#include <opencv2/core.hpp>
#include <vector>
namespace vvt {
using Vec = cv::Vec3d;
using Mat = cv::Matx33d;
struct Camera {
  Vec origin;
  Mat rows; // world to camera, rows right/down/forward
  double f, cx, cy, baseline;
  Vec ray(double x, double y) const { return rows.t() * Vec((x - cx) / f, (y - cy) / f, 1); }
  Vec project(Vec p) const {
    Vec q = rows * (p - origin);
    return {cx + f * q[0] / q[2], cy + f * q[1] / q[2], q[2]};
  }
  Vec reconstruct(double x, double y, double disparity) const {
    return origin + ray(x, y) * (f * baseline / disparity);
  }
};
struct CameraRig {
  int width, height, background;
  std::vector<Camera> cameras;
};
struct Frame {
  cv::Mat gray;
  double exposure;
  cv::Mat bgr{}; // Optional aligned CV_8UC3, borrowed like gray.
}; // borrowed CV_8UC1, empty for missing cameras
struct FrameSet {
  double time;
  std::vector<Frame> frames;
};
enum class Algorithm { Rays, Full, Crop, Cached, Sparse, Persistent, Hybrid };
struct Selection {
  Vec center;
  double radius;
};
struct TrackingConfig {
  Algorithm algorithm = Algorithm::Persistent;
  double voxel = .03, minDepth = .75, maxDepth = 5, coast = .3;
  int tile = 16, samples = 100, radius = 16, block = 9, threshold = 16, refresh = 8;
  bool icp = false;
  std::vector<Selection> selections;
  int workers = 0; // 0 auto, 1 serial, 2 split stereo pairs. Includes caller.
  bool localAssociation = false;
};
enum class State { Discovered, Tracking, Predicted, Lost };
// Camera-derived, low precision RGB. Invalid means no chroma was supplied.
struct Appearance {
  cv::Vec3b rgb{};
  bool valid = false;
  double difference(const Appearance &other) const {
    if (!valid || !other.valid)
      return 0;
    int r = int(rgb[0]) - other.rgb[0], g = int(rgb[1]) - other.rgb[1],
        b = int(rgb[2]) - other.rgb[2];
    // Subtract common intensity changes before comparing clothing colors.
    return std::min(1., ((r - g) * (r - g) + (b - g) * (b - g) + (b - r) * (b - r)) / 32000.);
  }
  void observe(Appearance next, double rate) {
    if (!next.valid)
      return;
    if (!valid) {
      *this = next;
      return;
    }
    for (int k = 0; k < 3; k++)
      rgb[k] = cv::saturate_cast<uchar>((1 - rate) * rgb[k] + rate * next.rgb[k]);
  }
};
struct VirtualTracker {
  uint64_t id = 0;
  State state = State::Discovered;
  Vec position{}, velocity{}, angularVelocity{};
  Mat rotation = Mat::eye(); // relative to acquisition
  double confidence = 0;
  bool rotationValid = false;
  std::vector<uint64_t> voxelIDs;
  Appearance appearance{};
};
struct Diagnostics {
  bool discovery = true;
  std::array<uint64_t, 2> pairObservations{}; // Valid input points, including reused tiles
  double filterMs = 0, stereoMs = 0, voxelMs = 0, associationMs = 0;
  int samples = 0, activeVoxels = 0, correspondences = 0, foregroundTiles = 0, cacheHits = 0,
      tiles = 0, skipped = 0;
  uint64_t matchPixels = 0, candidates = 0;
  int pairWorkers = 1;
  int mutual = 0, contested = 0, appearanceRejected = 0, outsideGate = 0;
};
struct TrackingResult {
  std::vector<VirtualTracker> trackers;
  Diagnostics diagnostics;
};
struct VoxelSnapshot {
  uint64_t id, group;
  Vec position;
  double confidence, age;
  Appearance appearance{};
};
class TrackingEngine {
  struct Impl;
  std::unique_ptr<Impl> data;

public:
  TrackingEngine(CameraRig, TrackingConfig = {});
  ~TrackingEngine();
  void reset();
  std::vector<VoxelSnapshot> snapshot() const;
  TrackingResult process(const FrameSet &);
};
} // namespace vvt
