#pragma once
#include "vvt/tracker.hpp"
#include <chrono>
#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>
#include <optional>
#include <unordered_map>
namespace vvt {
using Clock = std::chrono::steady_clock;
inline double ms(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}
struct View {
  cv::Mat sum, bg, previous, mask, change;
  std::vector<cv::Rect> regions;
  int count = 0;
};
struct Observation {
  Vec point;
  int color;
  double texture;
  Appearance appearance{};
};
struct Tile {
  int last = -1000000;
  std::vector<Observation> cloud;
};
struct Pair {
  cv::Ptr<cv::StereoBM> bm;
  std::vector<Tile> cache;
};
struct Voxel {
  uint64_t id, group;
  Vec point, velocity;
  double color, confidence, last;
  Appearance appearance{};
};
struct Group {
  Vec center;
  std::vector<Observation> points;
};
struct Track {
  VirtualTracker value;
  double last;
  Vec measured;
  Vec origin;
  std::vector<Observation> reference;
};
struct Cell {
  int x, y, z;
  bool operator==(const Cell &) const = default;
};
struct Hash {
  size_t operator()(const Cell &k) const {
    return unsigned(k.x) * 73856093u ^ unsigned(k.y) * 19349663u ^ unsigned(k.z) * 83492791u;
  }
};
inline Cell cell(Vec p, double s) {
  return {int(floor(p[0] / s)), int(floor(p[1] / s)), int(floor(p[2] / s))};
}
class PairWorker;
struct Pipeline {
  CameraRig rig;
  TrackingConfig cfg;
  std::vector<View> views;
  std::vector<Pair> pairs;
  std::unique_ptr<PairWorker> helper;
  std::vector<Observation> points, secondary;
  std::vector<Voxel> voxels;
  std::vector<Track> tracks;
  uint64_t nextVoxel = 1, nextTrack = 1;
  int index = 0;
  double previousTime = -INFINITY;
  Pipeline(CameraRig, TrackingConfig);
  ~Pipeline();
  void considerParallel(double elapsedMs);
  void filter(const FrameSet &, size_t first, size_t last);
  std::optional<Vec> rays() const;
  void stereo(const FrameSet &, int, std::vector<Observation> &, Diagnostics &);
  std::vector<Group> cluster(const std::vector<Observation> &);
  std::vector<VirtualTracker> associate(std::vector<Group> &, double, Diagnostics &);
  TrackingResult step(const FrameSet &);
};
std::optional<Mat> rigid(const std::vector<Vec> &, const std::vector<Vec> &);
} // namespace vvt
