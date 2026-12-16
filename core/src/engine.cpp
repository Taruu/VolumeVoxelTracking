#include "internal.hpp"
#include <stdexcept>
namespace vvt {
Pipeline::Pipeline(CameraRig r, TrackingConfig c)
    : rig(std::move(r)), cfg(c), views(rig.cameras.size()), pairs(views.size() / 2) {
  if ((views.size() != 2 && views.size() != 4) || rig.width < 1 || rig.height < 1 ||
      rig.background < 1 ||
      !(c.voxel >= .001 && c.voxel <= 1 && c.minDepth > 0 && c.maxDepth > c.minDepth &&
        c.coast >= 0) ||
      c.tile < 1 || c.tile > 4096 || c.block < 5 || c.block % 2 == 0 ||
      c.block > std::min({255, rig.width, rig.height}) || c.samples <= 0 || c.radius > 65536 ||
      c.radius < 0 || c.refresh < 1 || c.threshold < 0 || c.threshold > 255)
    throw std::invalid_argument("Invalid rig or tracking configuration");
  for (size_t j = 0; j < views.size(); j += 2) {
    auto &l = rig.cameras[j], &right = rig.cameras[j + 1];
    if (!(l.f > 0 && l.baseline > 0 && l.f == right.f && l.cx == right.cx && l.cy == right.cy &&
          cv::norm(l.rows * l.rows.t() - Mat::eye()) < 1.e-6 &&
          cv::norm(l.rows - right.rows) < 1.e-6 &&
          cv::norm(right.origin - l.origin - l.rows.t() * Vec(l.baseline, 0, 0)) < 1.e-6))
      throw std::invalid_argument("Expected parallel rectified stereo pair");
  }
}
void Pipeline::filter(const FrameSet &frames) {
  for (size_t j = 0; j < views.size(); ++j) {
    auto &v = views[j];
    auto &im = frames.frames[j].gray;
    v.regions.clear();
    if (im.empty()) {
      v.mask.release();
      v.previous.release();
      continue;
    }
    if (index < rig.background) {
      if (v.sum.empty())
        v.sum = cv::Mat::zeros(im.size(), CV_32F);
      cv::accumulate(im, v.sum);
      ++v.count;
      continue;
    }
    if (v.bg.empty()) {
      if (!v.count)
        throw std::invalid_argument("No background samples for camera");
      v.sum.convertTo(v.bg, CV_8U, 1. / v.count);
      v.sum.release();
    }
    cv::absdiff(im, v.bg, v.mask);
    cv::threshold(v.mask, v.mask, cfg.threshold, 255, cv::THRESH_BINARY);
    cv::morphologyEx(v.mask, v.mask, cv::MORPH_CLOSE, cv::Mat());
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(v.mask, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    for (auto &p : contours)
      if (cv::contourArea(p) >= 12)
        v.regions.push_back(cv::boundingRect(p));
    if (v.previous.empty())
      v.change = cv::Mat(im.size(), CV_8U, cv::Scalar(255));
    else {
      cv::absdiff(im, v.previous, v.change);
      cv::threshold(v.change, v.change, cfg.threshold, 255, cv::THRESH_BINARY);
    }
    im.copyTo(v.previous);
  }
}
std::optional<Vec> Pipeline::rays() const {
  Mat A = Mat::zeros();
  Vec b{};
  int n = 0;
  for (size_t i = 0; i < views.size(); i++) {
    auto &v = views[i];
    if (v.regions.size() != 1)
      continue;
    auto &camera = rig.cameras[i];
    auto m = cv::moments(v.mask, true);
    Vec d = cv::normalize(camera.ray(m.m10 / m.m00, m.m01 / m.m00));
    Mat proj = Mat::eye() - d * d.t();
    A += proj;
    b += proj * camera.origin;
    n++;
  }
  if (n < 2 || std::abs(cv::determinant(A)) < 1.e-6)
    return {};
  return A.inv() * b;
}
TrackingResult Pipeline::step(const FrameSet &frames) {
  if (frames.frames.size() != views.size() || !std::isfinite(frames.time) ||
      frames.time <= previousTime)
    throw std::invalid_argument("Frame order or camera count mismatch");
  for (auto &f : frames.frames)
    if (!std::isfinite(f.exposure) ||
        (!f.bgr.empty() && (f.bgr.type() != CV_8UC3 || f.bgr.size() != f.gray.size())) ||
        (!f.gray.empty() &&
         (f.gray.type() != CV_8UC1 || f.gray.size() != cv::Size(rig.width, rig.height))))
      throw std::invalid_argument("Unexpected frame format");
  TrackingResult result;
  auto &d = result.diagnostics;
  auto start = Clock::now();
  filter(frames);
  d.filterMs = ms(start);
  if (index >= rig.background) {
    std::vector<Observation> points;
    start = Clock::now();
    if (cfg.algorithm != Algorithm::Rays)
      for (size_t j = 0; j < views.size(); j += 2) {
        const auto startCount = points.size();
        stereo(frames, j, points, d);
        d.pairObservations[j / 2] = points.size() - startCount;
      }
    d.stereoMs = ms(start);
    start = Clock::now();
    auto groups = cluster(points);
    if (cfg.algorithm == Algorithm::Rays || cfg.algorithm == Algorithm::Hybrid) {
      if (auto center = rays()) {
        if (groups.empty())
          groups.push_back({*center, {}});
        else if (groups.size() == 1 && cv::norm(*center - groups[0].center) < .18)
          groups[0].center = *center * .75 + groups[0].center * .25;
      }
    }
    d.voxelMs = ms(start);
    start = Clock::now();
    result.trackers = associate(groups, frames.time, d);
    d.associationMs = ms(start);
  }
  previousTime = frames.time;
  ++index;
  return result;
}
struct TrackingEngine::Impl : Pipeline {
  using Pipeline::Pipeline;
};
TrackingEngine::TrackingEngine(CameraRig r, TrackingConfig c)
    : data(std::make_unique<Impl>(std::move(r), c)) {}
TrackingEngine::~TrackingEngine() = default;
std::vector<VoxelSnapshot> TrackingEngine::snapshot() const {
  std::vector<VoxelSnapshot> result;
  for (auto &v : data->voxels)
    result.push_back(
        {v.id, v.group, v.point, v.confidence, data->previousTime - v.last, v.appearance});
  return result;
}
void TrackingEngine::reset() { data = std::make_unique<Impl>(data->rig, data->cfg); }
TrackingResult TrackingEngine::process(const FrameSet &f) { return data->step(f); }
} // namespace vvt
