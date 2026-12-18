#include "vvt/volume.hpp"
#include <algorithm>
#include <cmath>
#include <opencv2/calib3d.hpp>

namespace vvt {
// Coefficients from sandbox.volume_temporal. Keep a decaying peak as well
// as short-term averages so a good single match cannot hide a slow slip.
double VolumeMarkers::temporalRisk(Patch &p, bool region, double score) {
  constexpr std::array<double, 14> patch = {-0.948660, -1.214378, 4.251802, -0.274568, 0.276356,
                                            1.506319,  -1.731492, 0.095982, -0.158498, 0.550277,
                                            -0.386651, -2.220640, 0.327026, 1.612968};
  constexpr std::array<double, 14> named = {2.516005,  -1.067695, 5.065471,  -1.888243, -0.107859,
                                            0.725087,  -1.879725, -3.392533, -0.348735, -0.126174,
                                            -0.763140, -2.733155, -0.147912, 1.381694};
  const auto &ev = p.evidence;
  auto &mem = p.memory;
  const auto &w = region ? named : patch;
  const double n = double(p.samples.size());
  double risk = alarm(p, region, score);
  std::array<double, 9> current = {
      risk,          ev.original,           score * std::min(1., n / 12.),
      ev.trend,      std::min(1., n / 48.), std::min(1., cv::norm(ev.centroidMotion) / .12),
      ev.views / 4., ev.agreement,          std::min(1., ev.uncertainty * 10)};
  mem.peakRisk = std::max(risk, .97 * mem.peakRisk);
  double z = w[0] + w[1] * risk + w[2] * mem.peakRisk + w[3] * (p.extent < .4) +
             w[4] * std::min(2., ev.elapsed);
  for (size_t j = 0; j < current.size(); ++j) {
    auto &avg = mem.averages[j];
    avg = mem.averaging ? .87 * avg + .13 * current[j] : current[j];
    z += avg * w[j + 5];
  }
  mem.averaging = true;
  return 1. / (1. + std::exp(-z));
}

// A small cloud with several independent planar faces can supply an
// absolute material frame. Fit it once per frame, then each patch must
// independently observe fresh compatible material at its projected anchor.
void VolumeMarkers::registerEnvelope(const Cloud &cloud, double time, bool first) {
  auto &frame = envelope;
  frame.valid = false;
  if (cloud.size() < 96 || (!first && time - frame.last > 2.5))
    return;
  // Reject split scenes. A few isolated returns should not cancel a fit.
  auto group = cloud[cloud.size() / 2]->group;
  size_t outside = std::count_if(cloud.begin(), cloud.end(),
                                 [group](auto v) { return v->group != group; });
  if (outside * 25 > cloud.size())
    return;
  auto axes = frame.axes;
  Vec center{}, span{};
  std::vector<Vec> local;
  local.reserve(700);
  std::vector<double> samples;
  samples.reserve(700);
  // Trim stereo outliers on each axis. A single connected compact volume
  // is required. Larger or changing scenes keep the independent estimator.
  for (int pass = 0; pass <= 3; ++pass) {
    local.clear();
    auto inverse = axes.t();
    size_t stride = (cloud.size() + 699) / 700;
    for (size_t k = 0; k < cloud.size(); k += stride)
      local.push_back(inverse * cloud[k]->position);
    for (int j = 0; j < 3; ++j) {
      samples.clear();
      for (auto x : local)
        samples.push_back(x[j]);
      size_t trim = samples.size() / 50;
      auto lo = samples.begin() + trim, hi = samples.end() - 1 - trim;
      std::nth_element(samples.begin(), lo, samples.end());
      std::nth_element(lo + 1, hi, samples.end());
      center[j] = .5 * (*lo + *hi);
      span[j] = *hi - *lo;
      if (span[j] > .69 || span[j] < .11)
        return;
    }
    if (ninth() && first && !pass) {
      // A sphere fills an ellipsoid inside the box. Require some corner
      // material outside that ellipsoid before fitting rotating face normals.
      size_t corners = 0;
      for (auto x : local) {
        auto u = (x - center).div(span) * 2.;
        corners += u.dot(u) > 1.24 * 1.24;
      }
      frame.translationOnly = corners < local.size() / 6;
    }
    if (frame.translationOnly)
      break;
    // Fit each face's intercept separately. The shared angular increment
    // is the least-squares slope of its normal residual vs tangential offset.
    struct Face {
      Vec mean{};
      double depth = 0;
      int count = 0;
    };
    std::array<Face, 6> faces{};
    Mat normal = Mat::eye() * .01;
    Vec rhs{};
    int supported = 0;
    for (auto x : local) {
      x -= center;
      int j = 0;
      for (int k = 1; k < 3; ++k)
        if (std::abs(x[k]) - .5 * span[k] > std::abs(x[j]) - .5 * span[j])
          j = k;
      double residual = std::abs(x[j]) - .5 * span[j];
      if (residual < -.046 || residual > .025)
        continue;
      Vec axis{};
      axis[j] = 1;
      Vec row = x.cross(axis);
      auto &f = faces[2 * j + (x[j] > 0)];
      Vec delta = row - f.mean;
      double dz = x[j] - f.depth;
      f.mean += delta / double(++f.count);
      f.depth += dz / f.count;
      normal += Mat(delta * (row - f.mean).t());
      rhs += delta * (x[j] - f.depth);
      ++supported;
    }
    int directions = 0;
    for (int j = 0; j < 3; ++j)
      directions += faces[2 * j].count + faces[2 * j + 1].count > int(local.size() / 10);
    if (directions < 2 || supported < int(.73 * local.size()))
      return;
    if (pass == 3)
      break;
    Vec omega = normal.inv(cv::DECOMP_CHOLESKY) * rhs;
    Mat delta;
    cv::Rodrigues(omega * std::min(1., .075 / std::max(1.e-6, cv::norm(omega))), delta);
    axes = axes * delta;
  }
  center = axes * center;
  if (!first) {
    if (cv::norm(center - frame.center) > .08 + 5 * (time - frame.last) ||
        cv::norm(span - frame.span) > .085 || cv::trace(axes.t() * frame.axes) < 2.97)
      return;
  } else
    frame.span = span;
  frame.axes = axes;
  frame.center = center;
  frame.last = time;
  frame.valid = true;
}
} // namespace vvt
