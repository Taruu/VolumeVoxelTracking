#include "vvt/spheres.hpp"
#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>
namespace vvt {
namespace {
constexpr int minSupport = 4;
constexpr int fitPasses = 8;
Vec limited(Vec v, double limit) {
  double n = cv::norm(v);
  return n > limit ? v * (limit / n) : v;
}
bool usable(const VoxelSnapshot &v) { return v.age == 0 && v.confidence > 0; }
size_t supported(const std::vector<SpherePose> &poses) {
  return std::count_if(poses.begin(), poses.end(), [](auto &p) { return p.support >= minSupport; });
}
} // namespace
FloatingSpheres::FloatingSpheres(SphereSetup calibration) : setup(std::move(calibration)) {
  if (!std::isfinite(cv::norm(setup.excludeDirection)) ||
      !std::isfinite(cv::norm(setup.extentOffset)))
    throw std::invalid_argument("Invalid calibration extent");
  if (cv::norm(setup.excludeDirection) > 0)
    setup.excludeDirection /= cv::norm(setup.excludeDirection);
  if (setup.links.empty())
    throw std::invalid_argument("Calibration requires links");
  for (auto &seed : setup.nodes) {
    if (!(seed.radius > 0) || !std::isfinite(cv::norm(seed.center)))
      throw std::invalid_argument("Bad seed");
    poses.push_back({seed.center});
  }
  for (const auto *list : {&setup.links, &setup.braces})
    for (auto [i, j] : *list) {
      if (i < 0 || j < 0 || size_t(i) >= poses.size() || size_t(j) >= poses.size() || i == j)
        throw std::invalid_argument("Invalid sphere index");
      double len = cv::norm(poses[i].position - poses[j].position);
      if (!(len > 0))
        throw std::invalid_argument("Coincident calibration nodes");
      lengths.push_back(len);
    }
}
const std::vector<SpherePose> &FloatingSpheres::update(
    double time, const std::vector<VoxelSnapshot> &samples, SphereDiagnostics *diagnostics) {
  if (!std::isfinite(time) || time <= previous)
    throw std::invalid_argument("Unordered sphere frames");
  double dt = std::min(.15, time - previous);
  previous = time;
  const size_t fresh = std::count_if(samples.begin(), samples.end(), usable);
  if (diagnostics) {
    *diagnostics = {};
    diagnostics->fresh = fresh;
    diagnostics->weight.resize(poses.size());
    diagnostics->residual.resize(poses.size());
  }
  if (fresh < 15) {
    poorSince = INFINITY;
    for (auto &a : poses) {
      a.support = 0;
      a.state = time - a.last <= .22 ? State::Predicted : State::Lost;
      if (a.state == State::Predicted)
        a.position += a.velocity * dt;
      a.velocity *= .75;
    }
    return poses;
  }
  const bool reset = !initialized || time - lastCloud > .55;
  if (reset) {
    if (diagnostics)
      diagnostics->reset = initialized ? "gap" : "initial";
    poses = seed(samples, false);
    initialized = true;
    poorSince = INFINITY;
  }
  lastCloud = time;
  const double assigned = fit(time, dt, samples, poses, reset, diagnostics);

  // A fresh cloud can keep arriving while the predicted plane rejects the subject.
  // Leave local dropouts to the normal predictor. Retry only after sustained loss.
  const size_t n = poses.size();
  if (supported(poses) * 2 >= n) {
    poorSince = INFINITY;
    return poses;
  }
  poorSince = std::min(poorSince, time);
  if (time - poorSince < .10 || time - lastAttempt < .25)
    return poses;

  lastAttempt = time;
  auto candidate = seed(samples, true);
  // Keep the learned color gate even when discarding stale velocities and positions.
  for (size_t i = 0; i < n; ++i)
    candidate[i].appearance = poses[i].appearance;
  SphereDiagnostics trial;
  if (diagnostics) {
    diagnostics->attempted = true;
    trial.attempted = true;
    trial.fresh = fresh;
    trial.reset = "recovery";
    trial.weight.resize(n);
    trial.residual.resize(n);
  }
  // Compare absolute assigned weight, since each fit can retain a different cloud.
  // Require support across links so isolated patches cannot win on weight alone.
  const double alternative = fit(time, dt, samples, candidate, true, diagnostics ? &trial : nullptr);
  size_t links = 0;
  for (auto [a, b] : setup.links)
    if (candidate[a].support >= minSupport && candidate[b].support >= minSupport)
      ++links;
  if (supported(candidate) * 2 > n && links * 2 >= setup.links.size() && alternative > assigned) {
    poses = std::move(candidate);
    poorSince = INFINITY;
    if (diagnostics)
      *diagnostics = std::move(trial);
  }
  return poses;
}

std::vector<SpherePose> FloatingSpheres::seed(const std::vector<VoxelSnapshot> &samples,
                                              bool recovery) const {
  Vec lo, hi, refLo = setup.nodes.front().center, refHi = refLo;
  std::vector<double> axis;
  for (int k = 0; k < 3; ++k) {
    axis.clear();
    for (auto &v : samples)
      if (usable(v))
        axis.push_back(v.position[k]);
    // Trim isolated clutter on recovery only. Keep the original acquisition extent.
    if (recovery) {
      const auto trim = axis.size() / 10;
      auto lower = axis.begin() + trim, upper = axis.end() - trim - 1;
      std::nth_element(axis.begin(), lower, axis.end());
      std::nth_element(lower + 1, upper, axis.end());
      lo[k] = *lower;
      hi[k] = *upper;
    } else {
      auto [lower, upper] = std::minmax_element(axis.begin(), axis.end());
      lo[k] = *lower;
      hi[k] = *upper;
    }
    for (auto &node : setup.nodes) {
      refLo[k] = std::min(refLo[k], node.center[k]);
      refHi[k] = std::max(refHi[k], node.center[k]);
    }
  }
  Vec translation = (lo + hi - refLo - refHi) * .5 - setup.extentOffset;
  std::vector<SpherePose> result;
  for (auto &node : setup.nodes)
    result.push_back({node.center + translation});
  return result;
}

double FloatingSpheres::fit(double time, double dt, const std::vector<VoxelSnapshot> &samples,
                            std::vector<SpherePose> &poses, bool reset,
                            SphereDiagnostics *diagnostics) const {
  const size_t n = poses.size();
  std::vector<Vec> p(n), sum(n);
  std::vector<double> weights(n);
  for (size_t i = 0; i < n; i++)
    p[i] = poses[i].position + limited(poses[i].velocity * dt, .19);
  // For a partial selection, avoid fitting the missing half of the subject
  // to the boundary marker. The plane follows its predicted position.
  const bool partial = setup.excludeDirection.dot(setup.excludeDirection) > .5;
  std::vector<Vec> cloud;
  std::vector<Appearance> colors;
  for (auto &v : samples) {
    if (!usable(v))
      continue;
    if (partial && (v.position - p.front()).dot(setup.excludeDirection) >
                       .62 * setup.nodes.front().radius)
      continue;
    cloud.push_back(v.position);
    colors.push_back(v.appearance);
  }
  if (diagnostics)
    diagnostics->kept = cloud.size();
  struct Segment {
    int a, b;
    Vec axis;
    double inverse;
  };
  std::vector<Segment> segments;
  // Alternate robust point-to-surface fitting with constraints on calibrated rest distances.
  for (int pass = 0; pass < fitPasses; pass++) {
    std::fill(sum.begin(), sum.end(), Vec{});
    std::fill(weights.begin(), weights.end(), 0.);
    segments.clear();
    for (auto [i, j] : setup.links) {
      Vec d = p[j] - p[i];
      segments.push_back({i, j, d, 1. / std::max(1.e-8, d.dot(d))});
    }
    for (size_t idx = 0; idx < cloud.size(); idx++) {
      Vec obs = cloud[idx];
      double best = partial ? .21 * .21 : .44 * .44, u = 0;
      Vec diff{};
      int a = -1, b = -1;
      for (auto &s : segments) {
        Vec rel = obs - p[s.a];
        double t = std::clamp(rel.dot(s.axis) * s.inverse, 0., 1.);
        Vec offset = rel - s.axis * t;
        double cost = offset.dot(offset);
        if (cost >= best)
          continue;
        // A bounded soft term lets geometry dominate when a sleeve changes color.
        if (colors[idx].valid) {
          const auto &left = poses[s.a].appearance, &right = poses[s.b].appearance;
          cost +=
              .0064 * ((1 - t) * left.difference(colors[idx]) + t * right.difference(colors[idx]));
        }
        if (cost < best) {
          best = cost;
          diff = offset;
          a = s.a;
          b = s.b;
          u = t;
        }
      }
      if (a < 0)
        continue;
      double radius = setup.nodes[a].radius * (1 - u) + setup.nodes[b].radius * u;
      double dist = cv::norm(diff);
      double w = std::min(1., .12 / std::max(.001, dist - radius));
      // Retain a modest centroid attraction on incomplete visible surfaces.
      Vec change = diff * std::clamp(1. - .77 * radius / std::max(dist, .01), -.34, .89);
      sum[a] += change * (w * (1 - u));
      sum[b] += change * (w * u);
      weights[a] += w * (1 - u);
      weights[b] += w * u;
      if (diagnostics && pass == fitPasses - 1) {
        double error = std::abs(dist - radius);
        diagnostics->residual[a] += error * w * (1 - u);
        diagnostics->residual[b] += error * w * u;
      }
    }
    for (size_t i = 0; i < n; ++i)
      p[i] += limited(sum[i] * (.97 / (weights[i] + 2)), .084);
    for (int loop = 0; loop < 3; loop++) {
      size_t k = 0;
      for (const auto *list : {&setup.links, &setup.braces})
        for (auto [i, j] : *list) {
          Vec d = p[i] - p[j];
          double length = cv::norm(d);
          Vec correction = d * (.42 * (1 - lengths[k++] / std::max(.0001, length)));
          p[i] -= correction;
          p[j] += correction;
        }
    }
  }
  for (size_t i = 0; i < n; i++) {
    if (diagnostics && weights[i] > 0) {
      diagnostics->weight[i] = weights[i];
      diagnostics->residual[i] /= weights[i];
    }
    auto &state = poses[i];
    int support = 0;
    Vec rgb{};
    int painted = 0;
    for (size_t j = 0; j < cloud.size(); j++) {
      if (cv::norm(cloud[j] - p[i]) >= setup.nodes[i].radius + .052)
        continue;
      if (colors[j].valid) {
        if (state.appearance.difference(colors[j]) > .86)
          continue;
        rgb += Vec(colors[j].rgb);
        painted++;
      }
      ++support;
    }
    if (painted >= minSupport)
      state.appearance.observe({cv::Vec3b(rgb * (1. / painted)), true}, .085);
    state.support = support;
    if (support >= minSupport) {
      state.state = std::isfinite(state.last) ? State::Tracking : State::Discovered;
      if (!reset)
        state.velocity = .42 * state.velocity + .58 * limited((p[i] - state.position) / dt, 3.8);
      state.last = time;
    } else {
      state.state = time - state.last <= .22 ? State::Predicted : State::Lost;
      state.velocity *= .65;
    }
    state.position = p[i];
  }
  return std::accumulate(weights.begin(), weights.end(), 0.);
}
} // namespace vvt
