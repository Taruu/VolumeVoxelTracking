#include "vvt/spheres.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>
namespace vvt {
namespace {
Vec limited(Vec v, double limit) {
  double n = cv::norm(v);
  return n > limit ? v * (limit / n) : v;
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
const std::vector<SpherePose> &FloatingSpheres::update(double time,
                                                       const std::vector<VoxelSnapshot> &samples) {
  if (!std::isfinite(time) || time <= previous)
    throw std::invalid_argument("Unordered sphere frames");
  double dt = std::min(.15, time - previous);
  previous = time;
  std::vector<Vec> cloud;
  std::vector<Appearance> colors;
  for (auto &v : samples)
    if (v.age == 0 && v.confidence > 0) {
      cloud.push_back(v.position);
      colors.push_back(v.appearance);
    }
  const size_t n = poses.size();
  std::vector<Vec> p(n), sum(n);
  std::vector<double> weights(n);
  bool reset = !initialized || time - lastCloud > .55;
  if (cloud.size() < 15) {
    for (auto &a : poses) {
      a.support = 0;
      a.state = time - a.last <= .22 ? State::Predicted : State::Lost;
      if (a.state == State::Predicted)
        a.position += a.velocity * dt;
      a.velocity *= .75;
    }
    return poses;
  }
  // Reacquire from the current extent after a long gap. No scene IDs enter the solver.
  if (reset) {
    Vec lo = cloud.front(), hi = lo, refLo = setup.nodes[0].center, refHi = refLo;
    for (auto q : cloud)
      for (int k = 0; k < 3; ++k) {
        lo[k] = std::min(lo[k], q[k]);
        hi[k] = std::max(hi[k], q[k]);
      }
    for (auto &a : setup.nodes)
      for (int k = 0; k < 3; k++) {
        refLo[k] = std::min(refLo[k], a.center[k]);
        refHi[k] = std::max(refHi[k], a.center[k]);
      }
    Vec translation = (lo + hi - refLo - refHi) * .5 - setup.extentOffset;
    for (size_t i = 0; i < n; ++i)
      poses[i] = {setup.nodes[i].center + translation};
    initialized = true;
  }
  lastCloud = time;
  for (size_t i = 0; i < n; i++)
    p[i] = poses[i].position + limited(poses[i].velocity * dt, .19);
  // For a partial selection, avoid fitting the missing half of the subject
  // to the boundary marker. The plane follows its predicted position.
  const bool partial = setup.excludeDirection.dot(setup.excludeDirection) > .5;
  if (partial) {
    size_t kept = 0;
    for (size_t j = 0; j < cloud.size(); j++) {
      if ((cloud[j] - p.front()).dot(setup.excludeDirection) > .62 * setup.nodes.front().radius)
        continue;
      colors[kept] = colors[j];
      cloud[kept++] = cloud[j];
    }
    cloud.resize(kept);
  }
  struct Segment {
    int a, b;
    Vec axis;
    double inverse;
  };
  std::vector<Segment> segments;
  // Alternate robust point-to-surface fitting with constraints on calibrated rest distances.
  for (int pass = 0; pass < 8; pass++) {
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
    if (painted >= 4)
      state.appearance.observe({cv::Vec3b(rgb * (1. / painted)), true}, .085);
    state.support = support;
    if (support >= 4) {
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
  return poses;
}
} // namespace vvt
