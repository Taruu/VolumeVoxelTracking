#include "vvt/spheres.hpp"
#include <algorithm>
#include <cmath>
#include <map>
#include <numeric>
#include <stdexcept>
namespace vvt {
namespace {
constexpr int minSupport = 4;
constexpr int fitPasses = 8;
constexpr double supportMargin = .052;
void prepareDiagnostics(SphereDiagnostics &d, size_t fresh, size_t nodes) {
  d = {};
  d.fresh = fresh;
  d.supportIDs.resize(nodes);
  d.weight.resize(nodes);
  d.residual.resize(nodes);
}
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
  if (diagnostics)
    prepareDiagnostics(*diagnostics, fresh, poses.size());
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
    if (diagnostics) {
      diagnostics->reset = initialized ? "gap" : "initial";
      diagnostics->seed = "extent";
    }
    poses = seed(samples, false);
    initialized = true;
    poorSince = INFINITY;
  }
  lastCloud = time;
  const auto mode = reset ? FitMode::Reset : FitMode::Track;
  const double assigned = fit(time, dt, samples, poses, mode, diagnostics);
  if (reset && setup.extentOffset.dot(setup.excludeDirection) > 0 &&
      supported(poses) < poses.size())
    refineSeed(time, dt, samples, diagnostics);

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
    prepareDiagnostics(trial, fresh, n);
    trial.attempted = true;
    trial.reset = "recovery";
    trial.seed = "trimmed";
  }
  // Compare absolute assigned weight, since each fit can retain a different cloud.
  // Require support across links so isolated patches cannot win on weight alone.
  const double alternative =
      fit(time, dt, samples, candidate, FitMode::Reset, diagnostics ? &trial : nullptr);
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

void FloatingSpheres::refineSeed(double time, double dt,
                                 const std::vector<VoxelSnapshot> &samples,
                                 SphereDiagnostics *diagnostics) {
  // Compare across the same observations. A dense patch on one side of a marker
  // gets one vote, regardless of how many samples came from that patch.
  auto score = [&](const std::vector<SpherePose> &candidate) {
    std::vector<double> evidence(candidate.size());
    for (size_t i = 0; i < candidate.size(); ++i) {
      if (candidate[i].support < minSupport)
        continue;
      std::array<double, 8> patches{};
      for (auto &v : samples) {
        if (!usable(v))
          continue;
        Vec d = v.position - candidate[i].position;
        double error = std::abs(cv::norm(d) - setup.nodes[i].radius);
        int patch = (d[0] > 0) + 2 * (d[1] > 0) + 4 * (d[2] > 0);
        patches[patch] = std::max(patches[patch], 1 - error / supportMargin);
      }
      evidence[i] = std::accumulate(patches.begin(), patches.end(), 0.);
    }
    double result = 0;
    size_t k = 0;
    for (auto [a, b] : setup.links) {
      double length = cv::norm(candidate[a].position - candidate[b].position);
      double error = std::abs(length - lengths[k++]);
      result += std::min(evidence[a], evidence[b]) / (1 + error / supportMargin);
    }
    return result;
  };
  double best = score(poses);
  const size_t required = std::max(supported(poses), poses.size() / 2) + 1;
  auto consider = [&](std::vector<SpherePose> candidate, FitMode mode) {
    SphereDiagnostics trial;
    if (diagnostics) {
      prepareDiagnostics(trial, diagnostics->fresh, poses.size());
      trial.reset = diagnostics->reset;
      trial.seed = mode == FitMode::Subset ? "subset" : "group";
    }
    fit(time, dt, samples, candidate, mode, diagnostics ? &trial : nullptr);
    if (supported(candidate) < required)
      return;
    double value = score(candidate);
    if (value > best) {
      best = value;
      poses = std::move(candidate);
      if (diagnostics)
        *diagnostics = std::move(trial);
    }
  };

  // A separate group can distort the extent. Inside a merged group, use
  // the far end of the unselected surface as a second lateral center.
  std::map<uint64_t, std::vector<VoxelSnapshot>> groups;
  for (auto &v : samples)
    if (usable(v))
      groups[v.group].push_back(v);
  Vec axis = setup.excludeDirection;
  double band = setup.extentOffset.dot(axis);
  for (int attempt = 0; attempt < 2 && !groups.empty(); ++attempt) {
    auto largest = std::max_element(groups.begin(), groups.end(), [](auto &a, auto &b) {
      return a.second.size() < b.second.size();
    });
    auto &group = largest->second;
    if (group.size() < 15)
      break;
    auto candidate = seed(group, false);
    if (attempt || groups.size() > 1)
      consider(candidate, FitMode::Reset);
    double top = -INFINITY;
    for (auto &v : group)
      top = std::max(top, v.position.dot(axis));
    Vec sum{};
    int count = 0;
    for (auto &v : group)
      if (v.position.dot(axis) >= top - band) {
        sum += v.position;
        ++count;
      }
    if (count >= minSupport) {
      Vec delta = sum / count - candidate.front().position;
      delta -= axis * delta.dot(axis);
      if (cv::norm(delta) > setup.nodes.front().radius) {
        for (auto &p : candidate)
          p.position += delta;
        consider(std::move(candidate), FitMode::Subset);
      }
    }
    groups.erase(largest);
  }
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
                            std::vector<SpherePose> &poses, FitMode mode,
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
  std::vector<uint64_t> ids;
  if (diagnostics) {
    diagnostics->start = p;
    ids.reserve(samples.size());
  }
  for (auto &v : samples) {
    if (!usable(v))
      continue;
    if (partial && (v.position - p.front()).dot(setup.excludeDirection) >
                       .62 * setup.nodes.front().radius)
      continue;
    cloud.push_back(v.position);
    colors.push_back(v.appearance);
    if (diagnostics)
      ids.push_back(v.id);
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
      // Do not let a neighboring surface pull a local acquisition candidate
      // away from its patch before comparing it with the whole-cloud fit.
      if (mode == FitMode::Subset && dist > radius + supportMargin)
        continue;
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
      if (cv::norm(cloud[j] - p[i]) >= setup.nodes[i].radius + supportMargin)
        continue;
      if (colors[j].valid) {
        if (state.appearance.difference(colors[j]) > .86)
          continue;
        rgb += Vec(colors[j].rgb);
        painted++;
      }
      ++support;
      if (diagnostics)
        diagnostics->supportIDs[i].push_back(ids[j]);
    }
    if (painted >= minSupport)
      state.appearance.observe({cv::Vec3b(rgb * (1. / painted)), true}, .085);
    state.support = support;
    if (support >= minSupport) {
      state.state = std::isfinite(state.last) ? State::Tracking : State::Discovered;
      if (mode == FitMode::Track)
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
