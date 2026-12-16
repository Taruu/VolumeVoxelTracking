#include "vvt/volume.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <unordered_map>

namespace vvt {
namespace {
constexpr int minPoints = 4;
constexpr double patchRadius = .09;
constexpr double contextRadius = .85;
Vec cap(Vec v, double limit) { return v * (limit / std::max(limit, cv::norm(v))); }
Vec median(std::vector<Vec> &points) {
  Vec result;
  auto mid = points.begin() + points.size() / 2;
  for (int k = 0; k < 3; ++k) {
    std::nth_element(points.begin(), mid, points.end(),
                     [k](const Vec &a, const Vec &b) { return a[k] < b[k]; });
    result[k] = (*mid)[k];
  }
  return result;
}
} // namespace

VolumeMarkers::VolumeMarkers(size_t count, std::vector<Selection> regions)
    : selections(std::move(regions)), automatic(count) {
  if (count > 64 || selections.size() > 64 || count + selections.size() == 0)
    throw std::invalid_argument("Invalid volume marker count");
  for (const auto &s : selections)
    if (!std::isfinite(cv::norm(s.center)) || !std::isfinite(s.radius) || s.radius <= 0)
      throw std::invalid_argument("Invalid volume selection");
  markers.resize(count + selections.size());
  for (size_t i = 0; i < markers.size(); ++i) {
    markers[i].id = i + 1;
    markers[i].state = State::Lost;
    patches.push_back(
        {i < count ? patchRadius : selections[i - count].radius, -INFINITY, {}, {}, {}});
  }
}

void VolumeMarkers::initialize(const Cloud &cloud) {
  Vec center{};
  double lo = INFINITY, hi = -INFINITY;
  for (auto v : cloud) {
    center += v->position;
    lo = std::min(lo, v->position[1]);
    hi = std::max(hi, v->position[1]);
  }
  center /= double(cloud.size());
  // Start centrally, then spread over the volume. Reject isolated stereo points.
  std::vector<double> separation(cloud.size(), INFINITY);
  for (size_t i = 0; i < automatic; ++i) {
    std::vector<size_t> order;
    for (size_t j = 0; j < cloud.size(); ++j) {
      if (i) {
        Vec d = cloud[j]->position - markers[i - 1].position;
        separation[j] = std::min(separation[j], d.dot(d));
      }
      if (separation[j] >= patchRadius * patchRadius)
        order.push_back(j);
    }
    auto merit = [&](size_t j) {
      return i ? separation[j] : -cv::norm(cloud[j]->position - center);
    };
    auto end = order.begin() + std::min<size_t>(order.size(), 32);
    std::partial_sort(order.begin(), end, order.end(),
                      [&](size_t a, size_t b) { return merit(a) > merit(b); });
    bool found = false;
    for (auto it = order.begin(); it != end; ++it) {
      auto v = cloud[*it];
      int nearby = 0;
      for (auto p : cloud)
        if (cv::norm(v->position - p->position) <= .7 * patchRadius &&
            v->appearance.difference(p->appearance) <= .35 && ++nearby >= minPoints)
          break;
      if (nearby < minPoints)
        continue;
      markers[i].position = v->position;
      markers[i].appearance = v->appearance;
      ++placed;
      found = true;
      break;
    }
    if (!found)
      break;
  }
  // Locate the standing calibration once using the upper band, away from low clutter.
  Vec upper{};
  int count = 0;
  for (auto v : cloud)
    if (v->position[1] >= hi - .42) {
      upper += v->position;
      ++count;
    }
  Vec origin = upper / double(count);
  origin[1] = (lo + hi) / 2;
  for (size_t j = 0; j < selections.size(); ++j)
    markers[automatic + j].position = origin + selections[j].center;
}

const std::vector<VirtualTracker> &
VolumeMarkers::update(double time, const std::vector<VoxelSnapshot> &snapshot) {
  if (!std::isfinite(time) || time <= previous)
    throw std::invalid_argument("Unordered volume marker frames");
  double dt = std::min(.15, time - previous);
  previous = time;
  Cloud cloud;
  std::unordered_map<uint64_t, const VoxelSnapshot *> byID;
  for (const auto &v : snapshot)
    if (v.age == 0 && v.confidence > 0) {
      cloud.push_back(&v);
      byID.emplace(v.id, &v);
    }
  bool first = !initialized;
  if (first) {
    if (cloud.size() < minPoints)
      return markers;
    initialize(cloud);
    initialized = true;
  }
  std::vector<Vec> shifts;
  for (size_t i = 0; i < markers.size(); ++i) {
    auto &m = markers[i];
    auto &patch = patches[i];
    if (i >= placed && i < automatic)
      continue;
    m.voxelIDs.clear();
    shifts.clear();
    for (auto &[id, p] : patch.samples) {
      auto it = byID.find(id);
      if (it != byID.end() && m.appearance.difference(it->second->appearance) < .35)
        shifts.push_back(it->second->position - p);
    }
    patch.samples.clear();
    Vec step = cap(m.velocity * dt, .20);
    if (shifts.size() >= minPoints) {
      Vec shift = median(shifts);
      int agree = std::count_if(shifts.begin(), shifts.end(),
                                [&](const Vec &v) { return cv::norm(v - shift) <= .045; });
      if (agree >= minPoints && 2 * agree > int(shifts.size()))
        step = .28 * step + .72 * cap(shift, .20);
    }
    Vec point = m.position + step;
    const bool region = i >= automatic;
    // Compare the local centroid with its previous offset from the marker.
    // Pulling towards the centroid itself would slide even a stationary patch
    // along a nonuniform surface. Learn the offset again after each update.
    auto centroid = [&](double gate, bool fit = false) {
      const bool wide = gate == contextRadius && !fit;
      Vec sum{};
      double total = 0;
      int count = 0;
      for (auto v : cloud) {
        Vec d = v->position - point;
        double d2 = d.dot(d);
        if (d2 >= gate * gate)
          continue;
        double color = m.appearance.difference(v->appearance);
        if (color > (wide ? .18 : .48))
          continue;
        double window = 1 - d2 / (gate * gate);
        double weight = (wide ? std::min(1., 2 * window) : window) / (1 + 8 * color);
        if (fit)
          d *= std::clamp(1. - patch.radius / std::max(.01, std::sqrt(d2)), -.5, .8);
        sum += weight * d;
        total += weight;
        ++count;
      }
      return count >= minPoints && total >= 1 ? Vec(sum / total)
                                              : (wide ? patch.context : patch.bias);
    };
    double gate = patch.radius + (region ? .065 : .025);
    if (!std::isfinite(patch.last)) {
      if (region)
        for (int pass = 3; pass >= 0; --pass)
          point += centroid(gate + .04 * pass, true);
    } else {
      // A wider matching color field captures tangential motion on flat
      // surfaces where nearest-neighbor ID shifts underestimate translation.
      point += cap(centroid(contextRadius) - patch.context, .12) * .85;
      point += cap(centroid(gate) - patch.bias, .06) * .85;
    }
    Vec rgb{};
    int painted = 0;
    for (auto v : cloud) {
      if (cv::norm(point - v->position) > patch.radius + (region ? .04 : 0.) ||
          m.appearance.difference(v->appearance) > .48)
        continue;
      patch.samples.emplace_back(v->id, v->position);
      if (v->appearance.valid) {
        rgb += Vec(v->appearance.rgb);
        ++painted;
      }
    }
    if (patch.samples.size() >= minPoints) {
      for (auto &[id, p] : patch.samples)
        m.voxelIDs.push_back(id);
      if (painted >= minPoints)
        m.appearance.observe({cv::Vec3b(rgb / double(painted)), true}, .04);
      patch.bias = centroid(gate);
      patch.context = centroid(contextRadius);
      m.state = std::isfinite(patch.last) ? State::Tracking : State::Discovered;
      if (m.state == State::Tracking)
        m.velocity = .4 * m.velocity + .6 * cap((point - m.position) / dt, 6.);
      m.position = point;
      m.confidence = std::min(1., patch.samples.size() / 12.);
      patch.last = time;
    } else {
      patch.samples.clear();
      m.state = time - patch.last <= .20 ? State::Predicted : State::Lost;
      if (m.state == State::Predicted)
        m.position += step;
      m.velocity *= .65;
      m.confidence = 0;
    }
  }
  return markers;
}
} // namespace vvt
