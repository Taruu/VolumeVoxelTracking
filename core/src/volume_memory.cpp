#include "vvt/volume.hpp"
#include <algorithm>
#include <cmath>

namespace vvt {
namespace {
constexpr size_t capacity = 48;
Vec bounded(Vec v, double limit) { return v * (limit / std::max(limit, cv::norm(v))); }
} // namespace

// Map coordinates are offsets from the selected material point, never room coordinates.
// Retain unseen cells for occlusions and retire weak ones first at capacity.
void VolumeMarkers::remember(Patch &p, const Cloud &cloud, Vec point, double time) {
  auto &map = p.memory.cells;
  const auto maxCells = sixth() ? 96u : capacity;
  map.reserve(maxCells);
  auto insert = [&](Feature f) {
    auto old =
        std::find_if(map.begin(), map.end(), [&](const Cell &c) { return c.material.id == f.id; });
    if (old != map.end()) {
      if (old->last == time)
        return;
      Vec delta = f.offset - old->material.offset;
      if (cv::norm(delta) > .08 || f.color.difference(old->material.color) > .28) {
        old->reliability *= .5;
        return;
      }
      old->velocity = .6 * old->velocity + .4 * bounded(delta / (time - old->last), 1.);
      old->material.offset += .25 * delta;
      old->material.color.observe(f.color, .15);
      if (f.normal.dot(f.normal) > .5)
        old->material.normal = f.normal;
      old->reliability += .2 * (1 - old->reliability);
      old->last = time;
      ++old->observations;
      return;
    }
    Cell candidate{f, {}, .5, time, 1};
    if (map.size() < maxCells) {
      map.push_back(candidate);
      ++p.evidence.admitted;
      if (sixth())
        p.evidence.learned.push_back(f.id);
    } else {
      auto value = [&](const Cell &c) {
        return c.reliability / (1 + 5 * (time - c.last)) +
               (cv::norm(c.material.offset) < p.radius ? .15 : 0.);
      };
      auto weakest = std::min_element(map.begin(), map.end(), [&](const auto &a, const auto &b) {
        return value(a) < value(b);
      });
      if (value(*weakest) < value(candidate)) {
        *weakest = candidate;
        ++p.evidence.admitted;
        if (sixth())
          p.evidence.learned.push_back(f.id);
      }
    }
  };
  for (auto &feature : p.memory.working)
    insert(feature);
  // Sample the shell as well as the core. Thin dense surfaces spatially.
  for (auto v : cloud) {
    Vec d = v->position - point;
    // Seed the context conservatively. Subsequent observations must pass
    // the independent feature check in verify before reaching this point.
    double radius = p.radius + (seventh() && p.original.empty() ? .035 : .105);
    if (d.dot(d) > radius * radius || p.seed.difference(v->appearance) > .28)
      continue;
    if (std::any_of(map.begin(), map.end(), [&](const Cell &c) {
          Vec diff = d - c.material.offset;
          return diff.dot(diff) < .0016 && c.material.id != v->id && time - c.last < .18;
        }))
      continue;
    insert({v->id, d, {}, v->appearance});
  }
  p.evidence.cells = int(map.size());
}

Vec VolumeMarkers::localMotion(Patch &p, const Cloud &cloud, Vec point, double time) {
  // Each octant has one vote so a dense neighbouring surface cannot dominate.
  struct Vote {
    Vec shift{};
    double weight = 0;
  };
  std::array<Vote, 8> votes{};
  Cloud near;
  double reach = p.radius + .18;
  if (sixth())
    near = neighborhood(point, reach);
  else
    for (auto v : cloud) {
      Vec d = v->position - point;
      if (d.dot(d) < reach * reach)
        near.push_back(v);
    }
  std::vector<uint64_t> used;
  used.reserve(capacity);
  for (auto &c : p.memory.cells) {
    Vec d = c.material.offset;
    Vec predicted = point + d + c.velocity * std::min(.04, time - c.last);
    const VoxelSnapshot *best = nullptr;
    double cost = .065 * .065;
    for (auto v : near) {
      Vec r = v->position - predicted;
      if (r.dot(r) > .0064)
        continue;
      double color = c.material.color.difference(v->appearance);
      if (color > .22)
        continue;
      double loss = (r.dot(r) + .008 * color) * (v->id == c.material.id ? .5 : 1.);
      if (loss < cost) {
        best = v;
        cost = loss;
      }
    }
    if (!best || std::find(used.begin(), used.end(), best->id) != used.end())
      continue;
    used.push_back(best->id);
    double weight = c.reliability / (1. + cost * 900. + (time - c.last) * 2.);
    auto &v = votes[(d[0] > 0) + 2 * (d[1] > 0) + 4 * (d[2] > 0)];
    v.shift += weight * (best->position - point - d);
    v.weight += weight;
  }
  std::vector<Vec> shifts;
  for (auto &v : votes)
    if (v.weight > .10)
      shifts.push_back(v.shift / v.weight);
  p.evidence.groups = int(shifts.size());
  if (shifts.size() < 2)
    return {};
  Vec median{};
  for (int axis = 0; axis < 3; ++axis) {
    std::sort(shifts.begin(), shifts.end(), [&](Vec a, Vec b) { return a[axis] < b[axis]; });
    median[axis] = .5 * (shifts[(shifts.size() - 1) / 2][axis] + shifts[shifts.size() / 2][axis]);
  }
  if (sixth(2)) {
    // Select a coherent displacement cluster. Weight proximity to the
    // independent prediction so an adjacent surface cannot win on density.
    double best = -1;
    auto center = median;
    for (auto h : shifts) {
      double score = 0;
      for (auto s : shifts)
        score += std::max(0., 1. - cv::norm(s - h) / .04);
      score /= 1. + cv::norm(h) * 8;
      if (score > best) {
        best = score;
        center = h;
      }
    }
    median = center;
  }
  Vec correction{};
  int count = 0;
  for (auto &s : shifts)
    if (cv::norm(s - median) < .035) {
      correction += s;
      ++count;
    }
  p.evidence.agreement = double(count) / shifts.size();
  if (count < 2 || count * 2 <= int(shifts.size()))
    return {};
  return .30 * bounded(correction / double(count), .045);
}

double VolumeMarkers::calibratedConfidence(const Patch &p, double raw) {
  // Logistic estimate of a measured 10 cm hit. Fit only on odd CMU subjects
  // with sandbox.volume_confidence. Only stage six uses this readout to gate peer corrections.
  const auto &ev = p.evidence;
  double speed = cv::norm(p.history.back().velocity);
  double logit = -3.79436 + 2.92699 * raw + 4.67547 * ev.original + .59266 * ev.agreement +
                 1.17657 * std::min(1., ev.views / 4.) - .06005 * ev.drift -
                 .20178 * std::min(speed, 4.) + 1.54856 * (p.extent < .4) -
                 .98324 * std::min(p.memory.age, 2.);
  return 1. / (1. + std::exp(-logit));
}
} // namespace vvt
