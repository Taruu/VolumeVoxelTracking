#include "vvt/volume.hpp"
#include <algorithm>
#include <opencv2/imgproc.hpp>

namespace vvt {
// One ordered index per cloud, shared by every marker. Narrow radius queries
// keep descriptor matching independent of distant surfaces.
VolumeMarkers::Cloud VolumeMarkers::neighborhood(Vec point, double radius) const {
  Cloud result;
  auto it = std::lower_bound(spatial.begin(), spatial.end(), point[0] - radius,
                             [](auto v, double x) { return v->position[0] < x; });
  for (; it != spatial.end() && (*it)->position[0] <= point[0] + radius; ++it) {
    auto d = (*it)->position - point;
    if (d.dot(d) <= radius * radius)
      result.push_back(*it);
  }
  return result;
}

VolumeMarkers::Cloud VolumeMarkers::spread(const Cloud &cloud, Vec point, size_t count) {
  if (cloud.size() <= count)
    return cloud;
  std::array<Cloud, 8> bins;
  for (auto v : cloud) {
    Vec d = v->position - point;
    bins[(d[0] > 0) + 2 * (d[1] > 0) + 4 * (d[2] > 0)].push_back(v);
  }
  Cloud selected;
  selected.reserve(count);
  for (size_t k = 0; selected.size() < count; ++k)
    for (const auto &bin : bins)
      if (k < bin.size() && selected.size() < count)
        selected.push_back(bin[k]);
  return selected;
}

// A fresh ID can replace an old one if the surrounding material moved with it.
// Keep two distinct prior frames. A blank frame invalidates both.
VolumeMarkers::Cloud VolumeMarkers::verify(Patch &p, const Cloud &cloud, Vec point) {
  auto &mem = p.memory;
  Cloud nearby;
  for (auto v : cloud) {
    Vec d = v->position - point;
    if (d.dot(d) < (p.radius + .105) * (p.radius + .105) && p.seed.difference(v->appearance) < .32)
      nearby.push_back(v);
  }
  auto candidates = spread(nearby, point, 128);
  Template next;
  Cloud verified;
  for (auto v : candidates) {
    Feature f{v->id, v->position - point, {}, v->appearance};
    auto agrees = [&](const Template &model) {
      return std::any_of(model.begin(), model.end(), [&](const Feature &b) {
        auto d = b.offset - f.offset;
        return d.dot(d) < (b.id == f.id ? .055 * .055 : .035 * .035) &&
               b.color.difference(f.color) < .18;
      });
    };
    if (agrees(mem.observed) && agrees(mem.earlier) && compatible(p, *v, point))
      verified.push_back(v);
    next.push_back(f);
  }
  mem.earlier = std::move(mem.observed);
  mem.observed = std::move(next);
  p.evidence.candidates = int(candidates.size());
  return verified;
}

bool VolumeMarkers::protect(Patch &p, VirtualTracker &m, Vec point, double score, double time) {
  auto &ev = p.evidence;
  auto &mem = p.memory;
  const double innovation =
      cv::norm(point - m.position - m.velocity * std::min(.15, time - p.last));
  const bool local = ev.groups >= 2 && ev.agreement >= .65;
  const bool ids = ev.idAgreement >= .65 && cv::norm(point - m.position - ev.idMotion) < .04 &&
                   p.samples.size() >= 4;
  const bool corroborated = int(local) + int(ids) + int(ev.views >= 2) >= 2;
  ev.identity = std::clamp(
      .65 * ev.original + .20 * ev.agreement + .15 * std::min(1., ev.views / 2.), 0., 1.);
  // Accumulate small, sustained disagreement instead of relying on the
  // residual of a single frame. A good fit gradually discharges the alarm.
  double risk = (.64 - ev.original) + .10 * (!local) + .08 * (!corroborated) + .14 * ev.ambiguous +
                std::min(.14, innovation) - .06;
  mem.suspicion = std::clamp(mem.suspicion * .87 + risk, 0., 1.);
  ev.trend = mem.suspicion;
  ev.drift = ev.drift || mem.suspicion > .31 || ev.identity < .53;
  if (p.recovered)
    mem.quarantine = 5;
  if ((p.interrupted || mem.suspicion > .75) && !mem.backup.cells.empty()) {
    mem.cells = std::move(mem.backup.cells);
    p.recent = std::move(mem.backup.recent);
    m.appearance = mem.backup.color;
    ev.rollback = true;
    ev.cells = int(mem.cells.size());
    mem.quarantine = 5;
  }
  const bool good = corroborated && !p.recovered && !ev.ambiguous && !ev.drift &&
                    ev.original >= .62 && ev.identity >= .63 && score >= .6;
  ev.materialState = good && !mem.quarantine ? MaterialState::Trusted : MaterialState::Uncertain;
  if (good && mem.quarantine)
    --mem.quarantine;
  return ev.materialState == MaterialState::Trusted;
}

void VolumeMarkers::checkpoint(Patch &p, VirtualTracker &m, double time) {
  auto &mem = p.memory;
  mem.backup = {mem.cells, p.recent, m.appearance};
  if (mem.references.size() < 4 && time - mem.checkpointTime > .35 && p.evidence.original > .72) {
    mem.references.push_back(mem.working);
    mem.checkpointTime = time;
  }
  p.evidence.keyframes = int(mem.references.size());
}

void VolumeMarkers::pyramid(const FrameSet &frames) {
  for (auto &level : levels)
    level.resize(frames.frames.size());
  for (size_t i = 0; i < frames.frames.size(); ++i) {
    auto &gray = frames.frames[i].gray;
    if (gray.empty()) {
      for (auto &level : levels)
        level[i].release();
      continue;
    }
    cv::pyrDown(gray, levels[0][i]);
    cv::pyrDown(levels[0][i], levels[1][i]);
  }
}
} // namespace vvt
