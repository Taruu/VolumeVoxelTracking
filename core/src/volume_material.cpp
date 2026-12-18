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
    if (agrees(mem.observed) && agrees(mem.earlier) && compatible(p, *v, point)) {
      // Provisional observations can locate a target, but they must not
      // bootstrap one another into the trusted map. Check a fixed view.
      auto anchored = [&](const Template &view) {
        return std::any_of(view.begin(), view.end(), [&](const Feature &b) {
          auto d = b.offset - f.offset;
          return d.dot(d) < .045 * .045 && b.color.difference(f.color) < .10;
        });
      };
      // Constrain the learned core independently from the wider search
      // area. A secondary view must not grow a chain into a neighboring patch.
      if (eighth() && ((ninth() && !anchored(p.original)) ||
                       cv::norm(f.offset) > std::min(.095, p.radius) ||
                       (!anchored(p.original) && p.seed.difference(f.color) > .07)))
        ++p.evidence.referenceRejected;
      else if (!seventh() || anchored(p.original) ||
               (cv::norm(f.offset) <= p.radius &&
                std::any_of(mem.references.begin(), mem.references.end(), anchored)))
        verified.push_back(v);
      else
        ++p.evidence.referenceRejected;
    }
    next.push_back(f);
  }
  mem.earlier = std::move(mem.observed);
  mem.observed = std::move(next);
  p.evidence.candidates = int(candidates.size());
  return verified;
}

// Regularized logistic fits from sandbox.volume_alarm. No label or
// reference trajectory is available to this decision during replay.
double VolumeMarkers::alarm(const Patch &p, bool region, double score) {
  constexpr std::array<double, 12> named = {0.721233,  1.400106,  -0.298513, -1.074900,
                                            -4.372325, -0.196769, -1.947033, 2.649313,
                                            2.147718,  -2.409818, -0.823059, 0.597659};
  constexpr std::array<double, 12> automaticFit = {0.113146,  -0.012240, 0.030503,  -1.114612,
                                                   -1.397198, 0.608694,  -1.576863, 1.884826,
                                                   0.335451,  -2.794712, 2.916030,  0.741057};
  const auto &ev = p.evidence;
  const auto &w = region ? named : automaticFit;
  const double n = double(p.samples.size());
  std::array<double, 12> x = {1.,
                              ev.original,
                              ev.agreement,
                              ev.views / 4.,
                              p.extent < .4 ? 1. : 0.,
                              std::min(2., ev.elapsed),
                              score * std::min(1., n / 12.),
                              ev.trend,
                              std::min(1., 10 * ev.uncertainty),
                              ev.groups / 8.,
                              std::min(1., n / 48.),
                              std::min(1., cv::norm(ev.centroidMotion) / .12)};
  double logit = 0;
  for (size_t j = 0; j < w.size(); ++j)
    logit += w[j] * x[j];
  return 1. / (1. + std::exp(-logit));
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
  if (seventh()) {
    // Distinguish a poor individual match from sustained identity loss.
    // Freezing a weak match does not require reporting a drift alarm.
    ev.driftRisk =
        eighth() ? temporalRisk(p, m.id > automatic, score) : alarm(p, m.id > automatic, score);
    // A camera-confirmed local match agreeing with independent face
    // alignment explains high apparent slip during an extended rotation.
    if (ev.rigidSupport && ev.views >= 2 && !p.interrupted)
      ev.driftRisk *= std::clamp(ev.anchorResidual / .09, .12, 1.);
    double threshold = eighth() ? (m.id > automatic ? .14 : .18) : (m.id > automatic ? .25 : .27);
    ev.drift =
        ev.driftRisk >= threshold || ev.original < .25 || (ev.ambiguous && ev.identity < .50);
  }
  if (p.recovered)
    mem.quarantine = 5;
  if ((p.interrupted || (mem.suspicion > .75 && (!seventh() || ev.drift))) &&
      !mem.backup.cells.empty()) {
    mem.cells = std::move(mem.backup.cells);
    p.recent = std::move(mem.backup.recent);
    m.appearance = mem.backup.color;
    ev.rollback = true;
    ev.cells = int(mem.cells.size());
    mem.quarantine = 5;
  }
  const bool stable = seventh() && ev.driftRisk < .12 && ev.views >= 2 && local &&
                      ev.original >= (p.extent < .4 ? .52 : .59) && ev.identity >= .60 &&
                      score >= .57;
  const bool good =
      (!eighth() || (ev.driftRisk < .11 &&
                     (!ev.rigidSupport || (ev.anchorResidual < .025 && ev.original > .70)))) &&
      (!ninth() || (!ev.conflict && p.samples.size() >= 4)) &&
      corroborated && !p.recovered && !ev.ambiguous && !ev.drift &&
      (stable || (ev.original >= .62 && ev.identity >= .63 && score >= .6));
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
