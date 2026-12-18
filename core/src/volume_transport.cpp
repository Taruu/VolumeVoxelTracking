#include "vvt/volume.hpp"
#include <algorithm>
#include <cmath>

namespace vvt {
// All votes describe the displacement of the selected point. A replacement
// voxel inherits its predecessor's offset for this vote only, never its ID.
Vec VolumeMarkers::transport(Patch &p, const VirtualTracker &m, Vec candidate, double time) {
  auto &ev = p.evidence;
  const auto &mem = p.memory;
  const Vec base = candidate - m.position;
  ev.proposedMotion = base;
  ev.trustedAge = time - mem.trustedTime;
  if (!std::isfinite(ev.trustedAge))
    ev.trustedAge = -1;

  // Project the last confirmed material frame independently from the working
  // position. Bound its horizon and require fresh support before using it.
  if (ev.trustedAge >= 0 && ev.trustedAge <= .20 && !mem.trustedView.empty()) {
    Vec predicted = mem.trusted.position + mem.trusted.velocity * ev.trustedAge;
    auto local = neighborhood(predicted, p.radius + .085);
    auto frozen = fit(mem.trustedView, local, predicted, .075, false);
    if (frozen.pairs >= 4 && frozen.score > .42) {
      ev.protectedMotion = predicted + frozen.shift - m.position;
      ev.protectedValid = true;
    }
  }
  if (p.interrupted || time - p.last > .10)
    return candidate;

  // Score reciprocal matches among arrivals only. IDs that existed anywhere
  // in the previous cloud are ineligible, even if they just entered this patch.
  auto arrivals = neighborhood(candidate, p.radius + .075);
  std::erase_if(arrivals, [&](auto v) {
    return previousIds.contains(v->id) || p.seed.difference(v->appearance) > .32;
  });
  arrivals = spread(arrivals, candidate, 48);
  const auto &old = mem.working;
  struct Choice {
    double cost = .075 * .075;
    int index = -1;
  };
  std::array<Choice, 48> forward{}, reverse{};
  const int count = std::min<int>(old.size(), forward.size());
  for (int i = 0; i < count; ++i) {
    for (size_t j = 0; j < arrivals.size(); ++j) {
      Vec d = arrivals[j]->position - candidate - old[i].offset;
      double color = old[i].color.difference(arrivals[j]->appearance);
      if (color > .18)
        continue;
      double cost = d.dot(d) + .012 * color;
      if (cost < forward[i].cost)
        forward[i] = {cost, int(j)};
      if (cost < reverse[j].cost)
        reverse[j] = {cost, i};
    }
  }
  std::vector<Vec> shifts;
  for (int i = 0; i < count; ++i) {
    int j = forward[i].index;
    if (j >= 0 && reverse[j].index == i)
      shifts.push_back(arrivals[j]->position - old[i].offset - m.position);
  }
  if (shifts.size() >= 3) {
    Vec median{};
    auto mid = shifts.begin() + shifts.size() / 2;
    for (int k = 0; k < 3; ++k) {
      std::nth_element(shifts.begin(), mid, shifts.end(),
                       [k](Vec a, Vec b) { return a[k] < b[k]; });
      median[k] = (*mid)[k];
    }
    Vec sum{};
    for (auto v : shifts)
      if (cv::norm(v - median) < .04) {
        sum += v;
        ++ev.arrivals;
      }
    if (ev.arrivals >= 3 && ev.arrivals * 2 > int(shifts.size()))
      ev.arrivalMotion = sum / double(ev.arrivals);
    else
      ev.arrivals = 0;
  }

  // Pick a mutually consistent pair or triple. In particular, two competing
  // surfaces cannot outvote the original template by providing more points.
  Vec votes[] = {ev.idMotion, ev.arrivalMotion, ev.protectedMotion};
  bool valid[] = {ev.idAgreement > 0, ev.arrivals > 0, ev.protectedValid};
  double best = INFINITY;
  int sources = int(valid[0]) + int(valid[1]) + int(valid[2]);
  Vec winner{};
  for (int i = 0; i < 3; ++i) {
    if (!valid[i])
      continue;
    int n = 1;
    Vec sum = votes[i];
    for (int j = 0; j < 3; ++j)
      if (i != j && valid[j] && cv::norm(votes[i] - votes[j]) <= .04) {
        ++n;
        sum += votes[j];
      }
    Vec mean = sum / double(n);
    double distance = cv::norm(mean - base);
    if (n > ev.agreeing || (n == ev.agreeing && distance < best)) {
      best = distance;
      ev.agreeing = n;
      winner = mean;
    }
  }
  ev.conflict = sources >= 2 && (ev.agreeing < 2 || best > .065);
  if (!ev.conflict && ev.agreeing >= 2) {
    ev.proposedMotion = winner;
    // Leave strong multiview measurements intact. Use the independent
    // proposal to constrain jumps with weak or missing camera support.
    if (ev.views < 2 && best > .018)
      candidate += .40 * (winner - base);
  }
  return candidate;
}
} // namespace vvt
