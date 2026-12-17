#include "vvt/volume.hpp"
#include <algorithm>
#include <cmath>

namespace vvt {
// A new ID may immediately help locate the surface if its relative position
// and color agree with the stored material. No global voxel ownership is assumed.
bool VolumeMarkers::compatible(const Patch &p, const VoxelSnapshot &v, Vec point) {
  Vec offset = v.position - point;
  auto near = [&](const Feature &f) {
    Vec d = f.offset - offset;
    return d.dot(d) < .085 * .085 && f.color.difference(v.appearance) < .32;
  };
  return std::any_of(p.memory.cells.begin(), p.memory.cells.end(),
                     [&](const auto &c) { return near(c.material); }) ||
         std::any_of(p.memory.working.begin(), p.memory.working.end(), near);
}

// Keep only local observations. To learn a new voxel require two consecutive
// observations moving with this patch, or a tight match to a replaced sample.
VolumeMarkers::Cloud VolumeMarkers::confirmed(Patch &p, const Cloud &cloud, Vec point) {
  auto &before = p.memory.observed;
  Template next;
  Cloud verified;
  constexpr size_t limit = 96;
  next.reserve(limit);
  const double radius = p.radius + .105;
  for (auto v : cloud) {
    Vec offset = v->position - point;
    if (offset.dot(offset) > radius * radius || p.seed.difference(v->appearance) > .32)
      continue;
    if (next.size() < limit)
      next.push_back({v->id, offset, {}, v->appearance});
    if (std::any_of(before.begin(), before.end(), [&](const Feature &old) {
          Vec change = offset - old.offset;
          double tolerance = old.id == v->id ? .055 : .035;
          return change.dot(change) < tolerance * tolerance &&
                 old.color.difference(v->appearance) < .18;
        }))
      verified.push_back(v);
  }
  before = std::move(next);
  return verified;
}

void VolumeMarkers::cooperate(const Cloud &cloud, double time, double elapsed) {
  // All proposals read the same independent measurements. Commit only after
  // visiting every unordered pair so no correction can propagate twice.
  const size_t n = markers.size();
  std::vector<Vec> proposals(n);
  auto trusted = [&](size_t i) {
    const auto &m = markers[i];
    const auto &p = patches[i];
    return (m.state == State::Tracking || m.state == State::Discovered) && m.confidence >= .80 &&
           !p.interrupted && !p.recovered && !p.evidence.drift && !p.evidence.ambiguous &&
           time >= assistedUntil[i];
  };
  size_t index = 0;
  for (size_t i = 0; i < n; ++i)
    for (size_t j = i + 1; j < n; ++j) {
      auto &link = links[index++];
      const Vec offset = markers[i].position - markers[j].position;
      const double distance = cv::norm(offset);
      const bool a = trusted(i), b = trusted(j);
      if (sixth(5) && link.strength > 0 && distance > .04) {
        const auto &x = markers[i], &y = markers[j];
        const Vec relative = x.velocity - y.velocity;
        const double radial = std::abs(relative.dot(offset)) / distance;
        int shared = 0;
        for (auto id : x.voxelIDs)
          shared += std::find(y.voxelIDs.begin(), y.voxelIDs.end(), id) != y.voxelIDs.end();
        const double overlap =
            double(shared) / std::max<size_t>(1, std::min(x.voxelIDs.size(), y.voxelIDs.size()));
        const double correlation = (.04 + x.velocity.dot(y.velocity)) /
                                   (.04 + cv::norm(x.velocity) * cv::norm(y.velocity));
        const double rigid = std::exp(-radial * 3. - .25 * cv::norm(relative));
        if (a && b)
          link.coherence =
              .7 * link.coherence + .3 * rigid * (.75 + .25 * correlation) * (1. - overlap);
        if (overlap > .4 || radial > 1.3)
          link.strength = std::max(0., link.strength - 2.);
      }
      if (elapsed > .5)
        link = {};
      if (a && b) {
        if (distance < .08 || distance > .70) {
          link = {};
          continue;
        }
        // Acquire from repeated independent observations. A separating pair
        // must qualify again from scratch before it can exert any influence.
        double error = distance - link.distance;
        if (link.strength <= 0 || std::abs(error) > .055) {
          link = {distance, 0, 1};
          continue;
        }
        const double gain = 1. / (1. + link.strength);
        link.distance += gain * error;
        link.deviation += gain * (std::abs(error) - link.deviation);
        link.strength = std::min(8., link.strength + 1.);
      }
      const bool active = link.strength >= (sixth(5) ? 5 : 3) && link.deviation < .025 &&
                          (!sixth(5) || link.coherence > .38);
      if (!a || !b)
        link.strength = std::max(0., link.strength - 4. * elapsed);
      if (!active)
        continue;
      ++patches[i].evidence.links;
      ++patches[j].evidence.links;
      if (a == b || distance <= .04)
        continue;
      const size_t receiver = a ? j : i, sender = a ? i : j;
      auto &p = patches[receiver];
      const auto &m = markers[receiver];
      if (m.state != State::Tracking || m.confidence >= .65 || p.recovered || p.evidence.updated ||
          p.evidence.ambiguous)
        continue;
      const double error = distance - link.distance;
      const double band = .035 + link.deviation;
      if (std::abs(error) <= band || std::abs(error) >= .22)
        continue;
      proposals[receiver] +=
          offset * ((a ? 1. : -1.) * (error - std::copysign(band, error)) / distance);
      p.evidence.neighbors.push_back(markers[sender].id);
    }

  for (size_t i = 0; i < n; ++i) {
    auto &p = patches[i];
    auto &m = markers[i];
    auto &ev = p.evidence;
    if (ev.neighbors.empty()) {
      p.memory.proposals = 0;
      continue;
    }
    Vec shift = proposals[i] / double(ev.neighbors.size());
    const double length = cv::norm(shift);
    if (length < .001)
      continue;
    shift *= .04 / std::max(.04, length);
    const Vec proposed = m.position + shift;
    Cloud support;
    for (auto v : cloud) {
      if (cv::norm(v->position - proposed) <= p.radius + (i < automatic ? 0. : .04) &&
          m.appearance.difference(v->appearance) <= .48 &&
          p.seed.difference(v->appearance) <= .46 && compatible(p, *v, proposed))
        support.push_back(v);
    }
    if (support.size() < 4)
      continue;
    const auto original = fit(p.original, support, proposed, .068, false);
    const auto recent = fit(p.recent, support, proposed, .068, false);
    if (original.pairs < 3 || recent.pairs < 3 || original.score < .32 || recent.score < .32 ||
        original.score + .10 < ev.original)
      continue;

    if (sixth(5)) {
      if (options.peers == PeerPolicy::Search) {
        p.memory.proposal = shift;
        continue;
      }
      if (options.peers == PeerPolicy::Output) {
        published[i].position = proposed;
        published[i].voxelIDs.clear();
        for (auto v : support)
          published[i].voxelIDs.push_back(v->id);
        ev.correction = shift;
        continue;
      }
      auto &mem = p.memory;
      if (cv::norm(shift - mem.priorProposal) > .016)
        mem.proposals = 0;
      mem.priorProposal = shift;
      if (++mem.proposals < 3 || original.score < ev.original)
        continue;
      mem.proposals = 0;
      mem.quarantine = 5;
    }
    // Retain the independent velocity, confidence and templates. Rebase the
    // observed centroids and history to start the next update at the new point.
    m.position = proposed;
    p.history.back().position = proposed;
    p.bias -= shift;
    p.context -= shift;
    p.memory.consistent = 0;
    for (auto &f : p.memory.observed)
      f.offset -= shift;
    for (auto &f : p.memory.working)
      f.offset -= shift;
    p.samples.clear();
    m.voxelIDs.clear();
    for (auto v : support) {
      p.samples.emplace_back(v->id, v->position);
      m.voxelIDs.push_back(v->id);
    }
    ev.correction = shift;
    assistedUntil[i] = time + .10;
  }
}
} // namespace vvt
