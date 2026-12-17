#include "internal.hpp"
#include <bit>
#include <numeric>
namespace vvt {
namespace {
// Reuse a contiguous hash table across groups. Insert in reverse so equal-cost
// candidates within a cell are visited in their original order.
class CellIndex {
  struct Entry {
    Cell key;
    size_t index, next;
  };
  static constexpr size_t end = SIZE_MAX;
  std::vector<size_t> heads;
  std::vector<Entry> entries;
  size_t bucket(Cell key) const { return Hash{}(key) & (heads.size() - 1); }

public:
  void reset(size_t count) {
    heads.assign(std::bit_ceil(2 * count), end);
    entries.clear();
    entries.reserve(count);
  }
  void insert(Cell key, size_t index) {
    auto &head = heads[bucket(key)];
    entries.push_back({key, index, head});
    head = entries.size() - 1;
  }
  template <typename F> void visit(Cell key, F f) const {
    for (auto k = heads[bucket(key)]; k != end; k = entries[k].next)
      if (entries[k].key == key)
        f(entries[k].index);
  }
};
template <class F> void neighbors(Cell c, F f) {
  for (int i = -1; i <= 1; i++)
    for (int j = -1; j <= 1; j++)
      for (int k = -1; k <= 1; k++)
        f(Cell{c.x + i, c.y + j, c.z + k});
}
Vec mean(const std::vector<Vec> &v) {
  return std::accumulate(v.begin(), v.end(), Vec{}) / double(v.size());
}
Vec center(const std::vector<Observation> &points) {
  Vec result;
  for (int k = 0; k < 3; ++k) {
    std::vector<double> values;
    for (auto &p : points)
      values.push_back(p.point[k]);
    std::sort(values.begin(), values.end());
    int trim = values.size() / 16;
    result[k] = (values[trim] + values[values.size() - 1 - trim]) * .5;
  }
  return result;
}
} // namespace
std::vector<Group> Pipeline::cluster(const std::vector<Observation> &raw) {
  // One textured representative per occupied cell, then connected components on a coarser hash.
  std::unordered_map<Cell, Observation, Hash> unique;
  for (auto &p : raw) {
    if (cfg.algorithm >= Algorithm::Persistent && views.size() == 4) {
      // Reject phantom stereo intersections contradicted by a second pair.
      bool rejected = false;
      for (size_t j = 0; j < views.size(); j += 2) {
        int outside = 0;
        for (size_t k = j; k < j + 2; k++) {
          auto &view = views[k];
          if (view.regions.empty())
            continue;
          Vec q = rig.cameras[k].project(p.point);
          if (q[2] <= 0 || q[0] < 0 || q[0] >= rig.width || q[1] < 0 || q[1] >= rig.height)
            continue;
          int margin = std::max(3, int(.035 * rig.cameras[k].f / q[2]));
          bool near = std::any_of(view.regions.begin(), view.regions.end(), [&](cv::Rect box) {
            return q[0] >= box.x - margin && q[0] < box.br().x + margin && q[1] >= box.y - margin &&
                   q[1] < box.br().y + margin;
          });
          if (!near)
            outside++;
        }
        if (outside == 2)
          rejected = true;
      }
      if (rejected)
        continue;
    }
    auto [it, inserted] = unique.try_emplace(cell(p.point, cfg.voxel), p);
    if (!inserted && it->second.texture < p.texture)
      it->second = p;
  }
  double pitch = std::max(.046, cfg.voxel * 1.15);
  std::unordered_map<Cell, std::vector<Observation>, Hash> grid;
  for (auto &[key, p] : unique)
    grid[cell(p.point, pitch)].push_back(p);
  std::vector<Group> groups;
  while (!grid.empty()) {
    std::vector<Cell> stack{grid.begin()->first};
    Group group;
    while (!stack.empty()) {
      auto k = stack.back();
      stack.pop_back();
      auto node = grid.extract(k);
      if (!node)
        continue;
      auto &p = node.mapped();
      group.points.insert(group.points.end(), p.begin(), p.end());
      neighbors(k, [&](Cell b) {
        if (grid.contains(b))
          stack.push_back(b);
      });
    }
    if (group.points.size() < size_t(cfg.voxel > .05 ? 6 : 15))
      continue;
    // Preserve separate motion hypotheses if multiple predicted trackers enter a component.
    std::vector<std::pair<Vec, Group>> seeds;
    for (auto &t : tracks) {
      if (t.value.state == State::Lost)
        continue;
      Vec predicted = t.value.position;
      if (std::any_of(group.points.begin(), group.points.end(),
                      [&](auto &obs) { return cv::norm(obs.point - predicted) < .11; }))
        seeds.push_back({predicted, {}});
    }
    if (seeds.size() > 1) {
      for (auto &obs : group.points) {
        auto nearest = std::min_element(seeds.begin(), seeds.end(), [&](auto &a, auto &b) {
          return cv::norm(a.first - obs.point) < cv::norm(b.first - obs.point);
        });
        nearest->second.points.push_back(obs);
      }
      for (auto &[seed, part] : seeds)
        if (part.points.size() >= 8) {
          part.center = center(part.points);
          groups.push_back(std::move(part));
        }
    } else {
      group.center = center(group.points);
      groups.push_back(std::move(group));
    }
  }
  // Adjacent faces may have no matches along the seam. Merge fragments only
  // if their image projections agree across independent viewpoints.
  if (cfg.algorithm >= Algorithm::Persistent && groups.size() > 1) {
    auto region = [&](size_t k, Vec point) {
      Vec p = rig.cameras[k].project(point);
      for (size_t m = 0; m < views[k].regions.size(); ++m)
        if (views[k].regions[m].contains(cv::Point(cvRound(p[0]), cvRound(p[1]))))
          return int(m);
      return -1;
    };
    for (size_t i = 0; i < groups.size(); i++)
      for (size_t j = i + 1; j < groups.size();) {
        auto &a = groups[i], &b = groups[j];
        bool separate = false;
        int shared = 0;
        for (size_t k = 0; k < views.size(); k++) {
          int x = region(k, a.center), y = region(k, b.center);
          if (x < 0 || y < 0)
            continue;
          if (x != y)
            separate = true;
          else
            shared++;
        }
        if (!separate && shared >= 2 && cv::norm(a.center - b.center) < .35) {
          a.points.insert(a.points.end(), b.points.begin(), b.points.end());
          a.center = center(a.points);
          groups.erase(groups.begin() + j);
        } else
          ++j;
      }
  }
  std::sort(groups.begin(), groups.end(),
            [](auto &a, auto &b) { return a.points.size() > b.points.size(); });
  return groups;
}
// Kabsch fit. Reject collinear samples and enforce a proper rotation.
std::optional<Mat> rigid(const std::vector<Vec> &from, const std::vector<Vec> &to) {
  if (from.size() != to.size() || from.size() < 6)
    return {};
  Vec a = mean(from), b = mean(to);
  Mat covariance = Mat::zeros();
  for (size_t i = 0; i < from.size(); i++)
    covariance += (from[i] - a) * (to[i] - b).t();
  Mat u, vt;
  Vec s;
  cv::SVD::compute(covariance, s, u, vt);
  if (s[1] < 1.e-5 || s[1] < s[0] * .025)
    return {};
  Mat flip = Mat::eye();
  if (cv::determinant(vt.t() * u.t()) < 0)
    flip(2, 2) = -1;
  return vt.t() * flip * u.t();
}
std::vector<VirtualTracker> Pipeline::associate(std::vector<Group> &groups, double time,
                                                Diagnostics &diag) {
  bool persistent = cfg.algorithm == Algorithm::Persistent || cfg.algorithm == Algorithm::Hybrid;
  double dt = time - previousTime;
  std::vector<VirtualTracker> out;
  if (!persistent) {
    for (auto &g : groups) {
      VirtualTracker v;
      v.id = out.size() + 1;
      v.position = g.center;
      v.confidence = 1;
      out.push_back(v);
      diag.activeVoxels += g.points.size();
    }
    return out;
  }
  struct Edge {
    double cost;
    size_t track, group;
  };
  std::vector<Edge> edges;
  std::vector<Appearance> colors;
  for (const auto &g : groups) {
    cv::Vec3d sum{};
    int n = 0;
    for (auto &p : g.points)
      if (p.appearance.valid) {
        sum += cv::Vec3d(p.appearance.rgb);
        ++n;
      }
    colors.push_back(n ? Appearance{cv::Vec3b(sum * (1. / n)), true} : Appearance{});
  }
  for (size_t i = 0; i < tracks.size(); i++) {
    auto &v = tracks[i].value;
    v.position += v.velocity * dt;
    for (size_t j = 0; j < groups.size(); j++) {
      double d = cv::norm(v.position - groups[j].center);
      if (d < .20 + std::min(.55, 5 * dt + time - tracks[i].last))
        edges.push_back({d + .14 * v.appearance.difference(colors[j]), i, j});
    }
  }
  std::sort(edges.begin(), edges.end(), [](auto a, auto b) { return a.cost < b.cost; });
  std::vector<int> assigned(tracks.size(), -1);
  std::vector<bool> used(groups.size());
  for (auto e : edges)
    if (assigned[e.track] < 0 && !used[e.group]) {
      assigned[e.track] = e.group;
      used[e.group] = true;
    }
  for (size_t j = 0; j < groups.size(); j++)
    if (!used[j]) {
      if (!cfg.selections.empty() &&
          std::none_of(cfg.selections.begin(), cfg.selections.end(),
                       [&](auto s) { return cv::norm(s.center - groups[j].center) <= s.radius; }))
        continue;
      Track t;
      t.value.id = nextTrack++;
      t.value.position = t.measured = groups[j].center;
      t.last = time;
      tracks.push_back(t);
      assigned.push_back(j);
    }
  const double gate = std::clamp(cfg.voxel * 2.5, .045, .12);
  std::unordered_map<uint64_t, std::vector<size_t>> members;
  for (size_t k = 0; k < voxels.size(); k++)
    members[voxels[k].group].push_back(k);
  // Optional reconstruction experiment. Propose all matches before consuming
  // any voxels, including material crossing a split or merged component.
  std::unordered_map<const Observation *, size_t> assignments;
  if (cfg.localAssociation) {
    struct Choice {
      double cost;
      size_t old, serial;
      const Observation *obs;
      bool mutual = false;
    };
    std::vector<Choice> proposals;
    std::vector<Vec> predicted;
    std::vector<double> reverse(voxels.size(), INFINITY);
    CellIndex index;
    index.reset(voxels.size());
    std::unordered_map<uint64_t, Vec> shifts;
    for (size_t i = 0; i < tracks.size(); ++i)
      if (assigned[i] >= 0)
        shifts[tracks[i].value.id] = groups[assigned[i]].center - tracks[i].measured;
    for (size_t k = 0; k < voxels.size(); ++k) {
      const auto &old = voxels[k];
      Vec motion = old.velocity * std::min(.12, time - old.last);
      if (shifts.count(old.group)) {
        Vec step = shifts[old.group];
        double w = .65 * std::exp(-cv::norm(step - motion) / .10);
        motion += w * (step - motion);
      }
      predicted.push_back(old.point + motion);
      index.insert(cell(predicted.back(), gate), k);
    }
    size_t serial = 0;
    for (size_t i = 0; i < tracks.size(); ++i)
      if (assigned[i] >= 0) {
        const auto &pts = groups[assigned[i]].points;
        int count = std::min(cfg.samples, int(pts.size()));
        for (int m = 0; m < count; ++m, ++serial) {
          const auto &obs = pts[m * pts.size() / count];
          std::array<Choice, 4> best{};
          int n = 0;
          neighbors(cell(obs.point, gate), [&](Cell key) {
            index.visit(key, [&](size_t k) {
              const auto &old = voxels[k];
              Vec d = predicted[k] - obs.point;
              if (d.dot(d) > gate * gate) {
                ++diag.outsideGate;
                return;
              }
              double color = old.appearance.difference(obs.appearance);
              if (color > .35) {
                ++diag.appearanceRejected;
                return;
              }
              double cost = d.dot(d) + .004 * color +
                            std::pow((old.color - obs.color) * .00065, 2) +
                            .0005 * (old.group != tracks[i].value.id) +
                            .002 * std::max(0., time - old.last - dt);
              if (cost >= gate * gate) {
                ++diag.outsideGate;
                return;
              }
              reverse[k] = std::min(reverse[k], cost);
              int j = n;
              while (j && best[j - 1].cost > cost) {
                if (j < 4)
                  best[j] = best[j - 1];
                --j;
              }
              if (j < 4) {
                best[j] = {cost, k, serial, &obs};
                n = std::min(n + 1, 4);
              }
            });
          });
          for (int j = 0; j < n; ++j)
            proposals.push_back(best[j]);
        }
      }
    const Observation *last = nullptr;
    for (auto &c : proposals) {
      c.mutual = c.obs != last && c.cost == reverse[c.old];
      last = c.obs;
    }
    std::sort(proposals.begin(), proposals.end(), [](const auto &a, const auto &b) {
      if (a.mutual != b.mutual)
        return a.mutual;
      return std::tie(a.cost, a.serial, a.old) < std::tie(b.cost, b.serial, b.old);
    });
    std::vector<bool> taken(voxels.size());
    for (const auto &c : proposals) {
      if (taken[c.old] || assignments.count(c.obs)) {
        ++diag.contested;
        continue;
      }
      assignments[c.obs] = c.old;
      taken[c.old] = true;
      diag.mutual += c.mutual;
    }
  }
  CellIndex local;
  for (size_t i = 0; i < tracks.size(); ++i) {
    Track &tr = tracks[i];
    auto &v = tr.value;
    if (assigned[i] < 0) {
      v.state = time - tr.last <= cfg.coast ? State::Predicted : State::Lost;
      v.confidence *= .75;
      v.rotationValid = false;
      if (time - tr.last <= cfg.coast + 1.)
        out.push_back(v);
      continue;
    }
    auto &g = groups[assigned[i]];
    v.appearance.observe(colors[assigned[i]], .20);
    bool initial = tr.last == time;
    v.state = initial ? State::Discovered : State::Tracking;
    Vec before = tr.measured;
    if (!initial) {
      Vec innovation = g.center - v.position;
      v.velocity += innovation * (.16 / (time - tr.last));
      v.position += innovation * .78;
    }
    v.confidence = std::min(1., .55 + g.points.size() * .005);
    tr.last = time;
    tr.measured = g.center;
    v.voxelIDs.clear();
    Vec delta = g.center - before;
    const auto &prior = members[v.id];
    local.reset(prior.size());
    for (auto it = prior.rbegin(); it != prior.rend(); ++it)
      local.insert(cell(voxels[*it].point + delta, gate), *it);
    // Distribute a bounded sample across the component rather than taking one face.
    auto &pts = g.points;
    int count = std::min(cfg.samples, int(pts.size()));
    std::vector<Vec> from, to;
    int textured = 0;
    for (int m = 0; m < count; m++) {
      auto &obs = pts[m * pts.size() / count];
      double best = gate * gate;
      size_t chosen = voxels.size();
      if (cfg.localAssociation) {
        auto it = assignments.find(&obs);
        if (it != assignments.end())
          chosen = it->second;
      } else
        neighbors(cell(obs.point, gate), [&](Cell key) {
          local.visit(key, [&](size_t k) {
            auto &old = voxels[k];
            // Frame time strictly increases. An update this frame consumes the voxel.
            if (old.last == time)
              return;
            Vec diff = old.point + delta - obs.point;
            double distance = diff.dot(diff);
            if (distance >= best)
              return;
            double color = (old.color - obs.color) * .00065;
            double cost =
                distance + color * color + .0025 * old.appearance.difference(obs.appearance);
            if (cost < best) {
              best = cost;
              chosen = k;
            }
          });
        });
      if (chosen == voxels.size()) {
        voxels.push_back({nextVoxel++, v.id, obs.point, v.velocity, double(obs.color), .5, time,
                          obs.appearance});
      } else {
        auto &old = voxels[chosen];
        if (time - old.last <= dt * 1.1 && obs.texture > 15 &&
            std::abs(old.color - obs.color) < 32) {
          from.push_back(old.point);
          to.push_back(obs.point);
        }
        old.velocity = old.velocity * .6 + (obs.point - old.point) * (.4 / (time - old.last));
        if (cfg.localAssociation)
          old.group = v.id;
        old.point = obs.point;
        old.last = time;
        old.color = obs.color;
        old.appearance.observe(obs.appearance, .45);
        old.confidence = std::min(1., old.confidence + .12);
        diag.correspondences++;
      }
      if (obs.texture > 32)
        textured++;
      v.voxelIDs.push_back(voxels[chosen].id);
    }
    v.rotationValid = false;
    v.angularVelocity = {};
    if (initial) {
      tr.origin = g.center;
      for (int k = 0; k < count; k++)
        tr.reference.push_back(pts[k * pts.size() / count]);
    } else if (textured >= 8 && textured * 4 >= count) {
      auto rotation = rigid(from, to);
      if (rotation && cfg.icp) {
        // A second nearest-neighbour fit around the first rigid transform.
        Vec a = mean(from), b = mean(to);
        std::vector<Vec> refined;
        for (auto q : from) {
          Vec target = (*rotation) * (q - a) + b;
          auto best = std::min_element(to.begin(), to.end(), [&](Vec x, Vec y) {
            return cv::norm(x - target) < cv::norm(y - target);
          });
          refined.push_back(*best);
        }
        rotation = rigid(from, refined);
      }
      if (rotation) {
        Vec omega;
        cv::Rodrigues(*rotation, omega);
        if (cv::norm(omega) < .55) {
          Mat proposal = (*rotation) * v.rotation;
          // Correct accumulated frame-to-frame error against a fixed local reference.
          // Color helps distinguish neighboring surface patches on the same plane.
          std::vector<Vec> anchor, target;
          constexpr double limit = .045;
          const bool indexed = pts.size() >= 128 && tr.reference.size() >= 32;
          if (indexed) {
            local.reset(pts.size());
            for (size_t k = pts.size(); k-- > 0;)
              local.insert(cell(pts[k].point, limit), k);
          }
          for (auto &sample : tr.reference) {
            if (sample.texture < 24)
              continue;
            Vec offset = sample.point - tr.origin;
            Vec aim = g.center + proposal * offset;
            double bestCost = limit * limit;
            const Observation *winner = nullptr;
            auto consider = [&](const Observation &point) {
              Vec diff = point.point - aim;
              double distance = diff.dot(diff);
              if (distance > bestCost)
                return;
              double color = .001 * (sample.color - point.color);
              double cost =
                  distance + color * color + .0025 * sample.appearance.difference(point.appearance);
              // Preserve the first point in input order on ties across cells.
              if (cost < bestCost || (cost == bestCost && winner && &point < winner)) {
                winner = &point;
                bestCost = cost;
              }
            };
            if (indexed)
              neighbors(cell(aim, limit),
                        [&](Cell key) { local.visit(key, [&](size_t k) { consider(pts[k]); }); });
            else
              for (auto &point : pts)
                consider(point);
            if (winner) {
              anchor.push_back(offset);
              target.push_back(winner->point);
            }
          }
          if (auto absolute = rigid(anchor, target);
              absolute && anchor.size() >= tr.reference.size() / 4) {
            Vec adjustment;
            cv::Rodrigues((*absolute) * proposal.t(), adjustment);
            if (cv::norm(adjustment) < .15)
              proposal = *absolute;
          }
          cv::Rodrigues(proposal * v.rotation.t(), omega);
          v.rotation = proposal;
          v.angularVelocity = omega / dt;
          v.rotationValid = true;
        }
      }
    }
    out.push_back(v);
  }
  std::erase_if(tracks, [&](auto &t) { return time - t.last > cfg.coast + 1.; });
  for (auto &v : voxels)
    if (v.last < time)
      v.confidence *= .85;
  std::erase_if(voxels,
                [&](auto &v) { return time - v.last > cfg.coast + .15 || v.confidence < .1; });
  diag.activeVoxels = voxels.size();
  return out;
}
} // namespace vvt
