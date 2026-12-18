#include "internal.hpp"
#include "vvt/volume.hpp"
#include <algorithm>
#include <cmath>

namespace vvt {
namespace {
Vec limited(Vec d, double limit) { return d * (limit / std::max(limit, cv::norm(d))); }
// PCA of the local surface. Use the normal only if the two tangential directions
// have enough spread to distinguish a surface from a line.
template <class Points> Vec normal(const Points &cloud, Vec origin) {
  Mat scatter = Mat::zeros();
  Vec sum{};
  int n = 0;
  for (auto v : cloud) {
    Vec d = v->position - origin;
    if (d.dot(d) > .0064)
      continue;
    sum += d;
    scatter += d * d.t();
    ++n;
  }
  if (n < 5)
    return {};
  scatter -= Mat(sum * sum.t()) * (1. / n);
  Vec values;
  Mat axes;
  cv::eigen(scatter, values, axes);
  if (values[1] < .0001 || values[2] > .5 * values[1])
    return {};
  return {axes(2, 0), axes(2, 1), axes(2, 2)};
}
} // namespace

bool VolumeMarkers::calibrate(const Cloud &cloud) {
  if (cloud.size() < 20)
    return false;
  double floor = INFINITY, top = -INFINITY;
  for (auto v : cloud) {
    floor = std::min(floor, v->position[1]);
    top = std::max(top, v->position[1]);
  }
  if (sixth() && options.supportedCalibration.value_or(seventh())) {
    // Sparse lower surfaces can occupy less than one percentile. Keep the
    // extreme when it belongs to a local surface, discarding isolated returns.
    floor = INFINITY;
    top = -INFINITY;
    for (auto v : cloud) {
      double y = v->position[1];
      if (y >= floor && y <= top)
        continue;
      int neighbors = 0;
      for (auto other : cloud) {
        Vec d = v->position - other->position;
        if (d.dot(d) <= .075 * .075 && ++neighbors == 4) {
          floor = std::min(floor, y);
          top = std::max(top, y);
          break;
        }
      }
    }
  } else if (sixth() && cloud.size() >= 100) {
    std::vector<double> heights;
    for (auto v : cloud)
      heights.push_back(v->position[1]);
    std::sort(heights.begin(), heights.end());
    const size_t trim = heights.size() / 100;
    floor = heights[trim];
    top = heights[heights.size() - 1 - trim];
  }
  if (top - floor < .6)
    return false;
  Vec upper{};
  int count = 0;
  for (auto v : cloud)
    if (v->position[1] > top - .43) {
      upper += v->position;
      ++count;
    }
  if (count < 6)
    return false;
  upper /= double(count);
  // Principal horizontal axis across the upper cloud, oriented towards +X.
  double xx = 0, zz = 0, xz = 0;
  for (auto v : cloud) {
    Vec d = v->position - upper;
    if (v->position[1] < top - .6 || d.dot(d) > .36)
      continue;
    xx += d[0] * d[0];
    zz += d[2] * d[2];
    xz += d[0] * d[2];
  }
  double yaw = .5 * std::atan2(2 * xz, xx - zz);
  Vec side(std::cos(yaw), 0, std::sin(yaw)), forward(-side[2], 0, side[0]);
  Vec origin = upper - Vec(0, 0, .065);
  origin[1] = floor + .85;
  for (size_t j = 0; j < selections.size(); ++j) {
    auto s = selections[j];
    Vec seed = origin + side * s.center[0] + forward * (s.center[2] + .08) + Vec(0, s.center[1], 0);
    auto &p = patches[automatic + j];
    auto &m = markers[automatic + j];
    // A lower boundary is often sparsely sampled. Select the dominant
    // appearance across the whole low band, not the densest point at its top.
    p.boundary =
        options.supportedCalibration.value_or(seventh()) && seed[1] - floor < 1.5 * s.radius;
    // Prefer locally consistent material around each neutral seed.
    double best = 0;
    Appearance color;
    for (auto a : cloud) {
      Vec d = a->position - seed;
      if (d.dot(d) > s.radius * s.radius * 1.6)
        continue;
      if (p.boundary && a->position[1] - floor > s.radius)
        continue;
      double weight = 0;
      for (auto b : cloud) {
        if (p.boundary) {
          Vec r = b->position - seed;
          if (r.dot(r) < s.radius * s.radius * 1.6 && b->position[1] - floor < s.radius)
            weight += 1. / (1 + 20 * a->appearance.difference(b->appearance));
          continue;
        }
        Vec delta = b->position - a->position;
        if (delta.dot(delta) < .0049)
          weight += 1. / (1 + 12 * a->appearance.difference(b->appearance));
      }
      weight /= 1 + (p.boundary ? .15 : 2.) * d.dot(d) / (s.radius * s.radius);
      if (weight > best) {
        best = weight;
        color = a->appearance;
      }
    }
    if (best > 0 && (!p.stable || p.seed.difference(color) < .2))
      m.appearance = color;
    if (p.boundary && best > 0) {
      Vec sum{};
      int n = 0;
      for (auto b : cloud) {
        Vec d = b->position - seed;
        if (d.dot(d) < 2 * s.radius * s.radius && b->position[1] - floor < s.radius &&
            m.appearance.difference(b->appearance) < .15) {
          sum += b->position;
          ++n;
        }
      }
      if (n >= 4)
        seed = .35 * seed + .65 * sum / n;
    }
    m.position = p.stable ? (seed + p.calibrated * p.stable) / (p.stable + 1.) : seed;
  }
  return true;
}

VolumeMarkers::Template VolumeMarkers::capture(const Cloud &cloud, Vec point, size_t capacity) {
  Template model;
  size_t count = std::min(capacity, cloud.size());
  for (size_t i = 0; i < count; ++i) {
    auto v = cloud[i * cloud.size() / count];
    model.push_back({v->id, v->position - point, normal(cloud, v->position), v->appearance});
  }
  return model;
}

VolumeMarkers::Fit VolumeMarkers::fit(const Template &model, const Cloud &cloud, Vec point,
                                      double gate, bool rotate) {
  Fit best;
  if (model.empty() || cloud.size() < 4)
    return best;
  Vec offset{};
  Mat R = Mat::eye();
  for (int pass = 0; pass < (rotate ? 3 : 1); ++pass) {
    std::vector<Vec> from, to;
    std::vector<uint64_t> used;
    Vec residual{};
    double weight = 0, errors = 0, colors = 0;
    for (auto &feature : model) {
      Vec guess = R * feature.offset + offset;
      double cost = gate * gate;
      const VoxelSnapshot *match = nullptr;
      for (auto v : cloud) {
        Vec d = v->position - point - guess;
        double d2 = d.dot(d);
        if (d2 >= gate * gate)
          continue;
        double color = feature.color.difference(v->appearance);
        if (color > .38)
          continue;
        double merit = (d2 + .004 * color) * (v->id == feature.id ? .35 : 1.);
        if (merit < cost) {
          cost = merit;
          match = v;
        }
      }
      if (!match || std::find(used.begin(), used.end(), match->id) != used.end())
        continue;
      Vec target = match->position - point;
      Vec d = target - guess;
      double distance = cv::norm(d);
      double agreement = 1. / (1 + 8 * feature.color.difference(match->appearance));
      double w = agreement / std::max(1., distance / .025);
      Vec n = R * feature.normal;
      // Robust point-to-plane residual with a tangential point-to-point term.
      residual += w * (d + .5 * (d.dot(n) * n - d * n.dot(n)));
      weight += w;
      errors += distance;
      colors += agreement;
      used.push_back(match->id);
      if (distance <= .045) {
        from.push_back(feature.offset);
        to.push_back(target);
      }
    }
    if (used.size() < 3)
      break;
    double error = errors / used.size();
    Fit trial;
    trial.shift = offset + residual / weight;
    trial.pairs = int(used.size());
    trial.residual = error;
    trial.score =
        (.55 * used.size() / model.size() + .45 * colors / used.size()) * std::exp(-error / .085);
    if (!rotate || from.size() < 6 || from.size() * 2 < model.size()) {
      if (!pass)
        best = trial;
      break;
    }
    auto turn = rigid(from, to);
    if (!turn) {
      if (!pass)
        best = trial;
      break;
    }
    Vec shift{};
    for (size_t i = 0; i < from.size(); ++i)
      shift += to[i] - *turn * from[i];
    shift /= double(from.size());
    double rms = 0;
    for (size_t i = 0; i < from.size(); ++i) {
      Vec d = to[i] - shift - *turn * from[i];
      rms += d.dot(d);
    }
    rms = std::sqrt(rms / from.size());
    // Reject featureless planar fits and excessive rotations.
    Mat spread = Mat::zeros();
    Vec mean{};
    for (auto f : from)
      mean += f;
    mean /= double(from.size());
    for (auto f : from) {
      Vec d = f - mean;
      spread += d * d.t();
    }
    Vec eig;
    cv::eigen(spread, eig);
    if (rms > .012 || eig[2] < .035 * eig[0] || cv::trace(*turn) < 2.72) {
      if (!pass)
        best = trial;
      break;
    }
    trial.rotation = *turn;
    trial.shift = shift;
    best = trial;
    R = *turn;
    offset = shift;
    if (rms < 1.e-6)
      break;
  }
  return best;
}

double VolumeMarkers::refine(size_t i, const Cloud &cloud, Vec &point, double dt, double gap) {
  auto &p = patches[i];
  auto &m = markers[i];
  bool missing = p.interrupted;
  double travel = cv::norm(m.velocity) * dt;
  double extra = std::min(.15, travel * .7 + std::max(0., gap - dt) * .4);
  double reach = p.radius + .08 + extra;
  Cloud nearby;
  for (auto v : cloud) {
    Vec d = v->position - point;
    if (d.dot(d) < reach * reach && p.seed.difference(v->appearance) < .45)
      nearby.push_back(v);
  }
  double gate = std::min(.12, .068 + extra * .45);
  Template oriented;
  if (sixth(2)) {
    oriented = p.original;
    for (auto &f : oriented) {
      f.offset = p.memory.orientation * f.offset;
      f.normal = p.memory.orientation * f.normal;
    }
  }
  const auto &anchor = sixth(2) ? oriented : p.original;
  const bool rotation = sixth(2) && !missing && !p.memory.quarantine && !p.memory.suspicion;
  Fit fixed =
      fit(anchor, nearby, point, gate, (options.mode == VolumeMode::V3 && !missing) || rotation);
  if (sixth(2))
    p.evidence.uncertainty = fixed.pairs ? fixed.residual : 1.;
  Fit recent = fit(p.recent, nearby, point, gate, false);
  bool memory = options.mode == VolumeMode::V5 || sixth();
  bool multi = memory && options.stage >= 3 && options.recovery;
  if (options.mode == VolumeMode::V4 || memory) {
    bool island = p.extent < .4;
    // Compare independent motion hypotheses before adapting either appearance
    // or geometry. Keep a runner-up only for spatially distinct locations.
    struct Match {
      Vec center;
      Fit original, recent;
      double score;
    };
    const auto &last = p.history.back();
    Vec coast = last.position + limited(last.velocity * std::min(gap, .22), .65);
    Vec prior =
        missing ? (p.confirm ? p.pending + p.pendingStep : coast) : m.position + m.velocity * dt;
    std::vector<Match> matches;
    matches.reserve(12);
    auto propose = [&](Vec center, Fit a, Fit b) {
      double innovation = cv::norm(center - prior);
      double continuity = std::exp(-innovation / (.085 + travel));
      double value = .48 * a.score + .32 * b.score + .20 * continuity;
      if (sixth(4) && missing && a.pairs >= 3) {
        double retained = a.score;
        for (const auto &ref : p.memory.references)
          retained = std::max(retained, fit(ref, nearby, center, gate, false).score);
        value = .85 * value + .15 * retained;
      }
      matches.push_back({center, a, b, value});
    };
    propose(point, fixed, recent);
    auto test = [&](Vec at) {
      for (const auto &candidate : matches)
        if (cv::norm(candidate.center - at) < (sixth(5) ? .006 : .042))
          return;
      Cloud local;
      for (auto v : cloud) {
        Vec d = v->position - at;
        if (d.dot(d) < reach * reach && p.seed.difference(v->appearance) < .45)
          local.push_back(v);
      }
      propose(at, fit(anchor, local, at, gate, false), fit(p.recent, local, at, gate, false));
    };
    test(prior);
    if (ninth()) {
      if (p.evidence.protectedValid && (missing || p.evidence.conflict || fixed.score < .46))
        test(m.position + p.evidence.protectedMotion);
      if (p.evidence.agreeing >= 2 && !p.evidence.conflict && fixed.score < .50)
        test(m.position + p.evidence.proposedMotion);
    }
    if (sixth(5) && options.peers == PeerPolicy::Search && cv::norm(p.memory.proposal) > 0) {
      test(prior + p.memory.proposal);
      p.memory.proposal = {};
    }
    if (multi && (missing || fixed.score < .50 || p.evidence.groups < 2)) {
      for (const auto &h : p.memory.hypotheses)
        test(h.position + h.step);
    }
    if (missing && options.recovery) {
      test(m.position);
      for (auto v : cloud) {
        if (matches.size() >= 12)
          break;
        if (p.seed.difference(v->appearance) > .15 ||
            cv::norm(v->position - prior) > .18 + std::min(.35, gap))
          continue;
        Vec at = v->position - p.initialBias;
        if (std::none_of(matches.begin(), matches.end(),
                         [&](const Match &q) { return cv::norm(q.center - at) < .095; }))
          test(at);
      }
    } else if (travel > .05) {
      test(m.position + m.velocity * dt * 1.5);
      test(m.position + p.evidence.idMotion);
    }
    if (multi) {
      // Propagate only distinct paths. Never carry observations across a blank frame.
      std::vector<Hypothesis> next;
      for (auto &q : matches) {
        if (q.original.pairs < 3 || q.original.score < .28)
          continue;
        Hypothesis path{q.center, limited(q.center - m.position, .16), q.score, 1};
        double nearest = .075;
        for (const auto &h : p.memory.hypotheses) {
          Vec delta = q.center - h.position;
          double deviation = cv::norm(delta - h.step);
          if (deviation >= nearest || cv::norm(delta) > .20)
            continue;
          nearest = deviation;
          path.step = delta;
          path.observations = std::min(h.observations + 1, 5);
          path.score = .65 * q.score + .35 * h.score;
        }
        if (path.observations > 1)
          q.score = .8 * q.score + .2 * path.score + .035 * (1 - nearest / .075);
        next.push_back(path);
      }
      std::stable_sort(next.begin(), next.end(),
                       [](const auto &a, const auto &b) { return a.score > b.score; });
      p.memory.hypotheses.clear();
      for (auto &h : next) {
        if (std::none_of(p.memory.hypotheses.begin(), p.memory.hypotheses.end(),
                         [&](const auto &q) { return cv::norm(h.position - q.position) < .06; }))
          p.memory.hypotheses.push_back(h);
        if (p.memory.hypotheses.size() == (sixth(4) ? 4u : 3u))
          break;
      }
      p.evidence.hypotheses = int(p.memory.hypotheses.size());
    }
    const auto &best = *std::max_element(matches.begin(), matches.end(),
                                         [](auto &a, auto &b) { return a.score < b.score; });
    double runner = 0;
    for (auto &q : matches)
      if (cv::norm(q.center - best.center) > .075)
        runner = std::max(runner, q.score);
    auto &ev = p.evidence;
    ev.bestCost = 1 - best.score;
    ev.alternateCost = 1 - runner;
    ev.ambiguous = runner > 0 && best.score - runner < .02;
    if (sixth(4) && missing) {
      ev.ambiguous |= runner > 0 && best.score - runner < .065;
      ev.original = best.original.score;
      ev.recovery = std::clamp(best.score - runner, 0., 1.);
      if (options.recovery &&
          (best.original.score < .48 + std::min(.15, gap * .16) || best.recent.score < .32 ||
           best.original.pairs < 4 || (ev.views >= 2 && cv::norm(best.center - point) > .09)))
        return 0;
    }
    if (missing && options.recovery) {
      if (multi) {
        // With a longer gap require stronger identity evidence. Pending
        // observations can continue only along a consistent path.
        double threshold = .39 + std::min(.105, gap * .28);
        if (best.original.score < threshold || best.score < .43 ||
            (gap > .25 && p.confirm >= 2 &&
             std::none_of(p.memory.hypotheses.begin(), p.memory.hypotheses.end(), [&](auto &h) {
               return h.observations >= 3 && cv::norm(best.center - h.position) < .06;
             })))
          return 0;
      }
      if (ev.ambiguous || best.original.score < (island ? .30 : .40) || best.recent.score < .20 ||
          best.original.pairs < 3 || cv::norm(best.center - prior) > .22 + travel)
        return 0;
      point = best.center;
      fixed = best.original;
      recent = best.recent;
    } else if (best.score > matches.front().score + .14) {
      point = best.center;
      fixed = best.original;
      recent = best.recent;
    }
  } else if (missing && options.recovery && fixed.score < .33) {
    // Test separated, appearance-compatible candidates against the frozen seed.
    Cloud tested;
    for (auto v : cloud) {
      if (tested.size() >= 12)
        break;
      if (p.seed.difference(v->appearance) > .16 ||
          cv::norm(v->position - point) > .22 + std::min(.55, gap))
        continue;
      if (std::any_of(tested.begin(), tested.end(),
                      [&](auto q) { return cv::norm(q->position - v->position) < .09; }))
        continue;
      tested.push_back(v);
      Cloud local;
      for (auto q : cloud)
        if (cv::norm(q->position - v->position) < p.radius + .06 &&
            p.seed.difference(q->appearance) < .35)
          local.push_back(q);
      auto candidate = fit(p.original, local, v->position, gate, false);
      if (candidate.score > fixed.score + .05) {
        point = v->position;
        fixed = candidate;
        recent = fit(p.recent, local, point, gate, false);
      }
    }
  }
  if (memory) {
    p.evidence.original = fixed.score;
    p.evidence.drift = fixed.score < .42 || recent.score - fixed.score > .19 ||
                       cv::norm(point - m.position - m.velocity * dt) > .07 + travel * .5 ||
                       (p.evidence.groups >= 2 && p.evidence.agreement < .38);
  }
  if (missing && options.recovery && (fixed.score < .29 || fixed.pairs < 3))
    return 0;
  if (fixed.rotation && fixed.score > .58 && recent.score > .42 &&
      (!sixth() ||
       (!p.evidence.drift && !p.evidence.ambiguous && fixed.pairs >= 8 && fixed.residual < .017 &&
        fixed.score > .67 && std::any_of(anchor.begin(), anchor.end(), [&](const Feature &f) {
          return f.color.difference(anchor.front().color) > .025;
        })))) {
    if (sixth(2)) {
      fixed.rotation = (*fixed.rotation) * p.memory.orientation;
      p.evidence.rotationObserved = true;
    }
    Vec omega;
    cv::Rodrigues(*fixed.rotation * m.rotation.t(), omega);
    m.angularVelocity = omega / dt;
    m.rotation = *fixed.rotation;
    m.rotationValid = true;
  }
  Vec correction = (recent.score * recent.shift + fixed.score * fixed.shift) /
                   std::max(.01, recent.score + fixed.score);
  point += limited(correction, .055) * (missing ? .9 : (i < automatic ? .20 : .42));
  double inertia = std::exp(-cv::norm(point - m.position - m.velocity * dt) / (.09 + travel));
  double score = .40 * fixed.score + .38 * recent.score + .22 * inertia;
  if (!p.history.empty() && p.history.back().confidence > .55 && !missing) {
    const auto &last = p.history.back();
    double innovation = cv::norm(point - last.position - last.velocity * dt);
    score *= 1. - .15 * std::clamp((innovation - .04) / .16, 0., 1.);
  }
  return p.evidence.ambiguous ? score * .6 : score;
}
} // namespace vvt
