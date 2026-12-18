#include "vvt/volume.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>
#include <unordered_map>

namespace vvt {
namespace {
constexpr int minPoints = 4;
constexpr double patchRadius = .09;
constexpr double regionContext = .90;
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

VolumeMarkers::VolumeMarkers(size_t count, std::vector<Selection> regions, MarkerOptions config)
    : options(config), selections(std::move(regions)), automatic(count),
      calibration(config.standingFrames ? CalibrationState::Collecting
                                        : CalibrationState::Disabled) {
  if (config.experiment < 1 || config.experiment > 6)
    throw std::invalid_argument("Invalid V6 experiment");
  if (config.stage < 1 || config.stage > 6)
    throw std::invalid_argument("V5 stage must be 1 through 6");
  if (!config.regionVoxels.empty() &&
      (config.standingFrames || config.regionVoxels.size() != selections.size()))
    throw std::invalid_argument("Require one voxel pick per region without standing calibration");
  if (config.standingFrames < 0 || config.standingFrames > 300)
    throw std::invalid_argument("Invalid calibration interval");
  if (count > 64 || selections.size() > 64 || count + selections.size() == 0)
    throw std::invalid_argument("Invalid volume marker count");
  for (const auto &s : selections)
    if (!std::isfinite(cv::norm(s.center)) || !std::isfinite(s.radius) || s.radius <= 0)
      throw std::invalid_argument("Invalid volume selection");
  markers.resize(count + selections.size());
  if ((config.mode == VolumeMode::V5 && config.stage == 6 && config.cooperation) ||
      (sixth(5) && config.peers != PeerPolicy::Independent)) {
    links.resize(markers.size() * (markers.size() - 1) / 2);
    assistedUntil.resize(markers.size(), -INFINITY);
  }
  for (size_t i = 0; i < markers.size(); ++i) {
    markers[i].id = i + 1;
    markers[i].state = State::Lost;
    patches.emplace_back(i < count ? patchRadius : selections[i - count].radius);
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
  // Start centrally, then spread over the volume. Reject isolated stereo
  // points.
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
  if (!options.regionVoxels.empty()) {
    for (size_t j = 0; j < selections.size(); ++j) {
      auto &pick = options.regionVoxels[j];
      if (!pick)
        continue;
      auto found = std::find_if(cloud.begin(), cloud.end(), [&](auto v) { return v->id == *pick; });
      if (found == cloud.end()) {
        pick.reset();
        continue;
      }
      auto &m = markers[automatic + j];
      m.position = (*found)->position;
      m.appearance = (*found)->appearance;
    }
    return;
  }
  // Locate the standing calibration once using the upper band, away from low
  // clutter.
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

const std::vector<VirtualTracker> &VolumeMarkers::update(double time,
                                                         const std::vector<VoxelSnapshot> &snapshot,
                                                         const CameraRig *rig,
                                                         const FrameSet *frames) {
  const bool memory = options.mode == VolumeMode::V5 || sixth();
  const bool admission = (memory && options.stage == 6) || sixth();
  const bool cameras = memory && options.stage >= 4 && rig && frames;
  if (cameras && (frames->time != time || frames->frames.size() != rig->cameras.size()))
    throw std::invalid_argument("Mismatched marker views");
  if (cameras)
    for (auto &view : frames->frames)
      if (!view.gray.empty() &&
          (view.gray.type() != CV_8UC1 || view.gray.size() != cv::Size(rig->width, rig->height)))
        throw std::invalid_argument("Invalid marker image");
  if (!std::isfinite(time) || time <= previous)
    throw std::invalid_argument("Unordered volume marker frames");
  double elapsed = time - previous;
  double dt = std::min(.15, elapsed);
  previous = time;
  Cloud cloud;
  std::unordered_map<uint64_t, const VoxelSnapshot *> byID;
  for (const auto &v : snapshot)
    if (v.age == 0 && v.confidence > 0) {
      cloud.push_back(&v);
      byID.emplace(v.id, &v);
    }
  if (sixth()) {
    spatial = cloud;
    std::sort(spatial.begin(), spatial.end(), [](auto a, auto b) {
      return a->position[0] < b->position[0] || (a->position[0] == b->position[0] && a->id < b->id);
    });
    if (cameras && sixth(6))
      pyramid(*frames);
  }
  bool first = !initialized;
  if (first) {
    if (cloud.size() < minPoints) {
      for (auto &id : options.regionVoxels)
        id.reset();
      if (calibration == CalibrationState::Collecting && ++collected >= options.standingFrames)
        calibration = CalibrationState::Rejected;
      return markers;
    }
    initialize(cloud);
    initialized = true;
  }
  if (eighth())
    registerEnvelope(cloud, time, first);
  const bool enhanced = options.mode != VolumeMode::V1;
  const bool guarded = memory || options.mode == VolumeMode::V4;
  bool standing = calibration == CalibrationState::Collecting;
  bool validPose = !standing || !enhanced || calibrate(cloud);
  std::vector<Vec> shifts;
  for (size_t i = 0; i < markers.size(); ++i) {
    auto &m = markers[i];
    auto &patch = patches[i];
    if (i >= placed && i < automatic)
      continue;
    if (i >= automatic && !options.regionVoxels.empty() && !options.regionVoxels[i - automatic])
      continue;
    patch.evidence = {};
    if (memory) {
      patch.evidence.keyframes = int(patch.memory.references.size());
      patch.evidence.extent = patch.extent;
      patch.evidence.cells = int(patch.memory.cells.size());
      if (!first)
        patch.memory.age += dt;
      patch.evidence.elapsed = patch.memory.age;
    }
    patch.recovered = false;
    Mat priorRotation = m.rotation;
    m.rotationValid = false;
    m.angularVelocity = {};
    m.voxelIDs.clear();
    if (i >= automatic && ((enhanced && calibration == CalibrationState::Rejected) || !validPose)) {
      m.state = State::Lost;
      m.confidence = 0;
      continue;
    }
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
      if (agree >= minPoints && 2 * agree > int(shifts.size())) {
        patch.evidence.idMotion = shift;
        patch.evidence.idAgreement = double(agree) / shifts.size();
        if (sixth(3)) {
          double w = .72 * patch.evidence.idAgreement /
                     (1 + 8 * std::max(0., cv::norm(shift - step) - .04));
          step = (1 - w) * step + w * cap(shift, .20);
        } else
          step = .28 * step + .72 * cap(shift, .20);
      }
    }
    if (enhanced && standing && i >= automatic)
      step = {};
    Vec point = m.position + step;
    if (sixth(6) && !standing && cv::norm(m.velocity) > 1.5)
      point += cap(patch.memory.acceleration * (.5 * dt * dt), .022);
    if (enhanced && patch.confirm > 0)
      point = patch.pending + (guarded ? patch.pendingStep : Vec{});
    const bool region = i >= automatic;
    // Compare the local centroid with its previous offset from the marker.
    // Pulling towards the centroid itself would slide even a stationary patch
    // along a nonuniform surface. Learn the offset again after each update.
    auto centroid = [&](double gate, bool fit = false) {
      const bool wide = gate == patch.extent && !fit;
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
    bool newSeed = !std::isfinite(patch.last);
    bool placing = enhanced && standing && region;
    if (placing) {
      // Stay near the estimated center rather than a single visible face.
      point += cap(centroid(gate, true), .022);
    } else if (newSeed) {
      if (region && options.regionVoxels.empty())
        for (int pass = 3; pass >= 0; --pass)
          point += centroid(gate + .04 * pass, true);
    } else {
      // A wider matching color field captures tangential motion on flat
      // surfaces where nearest-neighbor ID shifts underestimate translation.
      Vec prior = point;
      point += cap(centroid(patch.extent) - patch.context, .12) * .85;
      point += cap(centroid(gate) - patch.bias, .06) * .85;
      // A small fixed restoring term limits tangential slip without replacing
      // the local velocity estimate with the center of the visible surface.
      if (guarded && !region && patch.extent > .4)
        point += cap(centroid(gate) - patch.initialBias, .04) * .025;
      if (guarded && region && patch.extent < .4)
        point += cap(centroid(gate), .04) * .20;
      patch.evidence.centroidMotion = point - prior;
      if (memory && options.stage >= 2 && !patch.interrupted) {
        point += localMotion(patch, cloud, point, time);
        if (cameras)
          point += cameraMotion(patch, m.position, point, *rig, *frames);
      }
    }
    if (sixth(6) && options.cameraRecovery && cameras && patch.interrupted && patch.confirm > 0)
      point += cameraMotion(patch, patch.pending, point, *rig, *frames);
    if (ninth() && !newSeed && !placing)
      point = transport(patch, m, point, time);
    double score = 1.;
    if (enhanced && !newSeed && !placing) {
      auto begin = std::chrono::steady_clock::now();
      score = refine(i, cloud, point, dt, time - patch.last);
      if (sixth()) {
        double ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin)
                .count();
        if (patch.interrupted)
          patch.evidence.recoveryMs = ms;
        else
          patch.evidence.registrationMs = ms;
      }
    }
    if (eighth() && envelope.valid && patch.anchor && !newSeed && !placing) {
      // Return to the immutable material coordinate even after a partial turn.
      Vec candidate = envelope.center + envelope.axes * *patch.anchor;
      int count = 0;
      for (auto v : cloud) {
        if (cv::norm(v->position - candidate) <= patch.radius &&
            patch.seed.difference(v->appearance) < .25 && ++count >= minPoints)
          break;
      }
      if (count >= minPoints) {
        patch.evidence.anchorResidual = cv::norm(point - candidate);
        point = candidate;
        patch.evidence.rigidSupport = true;
        score = std::max(score, .65);
        // Local rotation was fitted at the free hypothesis, not this position.
        m.rotationValid = false;
        m.angularVelocity = {};
        patch.evidence.rotationObserved = false;
      }
    }
    Cloud support;
    Vec rgb{};
    int painted = 0;
    // Keep an extra shell for continuing sparse tracks. Never use these
    // points for placement, recovery, or when the core has enough support.
    Cloud shell;
    double radius = patch.radius + (region ? .04 : 0.);
    bool extend = ninth() && !newSeed && !placing && !patch.interrupted &&
                  !patch.evidence.ambiguous && patch.evidence.views >= 2 && score > .25;
    for (auto v : cloud) {
      double distance = cv::norm(point - v->position);
      if (distance > radius + (extend ? .022 : 0.) ||
          m.appearance.difference(v->appearance) > .48)
        continue;
      if (enhanced && region && standing) {
        // Assign shared support to the closer selection during calibration
        // only.
        bool closer = false;
        for (size_t j = automatic; j < markers.size(); ++j)
          if (j != i &&
              cv::norm(markers[j].position - v->position) < cv::norm(point - v->position)) {
            closer = true;
            break;
          }
        if (closer)
          continue;
      }
      if (enhanced && !newSeed && patch.seed.difference(v->appearance) > .46)
        continue;
      if (admission && !newSeed && !placing && !compatible(patch, *v, point)) {
        ++patch.evidence.rejected;
        continue;
      }
      if (distance > radius) {
        if (patch.seed.difference(v->appearance) < .16)
          shell.push_back(v);
        continue;
      }
      support.push_back(v);
      patch.samples.emplace_back(v->id, v->position);
      if (v->appearance.valid) {
        rgb += Vec(v->appearance.rgb);
        ++painted;
      }
    }
    if (patch.samples.size() >= 2 && patch.samples.size() < minPoints) {
      for (auto v : shell) {
        support.push_back(v);
        patch.samples.emplace_back(v->id, v->position);
        if (patch.samples.size() == minPoints)
          break;
      }
    }
    bool accepted = patch.samples.size() >= minPoints && score > 0;
    // A thin visible edge can keep a previously attached point measured,
    // but cannot seed a selection or by itself confirm a return.
    if (ninth() && !accepted && !newSeed && !placing && !patch.interrupted &&
        patch.samples.size() == 3 && score > .25 && !patch.evidence.ambiguous &&
        (patch.evidence.views >= 2 || patch.evidence.agreeing >= 2))
      accepted = true;
    if (eighth() && patch.interrupted && accepted && options.recovery && !placing && !newSeed &&
        !patch.evidence.rigidSupport) {
      // Spatial continuity alone cannot validate a return on a broad
      // surface. Require a stronger lead if the last attachment was suspect.
      auto &ev = patch.evidence;
      double margin = ev.alternateCost - ev.bestCost;
      if ((patch.extent > .4 && patch.memory.suspicion > .55 && ev.original < .80) ||
          (ev.hypotheses > 1 && margin < .10 && ev.original < .68) ||
          (ev.views == 1 && ev.original < .70)) {
        accepted = false;
        ev.returnRejected = true;
      }
    }
    if (enhanced && patch.interrupted && options.recovery && !newSeed && !placing) {
      if (!accepted)
        patch.confirm = 0;
      else {
        Vec delta = point - patch.pending;
        if (patch.confirm &&
            (cv::norm(delta) > .15 ||
             (guarded && patch.confirm >= 2 && cv::norm(delta - patch.pendingStep) > .065)))
          patch.confirm = 0;
        patch.pendingStep = patch.confirm ? delta : Vec{};
        patch.pending = point;
        const int need = sixth(4) && time - patch.last > .30 ? 5 : 3;
        accepted = ++patch.confirm >= need;
        patch.evidence.recovery = std::min(1., double(patch.confirm) / need);
        patch.recovered = accepted;
      }
    }
    if (accepted) {
      if (standing && region) {
        if (!patch.stable || cv::norm(point - patch.calibrated) < .075) {
          patch.calibrated = (patch.calibrated * patch.stable + point) / (patch.stable + 1.);
          ++patch.stable;
        }
      }
      for (auto &[id, p] : patch.samples)
        m.voxelIDs.push_back(id);
      if (memory) {
        auto &mem = patch.memory;
        mem.working =
            sixth() ? capture(spread(support, point, 48), point, 48) : capture(support, point);
        if (newSeed) {
          if (admission) {
            patch.seed = m.appearance;
            if (sixth()) {
              verify(patch, cloud, point);
              mem.references.push_back(mem.working);
              mem.checkpointTime = time;
              patch.evidence.keyframes = 1;
              patch.evidence.materialState = MaterialState::Trusted;
            } else
              confirmed(patch, cloud, point);
          }
          remember(patch, cloud, point, time);
        } else {
          const bool safe = sixth() ? (!placing && protect(patch, m, point, score, time))
                                    : !placing && !patch.recovered && !patch.evidence.ambiguous &&
                                          !patch.evidence.drift && score >= .57 &&
                                          patch.evidence.original >= .45;
          mem.consistent = safe ? mem.consistent + 1 : 0;
          Cloud verified, core;
          if (admission) {
            if (patch.recovered || elapsed > .10 || patch.evidence.ambiguous) {
              mem.observed.clear();
              mem.earlier.clear();
            }
            verified = sixth() ? verify(patch, cloud, point) : confirmed(patch, cloud, point);
            for (auto v : support)
              if (std::find(verified.begin(), verified.end(), v) != verified.end())
                core.push_back(v);
            patch.evidence.provisional = int(support.size() - core.size());
          }
          if (mem.consistent >= 3 && (!admission || core.size() >= minPoints)) {
            if (admission) {
              mem.working =
                  sixth() ? capture(spread(core, point, 48), point, 48) : capture(core, point);
              if (sixth())
                checkpoint(patch, m, time);
              remember(patch, verified, point, time);
              rgb = {};
              painted = 0;
              for (auto v : core)
                if (v->appearance.valid) {
                  rgb += Vec(v->appearance.rgb);
                  ++painted;
                }
            } else
              remember(patch, cloud, point, time);
            patch.recent = mem.working;
            patch.evidence.updated = true;
            mem.consistent = 0;
          }
        }
      }
      if ((!memory || newSeed || patch.evidence.updated) && painted >= minPoints &&
          (!enhanced ||
           (score >= .5 && !patch.evidence.ambiguous && !(guarded && patch.recovered))))
        m.appearance.observe({cv::Vec3b(rgb / double(painted)), true}, .04);
      patch.bias = centroid(gate);
      if (guarded && newSeed) {
        // Restrict compact islands of material to exclude distant lookalikes.
        int inner = 0, outer = 0;
        for (auto v : cloud)
          if (m.appearance.difference(v->appearance) < .18) {
            double d = cv::norm(v->position - point);
            inner += d < .21;
            outer += d < .39;
          }
        patch.extent = inner >= 4 && outer < inner * 1.35 ? .34 : region ? regionContext : .60;
        // A small selection beside the occupied lower boundary should not
        // follow a distant surface just because it has the same color.
        if (placing && patch.boundary)
          patch.extent = .34;
      }
      patch.context = centroid(patch.extent);
      m.state = std::isfinite(patch.last) ? State::Tracking : State::Discovered;
      Vec oldVelocity = m.velocity;
      if (m.state == State::Tracking)
        m.velocity =
            .4 * m.velocity +
            .6 * cap((point - m.position) / (patch.recovered ? time - patch.last : dt), 6.);
      if (placing)
        m.velocity = {};
      if (sixth(6))
        patch.memory.acceleration =
            patch.recovered
                ? Vec{}
                : .65 * patch.memory.acceleration + .35 * cap((m.velocity - oldVelocity) / dt, 30.);
      if (ninth()) {
        auto &mem = patch.memory;
        auto &ev = patch.evidence;
        bool reliable = ev.materialState == MaterialState::Trusted && !placing &&
                        !patch.recovered && !ev.conflict && !ev.rollback;
        mem.reliable = reliable ? mem.reliable + 1 : 0;
        if (newSeed || mem.reliable >= 2) {
          Vec velocity{};
          if (!newSeed && time - mem.trustedTime <= .15) {
            Vec observed = cap((point - mem.trusted.position) / (time - mem.trustedTime), 6.);
            velocity = .35 * mem.trusted.velocity + .65 * observed;
          }
          mem.trusted = {point, velocity, score};
          mem.trustedTime = time;
          mem.trustedView = mem.working;
          ev.promoted = true;
        }
      }
      m.position = point;
      m.confidence = std::min(1., patch.samples.size() / 12.);
      if (enhanced) {
        if (newSeed) {
          patch.seed = m.appearance;
          if (eighth() && first && envelope.valid)
            patch.anchor = envelope.axes.t() * (point - envelope.center);
          patch.initialBias = patch.bias;
          patch.original = memory ? patch.memory.working : capture(support, point);
          patch.recent = patch.original;
        } else if (!memory && score >= .48 && !patch.recovered && !patch.evidence.ambiguous) {
          patch.recent = capture(support, point);
          patch.evidence.updated = true;
        }
        m.confidence *= score;
        patch.evidence.rawConfidence = m.confidence;
        patch.history.push_back({point, m.velocity, m.confidence});
        if (patch.history.size() > 8)
          patch.history.pop_front();
        if (memory && options.stage >= 5 && !newSeed && !placing)
          m.confidence = calibratedConfidence(patch, m.confidence);
        if (sixth()) {
          patch.evidence.measurement = m.confidence;
          if (newSeed)
            patch.evidence.identity = m.confidence;
          if (patch.evidence.rotationObserved)
            patch.memory.orientation = m.rotation;
          else
            m.rotation = patch.memory.orientation;
        }
        patch.interrupted = false;
        patch.confirm = 0;
      }
      patch.last = time;
    } else {
      patch.samples.clear();
      patch.memory.consistent = 0;
      patch.memory.reliable = 0;
      patch.memory.averaging = false;
      patch.memory.peakRisk = 0;
      patch.memory.observed.clear();
      patch.memory.earlier.clear();
      patch.interrupted = true;
      m.rotation = priorRotation;
      m.rotationValid = false;
      m.angularVelocity = {};
      m.state = time - patch.last <= .20 ? State::Predicted : State::Lost;
      if (sixth())
        patch.evidence.materialState = patch.confirm                 ? MaterialState::Confirming
                                       : m.state == State::Predicted ? MaterialState::Predicting
                                                                     : MaterialState::Searching;
      if (m.state == State::Predicted)
        m.position += step;
      m.velocity *= .65;
      m.confidence = 0;
    }
  }
  if (ninth()) {
    previousIds.clear();
    for (auto v : cloud)
      previousIds.insert(v->id);
  }
  if (sixth(5) && options.peers == PeerPolicy::Output)
    published = markers;
  if (!links.empty() && !standing) {
    auto before = std::chrono::steady_clock::now();
    cooperate(cloud, time, elapsed);
    if (sixth())
      for (auto &p : patches)
        p.evidence.cooperationMs =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - before)
                .count() /
            patches.size();
  }
  if (sixth(6)) {
    if (cameras)
      oldLevels.swap(levels);
    else
      oldLevels = {};
  }
  if (cameras) {
    previousViews.resize(frames->frames.size());
    for (size_t j = 0; j < previousViews.size(); ++j)
      frames->frames[j].gray.copyTo(previousViews[j]);
  } else
    previousViews.clear();
  if (standing && ++collected == options.standingFrames) {
    bool ready = true;
    for (size_t i = automatic; i < markers.size(); ++i)
      ready &= patches[i].stable * 3 >= options.standingFrames * 2;
    calibration = ready ? CalibrationState::Accepted : CalibrationState::Rejected;
  }
  return sixth(5) && options.peers == PeerPolicy::Output ? published : markers;
}
} // namespace vvt
