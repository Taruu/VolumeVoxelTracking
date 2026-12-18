#include "decoder.hpp"
#include "vvt/spheres.hpp"
#include "vvt/volume.hpp"
#include <chrono>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <future>
#include <iostream>
#include <nlohmann/json.hpp>
#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>
using namespace vvt;
using json = nlohmann::json;
using Clock = std::chrono::steady_clock;
namespace {
// ru_maxrss may retain the Python launcher's pre-exec high water mark.
// Linux VmHWM describes only the current address space.
double peakMiB() {
  std::ifstream status("/proc/self/status");
  std::string line;
  while (std::getline(status, line))
    if (line.starts_with("VmHWM:"))
      return std::stod(line.substr(6)) / 1024.;
  throw std::runtime_error("Cannot measure replay VmHWM");
}
double elapsed(Clock::time_point t) {
  return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
}
json read(const std::filesystem::path &path) {
  std::ifstream file(path);
  return json::parse(file);
}
Vec vec(const json &a) { return {a.at(0), a.at(1), a.at(2)}; }
json array(Vec v) { return {v[0], v[1], v[2]}; }
json rgb(const Appearance &a) {
  if (!a.valid)
    return nullptr;
  return json::array({a.rgb[0], a.rgb[1], a.rgb[2]});
}
json serialize(const VirtualTracker &v) {
  Vec r;
  cv::Rodrigues(v.rotation, r);
  double angle = cv::norm(r);
  Vec xyz = angle > 0 ? r * (std::sin(angle / 2) / angle) : Vec{};
  static const char *names[] = {"discovered", "tracking", "predicted", "lost"};
  return {{"id", v.id},
          {"position", array(v.position)},
          {"velocity", array(v.velocity)},
          {"rotation_valid", v.rotationValid},
          {"rotation", {xyz[0], xyz[1], xyz[2], std::cos(angle / 2)}},
          {"angular_velocity", array(v.angularVelocity)},
          {"confidence", v.confidence},
          {"state", names[int(v.state)]},
          {"rgb", rgb(v.appearance)},
          {"voxel_count", v.voxelIDs.size()}};
}
TrackingConfig config(const json &c, std::string name) {
  std::vector<std::string> modes = {"rays",   "full",       "crop",  "cached",
                                    "sparse", "persistent", "hybrid"};
  auto it = std::find(modes.begin(), modes.end(), name);
  if (it == modes.end())
    throw std::invalid_argument("Unknown mode");
  TrackingConfig cfg;
  cfg.algorithm = Algorithm(it - modes.begin());
  cfg.voxel = c.at("voxel");
  cfg.tile = c.at("tile");
  cfg.block = c.at("block");
  cfg.refresh = c.at("refresh");
  cfg.threshold = c.at("threshold");
  cfg.minDepth = c.at("min_depth");
  cfg.maxDepth = c.at("max_depth");
  cfg.radius = c.at("radius");
  cfg.localAssociation = c.value("local_association", false);
  cfg.samples = c.at("samples");
  cfg.coast = c.at("coast");
  cfg.icp = c.at("icp");
  cfg.workers = c.value("workers", cfg.workers);
  for (auto &s : c.at("selections"))
    cfg.selections.push_back({vec(s.at("center")), s.at("radius")});
  return cfg;
}
} // namespace
int main(int argc, char **argv) try {
  if (argc != 5 && argc != 6)
    throw std::invalid_argument(
        "Usage: replay INPUT TRACKING.json MODE OUTPUT.jsonl [VOXELS.jsonl]");
  cv::setNumThreads(1);
  std::filesystem::path input = argv[1];
  auto meta = read(input / "rig.json");
  CameraRig rig{meta.at("width"), meta.at("height"), meta.at("background"), {}};
  auto &views = meta.at("cameras");
  std::vector<Decoder> streams(views.size());
  for (size_t j = 0; j < views.size(); j++) {
    auto &v = views[j];
    Mat R;
    for (int y = 0; y < 3; ++y)
      for (int x = 0; x < 3; ++x)
        R(y, x) = v.at("rows").at(y).at(x);
    rig.cameras.push_back(
        {vec(v.at("origin")), R, v.at("f"), v.at("cx"), v.at("cy"), v.at("baseline")});
    streams[j].open((input / (std::to_string(j) + ".avi")).string());
  }
  auto settings = read(argv[2]);
  bool useColor = settings.value("use_color", true);
  const bool logFit = settings.value("fit_diagnostics", false);
  const bool parallelDecode = settings.value("parallel_decode", false);
  const auto &timings = meta.at("timing");
  TrackingEngine engine(rig, config(settings, argv[3]));
  std::vector<VolumeMarkers> markers;
  std::vector<std::string> versions;
  const int perturb = settings.value("voxel_perturbation", 0);
  const bool timingOnly = settings.value("timing_only", false);
  const int order = settings.value("measurement_order", 0);
  if (settings.contains("volume_markers")) {
    if (settings.contains("spheres"))
      throw std::invalid_argument("Choose one marker model per replay");
    const auto &vol = settings.at("volume_markers");
    std::vector<Selection> regions;
    bool placed = vol.value("surface_picks", false);
    for (auto &s : vol.at("regions"))
      regions.push_back({placed ? Vec{} : vec(s.at("offset")), s.at("radius")});
    std::string mode = vol.value("mode", "v1");
    if (mode == "transport")
      versions = {"v1", "v8", "v9"};
    else if (mode == "continuity")
      versions = {"v1", "v7", "v8"};
    else if (mode == "precision")
      versions = {"v1", "v6", "v7"};
    else if (mode == "floor_test")
      versions = {"v6", "v6_floor", "v7_trim", "v7"};
    else if (mode == "material")
      versions = {"v1", "v5_6", "v6"};
    else if (mode == "policies")
      versions = {"v6_independent", "v6", "v6_output", "v6_persistent"};
    else if (mode == "cooperative" || mode == "links") {
      versions = {"v1", "v5", "v5_6"};
      if (mode == "links")
        versions.push_back("v5_local");
    } else if (mode == "memory" || mode == "stages") {
      versions = {"v1", "v4", "v5"};
      if (mode == "stages")
        versions.insert(versions.end(), {"v5_1", "v5_2", "v5_3", "v5_4"});
    } else if (mode == "all" || mode == "compare") {
      versions = {"v1", "v2", mode == "all" ? "v3" : "v4"};
      if (mode == "compare" && vol.value("ablation", false))
        versions.push_back("v4_raw");
    } else {
      versions = {mode};
    }
    for (auto &version : versions) {
      VolumeMode algorithm;
      if (version == "v1")
        algorithm = VolumeMode::V1;
      else if (version == "v2")
        algorithm = VolumeMode::V2;
      else if (version == "v3")
        algorithm = VolumeMode::V3;
      else if (version == "v4" || version == "v4_raw")
        algorithm = VolumeMode::V4;
      else if (version == "v9")
        algorithm = VolumeMode::V9;
      else if (version == "v8")
        algorithm = VolumeMode::V8;
      else if (version == "v7" || version == "v7_trim")
        algorithm = VolumeMode::V7;
      else if (version == "v6_floor" || version == "v6" || version == "v6_output" ||
               version == "v6_persistent" || version == "v6_independent" ||
               (version.size() == 4 && version.starts_with("v6_") && version[3] >= '1' &&
                version[3] <= '6'))
        algorithm = VolumeMode::V6;
      else if (version == "v5" || version == "v5_1" || version == "v5_2" || version == "v5_3" ||
               version == "v5_4" || version == "v5_6" || version == "v5_local")
        algorithm = VolumeMode::V5;
      else
        throw std::invalid_argument("Unknown volume mode");
      MarkerOptions options{algorithm, vol.value("standing_frames", 0),
                            version != "v4_raw" && vol.value("recovery", true)};
      if (algorithm == VolumeMode::V6 || algorithm == VolumeMode::V7 ||
          algorithm == VolumeMode::V8 || algorithm == VolumeMode::V9) {
        options.supportedCalibration = version == "v6_floor" || version == "v7" ||
                                       version == "v8" || version == "v9";
        options.experiment = version.size() == 4 ? version.back() - '0' : 6;
        options.peers = version == "v6_output"        ? PeerPolicy::Output
                        : version == "v6_persistent"  ? PeerPolicy::Persistent
                        : version == "v6_independent" ? PeerPolicy::Independent
                                                      : PeerPolicy::Search;
        options.cameraRecovery = vol.value("camera_recovery", true);
      }
      if (algorithm == VolumeMode::V5)
        options.stage = version.size() == 4 ? version.back() - '0' : 5;
      if (version == "v5_local") {
        options.stage = 6;
        options.cooperation = false;
      }
      if (placed)
        for (auto &s : vol.at("regions")) {
          auto &id = s.at("voxel_id");
          options.regionVoxels.push_back(id.is_null() ? std::nullopt
                                                      : std::optional{id.get<uint64_t>()});
        }
      markers.emplace_back(vol.at("automatic").get<size_t>(), regions, options);
    }
  }
  std::unique_ptr<FloatingSpheres> spheres;
  SphereSetup calibration;
  if (settings.contains("spheres")) {
    auto &g = settings.at("spheres");
    if (g.contains("exclude_direction"))
      calibration.excludeDirection = vec(g.at("exclude_direction"));
    if (g.contains("extent_offset"))
      calibration.extentOffset = vec(g.at("extent_offset"));
    for (auto &node : g.at("nodes"))
      calibration.nodes.push_back({node.at(0), {node.at(1), node.at(2), node.at(3)}, node.at(4)});
    calibration.links = g.at("links").get<std::vector<std::pair<int, int>>>();
    calibration.braces = g.at("braces").get<std::vector<std::pair<int, int>>>();
    spheres = std::make_unique<FloatingSpheres>(calibration);
  }
  std::ofstream out(argv[4]);
  out.exceptions(std::ios::badbit | std::ios::failbit);
  std::ofstream vox;
  if (argc == 6) {
    vox.exceptions(std::ios::badbit | std::ios::failbit);
    vox.open(argv[5]);
  }
  FrameSet frames;
  SphereDiagnostics fit;
  frames.frames.resize(views.size());
  std::vector<cv::Mat> decoded(views.size());
  int n = meta.at("frames");
  double fps = meta.at("fps");
  if (n <= rig.background || fps <= 0)
    throw std::invalid_argument("Invalid sequence length");
  for (int i = 0; i < n; ++i) {
    frames.time = i / fps;
    auto cpu = std::clock();
    auto start = Clock::now();
    auto decodeView = [&](size_t j) {
      const auto &timing = timings.at(j).at(i);
      auto &f = frames.frames[j];
      f.exposure = timing.at("t");
      if (!streams[j].read(decoded[j], useColor ? &f.bgr : nullptr) ||
          decoded[j].size() != cv::Size(rig.width, rig.height))
        throw std::runtime_error("Invalid or truncated input");
      if (timing.at("present").get<bool>())
        f.gray = decoded[j];
      else {
        f.gray.release();
        f.bgr.release();
      }
    };
    if (parallelDecode) {
      // Each camera has an independent FFV1 decoder. Join this entire set
      // before tracking, including on an exception from any camera.
      std::vector<std::future<void>> pending;
      pending.reserve(streams.size() - 1);
      for (size_t j = 1; j < streams.size(); ++j)
        pending.push_back(std::async(std::launch::async, decodeView, j));
      decodeView(0);
      for (auto &view : pending)
        view.get();
    } else {
      for (size_t j = 0; j < streams.size(); ++j)
        decodeView(j);
    }
    double decode = elapsed(start);
    auto engineCpu = std::clock();
    auto algorithmStart = Clock::now();
    auto result = engine.process(frames);
    auto markerStart = Clock::now();
    // A matched comparison shares decoding and voxel reconstruction. Time
    // each independent update including its own snapshot, rotating order.
    struct Measurement {
      const std::vector<VirtualTracker> *points;
      double ms, cpu;
    };
    const auto sharedEnd = std::clock();
    std::vector<Measurement> measured(markers.size());
    for (size_t j = 0; j < markers.size(); ++j) {
      size_t k = (i + j + order) % markers.size();
      auto before = std::clock();
      auto stamp = Clock::now();
      static const std::vector<VirtualTracker> empty;
      const auto &pts = [&]() -> const std::vector<VirtualTracker> & {
        if (i < settings.at("volume_markers").value("start_frame", 0))
          return empty;
        auto cloud = engine.snapshot();
        if (perturb && i >= 36 && i < 72) {
          if (perturb <= 2) {
            for (auto &v : cloud)
              if (perturb == 1 || v.id % 2 == 0)
                v.id += uint64_t(i / 6) << 40;
          } else {
            std::erase_if(cloud,
                          [&](auto &v) { return perturb == 3 ? v.id % 2 == 0 : v.id % 4 != 0; });
          }
        }
        return markers[k].update(frames.time, cloud, &rig, &frames);
      }();
      measured[k] = {&pts, elapsed(stamp), (std::clock() - before) * 1000. / CLOCKS_PER_SEC};
    }
    const auto *anchors =
        spheres ? &spheres->update(frames.time, engine.snapshot(), logFit ? &fit : nullptr)
                : nullptr;
    double markerMs = elapsed(markerStart);
    double algo = elapsed(algorithmStart), total = elapsed(start);
    auto cpuEnd = std::clock();
    double cpuMs = (cpuEnd - cpu) * 1000. / CLOCKS_PER_SEC;
    double engineCpuMs = (cpuEnd - engineCpu) * 1000. / CLOCKS_PER_SEC;
    auto &d = result.diagnostics;

    json trackers = json::array();
    for (auto &v : result.trackers)
      trackers.push_back(serialize(v));
    json row = {{"frame", i},
                {"t", frames.time},
                {"trackers", trackers},
                {"discovery", d.discovery},
                {"decode_ms", decode},
                {"algorithm_ms", algo},
                {"total_ms", total},
                {"cpu_ms", cpuMs},
                {"engine_cpu_ms", engineCpuMs},
                {"rss_mb", peakMiB()},
                {"filter_ms", d.filterMs},
                {"stereo_ms", d.stereoMs},
                {"voxel_ms", d.voxelMs},
                {"association_ms", d.associationMs},
                {"samples", d.samples},
                {"pair_observations", d.pairObservations},
                {"pair_workers", d.pairWorkers},
                {"voxels", d.activeVoxels},
                {"correspondences", d.correspondences},
                {"tiles", d.tiles},
                {"foreground_tiles", d.foregroundTiles},
                {"cache_hits", d.cacheHits},
                {"skipped", d.skipped},
                {"match_pixels", d.matchPixels},
                {"candidates", d.candidates}};
    if (settings.value("local_association", false))
      row["association"] = {{"mutual", d.mutual},
                            {"contested", d.contested},
                            {"appearance", d.appearanceRejected},
                            {"gate", d.outsideGate}};
    for (size_t j = 0; j < markers.size(); ++j) {
      auto &entry = markers.size() == 1 ? row : row["variants"][versions[j]];
      const auto &measurement = measured[j];
      entry["marker_ms"] = measurement.ms;
      entry["algorithm_ms"] =
          std::chrono::duration<double, std::milli>(markerStart - algorithmStart).count() +
          measurement.ms;
      entry["total_ms"] =
          std::chrono::duration<double, std::milli>(markerStart - start).count() + measurement.ms;
      entry["engine_cpu_ms"] = (sharedEnd - engineCpu) * 1000. / CLOCKS_PER_SEC + measurement.cpu;
      entry["cpu_ms"] = (sharedEnd - cpu) * 1000. / CLOCKS_PER_SEC + measurement.cpu;
      if (timingOnly)
        continue;
      static const char *states[] = {"disabled", "collecting", "accepted", "rejected"};
      entry["calibration"] = states[int(markers[j].status())];
      entry["volume_markers"] = json::array();
      for (const auto &v : *measurement.points) {
        json marker = serialize(v);
        auto actual = [&](auto ids) {
          if (perturb)
            for (auto &id : ids)
              id &= (uint64_t(1) << 40) - 1;
          return ids;
        };
        marker["support_ids"] = actual(v.voxelIDs);
        const bool material =
            versions[j].starts_with("v6") || versions[j].starts_with("v7") || versions[j] == "v8" || versions[j] == "v9";
        marker["recovered"] = markers[j].recovered(v.id - 1);
        if (versions[j] == "v4" || versions[j] == "v4_raw" || versions[j].starts_with("v5") ||
            material) {
          const auto &ev = markers[j].evidence(v.id - 1);
          marker["evidence"] = {
              {"id_motion", array(ev.idMotion)}, {"centroid_motion", array(ev.centroidMotion)},
              {"best_cost", ev.bestCost},        {"alternate_cost", ev.alternateCost},
              {"ambiguous", ev.ambiguous},       {"updated", ev.updated}};
          if (versions[j].starts_with("v5") || material) {
            marker["memory"] = {
                {"cells", ev.cells},           {"groups", ev.groups},
                {"agreement", ev.agreement},   {"drift", ev.drift},
                {"original_fit", ev.original}, {"hypotheses", ev.hypotheses},
                {"views", ev.views},           {"raw_confidence", ev.rawConfidence},
                {"extent", ev.extent},         {"estimated_speed", cv::norm(v.velocity)},
                {"elapsed", ev.elapsed}};
            if (material) {
              static const char *names[] = {"trusted", "uncertain", "predicting", "searching",
                                            "confirming"};
              marker["material"] = {{"mode", names[int(ev.materialState)]},
                                    {"measurement", ev.measurement},
                                    {"identity", ev.identity},
                                    {"recovery", ev.recovery},
                                    {"registration_error_m", ev.uncertainty},
                                    {"trend", ev.trend},
                                    {"rollback", ev.rollback},
                                    {"keyframes", ev.keyframes},
                                    {"candidates", ev.candidates},
                                    {"learned", actual(ev.learned)},
                                    {"registration_ms", ev.registrationMs},
                                    {"recovery_ms", ev.recoveryMs},
                                    {"cooperation_ms", ev.cooperationMs}};
              if (versions[j] == "v9") {
                marker["motion"] = {{"arrival", array(ev.arrivalMotion)},
                                    {"protected", array(ev.protectedMotion)},
                                    {"proposal", array(ev.proposedMotion)},
                                    {"arrivals", ev.arrivals},
                                    {"agreement_count", ev.agreeing},
                                    {"retained", ev.idAgreement > 0},
                                    {"protected_valid", ev.protectedValid},
                                    {"trusted_age", ev.trustedAge},
                                    {"promoted", ev.promoted},
                                    {"conflict", ev.conflict}};
              }
              if (versions[j] == "v8" || versions[j] == "v9") {
                marker["material"]["rigid_support"] = ev.rigidSupport;
                marker["material"]["anchor_residual_m"] = ev.anchorResidual;
                marker["material"]["return_rejected"] = ev.returnRejected;
              }
              if (versions[j].starts_with("v7") || versions[j] == "v8" || versions[j] == "v9") {
                marker["material"]["drift_risk"] = ev.driftRisk;
                marker["material"]["reference_rejected"] = ev.referenceRejected;
              }
            }
            if (material || versions[j] == "v5_6" || versions[j] == "v5_local")
              marker["cooperation"] = {
                  {"links", ev.links},         {"provisional", ev.provisional},
                  {"rejected", ev.rejected},   {"admitted", ev.admitted},
                  {"neighbors", ev.neighbors}, {"correction", array(ev.correction)}};
          }
        }
        entry["volume_markers"].push_back(std::move(marker));
      }
    }
    if (anchors) {
      row["sphere_ms"] = markerMs;
      if (logFit)
        row["fit"] = {{"fresh", fit.fresh},
                      {"kept", fit.kept},
                      {"reset", fit.reset},
                      {"seed", fit.seed},
                      {"attempted", fit.attempted}};
      static const char *names[] = {"discovered", "tracking", "predicted", "lost"};
      for (size_t k = 0; k < anchors->size(); k++) {
        auto &a = anchors->at(k);
        row["spheres"][calibration.nodes[k].name] = {{"position", array(a.position)},
                                                     {"velocity", array(a.velocity)},
                                                     {"state", names[int(a.state)]},
                                                     {"rgb", rgb(a.appearance)},
                                                     {"support", a.support}};
        if (logFit) {
          auto &node = row["spheres"][calibration.nodes[k].name];
          node["start"] = fit.start.empty() ? json(nullptr) : array(fit.start[k]);
          node["support_ids"] = fit.supportIDs[k];
          node["weight"] = fit.weight[k];
          node["residual_m"] = fit.weight[k] > 0 ? json(fit.residual[k]) : json(nullptr);
        }
      }
    }
    if (argc == 6) {
      json cloud = json::array();
      for (auto &v : engine.snapshot())
        cloud.push_back({v.id, v.group, v.position[0], v.position[1], v.position[2], v.confidence,
                         v.age, rgb(v.appearance)});
      vox << cloud.dump() << '\n';
    }
    out << row.dump() << '\n';
  }
  for (auto &s : streams) {
    cv::Mat m;
    if (s.read(m))
      throw std::runtime_error("Extra video frame");
  }
  out.close();
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
