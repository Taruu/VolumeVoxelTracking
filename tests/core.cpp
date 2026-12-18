#include "../core/src/internal.hpp"
#include "vvt/spheres.hpp"
#include "vvt/volume.hpp"
#include <gtest/gtest.h>
#include <set>
using namespace vvt;
TEST(Geometry, RoundTrip) {
  Camera c{{0, 1.25, 2.8}, Mat(1, 0, 0, 0, -1, 0, 0, 0, -1), 819, 639.5, 359.5, .2};
  Vec p(.3, .7, 1.8);
  Vec q = c.project(p);
  EXPECT_GT(c.f * c.baseline / q[2], 128);
  EXPECT_LT(cv::norm(c.reconstruct(q[0], q[1], c.f * c.baseline / q[2]) - p), 1e-8);
}
namespace {
CameraRig testRig() {
  return {160,
          90,
          1,
          {{{0, 0, 0}, Mat::eye(), 125, 79.5, 44.5, .20},
           {{.2, 0, 0}, Mat::eye(), 125, 79.5, 44.5, .20}}};
}
FrameSet blank(double time) {
  return {time, {{cv::Mat::zeros(90, 160, CV_8U), time}, {cv::Mat::zeros(90, 160, CV_8U), time}}};
}
FrameSet target(double time) {
  auto f = blank(time);
  cv::Mat patch(32, 38, CV_8U);
  cv::RNG rng(457);
  rng.fill(patch, cv::RNG::UNIFORM, 75, 245);
  for (int j = 0; j < 2; j++)
    patch.copyTo(f.frames[j].gray(cv::Rect(66 - j * 10, 30, 38, 32)));
  return f;
}
} // namespace
TEST(Geometry, RejectUnrectified) {
  auto r = testRig();
  r.cameras[1].origin[1] = .1;
  EXPECT_THROW(TrackingEngine{r}, std::invalid_argument);
}
TEST(Engine, RejectWrongFramesAndReset) {
  TrackingEngine e(testRig());
  auto f = blank(0);
  e.process(f);
  EXPECT_THROW(e.process(f), std::invalid_argument);
  e.reset();
  EXPECT_TRUE(e.process(f).trackers.empty());
  f.frames.pop_back();
  f.time = .1;
  EXPECT_THROW(e.process(f), std::invalid_argument);
}
TEST(Stereo, KnownDisparityAndEmptyRoom) {
  for (auto mode : {Algorithm::Rays, Algorithm::Full, Algorithm::Crop, Algorithm::Cached,
                    Algorithm::Sparse, Algorithm::Persistent, Algorithm::Hybrid}) {
    TrackingConfig cfg;
    cfg.algorithm = mode;
    TrackingEngine e(testRig(), cfg);
    e.process(blank(0));
    ASSERT_TRUE(e.process(blank(.03)).trackers.empty());
    auto r = e.process(target(.06));
    ASSERT_FALSE(r.trackers.empty()) << int(mode);
    EXPECT_NEAR(r.trackers[0].position[2], 2.5, .09) << int(mode);
  }
}
TEST(Stereo, InvalidateEitherSideRefreshAndClear) {
  for (int side : {0, 1}) {
    TrackingConfig cfg;
    cfg.refresh = 3;
    TrackingEngine e(testRig(), cfg);
    e.process(blank(0));
    auto one = e.process(target(.03)), two = e.process(target(.06));
    ASSERT_FALSE(one.trackers.empty());
    ASSERT_FALSE(two.trackers.empty());
    EXPECT_EQ(one.trackers[0].id, two.trackers[0].id);
    EXPECT_GT(two.diagnostics.cacheHits, 0);
    EXPECT_GT(two.diagnostics.correspondences, 0);
    EXPECT_EQ(two.diagnostics.samples, 0);
    e.process(target(.09));
    EXPECT_GT(e.process(target(.12)).diagnostics.samples, 0);
    auto f = target(.15);
    f.frames[side].gray.at<uchar>(44, 80) = 1;
    EXPECT_GT(e.process(f).diagnostics.samples, 0);
    EXPECT_EQ(e.process(blank(.18)).trackers.at(0).state, State::Predicted);
    EXPECT_EQ(e.process(blank(.6)).trackers.at(0).state, State::Lost);
    EXPECT_TRUE(e.process(blank(2.)).trackers.empty());
    EXPECT_TRUE(e.snapshot().empty());
  }
}
TEST(Engine, MissingImageDoesNotReuseStaleMeasurements) {
  TrackingEngine e(testRig());
  e.process(blank(0));
  e.process(target(.03));
  auto f = target(.06);
  f.frames[0].gray.release();
  EXPECT_EQ(e.process(f).trackers.at(0).state, State::Predicted);
  EXPECT_GT(e.process(target(.09)).diagnostics.samples, 0);
}
TEST(Engine, ManualSelection) {
  TrackingConfig c;
  c.selections.push_back({{5, 0, 0}, .2});
  TrackingEngine e(testRig(), c);
  e.process(blank(0));
  EXPECT_TRUE(e.process(target(.03)).trackers.empty());
}
TEST(Estimation, RotationAndDegeneracy) {
  std::vector<Vec> a, b;
  Mat R;
  cv::Rodrigues(Vec(.05, .4, .6), R);
  for (int i = 0; i < 8; i++) {
    a.emplace_back(i % 2, i / 2 % 2, i / 4);
    b.push_back(R * a.back() + Vec(1, 2, 3));
  }
  ASSERT_TRUE(rigid(a, b));
  EXPECT_LT(cv::norm(*rigid(a, b) - R), 1.e-8);
  EXPECT_FALSE(rigid(std::vector<Vec>(8, Vec{}), b));
}
TEST(Estimation, NegativeCells) { EXPECT_EQ(cell(Vec(-.025, .01, -.11), .1), (Cell{-1, 0, -2})); }
TEST(Stereo, IndependentPairContributions) {
  auto rig = testRig();
  auto second = testRig().cameras;
  for (auto cam : second) {
    cam.origin[1] += .2;
    rig.cameras.push_back(cam);
  }
  auto pairSet = [](FrameSet a, const FrameSet &b) {
    a.frames.insert(a.frames.end(), b.frames.begin(), b.frames.end());
    return a;
  };
  TrackingEngine engine(rig);
  engine.process(pairSet(blank(0), blank(0)));
  auto both = engine.process(pairSet(target(.03), target(.03))).diagnostics;
  EXPECT_GT(both.pairObservations[0], 0);
  EXPECT_GT(both.pairObservations[1], 0);
  auto bOnly = engine.process(pairSet(blank(.06), target(.06))).diagnostics;
  EXPECT_EQ(bOnly.pairObservations[0], 0);
  EXPECT_GT(bOnly.pairObservations[1], 0);
  auto aOnly = engine.process(pairSet(target(.09), blank(.09))).diagnostics;
  EXPECT_GT(aOnly.pairObservations[0], 0);
  EXPECT_EQ(aOnly.pairObservations[1], 0);
}
TEST(Stereo, AutoUsesSecondWorkerOnlyForOverBudgetDualStereo) {
  auto rig = testRig();
  auto second = testRig().cameras;
  rig.cameras.insert(rig.cameras.end(), second.begin(), second.end());
  FrameSet four = blank(0);
  four.frames.resize(4);
  Pipeline automatic(rig, {});
  automatic.considerParallel(15);
  EXPECT_EQ(automatic.step(four).diagnostics.pairWorkers, 1);
  automatic.considerParallel(15.1);
  four.time = .03;
  EXPECT_EQ(automatic.step(four).diagnostics.pairWorkers, 2);
  automatic.considerParallel(4);
  four.time = .06;
  EXPECT_EQ(automatic.step(four).diagnostics.pairWorkers, 2);
  Pipeline single(testRig(), {});
  single.considerParallel(21);
  EXPECT_EQ(single.step(blank(0)).diagnostics.pairWorkers, 1);
}
TEST(Stereo, ParallelPairsMatchSerialThroughDropsAndReset) {
  auto rig = testRig();
  for (auto cam : testRig().cameras) {
    cam.origin[1] += .15;
    rig.cameras.push_back(cam);
  }
  auto duplicate = [](FrameSet frame) {
    auto other = frame.frames;
    frame.frames.insert(frame.frames.end(), other.begin(), other.end());
    return frame;
  };
  TrackingConfig cfg;
  cfg.workers = 3;
  EXPECT_THROW(TrackingEngine(rig, cfg), std::invalid_argument);
  for (auto mode : {Algorithm::Persistent, Algorithm::Full, Algorithm::Hybrid}) {
    cfg.algorithm = mode;
    cfg.block = 7;
    cfg.workers = 1;
    TrackingEngine serial(rig, cfg);
    cfg.workers = 2;
    TrackingEngine parallel(rig, cfg);
    auto incomplete = duplicate(blank(0));
    incomplete.frames[2].gray.release();
    parallel.process(incomplete);
    EXPECT_THROW(parallel.process(duplicate(target(.03))), std::invalid_argument);
    parallel.reset();
    for (int i = 0; i < 12; ++i) {
      auto frame = duplicate(i ? target(i * .03) : blank(0));
      if (i == 3 || i == 6)
        frame.frames[i == 3 ? 0 : 3].gray.release();
      auto a = serial.process(frame), b = parallel.process(frame);
      EXPECT_EQ(a.diagnostics.pairWorkers, 1);
      EXPECT_EQ(b.diagnostics.pairWorkers, 2);
      EXPECT_EQ(a.diagnostics.pairObservations, b.diagnostics.pairObservations);
      EXPECT_EQ(a.diagnostics.candidates, b.diagnostics.candidates);
      EXPECT_EQ(a.diagnostics.discovery, b.diagnostics.discovery);
      EXPECT_EQ(a.diagnostics.cacheHits, b.diagnostics.cacheHits);
      ASSERT_EQ(a.trackers.size(), b.trackers.size());
      for (size_t j = 0; j < a.trackers.size(); ++j) {
        EXPECT_EQ(a.trackers[j].id, b.trackers[j].id);
        EXPECT_EQ(a.trackers[j].voxelIDs, b.trackers[j].voxelIDs);
        EXPECT_EQ(a.trackers[j].position, b.trackers[j].position);
      }
      auto va = serial.snapshot(), vb = parallel.snapshot();
      ASSERT_EQ(va.size(), vb.size());
      if (i == 1 && mode >= Algorithm::Persistent)
        EXPECT_FALSE(va.empty());
      for (size_t j = 0; j < va.size(); ++j) {
        EXPECT_EQ(va[j].id, vb[j].id);
        EXPECT_EQ(va[j].position, vb[j].position);
        EXPECT_EQ(va[j].age, vb[j].age);
      }
    }
  }
}
TEST(Spheres, TranslationOcclusionAndReentry) {
  SphereSetup graph{{{"a", {0, 0, 0}, .06}, {"b", {.4, 0, 0}, .06}}, {{0, 1}}, {}};
  FloatingSpheres spheres(graph);
  std::vector<VoxelSnapshot> points;
  for (double x : {1., 1.4})
    for (int k = 0; k < 16; k++) {
      double a = k * CV_PI / 8;
      points.push_back({points.size(), 0, {x, .06 * std::cos(a), .06 * std::sin(a)}, 1, 0});
    }
  const auto &start = spheres.update(0, points);
  ASSERT_EQ(start.size(), 2u);
  EXPECT_EQ(start[0].state, State::Discovered);
  EXPECT_NEAR(start[1].position[0], 1.4, .001);
  for (auto &p : points)
    p.position[0] += .04;
  const auto &moved = spheres.update(.05, points);
  EXPECT_EQ(moved[1].state, State::Tracking);
  EXPECT_GT(moved[0].position[0], 1.);
  for (auto &p : points)
    p.age = .05;
  EXPECT_EQ(spheres.update(.1, points)[0].state, State::Predicted);
  EXPECT_EQ(spheres.update(.31, points)[0].state, State::Lost);
  for (auto &p : points) {
    p.age = 0;
    p.position[0] += 2;
  }
  const auto &back = spheres.update(.9, points);
  EXPECT_EQ(back[0].state, State::Discovered);
  EXPECT_NEAR(back[0].position[0], 3.04, .001);
  EXPECT_THROW(spheres.update(.9, points), std::invalid_argument);
  graph.links[0].second = 2;
  EXPECT_THROW(FloatingSpheres{graph}, std::invalid_argument);
}
namespace {
class PartialAcquisition : public ::testing::Test {
protected:
  SphereSetup graph{{{"root", {0, .8, 0}, .06},
                     {"left", {-.14, .4, 0}, .06},
                     {"right", {.14, .4, 0}, .06},
                     {"left_foot", {-.14, 0, 0}, .06},
                     {"right_foot", {.14, 0, 0}, .06}},
                    {{0, 1}, {0, 2}, {1, 3}, {2, 4}},
                    {},
                    {0, 1, 0},
                    {0, .35, 0}};
  std::vector<VoxelSnapshot> points;
  void ring(Vec center, uint64_t group = 1) {
    for (int k = 0; k < 24; ++k) {
      double angle = 2 * CV_PI * k / 24;
      Vec offset(.06 * std::cos(angle), 0, .06 * std::sin(angle));
      points.push_back({points.size(), group, center + offset, 1, 0});
    }
  }
  void subject(bool occluded = false) {
    for (size_t i = 0; i < graph.nodes.size() - size_t(occluded); ++i)
      ring(graph.nodes[i].center);
    ring({0, 1.5, 0});
  }
  void check(const char *source, size_t visible = 5) {
    FloatingSpheres body(graph);
    SphereDiagnostics fit;
    auto &poses = body.update(0, points, &fit);
    EXPECT_STREQ(fit.seed, source);
    for (size_t i = 0; i < poses.size(); ++i) {
      EXPECT_EQ(fit.supportIDs[i].size(), size_t(poses[i].support));
      if (i < visible) {
        EXPECT_EQ(poses[i].state, State::Discovered);
        EXPECT_LT(cv::norm(poses[i].position - graph.nodes[i].center), .03);
      } else {
        EXPECT_EQ(poses[i].state, State::Lost);
      }
    }
  }
};
} // namespace
TEST_F(PartialAcquisition, DistantBall) {
  subject();
  ring({2, .1, 0}, 2);
  check("group");
}
TEST_F(PartialAcquisition, ChairInSameGroup) {
  subject();
  for (int j = 1; j <= 7; ++j)
    ring({0, .4, -.1 * j});
  ring({0, .85, -.7});
  check("subset");
}
TEST_F(PartialAcquisition, OccludedFootWithDistantBall) {
  subject(true);
  ring({2, .1, 0}, 2);
  check("group", 4);
}
TEST_F(PartialAcquisition, ClutterAloneCannotAcquireGraph) {
  ring({-1, .1, 0}, 1);
  ring({1, .1, 0}, 2);
  check("extent", 0);
}
TEST(Spheres, PersistentLossWithFreshCloud) {
  SphereSetup graph{{{"root", {0, .8, 0}, .06},
                     {"left", {-.14, .4, 0}, .06},
                     {"right", {.14, .4, 0}, .06},
                     {"left_foot", {-.14, 0, 0}, .06},
                     {"right_foot", {.14, 0, 0}, .06}},
                    {{0, 1}, {0, 2}, {1, 3}, {2, 4}},
                    {}};
  graph.excludeDirection = {0, 1, 0};
  FloatingSpheres body(graph);
  std::vector<VoxelSnapshot> points;
  auto ring = [&](Vec center, int count) {
    for (int k = 0; k < count; ++k) {
      double angle = 2 * CV_PI * k / count;
      Vec offset(.06 * std::cos(angle), 0, .06 * std::sin(angle));
      points.push_back({points.size(), 0, center + offset, 1, 0});
    }
  };
  for (auto &node : graph.nodes)
    ring(node.center, 32);
  SphereDiagnostics fit;
  ASSERT_EQ(body.update(0, points, &fit).back().state, State::Discovered);
  EXPECT_STREQ(fit.reset, "initial");
  ASSERT_EQ(fit.start.size(), graph.nodes.size());
  EXPECT_LT(cv::norm(fit.start[0] - graph.nodes[0].center), 1.e-8);
  for (size_t i = 0; i < graph.nodes.size(); ++i) {
    ASSERT_EQ(fit.supportIDs.at(i).size(), 32u);
    for (size_t j = 0; j < 32; ++j)
      EXPECT_EQ(fit.supportIDs[i][j], i * 32 + j);
  }

  // One missing foot must not restart the rest of the graph.
  points.resize(points.size() - 32);
  for (int frame = 1; frame <= 12; ++frame) {
    auto &poses = body.update(frame / 30., points, &fit);
    EXPECT_FALSE(fit.attempted);
    for (size_t i = 0; i < 4; ++i) {
      EXPECT_EQ(poses[i].state, State::Tracking);
      EXPECT_LT(cv::norm(poses[i].position - graph.nodes[i].center), .03);
    }
  }
  EXPECT_EQ(body.update(13 / 30., points).back().state, State::Lost);

  // A compact distractor keeps the cloud fresh, but cannot support a graph.
  points.clear();
  ring({-1, 1.5, 0}, 16);
  int attempts = 0;
  double lastAttempt = -INFINITY;
  for (int frame = 14; frame < 33; ++frame) {
    double time = frame / 30.;
    for (auto &pose : body.update(time, points, &fit))
      EXPECT_EQ(pose.support, 0);
    EXPECT_EQ(fit.fresh, 16u);
    EXPECT_EQ(fit.kept, 0u);
    EXPECT_STREQ(fit.reset, "none");
    if (fit.attempted) {
      EXPECT_GE(time - 14 / 30., .10);
      EXPECT_GE(time - lastAttempt, .25);
      lastAttempt = time;
      ++attempts;
    }
  }
  EXPECT_GE(attempts, 2);

  // All surfaces now lie above the stale plane. Keep the distractor in view.
  Vec shift(1, 1, .2);
  for (auto &node : graph.nodes)
    ring(node.center + shift, 32);
  int recoveries = 0;
  for (int frame = 33; frame < 48; ++frame) {
    body.update(frame / 30., points, &fit);
    if (fit.attempted) {
      EXPECT_GE(frame / 30. - lastAttempt, .25);
      EXPECT_STREQ(fit.reset, "recovery");
      EXPECT_GT(fit.kept, 0u);
      for (size_t i = 0; i < graph.nodes.size(); ++i) {
        EXPECT_EQ(fit.supportIDs.at(i).size(), 32u);
        EXPECT_GT(fit.weight.at(i), 0);
        EXPECT_LT(fit.residual.at(i), .02);
      }
      ++recoveries;
    }
  }
  EXPECT_EQ(recoveries, 1);
  auto &back = body.update(48 / 30., points);
  for (size_t i = 0; i < back.size(); ++i) {
    EXPECT_EQ(back[i].state, State::Tracking);
    EXPECT_LT(cv::norm(back[i].position - graph.nodes[i].center - shift), .03);
  }
  body.update(49 / 30., {}, &fit);
  EXPECT_TRUE(fit.start.empty());
  for (auto &ids : fit.supportIDs)
    EXPECT_TRUE(ids.empty());
}
TEST(Color, StereoAppearanceAndFallback) {
  TrackingEngine engine(testRig());
  engine.process(blank(0));
  auto f = target(.03);
  for (auto &eye : f.frames)
    eye.bgr = cv::Mat(eye.gray.size(), CV_8UC3, cv::Scalar(40, 100, 216));
  auto tracks = engine.process(f).trackers;
  ASSERT_FALSE(tracks.empty());
  ASSERT_TRUE(tracks[0].appearance.valid);
  EXPECT_EQ(tracks[0].appearance.rgb, cv::Vec3b(216, 104, 40));
  auto cloud = engine.snapshot();
  ASSERT_FALSE(cloud.empty());
  EXPECT_EQ(cloud[0].appearance.rgb, cv::Vec3b(216, 104, 40));
  Appearance red{cv::Vec3b(190, 40, 20), true};
  EXPECT_DOUBLE_EQ(red.difference({cv::Vec3b(210, 60, 40), true}), 0);
  EXPECT_GT(red.difference({cv::Vec3b(20, 40, 190), true}), .9);
  EXPECT_EQ(red.difference({}), 0);
  f.time = .06;
  f.frames[0].bgr = f.frames[0].gray;
  EXPECT_THROW(engine.process(f), std::invalid_argument);
  engine.reset();
  engine.process(blank(0));
  engine.process(target(.03));
  auto gray = engine.snapshot();
  ASSERT_FALSE(gray.empty());
  EXPECT_FALSE(gray.front().appearance.valid);
}
TEST(Color, RejectConflictingSphereSupport) {
  FloatingSpheres body({{{"left", {0, 0, 0}, .06}, {"right", {.4, 0, 0}, .06}}, {{0, 1}}, {}});
  std::vector<VoxelSnapshot> points;
  for (double x : {0., .4})
    for (int k = 0; k < 12; k++)
      points.push_back({points.size(),
                        0,
                        {x, .06 * std::cos(k * CV_PI / 6), .06 * std::sin(k * CV_PI / 6)},
                        1,
                        0,
                        {{220, 40, 30}, true}});
  auto markers = body.update(0, points);
  EXPECT_TRUE(markers[0].appearance.valid);
  EXPECT_EQ(markers[1].state, State::Discovered);
  for (auto &point : points)
    point.appearance.rgb = {30, 50, 225};
  EXPECT_EQ(body.update(.05, points)[0].state, State::Predicted);
  EXPECT_EQ(body.update(.30, points)[1].state, State::Lost);
}
TEST(Spheres, PartialGraphIgnoresUnselectedSurface) {
  SphereSetup graph{{{"root", {0, 0, 0}, .06}, {"foot", {0, -.5, 0}, .06}}, {{0, 1}}, {}};
  graph.excludeDirection = {0, 1, 0};
  graph.extentOffset = {0, .15, 0};
  FloatingSpheres body(graph);
  std::vector<VoxelSnapshot> points;
  for (double y : {0., -.5, .30})
    for (int k = 0; k < 20; k++) {
      double a = k * CV_PI / 10;
      points.push_back({points.size(), 0, {.06 * std::cos(a), y, .06 * std::sin(a)}, 1, 0});
    }
  for (int i = 0; i < 20; i++) {
    auto &poses = body.update(i / 30., points);
    EXPECT_NEAR(poses[0].position[1], 0, .001);
    EXPECT_NEAR(poses[1].position[1], -.5, .001);
  }
  graph.excludeDirection[2] = NAN;
  EXPECT_THROW(FloatingSpheres{graph}, std::invalid_argument);
}

TEST(VolumeMarkers, StableOnUnevenSurfaceAndFollowsTranslation) {
  VolumeMarkers tracking(1);
  std::vector<VoxelSnapshot> points;
  for (int i = 0; i < 12; ++i)
    points.push_back({points.size(), 0, {.0006 * i * i, .01 * (i % 3), 0}, 1, 0});
  EXPECT_EQ(tracking.update(0, {})[0].state, State::Lost);
  auto seed = tracking.update(.1, points)[0];
  ASSERT_EQ(seed.state, State::Discovered);
  for (int i = 2; i < 42; ++i)
    EXPECT_LT(cv::norm(tracking.update(i * .1, points)[0].position - seed.position), 1e-8);

  Vec step(.03, 0, .01);
  for (auto &v : points) {
    v.position += step;
    v.id += 100; // Full ID churn
  }
  auto moved = tracking.update(4.2, points)[0];
  EXPECT_EQ(moved.id, seed.id);
  EXPECT_EQ(moved.state, State::Tracking);
  EXPECT_LT(cv::norm(moved.position - seed.position - step), .01);
  for (auto &v : points)
    v.age = .1;
  auto coast = tracking.update(4.3, points)[0];
  EXPECT_EQ(coast.state, State::Predicted);
  EXPECT_TRUE(coast.voxelIDs.empty());
  EXPECT_EQ(tracking.update(4.5, points)[0].state, State::Lost);
  EXPECT_THROW(tracking.update(4.5, points), std::invalid_argument);
}

TEST(VolumeMarkers, SelectionsLoseAndRecoverIndependently) {
  VolumeMarkers tracking(0, {{{-1, 0, 0}, .05}, {{1, 0, 0}, .05}});
  std::vector<VoxelSnapshot> points;
  for (double x : {-1., 1.})
    for (int i = 0; i < 16; ++i)
      points.push_back(
          {points.size(), 0, {x, .05 * cos(i * CV_PI / 8), .05 * sin(i * CV_PI / 8)}, 1, 0});
  auto start = tracking.update(0, points);
  ASSERT_EQ(start.size(), 2u);
  EXPECT_EQ(start[1].state, State::Discovered);
  for (auto &v : points)
    if (v.position[0] < 0)
      v.confidence = 0;
  auto partial = tracking.update(.3, points);
  EXPECT_EQ(partial[0].state, State::Lost);
  EXPECT_EQ(partial[1].state, State::Tracking);
  EXPECT_LT(cv::norm(partial[1].position - start[1].position), 1e-8);
  for (auto &v : points)
    v.confidence = 1;
  auto recovered = tracking.update(.4, points);
  EXPECT_EQ(recovered[0].state, State::Tracking);
  EXPECT_EQ(recovered[0].id, start[0].id);
  EXPECT_EQ(recovered[0].voxelIDs.size(), 16u);
  EXPECT_THROW(VolumeMarkers(0), std::invalid_argument);
  EXPECT_THROW(VolumeMarkers(0, {{{0, 0, 0}, NAN}}), std::invalid_argument);
}

namespace {
std::vector<VoxelSnapshot> patchCloud(bool flat = false) {
  std::vector<VoxelSnapshot> points;
  for (int i = 0; i < 12; ++i)
    points.push_back({points.size() + 1,
                      0,
                      {.02 * (i % 3 - 1), .02 * (i / 3 % 2), flat ? 0. : .026 * (i / 6)},
                      1,
                      0,
                      {{static_cast<uchar>(80 + 10 * i), 50, 180}, true}});
  return points;
}
} // namespace

TEST(VolumeMarkers, TemplateSurvivesReplacementAndConfirmsOnlyConsecutiveSupport) {
  VolumeMarkers tracking(1, {}, {VolumeMode::V2});
  auto cloud = patchCloud();
  auto seed = tracking.update(0, cloud)[0];
  Vec shift(.025, .01, -.015);
  for (auto &v : cloud) {
    v.position += shift;
    v.id += 100;
  }
  auto moved = tracking.update(.033, cloud)[0];
  EXPECT_LT(cv::norm(moved.position - seed.position - shift), .01);
  EXPECT_EQ(moved.state, State::Tracking);
  EXPECT_FALSE(moved.rotationValid);
  EXPECT_EQ(tracking.update(.066, {})[0].state, State::Predicted);
  EXPECT_EQ(tracking.update(.30, {})[0].state, State::Lost);
  for (double t : {.33, .36})
    EXPECT_EQ(tracking.update(t, cloud)[0].state, State::Lost);
  tracking.update(.39, {});
  for (double t : {.42, .45})
    EXPECT_EQ(tracking.update(t, cloud)[0].state, State::Lost);
  auto back = tracking.update(.48, cloud)[0];
  EXPECT_EQ(back.id, seed.id);
  EXPECT_EQ(back.state, State::Tracking);
  EXPECT_TRUE(tracking.recovered(0));
  tracking.update(.51, cloud);
  EXPECT_FALSE(tracking.recovered(0));
}

TEST(VolumeMarkers, RigidFitRejectsDegenerateRotation) {
  for (bool flat : {false, true}) {
    VolumeMarkers tracking(1, {}, {VolumeMode::V3});
    auto cloud = patchCloud(flat);
    auto seed = tracking.update(0, cloud)[0];
    Mat turn;
    cv::Rodrigues(Vec(0, .1, 0), turn);
    Vec step(.012, 0, 0);
    for (auto &v : cloud)
      v.position = turn * (v.position - seed.position) + seed.position + step;
    auto pose = tracking.update(.033, cloud)[0];
    EXPECT_EQ(pose.state, State::Tracking);
    EXPECT_LT(cv::norm(pose.position - seed.position - step), .006);
    EXPECT_EQ(pose.rotationValid, !flat);
    if (!flat)
      EXPECT_LT(cv::norm(pose.rotation - turn), 1.e-6);
  }
}

TEST(VolumeMarkers, CalibrationSelectsDistinctSupportAndNeverRestarts) {
  std::vector<Selection> selections{{{-.12, -.84, 0}, .14}, {{.12, -.84, 0}, .14}};
  VolumeMarkers tracking(0, selections, {VolumeMode::V2, 30});
  std::vector<VoxelSnapshot> points;
  for (double x : {-.12, .12})
    for (double y : {0., 1.65})
      for (auto p : patchCloud()) {
        p.id = points.size() + 1;
        p.position += Vec(x, y, 0);
        points.push_back(p);
      }
  VolumeMarkers failed(0, selections, {VolumeMode::V2, 30});
  for (int k = 0; k < 30; ++k) {
    EXPECT_EQ(tracking.status(), CalibrationState::Collecting);
    auto result = tracking.update(k / 30., points);
    failed.update(k / 30., {});
    for (auto id : result[0].voxelIDs)
      EXPECT_EQ(std::count(result[1].voxelIDs.begin(), result[1].voxelIDs.end(), id), 0);
  }
  EXPECT_EQ(tracking.status(), CalibrationState::Accepted);
  EXPECT_EQ(failed.status(), CalibrationState::Rejected);
  for (auto &m : tracking.update(1, points))
    EXPECT_EQ(m.state, State::Tracking);
  for (auto &m : failed.update(1, points))
    EXPECT_EQ(m.state, State::Lost);
  EXPECT_THROW(VolumeMarkers(1, {}, {VolumeMode::V2, -1}), std::invalid_argument);
}

TEST(VolumeMarkers, AdaptiveContextFreezesAmbiguousMatches) {
  // Symmetric clusters both match the original exactly. A later clean view
  // should still have to pass three confirmations against the frozen seed.
  std::vector<VoxelSnapshot> original;
  for (int x : {0, -1, 1})
    for (int y : {0, -1, 1})
      original.push_back(
          {original.size() + 1, 0, {x * .02, y * .02, 0}, 1, 0, {{120, 190, 45}, true}});
  VolumeMarkers tracking(1, {}, {VolumeMode::V4});
  const auto seed = tracking.update(0, original)[0];
  ASSERT_EQ(seed.state, State::Discovered);
  tracking.update(.25, {});
  std::vector<VoxelSnapshot> copies;
  for (double offset : {-.14, .14})
    for (auto p : original) {
      p.position[0] += offset;
      p.id = copies.size() + 100;
      copies.push_back(p);
    }
  for (int j = 0; j < 4; ++j) {
    EXPECT_EQ(tracking.update(.30 + j / 30., copies)[0].state, State::Lost);
    auto evidence = tracking.evidence(0);
    EXPECT_TRUE(evidence.ambiguous);
    EXPECT_NEAR(evidence.bestCost, evidence.alternateCost, 1e-8);
    EXPECT_FALSE(evidence.updated);
    EXPECT_FALSE(tracking.recovered(0));
  }
  for (auto &p : original)
    p.id += 200;
  EXPECT_EQ(tracking.update(.45, original)[0].state, State::Lost);
  EXPECT_EQ(tracking.update(.48, original)[0].state, State::Lost);
  auto back = tracking.update(.51, original)[0];
  EXPECT_EQ(back.id, seed.id);
  EXPECT_EQ(back.state, State::Tracking);
  EXPECT_TRUE(tracking.recovered(0));
  EXPECT_FALSE(tracking.evidence(0).updated);
  EXPECT_LT(cv::norm(back.position - seed.position), .005);
}

TEST(VolumeMarkers, AdaptiveContextRejectsDistantColorMotion) {
  VolumeMarkers tracker(1, {}, {VolumeMode::V4});
  auto points = patchCloud();
  auto seed = tracker.update(0, points)[0];
  auto copy = points;
  for (auto p : copy) {
    p.position[0] += .56;
    p.id += 100;
    points.push_back(p);
  }
  for (int j = 1; j <= 6; ++j) {
    auto track = tracker.update(j / 30., points)[0];
    EXPECT_EQ(track.state, State::Tracking);
    EXPECT_LT(cv::norm(track.position - seed.position), .001);
    EXPECT_FALSE(track.rotationValid);
  }
  Vec motion(.04, 0, 0);
  for (auto &v : points)
    v.position += motion;
  auto moved = tracker.update(7. / 30., points)[0];
  EXPECT_LT(cv::norm(moved.position - seed.position - motion), .008);
  EXPECT_LT(cv::norm(tracker.evidence(0).idMotion - motion), 1.e-6);
  EXPECT_TRUE(tracker.evidence(0).updated);
}

TEST(VolumeMarkers, RecoveryControlSkipsConfirmation) {
  auto points = patchCloud();
  VolumeMarkers tracker(1, {}, {VolumeMode::V4, 0, false});
  tracker.update(0, points);
  EXPECT_EQ(tracker.update(.3, {})[0].state, State::Lost);
  EXPECT_EQ(tracker.update(.34, points)[0].state, State::Tracking);
  EXPECT_FALSE(tracker.recovered(0));
}

TEST(VolumeMarkers, FirstFrameSurfacePickIgnoresNeutralOffsetsAndDoesNotSnap) {
  for (auto mode : {VolumeMode::V1, VolumeMode::V2, VolumeMode::V4, VolumeMode::V5}) {
    auto points = patchCloud();
    MarkerOptions opts{mode, 0, true, {points[0].id, std::nullopt, 500}};
    VolumeMarkers tracking(1, {{{2., 3., 1.}, .09}, {{}, .09}, {{}, .09}}, opts);
    auto first = tracking.update(.0, points);
    ASSERT_EQ(first.size(), 4u);
    EXPECT_EQ(first[1].state, State::Discovered);
    EXPECT_EQ(first[1].position, points[0].position);
    EXPECT_EQ(first[2].state, State::Lost);
    EXPECT_EQ(first[3].state, State::Lost);
    for (auto &p : points) {
      p.position += Vec(.018, .012, .005);
      p.id += 499;
    }
    auto next = tracking.update(.033, points);
    EXPECT_EQ(next[1].state, State::Tracking);
    EXPECT_LT(cv::norm(next[1].position - points[0].position), .01);
    EXPECT_EQ(next[2].state, State::Lost);
    // Voxel 500 first appears on the second frame. It was never selected.
    EXPECT_EQ(next[3].state, State::Lost);
  }
  EXPECT_THROW(VolumeMarkers(0, {{{}, .09}}, {VolumeMode::V4, 30, true, {1}}),
               std::invalid_argument);
  EXPECT_THROW(VolumeMarkers(0, {{{}, .09}}, {VolumeMode::V4, 0, true, {1, 2}}),
               std::invalid_argument);
}

TEST(VolumeMarkers, MemoryRequiresThreeGoodMeasurementsAndSurvivesOcclusion) {
  VolumeMarkers tracking(1, {}, {VolumeMode::V5});
  auto cloud = patchCloud();
  auto seed = tracking.update(0, cloud)[0];
  const int count = tracking.evidence(0).cells;
  ASSERT_GE(count, 4);
  for (int j = 1; j <= 3; j++) {
    tracking.update(j / 30., cloud);
    EXPECT_EQ(tracking.evidence(0).updated, j == 3);
    EXPECT_GE(tracking.evidence(0).groups, 2);
    EXPECT_LE(tracking.evidence(0).hypotheses, 3);
  }
  EXPECT_EQ(tracking.update(.4, {})[0].state, State::Lost);
  EXPECT_EQ(tracking.evidence(0).cells, count);
  EXPECT_FALSE(tracking.evidence(0).updated);
  for (auto &v : cloud)
    v.id += 100;
  for (double t : {.43, .46})
    EXPECT_EQ(tracking.update(t, cloud)[0].state, State::Lost);
  auto back = tracking.update(.49, cloud)[0];
  EXPECT_EQ(back.state, State::Tracking);
  EXPECT_EQ(back.id, seed.id);
  EXPECT_TRUE(tracking.recovered(0));
  EXPECT_FALSE(tracking.evidence(0).updated);
  EXPECT_LT(cv::norm(back.position - seed.position), .005);
}

TEST(VolumeMarkers, PrivateMapsStayBoundedAndIndependent) {
  std::vector<VoxelSnapshot> points;
  for (int i = 0; i < 2; ++i)
    for (int x = -4; x <= 4; ++x)
      for (int y = -4; y <= 4; ++y)
        points.push_back(
            {points.size() + 1, 0, {i * .8 + x * .025, y * .025, 1.}, 1, 0, {{90, 60, 130}, true}});
  VolumeMarkers t(0, {{{}, .12}, {{}, .12}}, {VolumeMode::V5, 0, true, {41, 122}});
  auto start = t.update(0, points);
  for (int j = 1; j <= 15; ++j) {
    for (auto &p : points)
      if (p.id <= 81)
        p.position[1] += .011;
    auto current = t.update(j / 30., points);
    EXPECT_NEAR(current[0].position[1] - start[0].position[1], j * .011, .015);
    EXPECT_LT(cv::norm(current[1].position - start[1].position), .002);
    for (int i : {0, 1}) {
      EXPECT_LE(t.evidence(i).cells, 48);
      EXPECT_GE(t.evidence(i).cells, 16);
    }
  }
  EXPECT_THROW(VolumeMarkers(1, {}, {VolumeMode::V5, 0, true, {}, 7}), std::invalid_argument);
}

TEST(VolumeMarkers, CamerasRequireAlignedTexturedPairsAndOwnPreviousPixels) {
  auto rig = testRig();
  auto cloud = patchCloud();
  for (auto &v : cloud)
    v.position[2] += 2.5;
  VolumeMarkers full(1, {}, {VolumeMode::V5}), raw(1, {}, {VolumeMode::V5, 0, true, {}, 4});
  auto before = target(0);
  full.update(0, cloud, &rig, &before);
  raw.update(0, cloud, &rig, &before);
  before.frames[0].gray.setTo(0);
  auto after = target(.033);
  for (auto &f : after.frames) {
    cv::Mat shifted = cv::Mat::zeros(f.gray.size(), CV_8U);
    f.gray(cv::Rect(0, 0, 156, 90)).copyTo(shifted(cv::Rect(4, 0, 156, 90)));
    f.gray = shifted;
  }
  auto a = full.update(.033, cloud, &rig, &after)[0];
  auto b = raw.update(.033, cloud, &rig, &after)[0];
  EXPECT_EQ(full.evidence(0).views, 2);
  EXPECT_EQ(a.position, b.position);
  EXPECT_EQ(full.evidence(0).rawConfidence, b.confidence);
  EXPECT_NE(a.confidence, b.confidence);
  EXPECT_THROW(full.update(.066, cloud, &rig, &after), std::invalid_argument);
  after.time = .066;
  after.frames[1].gray.release();
  full.update(.066, cloud, &rig, &after);
  EXPECT_EQ(full.evidence(0).views, 0);
  auto returned = target(.099);
  full.update(.099, cloud, &rig, &returned);
  EXPECT_EQ(full.evidence(0).views, 0);
  auto uniform = blank(.132);
  full.update(.132, cloud, &rig, &uniform);
  uniform.time = .165;
  full.update(.165, cloud, &rig, &uniform);
  EXPECT_EQ(full.evidence(0).views, 0);
}

namespace {
auto pairCloud(double distance = .4, int count = 12, int color = 0) {
  auto cloud = patchCloud();
  for (auto v : patchCloud()) {
    if (v.id > count)
      break;
    v.id += 100;
    v.position[0] += distance;
    v.appearance.rgb[1] += color;
    cloud.push_back(v);
  }
  return cloud;
}
} // namespace

TEST(VolumeMarkers, CooperativeLinksRequireConsistentPairsAndExpire) {
  VolumeMarkers t(0, {{{}, .09}, {{}, .09}}, {VolumeMode::V5, 0, true, {1, 101}, 6});
  for (int j = 0; j < 7; ++j) {
    t.update(j / 30., pairCloud());
    EXPECT_EQ(t.evidence(0).links, j >= 3);
    EXPECT_EQ(t.evidence(1).links, j >= 3);
    EXPECT_TRUE(t.evidence(0).neighbors.empty());
  }
  for (int j = 7; j < 17; ++j) {
    auto m = t.update(j / 30., patchCloud());
    EXPECT_EQ(m[1].state, j <= 12 ? State::Predicted : State::Lost);
    EXPECT_EQ(cv::norm(t.evidence(1).correction), 0);
    EXPECT_TRUE(t.evidence(1).neighbors.empty());
    EXPECT_FALSE(t.evidence(1).updated);
  }
  t.update(1.2, pairCloud());
  EXPECT_EQ(t.evidence(0).links, 0);
}

TEST(VolumeMarkers, CooperativeCorrectionNeedsLocalSupportAndIsIndependentOfOrder) {
  VolumeMarkers a(0, {{{}, .09}, {{}, .09}}, {VolumeMode::V5, 0, true, {1, 101}, 6});
  VolumeMarkers b(0, {{{}, .09}, {{}, .09}}, {VolumeMode::V5, 0, true, {101, 1}, 6});
  VolumeMarkers local(0, {{{}, .09}, {{}, .09}}, {VolumeMode::V5, 0, true, {1, 101}, 6, false});
  for (auto t : {&a, &b, &local}) {
    for (int j = 0; j < 7; ++j)
      t->update(j / 30., pairCloud());
  }
  auto sparse = pairCloud(.48, 6, 50);
  auto x = a.update(7 / 30., sparse);
  auto y = b.update(7 / 30., sparse);
  auto z = local.update(7 / 30., sparse);
  auto ev = a.evidence(1);
  ASSERT_EQ(ev.neighbors.size(), 1u);
  EXPECT_EQ(ev.neighbors.front(), 1u);
  EXPECT_EQ(local.evidence(1).links, 0);
  EXPECT_LT(ev.correction[0], -.01);
  EXPECT_LE(cv::norm(ev.correction), .04);
  EXPECT_FALSE(ev.updated);
  EXPECT_EQ(x[0].position, z[0].position);
  EXPECT_EQ(x[1].position, z[1].position + ev.correction);
  EXPECT_EQ(x[1].confidence, z[1].confidence);
  EXPECT_EQ(x[1].position, y[0].position);
  EXPECT_GE(x[1].voxelIDs.size(), 4u);
}

TEST(VolumeMarkers, CooperativeNewMaterialMustRepeatBeforeLearning) {
  VolumeMarkers t(0, {{{}, .09}}, {VolumeMode::V5, 0, true, {1}, 6});
  auto points = patchCloud();
  for (auto &v : points)
    v.appearance = points[0].appearance;
  for (int j = 0; j < 3; ++j)
    t.update(j / 30., points);
  auto extra = points.front();
  extra.id = 99;
  extra.position[1] += .08;
  points.push_back(extra);
  auto m = t.update(.10, points)[0];
  EXPECT_EQ(m.voxelIDs.size(), 13u);
  EXPECT_EQ(t.evidence(0).provisional, 1);
  EXPECT_TRUE(t.evidence(0).updated);
  EXPECT_EQ(t.evidence(0).admitted, 0);
  for (int j = 4; j <= 6; ++j)
    t.update(j / 30., points);
  EXPECT_EQ(t.evidence(0).admitted, 1);
  EXPECT_EQ(t.evidence(0).provisional, 0);
  for (auto &v : points)
    v.id += 200;
  m = t.update(7 / 30., points)[0];
  EXPECT_EQ(m.state, State::Tracking);
  EXPECT_EQ(m.voxelIDs.size(), 13u);
  EXPECT_EQ(t.evidence(0).provisional, 0);
  EXPECT_EQ(t.evidence(0).admitted, 0);

  auto intruder = points.front();
  intruder.id = 800;
  intruder.appearance.rgb[1] += 75;
  points.push_back(intruder);
  m = t.update(8 / 30., points)[0];
  EXPECT_EQ(t.evidence(0).rejected, 1);
  EXPECT_EQ(m.voxelIDs.size(), 13u);
}

TEST(VolumeMarkers, CooperativeLinksReleaseSeparatingObjects) {
  VolumeMarkers t(0, {{{}, .09}, {{}, .09}}, {VolumeMode::V5, 0, true, {1, 101}, 6});
  for (int j = 0; j < 7; ++j)
    t.update(j / 30., pairCloud());
  ASSERT_EQ(t.evidence(0).links, 1);
  for (int j = 1; j <= 20; ++j) {
    auto m = t.update((6 + j) / 30., pairCloud(.4 + .02 * j));
    EXPECT_EQ(cv::norm(t.evidence(1).correction), 0);
    EXPECT_EQ(m[1].state, State::Tracking);
  }
  EXPECT_EQ(t.evidence(0).links, 0);
}

TEST(VolumeMarkers, MaterialRotationRequiresShapeAndTexture) {
  for (int variant = 0; variant < 3; ++variant) {
    VolumeMarkers tracking(1, {}, {VolumeMode::V6});
    auto cloud = patchCloud(variant == 1);
    if (variant == 2)
      for (auto &v : cloud)
        v.appearance = cloud[0].appearance;
    auto seed = tracking.update(0, cloud)[0];
    Mat turn;
    cv::Rodrigues(Vec(0, .1, 0), turn);
    for (auto &v : cloud)
      v.position = turn * (v.position - seed.position) + seed.position;
    auto pose = tracking.update(.033, cloud)[0];
    EXPECT_EQ(pose.state, State::Tracking);
    EXPECT_EQ(pose.rotationValid, variant == 0);
    if (variant == 0)
      EXPECT_LT(cv::norm(pose.rotation - turn), .01);
  }
}

TEST(VolumeMarkers, MaterialRecoversOnlyAfterFiveAndQuarantinesUpdates) {
  auto cloud = patchCloud();
  VolumeMarkers t(1, {}, {VolumeMode::V6});
  t.update(0, cloud);
  for (int j = 1; j <= 12; ++j)
    t.update(j / 30., {});
  for (int j = 13; j <= 21; ++j) {
    auto m = t.update(j / 30., cloud)[0];
    EXPECT_EQ(m.state, j < 17 ? State::Lost : State::Tracking);
    EXPECT_EQ(t.recovered(0), j == 17);
    EXPECT_FALSE(t.evidence(0).updated);
  }
}

TEST(VolumeMarkers, MaterialMemoryIsBoundedAndResistsSingleFrameIntrusions) {
  VolumeMarkers t(1, {}, {VolumeMode::V6});
  auto cloud = patchCloud();
  for (auto &v : cloud)
    v.appearance = cloud.front().appearance;
  t.update(0, cloud);
  auto extra = cloud.front();
  extra.id = 99;
  extra.position[1] += .075;
  for (int j = 1; j <= 60; ++j) {
    auto current = cloud;
    if (j == 3 || j >= 7)
      current.push_back(extra);
    t.update(j / 30., current);
    auto &ev = t.evidence(0);
    EXPECT_LE(ev.cells, 96);
    EXPECT_LE(ev.candidates, 128);
    EXPECT_LE(ev.keyframes, 4);
    EXPECT_LE(ev.hypotheses, 4);
    EXPECT_EQ(ev.learned.size(), size_t(ev.admitted));
    if (j < 9)
      EXPECT_TRUE(ev.learned.empty());
    if (ev.updated)
      EXPECT_EQ(ev.materialState, MaterialState::Trusted);
  }
  EXPECT_GE(t.evidence(0).keyframes, 2);
  EXPECT_EQ(t.evidence(0).cells, 13);
}

TEST(Engine, MutualVoxelAssociationHasUniqueIDsAndSurvivesReset) {
  TrackingConfig cfg;
  cfg.localAssociation = true;
  TrackingEngine engine(testRig(), cfg);
  for (int repeat = 0; repeat < 2; ++repeat) {
    engine.process(blank(0));
    engine.process(target(.033));
    auto result = engine.process(target(.066));
    EXPECT_GT(result.diagnostics.mutual, 0);
    std::set<uint64_t> ids;
    for (const auto &v : engine.snapshot())
      EXPECT_TRUE(ids.insert(v.id).second);
    engine.reset();
  }
}

TEST(VolumeMarkers, BoundaryCalibrationPrefersSupportedLowBandToDenseDistractor) {
  // A low orange surface with a denser blue patch above it. A single
  // isolated stereo outlier must not lower the learned floor.
  std::vector<VoxelSnapshot> points;
  auto add = [&](Vec p, cv::Vec3b color) {
    points.push_back({points.size() + 1, 0, p, 1, 0, {color, true}});
  };
  for (int j = 0; j < 20; ++j) {
    add({.025 * (j % 5 - 2), .012 * (j / 5), .05 + .021 * (j % 3)}, {225, 150, 60});
    add({.03 * (j % 5 - 2), 1.65 + .01 * (j / 5), 0.}, {140, 110, 120});
  }
  for (int j = 0; j < 70; ++j)
    add({.005 * (j % 7 - 3), .115 + .005 * (j / 7), .015}, {70, 110, 235});
  add({0., -.35, .015}, {70, 110, 235});
  VolumeMarkers tracking(0, {{{0., -.795, 0.}, .095}}, {VolumeMode::V7, 30});
  for (int j = 0; j < 30; ++j) {
    auto m = tracking.update(j / 30., points)[0];
    EXPECT_LT(m.position[1], .07);
    ASSERT_GE(m.voxelIDs.size(), 4u);
    for (auto id : m.voxelIDs)
      EXPECT_GT(points.at(id - 1).appearance.rgb[0], 200);
  }
  EXPECT_EQ(tracking.status(), CalibrationState::Accepted);
  EXPECT_DOUBLE_EQ(tracking.evidence(0).extent, .34);
}

TEST(VolumeMarkers, AdmissionRejectsRepeatedUnanchoredMaterialEvenWithFreshIds) {
  auto cloud = patchCloud();
  for (auto &v : cloud)
    v.appearance = cloud.front().appearance;
  VolumeMarkers tracking(1, {}, {VolumeMode::V7});
  tracking.update(0, cloud);
  // A second island with the same color is close enough for provisional
  // support but outside the immutable view. Replace all original IDs.
  auto extra = cloud.front();
  extra.position[1] += .088;
  extra.id = 99;
  for (auto &v : cloud)
    v.id += 100;
  cloud.push_back(extra);
  bool replaced = false, rejected = false;
  for (int j = 1; j <= 20; ++j) {
    auto m = tracking.update(j / 30., cloud)[0];
    const auto &ev = tracking.evidence(0);
    EXPECT_EQ(m.state, State::Tracking);
    EXPECT_GE(ev.driftRisk, 0.);
    EXPECT_LE(ev.driftRisk, 1.);
    EXPECT_FALSE(ev.updated && ev.drift);
    if (j < 3)
      EXPECT_TRUE(ev.learned.empty());
    EXPECT_EQ(std::count(ev.learned.begin(), ev.learned.end(), 99), 0);
    rejected |= ev.referenceRejected > 0;
    replaced |= !ev.learned.empty();
  }
  EXPECT_TRUE(rejected);
  EXPECT_TRUE(replaced);
}

TEST(VolumeMarkers, ContinuityTracksACompleteTurnAcrossReplacementIds) {
  // Synthetic faces without any simulator object identity or camera motion.
  std::vector<VoxelSnapshot> block;
  for (int axis = 0; axis < 3; ++axis)
    for (int sign : {-1, 1})
      for (int a = -4; a <= 4; ++a)
        for (int b = -4; b <= 4; ++b) {
          Vec point{};
          point[axis] = sign;
          point[(axis + 1) % 3] = a / 5.;
          point[(axis + 2) % 3] = b / 5.;
          block.push_back({block.size() + 1, 1, point.mul(Vec(.17, .14, .12)), 1, 0,
                           {{110, 75, 120}, true}});
        }
  VolumeMarkers tracking(2, {}, {VolumeMode::V8});
  auto initial = tracking.update(0, block);
  for (int frame = 1; frame <= 180; ++frame) {
    auto cloud = block;
    Mat rotation;
    cv::Rodrigues(Vec(0, frame * CV_PI / 90, 0), rotation);
    Vec offset(.07 * std::sin(frame * .1), .06, 0);
    for (auto &v : cloud) {
      v.position = rotation * v.position + offset;
      v.id += frame * 1000;
    }
    const auto &markers = tracking.update(frame / 30., cloud);
    for (size_t j = 0; j < markers.size(); ++j) {
      ASSERT_TRUE(tracking.evidence(j).rigidSupport) << frame;
      EXPECT_EQ(markers[j].state, State::Tracking);
      EXPECT_LT(cv::norm(markers[j].position - rotation * initial[j].position - offset), .015);
    }
  }
  tracking.update(181 / 30., {});
  EXPECT_FALSE(tracking.evidence(0).rigidSupport);
  for (auto &v : block)
    v.group = v.position[0] > 0 ? 1 : 2;
  tracking.update(182 / 30., block);
  EXPECT_FALSE(tracking.evidence(0).rigidSupport);
}

TEST(VolumeMarkers, ContinuityRequiresFreshConfirmationForBothSets) {
  auto cloud = patchCloud();
  MarkerOptions options{VolumeMode::V8};
  options.regionVoxels = {cloud.front().id};
  VolumeMarkers t(1, {{{}, .09}}, options);
  t.update(0, cloud);
  for (int frame = 1; frame <= 12; ++frame)
    t.update(frame / 30., {});
  for (int frame = 13; frame <= 22; ++frame) {
    const auto &markers = t.update(frame / 30., frame == 15 ? std::vector<VoxelSnapshot>{} : cloud);
    for (size_t j = 0; j < markers.size(); ++j) {
      EXPECT_EQ(markers[j].state, frame < 20 ? State::Lost : State::Tracking);
      EXPECT_EQ(t.recovered(j), frame == 20);
      EXPECT_FALSE(t.evidence(j).updated);
      EXPECT_GE(t.evidence(j).driftRisk, 0.);
      EXPECT_LE(t.evidence(j).driftRisk, 1.);
    }
  }
}

TEST(VolumeMarkers, ContinuityAllowsProvisionalSupportOutsideTheLearningRadius) {
  auto cloud = patchCloud();
  MarkerOptions options{VolumeMode::V8};
  options.regionVoxels = {cloud.front().id};
  VolumeMarkers tracking(0, {{{}, .16}}, options);
  for (auto &v : cloud)
    v.appearance = cloud.front().appearance;
  auto extra = cloud.front();
  extra.position[0] += .125;
  extra.id = 99;
  cloud.push_back(extra);
  tracking.update(0, cloud);
  cloud.back().id = 100;
  bool provisional = false;
  for (int j = 1; j <= 20; ++j) {
    auto m = tracking.update(j / 30., cloud)[0];
    const auto &ev = tracking.evidence(0);
    if (cv::norm(cloud.back().position - m.position) > .095) {
      provisional |= ev.referenceRejected && std::count(m.voxelIDs.begin(), m.voxelIDs.end(), 100);
      EXPECT_EQ(std::count(ev.learned.begin(), ev.learned.end(), 100), 0);
    }
    EXPECT_FALSE(ev.drift && ev.updated);
  }
  EXPECT_TRUE(provisional);
}

TEST(VolumeMarkers, TransportSeparatesRetainedArrivingAndProtectedVotes) {
  auto cloud = patchCloud();
  MarkerOptions options{VolumeMode::V9};
  options.regionVoxels = {cloud.front().id};
  VolumeMarkers tracking(1, {{{}, .09}}, options);
  auto seed = tracking.update(0, cloud);
  const Vec step(.009, .004, .003);
  for (int frame = 1; frame <= 3; ++frame) {
    for (size_t i = 0; i < cloud.size(); ++i) {
      cloud[i].position += step;
      if (frame == 3 || (frame == 2 && i % 2))
        cloud[i].id += 100;
    }
    auto now = tracking.update(frame / 30., cloud);
    for (size_t i = 0; i < now.size(); ++i) {
      auto &ev = tracking.evidence(i);
      EXPECT_TRUE(ev.protectedValid);
      EXPECT_EQ(ev.arrivals > 0, frame >= 2);
      EXPECT_EQ(ev.idAgreement > 0, frame <= 2);
      EXPECT_GE(ev.agreeing, 2);
      EXPECT_FALSE(ev.conflict);
      EXPECT_LT(cv::norm(now[i].position - seed[i].position - frame * step), .02);
      EXPECT_FALSE(ev.updated);
    }
  }
}

TEST(VolumeMarkers, TransportFreezesHistoryDuringLossAndQuarantine) {
  auto cloud = patchCloud();
  MarkerOptions options{VolumeMode::V9};
  options.regionVoxels = {cloud.front().id};
  VolumeMarkers t(1, {{{}, .09}}, options);
  t.update(0, cloud);
  for (int f = 1; f <= 20; ++f) {
    const auto &now = t.update(f / 30., f <= 11 ? std::vector<VoxelSnapshot>{} : cloud);
    for (size_t i = 0; i < now.size(); ++i) {
      const auto &ev = t.evidence(i);
      EXPECT_FALSE(ev.promoted);
      EXPECT_FALSE(ev.updated);
      EXPECT_EQ(t.recovered(i), f == 16);
      if (f >= 7)
        EXPECT_FALSE(ev.protectedValid);
      if (f <= 11)
        EXPECT_TRUE(now[i].voxelIDs.empty());
    }
  }
}
