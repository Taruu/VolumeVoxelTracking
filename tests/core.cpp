#include "../core/src/internal.hpp"
#include "vvt/spheres.hpp"
#include <gtest/gtest.h>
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
