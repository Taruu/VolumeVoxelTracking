#include "vvt/tracker.hpp"
#include <chrono>
#include <ctime>
#include <iostream>
using namespace vvt;
bool measure(int workers) {
  cv::setNumThreads(workers);
  CameraRig rig{1280, 720, 5, {}};
  FrameSet f{};
  for (int j = 0; j < 4; j++) {
    rig.cameras.push_back({Vec(.2 * (j % 2), 0, 0), Mat::eye(), 819, 639.5, 359.5, .2});
    f.frames.push_back({cv::Mat::zeros(720, 1280, CV_8U), 0});
  }
  TrackingEngine engine(rig);
  std::vector<double> durations;
  std::clock_t cpu = 0;
  for (int i = 0; i < 110; ++i) {
    f.time = i / 30.;
    for (auto &v : f.frames)
      v.exposure = f.time;
    if (i == 10)
      cpu = std::clock();
    auto start = std::chrono::steady_clock::now();
    engine.process(f);
    if (i >= 10)
      durations.push_back(
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
              .count());
  }
  const double cores = (std::clock() - cpu) * 30. / (100. * CLOCKS_PER_SEC);
  std::sort(durations.begin(), durations.end());
  bool ok = durations[94] <= 60 && durations.back() <= 80;
  std::cout << "OpenCV workers=" << workers
            << " empty 720p x4 at 30 Hz, engine only, ms p50=" << durations[49]
            << " p95=" << durations[94] << " max=" << durations.back() << " core_pass=" << ok
            << " pct_at_target="
            << std::count_if(durations.begin(), durations.end(), [](double t) { return t <= 15; })
            << " pct_poor="
            << std::count_if(durations.begin(), durations.end(), [](double t) { return t >= 50; })
            << " cores=" << cores << "\n";
  return ok;
}
int main() {
  bool ok = true;
  for (int n : {1, 2, 4})
    ok &= measure(n);
  return ok ? 0 : 2;
}
