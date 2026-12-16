#include "internal.hpp"
#if defined(__SSE2__) && !defined(VVT_SCALAR)
#include <emmintrin.h>
#endif
namespace vvt {
namespace {
int sad(const cv::Mat &a, const cv::Mat &b, int x, int y, int disparity, int r) {
#if defined(__SSE2__) && !defined(VVT_SCALAR)
  // Both loads stay inside their row. At the right edge use the scalar path.
  if (r == 3 && x + 4 < a.cols) {
    const auto mask = _mm_set_epi64x(0, 0x00ffffffffffffffLL);
    __m128i sum = _mm_setzero_si128();
    for (int k = y - 3; k <= y + 3; ++k) {
      auto l = a.ptr<uchar>(k) + x - 3, right = b.ptr<uchar>(k) + x - 3 - disparity;
      auto aa = _mm_loadl_epi64(reinterpret_cast<const __m128i *>(l));
      auto bb = _mm_loadl_epi64(reinterpret_cast<const __m128i *>(right));
      sum = _mm_add_epi32(sum, _mm_sad_epu8(_mm_and_si128(aa, mask), _mm_and_si128(bb, mask)));
    }
    return _mm_cvtsi128_si32(sum);
  }
  if (r == 4 && x + 11 < a.cols) {
    // Include the ninth column in the high SAD lane. Reduce the two lanes
    // once per patch instead of accumulating a scalar edge on every row.
    const auto mask = _mm_set_epi64x(0xff, -1);
    __m128i sum = _mm_setzero_si128();
    for (int k = y - 4; k <= y + 4; ++k) {
      auto l = a.ptr<uchar>(k) + x - 4, right = b.ptr<uchar>(k) + x - 4 - disparity;
      auto aa = _mm_loadu_si128(reinterpret_cast<const __m128i *>(l));
      auto bb = _mm_loadu_si128(reinterpret_cast<const __m128i *>(right));
      sum = _mm_add_epi32(sum, _mm_sad_epu8(_mm_and_si128(aa, mask), _mm_and_si128(bb, mask)));
    }
    return _mm_cvtsi128_si32(_mm_add_epi32(sum, _mm_srli_si128(sum, 8)));
  }
  if (r == 4) {
    __m128i sum = _mm_setzero_si128();
    int edge = 0;
    for (int k = y - 4; k <= y + 4; k++) {
      auto l = a.ptr<uchar>(k) + x - 4, right = b.ptr<uchar>(k) + x - 4 - disparity;
      auto aa = _mm_loadl_epi64(reinterpret_cast<const __m128i *>(l));
      auto bb = _mm_loadl_epi64(reinterpret_cast<const __m128i *>(right));
      sum = _mm_add_epi32(sum, _mm_sad_epu8(aa, bb));
      edge += std::abs(l[8] - right[8]);
    }
    return _mm_cvtsi128_si32(sum) + edge;
  }
#endif
  int cost = 0;
  for (int k = y - r; k <= y + r; ++k) {
    auto l = a.ptr<uchar>(k) + x - r, right = b.ptr<uchar>(k) + x - r - disparity;
    for (int i = 0; i <= 2 * r; i++)
      cost += std::abs(l[i] - right[i]);
  }
  return cost;
}
// Search a bounded interval first. Reopen the full search for weak or edge minima.
double match(const cv::Mat &a, const cv::Mat &b, int x, int y, int low, int high, int predicted,
             int range, int r, Diagnostics &diag) {
  high = std::min(high, x - r);
  if (high <= low)
    return 0;
  int lo = low, hi = high;
  if (predicted && range) {
    lo = std::max(low, predicted - range);
    hi = std::min(high, predicted + range);
  }
  for (;;) {
    int best = INT_MAX, next = INT_MAX, d = 0;
    for (int z = lo; z <= hi; ++z) {
      int cost = sad(a, b, x, y, z, r);
      if (cost < best) {
        next = best;
        best = cost;
        d = z;
      } else
        next = std::min(next, cost);
      ++diag.candidates;
    }
    bool good = d && best < 42 * (2 * r + 1) * (2 * r + 1) && best * 1.04 < next;
    if ((lo != low || hi != high) && (!good || d == lo || d == hi)) {
      lo = low;
      hi = high;
      continue;
    }
    if (!good)
      return 0;
    if (d == low || d == high)
      return d;
    int a0 = sad(a, b, x, y, d - 1, r), a1 = sad(a, b, x, y, d + 1, r);
    return d + .5 * (a0 - a1) / std::max(1, a0 + a1 - 2 * best);
  }
}
} // namespace
void Pipeline::stereo(const FrameSet &frames, int j, std::vector<Observation> &points,
                      Diagnostics &diag) {
  auto &l = views[j], &r = views[j + 1];
  auto &pair = pairs[j / 2];
  auto &cam = rig.cameras[j];
  const auto &a = frames.frames[j].gray, &b = frames.frames[j + 1].gray;
  if (a.empty() || b.empty()) {
    pair.cache.clear();
    return;
  }
  int w = a.cols, h = a.rows, t = cfg.tile, cols = (w + t - 1) / t, rows = (h + t - 1) / t;
  int rad = cfg.block / 2;
  double fb = cam.f * cam.baseline;
  int upper = std::min(w - 1, int(std::ceil(fb / cfg.minDepth))),
      lower = std::max(1, int(fb / cfg.maxDepth));
  int D = 16 * ((upper + 16) / 16);
  bool full = cfg.algorithm == Algorithm::Full;
  bool sparse = cfg.algorithm >= Algorithm::Sparse;
  bool caching = cfg.algorithm >= Algorithm::Cached;
  diag.tiles += cols * rows;
  pair.cache.resize(rows * cols);
  cv::Rect bounds(0, 0, w, h), dirty;
  struct Job {
    cv::Rect box;
    Tile *tile;
  };
  std::vector<Job> jobs;
  // Project active samples only as search priors. Newly visible regions retain full discovery.
  struct Hint {
    int disp = 0;
    double z = INFINITY;
  };
  std::vector<Hint> hints(rows * cols);
  bool discover = tracks.empty() || index % cfg.refresh == 0 ||
                  std::any_of(tracks.begin(), tracks.end(),
                              [](auto &track) { return track.value.state == State::Predicted; });
  diag.discovery = discover;
  if (sparse)
    for (auto &v : voxels) {
      Vec q = cam.project(v.point + v.velocity * (frames.frames[j].exposure - v.last));
      if (q[2] <= 0 || q[0] < 0 || q[0] >= w || q[1] < 0 || q[1] >= h)
        continue;
      auto &hint = hints[int(q[1]) / t * cols + int(q[0]) / t];
      if (q[2] < hint.z)
        hint = {int(std::round(fb / q[2])), q[2]};
    }
  for (int y = 0; y < h; y += t)
    for (int x = 0; x < w; x += t) {
      int k = y / t * cols + x / t;
      auto &tile = pair.cache[k];
      cv::Rect box = cv::Rect(x, y, t, t) & bounds;
      // Between discovery passes restrict work to projected neighborhoods.
      // New objects enter on the next refresh, or sooner during recovery.
      if (!discover && sparse && !hints[k].disp) {
        bool near = false;
        for (int row = std::max(0, y / t - 1); row <= std::min(rows - 1, y / t + 1); ++row)
          for (int col = std::max(0, x / t - 1); col <= std::min(cols - 1, x / t + 1); ++col)
            near |= hints[row * cols + col].disp != 0;
        if (!near) {
          tile.cloud.clear();
          tile.last = -1000000;
          diag.skipped++;
          continue;
        }
      }
      if (r.regions.empty() || !cv::countNonZero(l.mask(box))) {
        tile.cloud.clear();
        tile.last = -1000000;
        diag.skipped++;
        continue;
      }
      diag.foregroundTiles++;
      cv::Rect support(x - rad, y - rad, t + 2 * rad, t + 2 * rad);
      cv::Rect right(x - upper - rad, y - rad, t + upper + 2 * rad, t + 2 * rad);
      if (caching && index - tile.last < cfg.refresh &&
          !cv::countNonZero(l.change(support & bounds)) &&
          !cv::countNonZero(r.change(right & bounds))) {
        diag.cacheHits++;
        points.insert(points.end(), tile.cloud.begin(), tile.cloud.end());
        continue;
      }
      tile.last = index;
      tile.cloud.clear();
      jobs.push_back({box, &tile});
      dirty |= box;
    }
  cv::Mat disp;
  cv::Rect roi = bounds;
  if (!sparse) {
    if (!full && jobs.empty())
      return;
    if (!full)
      roi = cv::Rect(dirty.x - D - rad - 6, dirty.y - rad - 6, dirty.width + D + 2 * rad + 12,
                     dirty.height + 2 * rad + 12) &
            bounds;
    if (roi.width <= D + cfg.block)
      return;
    if (!pair.bm)
      pair.bm = cv::StereoBM::create(D, cfg.block);
    pair.bm->compute(a(roi), b(roi), disp);
    diag.matchPixels += roi.area();
  }
  for (auto [box, tile] : jobs) {
    auto hint = hints[box.y / t * cols + box.x / t];
    double z = hint.disp ? hint.z : 2.6;
    int step = sparse ? std::clamp(int(cam.f * cfg.voxel / z * .55), 2, 12) : 1;
    for (int y = box.y; y < box.br().y; y += step)
      for (int x = box.x; x < box.br().x; x += step) {
        if (x <= rad || x + rad >= w || y < rad || y + rad >= h || !l.mask.at<uchar>(y, x))
          continue;
        int intensity = a.at<uchar>(y, x);
        double texture = std::abs(int(a.at<uchar>(y, x - 2)) - a.at<uchar>(y, x + 2)) +
                         std::abs(int(a.at<uchar>(y - 2, x)) - a.at<uchar>(y + 2, x));
        double d = 0;
        if (sparse) {
          if (texture < 9 && l.mask.at<uchar>(y, x - rad) && l.mask.at<uchar>(y, x + rad))
            continue;
          d = match(a, b, x, y, lower, upper, hint.disp, cfg.radius, rad, diag);
          diag.matchPixels++;
        } else
          d = disp.at<short>(y - roi.y, x - roi.x) / 16.;
        ++diag.samples;
        int xr = x - int(std::round(d));
        if (d <= 0 || xr < 0 || xr >= w || !r.mask.at<uchar>(y, xr) || fb / d < cfg.minDepth ||
            fb / d > cfg.maxDepth)
          continue;
        // Silhouette contrast alone does not constrain orientation.
        if (!l.mask.at<uchar>(y - 2, x) || !l.mask.at<uchar>(y + 2, x) ||
            !l.mask.at<uchar>(y, x - 2) || !l.mask.at<uchar>(y, x + 2))
          texture = 0;
        Observation obs{cam.reconstruct(x, y, d), intensity, texture};
        // Use the surface patch in both images, excluding background pixels.
        cv::Vec3i sum{};
        int count = 0;
        for (int eye = 0; eye < 2; eye++) {
          const auto &rgb = frames.frames[j + eye].bgr;
          if (rgb.empty())
            continue;
          int cx = eye ? xr : x;
          for (int yy = y - 1; yy <= y + 1; yy++)
            for (int xx = std::max(0, cx - 1); xx <= std::min(w - 1, cx + 1); xx++)
              if (views[j + eye].mask.at<uchar>(yy, xx)) {
                sum += cv::Vec3i(rgb.at<cv::Vec3b>(yy, xx));
                ++count;
              }
        }
        if (count) {
          obs.appearance.valid = true;
          for (int k = 0; k < 3; ++k)
            obs.appearance.rgb[k] = uchar(((sum[2 - k] / count) / 16) * 16 + 8);
        }
        tile->cloud.push_back(obs);
        points.push_back(obs);
      }
  }
}
} // namespace vvt
