#include "vvt/volume.hpp"
#include <algorithm>
#include <cmath>
#if defined(__SSE2__) && !defined(VVT_SCALAR)
#include <emmintrin.h>
#endif

namespace vvt {
namespace {
// Sparse flow at the material point. Sample a 15x15 patch on a stride-two grid.
// All image coordinates remain relative to an integer centre in the old frame.
struct Flow {
  double dx, dy, quality;
};
Flow search(const cv::Mat &a, const cv::Mat &b, int x, int y, double dx, double dy, int radius) {
  constexpr int pad = 7;
  auto inside = [&](int u, int v) {
    return u >= pad && u < a.cols - pad && v >= pad && v < a.rows - pad;
  };
  if (!inside(x, y))
    return {};
  int sum = 0, square = 0;
  for (int j = -pad; j <= pad; j += 2) {
    auto r = a.ptr<unsigned char>(y + j) + x;
    for (int k = -pad; k <= pad; k += 2) {
      sum += r[k];
      square += int(r[k]) * r[k];
    }
  }
  double variance = square / 64. - (sum / 64.) * (sum / 64.);
  if (variance < 20)
    return {};
  auto loss = [&](int u, int v) {
    if (!inside(x + u, y + v))
      return 1e6;
    int residual = 0;
#if defined(__SSE2__) && !defined(VVT_SCALAR)
    // Only the even bytes of each 16-byte row contribute. Keep both reads in bounds.
    if (x + 8 < a.cols && x + u + 8 < b.cols) {
      auto zero = _mm_setzero_si128(), sum = zero;
      for (int j = -pad; j <= pad; j += 2) {
        auto left =
            _mm_loadu_si128(reinterpret_cast<const __m128i *>(a.ptr<uchar>(y + j) + x - pad));
        auto right = _mm_loadu_si128(
            reinterpret_cast<const __m128i *>(b.ptr<uchar>(y + j + v) + x + u - pad));
        auto diff = _mm_or_si128(_mm_subs_epu8(left, right), _mm_subs_epu8(right, left));
        sum = _mm_add_epi32(sum, _mm_sad_epu8(_mm_min_epu8(diff, _mm_set1_epi16(40)), zero));
      }
      residual = _mm_cvtsi128_si32(_mm_add_epi32(sum, _mm_srli_si128(sum, 8)));
    } else
#endif
      for (int j = -pad; j <= pad; j += 2) {
        auto before = a.ptr<unsigned char>(y + j) + x;
        auto after = b.ptr<unsigned char>(y + j + v) + x + u;
        for (int k = -pad; k <= pad; k += 2)
          residual += std::min(40, std::abs(int(before[k]) - after[k]));
      }
    return residual / 64. + .013 * ((u - dx) * (u - dx) + (v - dy) * (v - dy));
  };
  int u = cvRound(dx), v = cvRound(dy);
  double best = 1e6;
  auto scan = [&](int r, int step) {
    int cx = u, cy = v;
    for (int j = cy - r; j <= cy + r; j += step)
      for (int i = cx - r; i <= cx + r; i += step) {
        double cost = loss(i, j);
        if (cost < best) {
          best = cost;
          u = i;
          v = j;
        }
      }
  };
  scan(radius, 2);
  scan(2, 1);
  if (best >= 17)
    return {};
  auto subpixel = [&](double l, double r) {
    return std::clamp(.5 * (l - r) / std::max(.1, l + r - 2 * best), -.5, .5);
  };
  return {u + subpixel(loss(u - 1, v), loss(u + 1, v)),
          v + subpixel(loss(u, v - 1), loss(u, v + 1)),
          std::min(1., std::sqrt(variance) / 14.) / (1 + best * .12)};
}
} // namespace

Vec VolumeMarkers::cameraMotion(Patch &p, Vec from, Vec predicted, const CameraRig &rig,
                                const FrameSet &frames) {
  if (previousViews.size() != frames.frames.size())
    return {};
  struct Observation {
    Vec x, y;
    double u, v, weight;
  };
  std::vector<Observation> rays;
  for (size_t j = 0; j < previousViews.size(); ++j) {
    const auto &a = previousViews[j], &b = frames.frames[j].gray;
    if (a.empty() || b.empty() || a.size() != b.size())
      continue;
    auto &cam = rig.cameras[j];
    Vec prev = cam.project(from), now = cam.project(predicted);
    if (!(prev[2] > .1 && now[2] > .1 && cam.f > 0))
      continue;
    int x = cvRound(prev[0]), y = cvRound(prev[1]);
    Vec prior = now - prev;
    double dx = prior[0], dy = prior[1];
    if (sixth(6) && oldLevels[0].size() == previousViews.size() &&
        (p.interrupted || std::hypot(dx, dy) > 9 || p.evidence.agreement < .45)) {
      for (int k = 1; k >= 0; --k) {
        int factor = 2 << k;
        auto &old = oldLevels[k][j];
        auto &nowLevel = levels[k][j];
        if (old.empty() || nowLevel.empty())
          continue;
        auto coarse = search(old, nowLevel, cvRound(prev[0] / factor), cvRound(prev[1] / factor),
                             dx / factor, dy / factor, k ? 7 : 4);
        if (coarse.quality > .22 &&
            std::hypot(coarse.dx * factor - dx, coarse.dy * factor - dy) < 22) {
          dx = coarse.dx * factor;
          dy = coarse.dy * factor;
        }
      }
    }
    Flow f = search(a, b, x, y, dx, dy, 12);
    if (f.quality < .18)
      continue;
    Flow back = search(b, a, x + cvRound(f.dx), y + cvRound(f.dy), -f.dx, -f.dy, 4);
    if (back.quality == 0 || std::hypot(f.dx + back.dx, f.dy + back.dy) > 2.)
      continue;
    auto row = [&](int k) { return Vec(cam.rows(k, 0), cam.rows(k, 1), cam.rows(k, 2)); };
    Vec xrow = row(0) - row(2) * ((prev[0] + f.dx - cam.cx) / cam.f);
    Vec yrow = row(1) - row(2) * ((prev[1] + f.dy - cam.cy) / cam.f);
    double scale = now[2] / cam.f;
    rays.push_back({xrow, yrow, (f.dx - prior[0]) * scale, (f.dy - prior[1]) * scale, f.quality});
  }
  if (rays.size() < 2)
    return {};
  // Fit the residual to the voxel prediction with a weak depth prior. Reject
  // inconsistent projections on the second pass, including occluded views.
  Vec delta{};
  for (int pass = 0; pass < 2; ++pass) {
    Mat A = Mat::eye() * .12;
    Vec rhs{};
    int count = 0;
    for (auto &r : rays) {
      if (pass && std::hypot(r.x.dot(delta) - r.u, r.y.dot(delta) - r.v) > .035)
        continue;
      A += r.weight * Mat(r.x * r.x.t() + r.y * r.y.t());
      rhs += r.weight * (r.x * r.u + r.y * r.v);
      ++count;
    }
    if (count < 2)
      return {};
    if (sixth(6)) {
      Vec eig;
      cv::eigen(A - Mat::eye() * .12, eig);
      if (eig[0] <= 0 || eig[2] < eig[0] * .00015)
        return {};
    }
    delta = A.inv(cv::DECOMP_CHOLESKY) * rhs;
    if (pass)
      p.evidence.views = count;
  }
  double weight = p.extent < .4 ? .12 : (p.extent > .7 ? .72 : .56);
  // Texture tracked in several views can resolve tangential motion that
  // neighboring voxels on a broad, nearly flat surface systematically miss.
  // A calibrated interior point projects onto a different surface in each
  // view. Keep the more conservative residual weight for such selections.
  if (ninth() && p.extent >= .4 && !p.interrupted &&
      ((!options.regionVoxels.empty() && p.extent > .7) ||
       (p.extent <= .7 && cv::norm(predicted - from) > .035)))
    weight = p.evidence.views >= 3 ? .94 : .82;
  return delta * (weight * .095 / std::max(.095, cv::norm(delta)));
}
} // namespace vvt
