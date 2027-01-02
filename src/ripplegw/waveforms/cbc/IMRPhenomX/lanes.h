// Double precision arithmetic on several points at once, for the generated IMRPhenomX kernels.
// The rational approximations and reductions follow the Cephes library (S. L. Moshier).
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

namespace lanes {
#ifndef RIPPLE_LANES
#if defined(__AVX512F__)
#define RIPPLE_LANES 8
#elif defined(__AVX__)
#define RIPPLE_LANES 4
#else
#define RIPPLE_LANES 2
#endif
#endif
constexpr int width = RIPPLE_LANES;
typedef double V __attribute__((vector_size(8 * RIPPLE_LANES)));
typedef int64_t M __attribute__((vector_size(8 * RIPPLE_LANES)));

inline V all(double x) { return x - V{}; }
inline M bits(V x) { M y; std::memcpy(&y, &x, sizeof y); return y; }
inline V real(M x) { V y; std::memcpy(&y, &x, sizeof y); return y; }
inline V pick(M m, V a, V b) { return real((m & bits(a)) | (~m & bits(b))); }
inline V abs(V x) { return real(bits(x) & ~bits(all(-0.0))); }
inline V copysign(V x, V s) { const M sign = bits(all(-0.0)); return real((bits(x) & ~sign) | (bits(s) & sign)); }
inline V sqrt(V x) { V y; for (int i = 0; i < width; ++i) y[i] = std::sqrt(x[i]); return y; }
// Both return NaN when an argument is NaN, as XLA does.
inline V max(V a, V b) { return pick((a > b) | (a != a), a, b); }
inline V min(V a, V b) { return pick((a < b) | (a != a), a, b); }
inline V rem(V a, V b) { V y; for (int i = 0; i < width; ++i) y[i] = std::fmod(a[i], b[i]); return y; }
inline V sign(V x) { return pick(x > 0, all(1.0), pick(x < 0, all(-1.0), x)); }

// Round to the nearest integer, for magnitudes below 2^51.
constexpr double shift = 6755399441055744.0;
inline V nearest(V x) { return (x + shift) - shift; }
inline M integer(V x) { return bits(x + shift) - bits(all(shift)); }

inline void sincos(V x, V& s, V& c) {
  // Reduce by pi/2 in three parts.
  const V n = nearest(x * 0.63661977236758134308);
  const M q = integer(n);
  V r = x - n * 1.57079625129699707031;
  r = r - n * 7.54978941586159635335e-8;
  r = r - n * 5.39030285815811905290e-15;
  const V z = r * r;
  const V sine = r + r * z * (((((1.58962301576546568060e-10 * z - 2.50507477628578072866e-8) * z
      + 2.75573136213857245213e-6) * z - 1.98412698295895385996e-4) * z
      + 8.33333333332211858878e-3) * z - 1.66666666666666307295e-1);
  const V cosine = 1.0 - 0.5 * z + z * z * (((((-1.13585365213876817300e-11 * z + 2.08757008419747316778e-9) * z
      - 2.75573141792967388112e-7) * z + 2.48015872888517045348e-5) * z
      - 1.38888888888730564116e-3) * z + 4.16666666666665929218e-2);
  const M odd = (q & 1) != 0;
  s = pick(odd, cosine, sine);
  c = pick(odd, sine, cosine);
  s = pick((q & 2) != 0, -s, s);
  c = pick(((q + 1) & 2) != 0, -c, c);
}
inline V sin(V x) { V s, c; sincos(x, s, c); return s; }
inline V cos(V x) { V s, c; sincos(x, s, c); return c; }
inline V tan(V x) { V s, c; sincos(x, s, c); return s / c; }

inline V atan(V x) {
  const V a = abs(x);
  const M large = a > 2.41421356237309504880, middle = a > 0.66;
  const V r = pick(large, -1.0 / a, pick(middle, (a - 1.0) / (a + 1.0), a));
  const V base = pick(large, all(1.57079632679489661923), pick(middle, all(0.78539816339744830962), all(0.0)));
  const V extra = pick(large, all(6.123233995736765886130e-17), pick(middle, all(3.061616997868382943e-17), all(0.0)));
  const V z = r * r;
  const V p = (((-8.750608600031904122785e-1 * z - 1.615753718733365076637e1) * z - 7.500855792314704667340e1) * z
      - 1.228866684490136173410e2) * z - 6.485021904942025371773e1;
  const V q = ((((z + 2.485846490142306297962e1) * z + 1.650270098316988542046e2) * z + 4.328810604912902668951e2) * z
      + 4.853903996359136964868e2) * z + 1.945506571482613964425e2;
  return copysign(base + (r + (r * z * p / q + extra)), x);
}
inline V atan2(V y, V x) {
  const V a = atan(y / x);
  const V turn = copysign(all(3.14159265358979323846), y);
  return pick((x == 0) & (y == 0), pick(bits(x) < 0, turn, y), pick(bits(x) < 0, a + turn, a));
}
inline V asin(V x) { return atan2(x, sqrt((1.0 - x) * (1.0 + x))); }
inline V acos(V x) { return 2.0 * atan2(sqrt(1.0 - x), sqrt(1.0 + x)); }

inline V exp(V x) {
  const V n = nearest(x * 1.4426950408889634073599);
  V r = x - n * 6.93145751953125e-1;
  r = r - n * 1.42860682030941723212e-6;
  const V z = r * r;
  const V p = r * ((1.26177193074810590878e-4 * z + 3.02994407707441961300e-2) * z + 9.99999999999999999910e-1);
  const V q = ((3.00198505138664455042e-6 * z + 2.52448340349684104192e-3) * z + 2.27265548208155028766e-1) * z + 2.0;
  const V y = 1.0 + 2.0 * p / (q - p);
  // Two factors, so that a subnormal result is reached without a wrong exponent.
  const M k = integer(pick(x == x, n, all(0.0))), half = k >> 1;
  const V result = y * real((half + 1023) << 52) * real((k - half + 1023) << 52);
  return pick(x > 709.78, all(std::numeric_limits<double>::infinity()), pick(x < -745.0, all(0.0), result));
}
inline V log(V x) {
  // For positive normal numbers. Zero gives -inf and a negative number gives NaN.
  const M u = bits(x);
  M e = ((u >> 52) & 0x7ff) - 1022;
  V m = real((u & 0x000fffffffffffffLL) | 0x3fe0000000000000LL);
  const M small = m < 0.70710678118654752440;
  e = e + small;
  m = pick(small, m + m, m) - 1.0;
  const V k = real(e + bits(all(shift))) - shift;
  const V z = m * m;
  const V p = ((((1.01875663804580931796e-4 * m + 4.97494994976747001425e-1) * m + 4.70579119878881725854e0) * m
      + 1.44989225341610930846e1) * m + 1.79368678507819816313e1) * m + 7.70838733755885391666e0;
  const V q = ((((m + 1.12873587189167450590e1) * m + 4.52279145837532221105e1) * m + 8.29875266912776603211e1) * m
      + 7.11544750618563894466e1) * m + 2.31251620126765340583e1;
  V y = m * (z * p / q);
  y = y - k * 2.121944400546905827679e-4 - 0.5 * z;
  const V result = (m + y) + k * 0.693359375;
  const double inf = std::numeric_limits<double>::infinity(), nan = std::numeric_limits<double>::quiet_NaN();
  return pick(x > 0, pick(x == inf, x, result), pick(x == 0, all(-inf), all(nan)));
}
inline V pow(V x, V y) { return exp(y * log(x)); }
inline V cbrt(V x) {
  const V a = abs(x);
  V y = exp(log(a) * (1.0 / 3.0));
  y = y - (y * y * y - a) / (3.0 * y * y);
  return pick(x == 0, x, copysign(y, x));
}
inline V tanh(V x) { const V e = exp(-2.0 * abs(x)); return copysign((1.0 - e) / (1.0 + e), x); }
inline V atanh(V x) { return 0.5 * log((1.0 + x) / (1.0 - x)); }

// Incomplete elliptic integral of the first kind for any amplitude, by the arithmetic-geometric mean.
inline V ellint_F(V phi, V k) {
  V out;
  for (int i = 0; i < width; ++i) {
    double a = 1.0, b = std::sqrt((1.0 - k[i]) * (1.0 + k[i])), t = phi[i], scale = 1.0;
    for (int n = 0; n < 40 && std::fabs(a - b) > 1e-16 * a; ++n) {
      const double turn = std::floor(t / M_PI + 0.5);
      t += turn * M_PI + std::atan(b / a * std::tan(t));
      const double mean = 0.5 * (a + b);
      b = std::sqrt(a * b);
      a = mean;
      scale *= 2.0;
    }
    out[i] = t / (scale * a);
  }
  return out;
}

// Solve a small dense system for each point, by elimination with partial pivoting.
template <int N>
inline void solve(const V* matrix, const V* right, V* out) {
  for (int lane = 0; lane < width; ++lane) {
    double a[N][N + 1];
    for (int i = 0; i < N; ++i) {
      for (int j = 0; j < N; ++j) a[i][j] = matrix[i * N + j][lane];
      a[i][N] = right[i][lane];
    }
    for (int c = 0; c < N; ++c) {
      int best = c;
      for (int r = c + 1; r < N; ++r) if (std::fabs(a[r][c]) > std::fabs(a[best][c])) best = r;
      if (best != c) for (int j = c; j <= N; ++j) std::swap(a[c][j], a[best][j]);
      for (int r = c + 1; r < N; ++r) {
        const double factor = a[r][c] / a[c][c];
        for (int j = c + 1; j <= N; ++j) a[r][j] -= factor * a[c][j];
      }
    }
    for (int i = N - 1; i >= 0; --i) {
      double x = a[i][N];
      for (int j = i + 1; j < N; ++j) x -= a[i][j] * out[j][lane];
      out[i][lane] = x / a[i][i];
    }
  }
}
}  // namespace lanes
