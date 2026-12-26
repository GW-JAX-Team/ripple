// Includes code adapted from gw-speed-limit (arXiv:2612.28780). See NOTICE.md.
// Derived from ripple's LALSuite-based aligned models (IMRPhenomD & IMRPhenomD_NRTidalv2),
// modified 2026-12-21. See NOTICE.md and LICENSE.
// Pure single-precision split setup and branch-free edge evaluator for CUDA and SIMD CPU walks.
#pragma once

#include <cmath>
#include <cstring>

#ifdef __CUDACC__
#define RF_INLINE __host__ __device__ __forceinline__
#define RF_CONST __constant__ const
#else
#define RF_INLINE inline __attribute__((always_inline))
#define RF_CONST inline const
#endif

namespace ripple_fast {

constexpr float kPi = 3.14159265358979323846f;
constexpr float kTwoPi = 6.28318530717958647692f;
constexpr float kMtsun = 4.925490947641266978197e-6f;
constexpr float kMpcOverC = 1.0292712505433902e14f;  // MPC / C in seconds
constexpr float kAmpScale = 1.0e22f;                 // keeps face-on amplitude O(1) in fp32
constexpr float kEulerGamma = 0.57721566490153286061f;

// Generated from ripple's PhenomD_coeff_table (19 x 11) in float32.
#include "ripple_fast_tables.inc"

// -----------------------------------------------------------------------------
// Branch-free, vectorizable elementary approximations (CPU SIMD + GPU).
// -----------------------------------------------------------------------------

RF_INLINE void fast_sincosf(float x, float& s, float& c) {
#ifdef __CUDACC__
  sincosf(x, &s, &c);
#else
  // Quadrant range reduction + minimax polynomials on [-pi/4, pi/4] (~1e-7).
  constexpr float kMagic = 12582912.0f;  // 1.5 * 2^23
  const float qf = (x * 0.63661977236758134f + kMagic) - kMagic;
  const float r = ((x - qf * 1.5703125f) - qf * 4.837512969970703125e-4f) -
                  qf * 7.54978995489188216e-8f;
  const int q = static_cast<int>(qf);
  const float r2 = r * r;
  const float sp =
      r + r * r2 * (-1.6666654611e-1f + r2 * (8.3321608736e-3f - 1.9515295891e-4f * r2));
  const float cp =
      1.0f - 0.5f * r2 +
      r2 * r2 * (4.166664568298827e-2f + r2 * (-1.388731625493765e-3f + 2.443315711809948e-5f * r2));
  const float ss = (q & 1) ? cp : sp;
  const float cc = (q & 1) ? sp : cp;
  s = (q & 2) ? -ss : ss;
  c = ((q + 1) & 2) ? -cc : cc;
#endif
}

RF_INLINE float fast_expf(float x) {
#ifdef __CUDACC__
  return expf(x);
#else
  x = fminf(fmaxf(x, -87.0f), 88.0f);
  constexpr float kMagic = 12582912.0f;
  const float n = (x * 1.44269504088896341f + kMagic) - kMagic;
  const float r = (x - n * 0.693359375f) + n * 2.12194440e-4f;
  const float y =
      (((((1.9875691500e-4f * r + 1.3981999507e-3f) * r + 8.3334519073e-3f) * r +
         4.1665795894e-2f) * r +
        1.6666665459e-1f) * r +
       5.0000001201e-1f) *
          (r * r) +
      r + 1.0f;
  const int bits = (static_cast<int>(n) + 127) << 23;
  float scale;
  std::memcpy(&scale, &bits, sizeof(scale));
  return y * scale;
#endif
}

RF_INLINE float fast_atanf(float x) {
  const float ax = fabsf(x);
  const bool hi = ax > 2.414213562373095f;
  const bool mid = ax > 0.4142135623730950f;
  const float x_hi = -1.0f / fmaxf(ax, 1.0e-30f);
  const float x_mid = (ax - 1.0f) / (ax + 1.0f);
  const float xr = hi ? x_hi : (mid ? x_mid : ax);
  const float base = hi ? 1.5707963267948966f : (mid ? 0.7853981633974483f : 0.0f);
  const float z = xr * xr;
  const float y =
      (((8.05374449538e-2f * z - 1.38776856032e-1f) * z + 1.99777106478e-1f) * z -
       3.33329491539e-1f) *
          z * xr +
      xr + base;
  return x < 0.0f ? -y : y;
}

// -----------------------------------------------------------------------------
// Split float32 waveform state (independent of luminosity distance).
// -----------------------------------------------------------------------------

struct PhaseWaveF32 {
  float M_s, eta;
  float c[14];    // PhenomD c[5..18]
  float phi[8];   // phi2, phi3, phi4, phi5, phi5_log, phi6, phi6_log, phi7
  float qm[2];    // 2PN and 3PN quadrupole-monopole terms
  float f_rd, f_damp, f1, f2, f_cut;
  float beta0, beta1, alpha0, alpha1;
  float t0, psi_ref, Mf_ref;
  float tidal_phase0, tidal_spin;
};

struct AmpWaveF32 {
  float M_s, eta;
  float c[7];     // PhenomD c[0..6]
  float A[5];     // A2, A3, A4, A5, A6
  float delta[5]; // intermediate amplitude quartic
  float f_rd, f_damp, f3, f4, f_cut;
  float amp0;       // scaled by kAmpScale at 1 Mpc
  float f_merger;   // tidal Planck taper start [Hz]
  float tidal_amp0; // scaled by kAmpScale at 1 Mpc
};

struct MassPowersF32 {
  float pi_m13, inv_pi_m13, log_pi_m;
  float m13, log_m, m34, mm76, inv_m;
  float inv_eta, pref, Mf_rd, inv_Mf_damp;
  float damp_g3, inv_damp_g3;
};

enum {
  kPowF = 0,
  kPowLogF = 1,
  kPowF13 = 2,
  kPowFm13 = 3,
  kPowF34 = 4,
  kPowFm76 = 5,
  kPowInvF = 6,
  kNumPow = 7
};

RF_INLINE float eval_phenom_poly(int row, float eta, float eta2, float x) {
  const float* t = kPhenomDCoeffsF32[row];
  const float x2 = x * x;
  return (t[0] + t[1] * eta) + x * (t[2] + t[3] * eta + t[4] * eta2) +
         x2 * (t[5] + t[6] * eta + t[7] * eta2) +
         (x2 * x) * (t[8] + t[9] * eta + t[10] * eta2);
}

RF_INLINE float qnm_lookup_f32(const float* table, int n, float a) {
  const float pos = (a + 1.0f) * (0.5f * static_cast<float>(n - 1));
  int idx = static_cast<int>(floorf(pos));
  idx = idx < 0 ? 0 : (idx > n - 2 ? n - 2 : idx);
  return table[idx] + (pos - static_cast<float>(idx)) * (table[idx + 1] - table[idx]);
}

RF_INLINE void component_masses_f32(float mc, float q, float& m1, float& m2, float& eta) {
  const float q1 = 1.0f + q;
  eta = q / (q1 * q1);
  const float M = mc / powf(eta, 0.6f);
  const float disc = sqrtf(fmaxf(1.0f - 4.0f * eta, 0.0f));
  m2 = 0.5f * M * (1.0f - disc);
  m1 = M - m2;
}

RF_INLINE void remnant_qnm_f32(float m1_s, float m2_s, float M_s, float eta, float seta,
                               float chi1, float chi2, const float* qnm_rd,
                               const float* qnm_damp, int qnm_n, float& f_rd, float& f_damp) {
  const float eta2 = eta * eta, eta3 = eta2 * eta, eta4 = eta3 * eta;
  const float inv_M2 = 1.0f / (M_s * M_s);
  const float S = (chi1 * m1_s * m1_s + chi2 * m2_s * m2_s) * inv_M2;
  const float S2 = S * S, S3 = S2 * S;
  const float af =
      eta * (3.4641016151377544f - 4.399247300629289f * eta + 9.397292189321194f * eta2 -
             13.180949901606242f * eta3 +
             S * ((1.0f / eta - 0.0850917821418767f - 5.837029316602263f * eta) +
                  (0.1014665242971878f - 2.0967746996832157f * eta) * S +
                  (-1.3546806617824356f + 4.108962025369336f * eta) * S2 +
                  (-0.8676969352555539f + 2.064046835273906f * eta) * S3));
  const float mm1 = 0.5f * (1.0f + seta), mm2 = 0.5f * (1.0f - seta);
  const float s = (mm1 * mm1 * chi1 + mm2 * mm2 * chi2) / (mm1 * mm1 + mm2 * mm2);
  const float erad =
      ((0.055974469826360077f * eta + 0.5809510763115132f * eta2 - 0.9606726679372312f * eta3 +
        3.352411249771192f * eta4) *
       (1.0f + (-0.0030302335878845507f - 2.0066110851351073f * eta + 7.7050567802399215f * eta2) * s)) /
      (1.0f + (-0.6714403054720589f - 1.4756929437702908f * eta + 7.304676214885011f * eta2) * s);
  const float scale = 1.0f / ((1.0f - erad) * M_s);
  f_rd = qnm_lookup_f32(qnm_rd, qnm_n, af) * scale;
  f_damp = qnm_lookup_f32(qnm_damp, qnm_n, af) * scale;
}

RF_INLINE void quad_oct_f32(float lam, float& quad, float& oct) {
  float log_q;
  if (lam < 1.0f) {
    quad = 1.0f + lam * (0.427688866723244f + lam * (-0.324336526985068f + 0.1107439432180572f * lam));
    log_q = logf(quad);
  } else {
    const float x = logf(lam);
    log_q = 0.1940f + x * (0.09163f + x * (0.04812f + x * (-4.283e-3f + 1.245e-4f * x)));
    quad = expf(log_q);
  }
  const float log_o =
      0.003131f + log_q * (2.071f + log_q * (-0.7152f + log_q * (0.2458f - 0.03309f * log_q)));
  oct = expf(log_o);
}

RF_INLINE float inspiral_phase_f32(const PhaseWaveF32& w, float Mf, float* dphi) {
  const float v = cbrtf(kPi * Mf);
  const float lv = logf(v);
  const float v2 = v * v, iv = 1.0f / v, iv2 = iv * iv, iv5 = iv2 * iv2 * iv;
  const float* p = w.phi;
  const float tf2 = iv5 + p[0] * iv2 * iv + p[1] * iv2 + p[2] * iv + p[4] * lv + p[3] +
                    p[6] * lv * v + p[5] * v + p[7] * v2;
  const float pref = 3.0f / (128.0f * w.eta);
  const float m13 = cbrtf(Mf), m23 = m13 * m13;
  const float* c = w.c;  // c[2..5] correspond to PhenomD c[7..10]
  const float val = tf2 * pref - 0.25f * kPi +
                    (c[2] * Mf + 0.75f * c[3] * Mf * m13 + 0.6f * c[4] * Mf * m23 + 0.5f * c[5] * Mf * Mf) /
                        w.eta +
                    pref * (w.qm[0] * iv + w.qm[1] * v);
  if (dphi) {
    float dv = -5.0f * iv5 * iv - 3.0f * p[0] * iv2 * iv2 - 2.0f * p[1] * iv2 * iv - p[2] * iv2 +
               p[4] * iv + p[6] * (lv + 1.0f) + p[5] + 2.0f * p[7] * v;
    dv += -w.qm[0] * iv2 + w.qm[1];
    *dphi = dv * pref * kPi / (3.0f * v2) + (c[2] + c[3] * m13 + c[4] * m23 + c[5] * Mf) / w.eta;
  }
  return val;
}

RF_INLINE float intermediate_phase_f32(const PhaseWaveF32& w, float Mf, float* dphi) {
  const float* c = w.c;  // c[6..8] correspond to PhenomD c[11..13]
  const float i3 = 1.0f / (Mf * Mf * Mf);
  if (dphi) *dphi = (c[6] + c[7] / Mf + c[8] * i3 / Mf) / w.eta;
  return (c[6] * Mf + c[7] * logf(Mf) - c[8] * i3 / 3.0f) / w.eta;
}

RF_INLINE float ringdown_phase_f32(const PhaseWaveF32& w, float Mf, float* dphi) {
  const float* c = w.c;  // c[9..13] correspond to PhenomD c[14..18]
  const float Mf_rd = w.f_rd * w.M_s, Mf_damp = w.f_damp * w.M_s;
  const float y = (Mf - c[13] * Mf_rd) / Mf_damp;
  const float q = sqrtf(Mf * sqrtf(Mf));
  if (dphi)
    *dphi = (c[9] + c[10] / (Mf * Mf) + c[11] * q / Mf + c[12] / (Mf_damp * (1.0f + y * y))) / w.eta;
  return (c[9] * Mf - c[10] / Mf + (4.0f / 3.0f) * c[11] * q + c[12] * atanf(y)) / w.eta;
}

RF_INLINE float raw_phase_f32(const PhaseWaveF32& w, float f) {
  const float Mf = f * w.M_s;
  if (f < w.f1) return inspiral_phase_f32(w, Mf, nullptr);
  if (f < w.f2) return intermediate_phase_f32(w, Mf, nullptr) + w.beta1 * Mf + w.beta0;
  return ringdown_phase_f32(w, Mf, nullptr) + w.alpha0 + w.alpha1 * Mf;
}

RF_INLINE void setup_phase_f32(float mc, float q, float chi1, float chi2, float lam1, float lam2,
                               bool tidal, float f_ref, float df, const float* qnm_rd,
                               const float* qnm_damp, int qnm_n, PhaseWaveF32& w,
                               MassPowersF32& mp) {
  float m1, m2, eta;
  component_masses_f32(mc, q, m1, m2, eta);
  const float m1_s = m1 * kMtsun, m2_s = m2 * kMtsun, M_s = m1_s + m2_s;
  eta = (m1_s * m2_s) / (M_s * M_s);
  const float eta2 = eta * eta, eta3 = eta2 * eta;
  const float seta = sqrtf(fabsf(1.0f - 4.0f * eta));
  const float chi_pn = 0.5f * (chi1 + chi2) * (1.0f - 76.0f * eta / 113.0f) + 0.5f * seta * (chi1 - chi2);
  const float x = chi_pn - 1.0f;
  w.M_s = M_s;
  w.eta = eta;
  for (int i = 0; i < 14; ++i) w.c[i] = eval_phenom_poly(i + 5, eta, eta2, x);

  const float m1M = m1_s / M_s, m2M = m2_s / M_s;
  float dq1 = 0.0f, dq2 = 0.0f, do1 = 0.0f, do2 = 0.0f;
  if (tidal) {
    float q1, o1, q2, o2;
    quad_oct_f32(lam1, q1, o1);
    quad_oct_f32(lam2, q2, o2);
    dq1 = q1 - 1.0f;
    dq2 = q2 - 1.0f;
    do1 = o1 - 1.0f;
    do2 = o2 - 1.0f;
  }
  w.qm[0] = -50.0f * (m1M * m1M * dq1 * chi1 * chi1 + m2M * m2M * dq2 * chi2 * chi2);
  w.qm[1] =
      (4703.5f / 8.4f + 2935.0f / 6.0f * m1M - 120.0f * m1M * m1M) * m1M * m1M * dq1 * chi1 * chi1 +
      (4703.5f / 8.4f + 2935.0f / 6.0f * m2M - 120.0f * m2M * m2M) * m2M * m2M * dq2 * chi2 * chi2;

  float* p = w.phi;
  p[0] = 5.0f * (74.3f / 8.4f + 11.0f * eta) / 9.0f;
  p[1] = -16.0f * kPi +
         (m1M * (25.0f + (38.0f / 3.0f) * m1M) * chi1 + m2M * (25.0f + (38.0f / 3.0f) * m2M) * chi2);
  p[2] = 5.0f * (3058.673f / 7.056f + (5429.0f / 7.0f) * eta + 617.0f * eta2) / 72.0f -
         (474.0f / 4.8f) * eta * chi1 * chi2 -
         (486.0f / 9.6f) * (m1M * m1M * chi1 * chi1 + m2M * m2M * chi2 * chi2);
  const float s5 =
      (-m1M * (1391.5f / 8.4f - m1M * (1.0f - m1M) * (10.0f / 3.0f) +
               m1M * (1276.0f / 8.1f + m1M * (1.0f - m1M) * (170.0f / 9.0f)))) *
          chi1 +
      (-m2M * (1391.5f / 8.4f - m2M * (1.0f - m2M) * (10.0f / 3.0f) +
               m2M * (1276.0f / 8.1f + m2M * (1.0f - m2M) * (170.0f / 9.0f)))) *
          chi2;
  p[3] = (5.0f / 9.0f) * (772.9f / 8.4f - 13.0f * eta) * kPi + s5;
  p[4] = (5.0f / 3.0f) * (772.9f / 8.4f - 13.0f * eta) * kPi + 3.0f * s5;
  p[5] = (11583.231236531f / 4.694215680f - (640.0f / 3.0f) * kPi * kPi -
          (684.8f / 2.1f) * kEulerGamma) +
         eta * (-15737.765635f / 3.048192f + (225.5f / 1.2f) * kPi * kPi) +
         eta2 * (76.055f / 1.728f) - eta3 * (127.825f / 1.296f) - (684.8f / 2.1f) * logf(4.0f) +
         kPi * (m1M * (1490.0f / 3.0f + 260.0f * m1M) * chi1 +
                m2M * (1490.0f / 3.0f + 260.0f * m2M) * chi2);
  p[6] = -684.8f / 2.1f;
  p[7] = kPi * (770.96675f / 2.54016f + (378.515f / 1.512f) * eta - (740.45f / 7.56f) * eta2) +
         m1M * (-17097.8035f / 4.8384f + (28764.25f / 6.72f) * eta + (47.35f / 1.44f) * eta2 +
                m1M * (-7189.233785f / 1.524096f + (458.555f / 3.024f) * eta -
                       (534.5f / 7.2f) * eta2)) *
             chi1 +
         m2M * (-17097.8035f / 4.8384f + (28764.25f / 6.72f) * eta + (47.35f / 1.44f) * eta2 +
                m2M * (-7189.233785f / 1.524096f + (458.555f / 3.024f) * eta -
                       (534.5f / 7.2f) * eta2)) *
             chi2;

  remnant_qnm_f32(m1_s, m2_s, M_s, eta, seta, chi1, chi2, qnm_rd, qnm_damp, qnm_n, w.f_rd, w.f_damp);
  w.f1 = 0.018f / M_s;
  w.f2 = 0.5f * w.f_rd;
  const float g2 = w.c[0], g3 = w.c[1];
  const float f4 = g2 >= 1.0f ? fabsf(w.f_rd - w.f_damp * g3 / g2)
                              : fabsf(w.f_rd + w.f_damp * (-1.0f + sqrtf(1.0f - g2 * g2)) * g3 / g2);
  w.f_cut = floorf(0.2f / M_s / df) * df;

  const float Mf1 = w.f1 * M_s, Mf2 = w.f2 * M_s;
  float d_ins, d_int, d_rd;
  const float p_ins = inspiral_phase_f32(w, Mf1, &d_ins);
  float p_int = intermediate_phase_f32(w, Mf1, &d_int);
  w.beta1 = d_ins - d_int;
  w.beta0 = p_ins - w.beta1 * Mf1 - p_int;
  p_int = intermediate_phase_f32(w, Mf2, &d_int) + w.beta1 * Mf2;
  const float p_rd = ringdown_phase_f32(w, Mf2, &d_rd);
  w.alpha1 = (d_int + w.beta1) - d_rd;
  w.alpha0 = p_int + w.beta0 - w.alpha1 * Mf2 - p_rd;
  ringdown_phase_f32(w, f4 * M_s, &w.t0);
  w.Mf_ref = f_ref * M_s;
  w.psi_ref = raw_phase_f32(w, f_ref);

  if (tidal) {
    const float M = m1 + m2, X1 = m1 / M, X2 = m2 / M;
    const float X1_5 = X1 * X1 * X1 * X1 * X1, X2_5 = X2 * X2 * X2 * X2 * X2;
    const float kappa = (3.0f / 13.0f) *
                        ((1.0f + 12.0f * X2 / X1) * X1_5 * lam1 + (1.0f + 12.0f * X1 / X2) * X2_5 * lam2);
    w.tidal_phase0 = 2.4375f * kappa / (m1M * m2M);
    const float x1s = m1M * m1M, x2s = m2M * m2M, c1s = chi1 * chi1, c2s = chi2 * chi2;
    const float ss = -400.0f * kPi * (dq1 * c1s * x1s + dq2 * c2s * x2s);
    const float sss =
        10.0f * ((x1s + (308.0f / 3.0f) * m1M) * chi1 + (x2s - (89.0f / 3.0f) * m2M) * chi2) * dq1 * x1s * c1s +
        10.0f * ((x2s + (308.0f / 3.0f) * m2M) * chi2 + (x1s - (89.0f / 3.0f) * m1M) * chi1) * dq2 * x2s * c2s -
        440.0f * (do1 * m1M * x1s * c1s * chi1 + do2 * m2M * x2s * c2s * chi2);
    w.tidal_spin = (3.0f / (128.0f * eta)) * (ss + sss);
  } else {
    w.tidal_phase0 = 0.0f;
    w.tidal_spin = 0.0f;
  }

  // Mass powers for fast edge evaluation.
  const float piM = kPi * M_s;
  mp.pi_m13 = cbrtf(piM);
  mp.inv_pi_m13 = 1.0f / mp.pi_m13;
  mp.log_pi_m = logf(piM);
  mp.m13 = cbrtf(M_s);
  mp.log_m = logf(M_s);
  mp.m34 = sqrtf(M_s * sqrtf(M_s));
  mp.mm76 = 1.0f / (M_s * sqrtf(mp.m13));
  mp.inv_m = 1.0f / M_s;
  mp.inv_eta = 1.0f / eta;
  mp.pref = 3.0f / (128.0f * eta);
  mp.Mf_rd = w.f_rd * M_s;
  mp.inv_Mf_damp = 1.0f / (w.f_damp * M_s);
  mp.damp_g3 = w.f_damp * M_s * g3;
  mp.inv_damp_g3 = 1.0f / mp.damp_g3;
}

RF_INLINE float inspiral_amp_f32(const AmpWaveF32& w, float Mf, float* damp) {
  const float m13 = cbrtf(Mf), m23 = m13 * m13, m43 = Mf * m13, m53 = Mf * m23, m2 = Mf * Mf;
  const float* A = w.A;
  const float* c = w.c;
  if (damp) {
    *damp = (2.0f / 3.0f) * A[0] / m13 + A[1] + (4.0f / 3.0f) * A[2] * m13 +
            (5.0f / 3.0f) * A[3] * m23 + 2.0f * A[4] * Mf + (7.0f / 3.0f) * c[0] * m43 +
            (8.0f / 3.0f) * c[1] * m53 + 3.0f * c[2] * m2;
  }
  return 1.0f + A[0] * m23 + A[1] * Mf + A[2] * m43 + A[3] * m53 + A[4] * m2 +
         c[0] * m2 * m13 + c[1] * m2 * m23 + c[2] * m2 * Mf;
}

RF_INLINE float ringdown_amp_f32(const AmpWaveF32& w, float Mf, float* damp) {
  const float s = w.f_damp * w.M_s * w.c[6];
  const float u = Mf - w.f_rd * w.M_s;
  const float den = u * u + s * s;
  const float a = expf(-u * w.c[5] / s) * (s * w.c[4]) / den;
  if (damp) *damp = a * (-w.c[5] / s - 2.0f * u / den);
  return a;
}

RF_INLINE void solve_mid_amp_f32(float f1, float f3, float v1, float v2, float v3, float d1,
                                 float d3, float* delta) {
  // Solve the 5-point Hermite polynomial on [f1, f2=(f1+f3)/2, f3] via shifted coordinate
  // t = (f - f2) / h where h = (f3 - f1)/2, then expand to powers of f.
  // Exact, tiny, and numerically well-conditioned in fp32!
  const float f2 = 0.5f * (f1 + f3);
  const float h = 0.5f * (f3 - f1);
  const float ih = 1.0f / h;
  const float dp1 = d1 * h, dp3 = d3 * h;
  // In t in [-1, 1]: P(0)=v2, P(-1)=v1, P(1)=v3, P'(-1)=dp1, P'(1)=dp3.
  // P(t) = b0 + b1*t + b2*t^2 + b3*t^3 + b4*t^4.
  const float b0 = v2;
  const float S_even = 0.5f * (v3 + v1) - v2;       // b2 + b4
  const float S_odd = 0.5f * (v3 - v1);             // b1 + b3
  const float D_even = 0.5f * (dp3 - dp1);          // 2*b2 + 4*b4
  const float D_odd = 0.5f * (dp3 + dp1);           // b1 + 3*b3
  const float b4 = 0.5f * (D_even - 2.0f * S_even);
  const float b2 = S_even - b4;
  const float b3 = 0.5f * (D_odd - S_odd);
  const float b1 = S_odd - b3;
  // Convert P((f - f2) * ih) to delta[0..4] in powers of f.
  const float q0 = b0, q1 = b1 * ih, q2 = b2 * ih * ih, q3 = b3 * ih * ih * ih,
              q4 = b4 * ih * ih * ih * ih;
  const float m = -f2, m2 = m * m, m3 = m2 * m, m4 = m2 * m2;
  delta[0] = q0 + q1 * m + q2 * m2 + q3 * m3 + q4 * m4;
  delta[1] = q1 + 2.0f * q2 * m + 3.0f * q3 * m2 + 4.0f * q4 * m3;
  delta[2] = q2 + 3.0f * q3 * m + 6.0f * q4 * m2;
  delta[3] = q3 + 4.0f * q4 * m;
  delta[4] = q4;
}

RF_INLINE void setup_amp_f32(float mc, float q, float chi1, float chi2, float lam1, float lam2,
                             bool tidal, float df, const float* qnm_rd, const float* qnm_damp,
                             int qnm_n, AmpWaveF32& w) {
  float m1, m2, eta;
  component_masses_f32(mc, q, m1, m2, eta);
  const float m1_s = m1 * kMtsun, m2_s = m2 * kMtsun, M_s = m1_s + m2_s;
  eta = (m1_s * m2_s) / (M_s * M_s);
  const float eta2 = eta * eta, eta3 = eta2 * eta;
  const float seta = sqrtf(fabsf(1.0f - 4.0f * eta));
  const float sp1 = 1.0f + seta, c12 = chi1 * chi1, c22 = chi2 * chi2;
  const float chi_pn = 0.5f * (chi1 + chi2) * (1.0f - 76.0f * eta / 113.0f) + 0.5f * seta * (chi1 - chi2);
  const float x = chi_pn - 1.0f;
  w.M_s = M_s;
  w.eta = eta;
  for (int i = 0; i < 7; ++i) w.c[i] = eval_phenom_poly(i, eta, eta2, x);

  constexpr float kPi23 = 2.1450293971110256f;
  constexpr float kPi43 = 4.6011511144675056f;
  constexpr float kPi53 = 6.738808595698141f;
  constexpr float kPi2 = kPi * kPi;
  w.A[0] = ((-969.0f + 1804.0f * eta) * kPi23) / 672.0f;
  w.A[1] = ((chi1 * (81.0f * sp1 - 44.0f * eta) + chi2 * (81.0f - 81.0f * seta - 44.0f * eta)) * kPi) / 48.0f;
  w.A[2] = ((-27312085.0f - 10287648.0f * c22 - 10287648.0f * c12 * sp1 + 10287648.0f * c22 * seta +
             24.0f * (-1975055.0f + 857304.0f * c12 - 994896.0f * chi1 * chi2 + 857304.0f * c22) * eta +
             35371056.0f * eta2) *
            kPi43) /
           8.128512e6f;
  w.A[3] = (kPi53 *
            (chi2 * (-285197.0f * (seta - 1.0f) + 4.0f * (-91902.0f + 1579.0f * seta) * eta - 35632.0f * eta2) +
             chi1 * (285197.0f * sp1 - 4.0f * (91902.0f + 1579.0f * seta) * eta - 35632.0f * eta2) +
             42840.0f * (-1.0f + 4.0f * eta) * kPi)) /
           32256.0f;
  w.A[4] = -(kPi2 *
             (-336.0f * (-3248849057.0f + 2943675504.0f * c12 - 3339284256.0f * chi1 * chi2 + 2943675504.0f * c22) *
                  eta2 -
              324322727232.0f * eta3 -
              7.0f * (-177520268561.0f + 107414046432.0f * c22 + 107414046432.0f * c12 * sp1 -
                      107414046432.0f * c22 * seta +
                      11087290368.0f * (chi1 + chi2 + chi1 * seta - chi2 * seta) * kPi) +
              12.0f * eta *
                  (-545384828789.0f - 176491177632.0f * chi1 * chi2 + 202603761360.0f * c22 +
                   77616.0f * c12 * (2610335.0f + 995766.0f * seta) - 77287373856.0f * c22 * seta +
                   5841690624.0f * (chi1 + chi2) * kPi + 21384760320.0f * kPi2))) /
           6.0085960704e10f;

  remnant_qnm_f32(m1_s, m2_s, M_s, eta, seta, chi1, chi2, qnm_rd, qnm_damp, qnm_n, w.f_rd, w.f_damp);
  w.f3 = 0.014f / M_s;
  const float g2 = w.c[5], g3 = w.c[6];
  w.f4 = g2 >= 1.0f ? fabsf(w.f_rd - w.f_damp * g3 / g2)
                    : fabsf(w.f_rd + w.f_damp * (-1.0f + sqrtf(1.0f - g2 * g2)) * g3 / g2);
  w.f_cut = floorf(0.2f / M_s / df) * df;

  float d1, d3;
  const float v1 = inspiral_amp_f32(w, w.f3 * M_s, &d1);
  const float v3 = ringdown_amp_f32(w, w.f4 * M_s, &d3);
  solve_mid_amp_f32(w.f3 * M_s, w.f4 * M_s, v1, w.c[3], v3, d1, d3, w.delta);

  // sqrt(2/3) * pi^(-1/6) * 2 * sqrt(5/(64*pi)) / (MPC/C) * kAmpScale
  constexpr float kAmpPref = 0.21278751013966343f * (kAmpScale / kMpcOverC);
  w.amp0 = kAmpPref * sqrtf(eta) * M_s * M_s;

  if (tidal) {
    const float M = m1 + m2, X1 = m1 / M, X2 = m2 / M;
    const float X1_5 = X1 * X1 * X1 * X1 * X1, X2_5 = X2 * X2 * X2 * X2 * X2;
    const float kappa = (3.0f / 13.0f) *
                        ((1.0f + 12.0f * X2 / X1) * X1_5 * lam1 + (1.0f + 12.0f * X1 / X2) * X2_5 * lam2);
    const float q0 = 0.3586f / sqrtf(m1_s / m2_s);
    const float m_omega = q0 * (1.0f + 3.35411203e-2f * kappa + 4.31460284e-5f * kappa * kappa) /
                          (1.0f + 7.54224145e-2f * kappa + 2.23626859e-4f * kappa * kappa);
    w.f_merger = m_omega / (M_s * kTwoPi);
    // -9 * kappa * (2*sqrt(5/(64*pi)) * 2*sqrt(pi/5)) * (M_s^2 / (MPC/C)) * kAmpScale
    // Note 4 * sqrt(1/64) = 0.5 -> -4.5 * kappa * M_s^2 * (kAmpScale / kMpcOverC)
    w.tidal_amp0 = -4.5f * kappa * M_s * M_s * (kAmpScale / kMpcOverC);
  } else {
    w.f_merger = 0.0f;
    w.tidal_amp0 = 0.0f;
  }
}

// -----------------------------------------------------------------------------
// Fast single-precision edge evaluation (no powf, merger-ringdown skippable).
// Returns scaled amplitude (amp * kAmpScale at 1 Mpc) and phase [rad].
// Pass has_mr = false only if every frequency is below both pw.f2 and aw.f4.
// The merger-ringdown terms are zero in that case.
// -----------------------------------------------------------------------------

RF_INLINE void eval_edge_f32(const PhaseWaveF32& pw, const AmpWaveF32& aw, const MassPowersF32& mp,
                             bool tidal, bool has_mr, float f, float log_f, float f13, float fm13,
                             float f34, float fm76, float inv_f, float& amp, float& phase) {
  constexpr float kThird = 1.0f / 3.0f;
  const float Mf = pw.M_s * f;
  const float v = mp.pi_m13 * f13;
  const float iv = mp.inv_pi_m13 * fm13;
  const float lv = (mp.log_pi_m + log_f) * kThird;
  const float v2 = v * v, iv2 = iv * iv, iv5 = iv2 * iv2 * iv;
  const float m13 = mp.m13 * f13, m23 = m13 * m13;
  const float* p = pw.phi;
  const float* cp = pw.c;
  const float tf2 = iv5 + p[0] * iv2 * iv + p[1] * iv2 + p[2] * iv + p[4] * lv + p[3] +
                    p[6] * lv * v + p[5] * v + p[7] * v2;
  const float ph_ins =
      tf2 * mp.pref - 0.25f * kPi +
      (cp[2] * Mf + 0.75f * cp[3] * Mf * m13 + 0.6f * cp[4] * Mf * m23 + 0.5f * cp[5] * Mf * Mf) *
          mp.inv_eta +
      mp.pref * (pw.qm[0] * iv + pw.qm[1] * v);

  const float iMf = mp.inv_m * inv_f;
  const float ph_int =
      (cp[6] * Mf + cp[7] * (mp.log_m + log_f) - cp[8] * (iMf * iMf * iMf) * kThird) * mp.inv_eta +
      pw.beta1 * Mf + pw.beta0;

  float ph_rd = 0.0f;
  if (has_mr) {
    const float y = (Mf - cp[13] * mp.Mf_rd) * mp.inv_Mf_damp;
    ph_rd = (cp[9] * Mf - cp[10] * iMf + (4.0f * kThird) * cp[11] * (mp.m34 * f34) +
             cp[12] * fast_atanf(y)) *
                mp.inv_eta +
            pw.alpha0 + pw.alpha1 * Mf;
  }
  const float raw = f < pw.f1 ? ph_ins : (f < pw.f2 ? ph_int : ph_rd);
  const bool inside = f < pw.f_cut;
  phase = inside ? -(raw - (pw.t0 * (Mf - pw.Mf_ref) + pw.psi_ref)) : -kTwoPi;

  const float m43 = Mf * m13, m53 = Mf * m23, m2 = Mf * Mf;
  const float* A = aw.A;
  const float* ca = aw.c;
  const float a_ins = 1.0f + A[0] * m23 + A[1] * Mf + A[2] * m43 + A[3] * m53 + A[4] * m2 +
                      ca[0] * m2 * m13 + ca[1] * m2 * m23 + ca[2] * m2 * Mf;
  const float a_int =
      aw.delta[0] + Mf * (aw.delta[1] + Mf * (aw.delta[2] + Mf * (aw.delta[3] + Mf * aw.delta[4])));
  float a_rd = 0.0f;
  if (has_mr) {
    const float u = Mf - mp.Mf_rd;
    a_rd = inside ? fast_expf(-u * ca[5] * mp.inv_damp_g3) * (mp.damp_g3 * ca[4]) /
                        (u * u + mp.damp_g3 * mp.damp_g3)
                  : 0.0f;
  }
  const float a_bbh = aw.amp0 * mp.mm76 * fm76 * (f < aw.f3 ? a_ins : (f < aw.f4 ? a_int : a_rd));

  if (tidal) {
    const float x = v2, x2 = x * x, x32 = x * v, x52 = x32 * x, x4 = x2 * x2;
    const float x289 = fast_expf(5.78f * lv);
    const float x134 = x2 * x * sqrtf(v);
    const float a_tidal =
        aw.tidal_amp0 * x134 * (1.0f + 4.157407407407407f * x + 2519.111111111111f * x289) /
        (1.0f + 13477.8073677f * x4);
    const float f_end = 1.2f * aw.f_merger;
    const float taper =
        f <= aw.f_merger
            ? 1.0f
            : (f >= f_end
                   ? 0.0f
                   : 1.0f / (1.0f + fast_expf(-((f_end - aw.f_merger) / (f - aw.f_merger) +
                                                (f_end - aw.f_merger) / (f - f_end)))));
    amp = taper * (a_bbh + a_tidal);
    const float num = 1.0f - 12.615214237993088f * x + 19.0537346970349f * x32 -
                      21.166863146081035f * x2 + 90.55082156324926f * x52 -
                      60.25357801943598f * x2 * x;
    const float den =
        1.0f - 15.111207827736678f * x + 22.195327350624694f * x32 + 8.064109635305156f * x2;
    phase += pw.tidal_phase0 * x52 * (num / den) - pw.tidal_spin * x;
  } else {
    amp = a_bbh;
  }
}

}  // namespace ripple_fast
#undef RF_INLINE
#undef RF_CONST
