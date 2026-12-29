#pragma once
#include <cmath>
#include <stdint.h>

namespace aerion {
namespace features {

using std::ceil;
using std::cos;
using std::floor;
using std::isfinite;
using std::log1p;
using std::sin;
using std::sqrt;

static const int kWindowSamples = 128;
static const int kNumBins = 16;
static const int kBinWidth = 8;
static const int kChannelFeatureCount = 43;  // 16 means + 16 stds + 5 stats + 6 FFT bands
static const int kBaselineFeatureCount = 258;
static const int kOrientRobustFeatureCount = 331;
static const int kHybridFeatureCount = 589;
static const double kGravityEps = 1e-6;
static const double kPi = 3.14159265358979323846;

// In-place radix-2 Cooley-Tukey FFT for N=128 (zero heap allocation).
inline void fft128(double* re, double* im) {
    // Bit-reversal permutation.
    int j = 0;
    for (int i = 1; i < kWindowSamples; ++i) {
        int bit = kWindowSamples >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) {
            double tr = re[i]; re[i] = re[j]; re[j] = tr;
            double ti = im[i]; im[i] = im[j]; im[j] = ti;
        }
    }
    for (int len = 2; len <= kWindowSamples; len <<= 1) {
        double ang = -2.0 * kPi / static_cast<double>(len);
        double wlen_r = cos(ang);
        double wlen_i = sin(ang);
        int half = len >> 1;
        for (int i = 0; i < kWindowSamples; i += len) {
            double wr = 1.0, wi = 0.0;
            for (int k = 0; k < half; ++k) {
                int u = i + k;
                int v = u + half;
                double vr = re[v] * wr - im[v] * wi;
                double vi = re[v] * wi + im[v] * wr;
                re[v] = re[u] - vr;
                im[v] = im[u] - vi;
                re[u] += vr;
                im[u] += vi;
                double nwr = wr * wlen_r - wi * wlen_i;
                wi = wr * wlen_i + wi * wlen_r;
                wr = nwr;
            }
        }
    }
}

inline void sort_doubles(double* a, int n) {
    for (int i = 1; i < n; ++i) {
        double key = a[i];
        int j = i - 1;
        while (j >= 0 && a[j] > key) {
            a[j + 1] = a[j];
            --j;
        }
        a[j + 1] = key;
    }
}

// Linear-interpolated quantile matching numpy.quantile default method='linear'.
inline double quantile_sorted(const double* sorted, int n, double q) {
    double pos = q * static_cast<double>(n - 1);
    int lo = static_cast<int>(floor(pos));
    int hi = static_cast<int>(ceil(pos));
    double frac = pos - static_cast<double>(lo);
    return sorted[lo] + frac * (sorted[hi] - sorted[lo]);
}

inline double mean_arr(const double* a, int n) {
    double s = 0.0;
    for (int i = 0; i < n; ++i) s += a[i];
    return s / static_cast<double>(n);
}

inline double std_arr(const double* a, int n, double m) {
    double s = 0.0;
    for (int i = 0; i < n; ++i) {
        double d = a[i] - m;
        s += d * d;
    }
    return sqrt(s / static_cast<double>(n));
}

inline double safe_corr(const double* a, const double* b, int n, double eps = kGravityEps) {
    double ma = mean_arr(a, n);
    double mb = mean_arr(b, n);
    double saa = 0.0, sbb = 0.0, sab = 0.0;
    for (int i = 0; i < n; ++i) {
        double da = a[i] - ma;
        double db = b[i] - mb;
        saa += da * da;
        sbb += db * db;
        sab += da * db;
    }
    double denom = sqrt(saa * sbb);
    if (denom <= eps) return 0.0;
    double r = sab / denom;
    if (r > 1.0) return 1.0;
    if (r < -1.0) return -1.0;
    return r;
}

inline double safe_ratio(double num, double den, double eps = kGravityEps, double cap = 2.0) {
    if (den <= eps) return 0.0;
    double r = num / den;
    if (r < 0.0) return 0.0;
    if (r > cap) return cap;
    return r;
}

// Compute the 43-feature block for C channels matching aerion.preprocess._channel_feature_block.
// Output layout matches NumPy: per channel c contiguous [16 bin_means, 16 bin_stds, 5 stats, 6 bands].
inline void channel_feature_block(const double* ch_data, int num_channels, float* out) {
    static const int band_lo[6] = {1, 3, 6, 12, 24, 48};
    static const int band_hi[6] = {3, 6, 12, 24, 48, 65};

    // Static scratch avoids overflowing the 8 KB ESP32 Arduino loopTask stack (zero heap).
    static double re[kWindowSamples];
    static double im[kWindowSamples];
    static double mag[65];

    // Match np.concatenate([bins.mean(-1), bins.std(-1), stats, bands], axis=-1).reshape(N, -1)
    // where each channel row c contributes contiguous [16 bin means, 16 bin stds, 5 stats, 6 bands] = 43 floats.
    for (int c = 0; c < num_channels; ++c) {
        const double* sig = ch_data + c * kWindowSamples;
        float* dst = out + c * kChannelFeatureCount;

        // 16 bin means and 16 bin stds (8 samples per bin).
        for (int b = 0; b < kNumBins; ++b) {
            const double* seg = sig + b * kBinWidth;
            double m = mean_arr(seg, kBinWidth);
            dst[b] = static_cast<float>(m);
            dst[kNumBins + b] = static_cast<float>(std_arr(seg, kBinWidth, m));
        }

        // 5 global stats: mean, std, min, max, rms_diff.
        double g_mean = mean_arr(sig, kWindowSamples);
        double g_std = std_arr(sig, kWindowSamples, g_mean);
        double g_min = sig[0], g_max = sig[0];
        double diff_sq = 0.0;
        for (int i = 0; i < kWindowSamples; ++i) {
            if (sig[i] < g_min) g_min = sig[i];
            if (sig[i] > g_max) g_max = sig[i];
            if (i + 1 < kWindowSamples) {
                double d = sig[i + 1] - sig[i];
                diff_sq += d * d;
            }
        }
        double rms_diff = sqrt(diff_sq / static_cast<double>(kWindowSamples - 1));
        dst[32] = static_cast<float>(g_mean);
        dst[33] = static_cast<float>(g_std);
        dst[34] = static_cast<float>(g_min);
        dst[35] = static_cast<float>(g_max);
        dst[36] = static_cast<float>(rms_diff);

        // 6 log1p FFT power bands on centered signal.
        for (int i = 0; i < kWindowSamples; ++i) {
            re[i] = sig[i] - g_mean;
            im[i] = 0.0;
        }
        fft128(re, im);
        const double scale = 1.0 / static_cast<double>(kWindowSamples * kWindowSamples);
        for (int k = 0; k < 65; ++k) {
            mag[k] = (re[k] * re[k] + im[k] * im[k]) * scale;
        }
        for (int b = 0; b < 6; ++b) {
            double sum = 0.0;
            for (int k = band_lo[b]; k < band_hi[b]; ++k) sum += mag[k];
            dst[37 + b] = static_cast<float>(log1p(sum));
        }
    }
}

// Extract baseline_v0.6 (258 features) from row-major float[6][128].
inline bool extract_baseline_v06(const float* win_6x128, float* out_258) {
    static double ch[6 * kWindowSamples];
    for (int i = 0; i < 6 * kWindowSamples; ++i) {
        if (!isfinite(win_6x128[i])) return false;
        ch[i] = static_cast<double>(win_6x128[i]);
    }
    channel_feature_block(ch, 6, out_258);
    for (int i = 0; i < kBaselineFeatureCount; ++i) {
        if (!isfinite(out_258[i])) return false;
    }
    return true;
}

// Extract orient_robust_v1 (331 SO(3)-invariant features) from row-major float[6][128].
// Matches aerion.preprocess.orient_robust_features using double intermediates.
inline bool extract_orient_robust_v1(const float* win_6x128, float* out_331) {
    for (int i = 0; i < 6 * kWindowSamples; ++i) {
        if (!isfinite(win_6x128[i])) return false;
    }

    // 1. Estimate window gravity vector mean(acc).
    double grav_vec[3] = {0.0, 0.0, 0.0};
    for (int c = 0; c < 3; ++c) {
        double s = 0.0;
        const float* a = win_6x128 + c * kWindowSamples;
        for (int t = 0; t < kWindowSamples; ++t) s += static_cast<double>(a[t]);
        grav_vec[c] = s / static_cast<double>(kWindowSamples);
    }
    double grav_norm = sqrt(
        grav_vec[0] * grav_vec[0] + grav_vec[1] * grav_vec[1] + grav_vec[2] * grav_vec[2]
    );
    double g_hat[3] = {0.0, 0.0, 0.0};
    if (grav_norm >= kGravityEps) {
        g_hat[0] = grav_vec[0] / grav_norm;
        g_hat[1] = grav_vec[1] / grav_norm;
        g_hat[2] = grav_vec[2] / grav_norm;
    }

    // 2. Build 7 rotation-invariant virtual channels (static scratch: zero heap, minimal stack).
    static double inv[7 * kWindowSamples];
    double* acc_mag = inv + 0 * kWindowSamples;
    double* gyro_mag = inv + 1 * kWindowSamples;
    double* acc_vert = inv + 2 * kWindowSamples;
    double* acc_horiz = inv + 3 * kWindowSamples;
    double* acc_dyn_mag = inv + 4 * kWindowSamples;
    double* gyro_vert = inv + 5 * kWindowSamples;
    double* gyro_horiz = inv + 6 * kWindowSamples;
    static double acc_dyn_dot_gyro[kWindowSamples];

    for (int t = 0; t < kWindowSamples; ++t) {
        double ax = static_cast<double>(win_6x128[0 * kWindowSamples + t]);
        double ay = static_cast<double>(win_6x128[1 * kWindowSamples + t]);
        double az = static_cast<double>(win_6x128[2 * kWindowSamples + t]);
        double gx = static_cast<double>(win_6x128[3 * kWindowSamples + t]);
        double gy = static_cast<double>(win_6x128[4 * kWindowSamples + t]);
        double gz = static_cast<double>(win_6x128[5 * kWindowSamples + t]);

        double dax = ax - grav_vec[0];
        double day = ay - grav_vec[1];
        double daz = az - grav_vec[2];

        acc_mag[t] = sqrt(ax * ax + ay * ay + az * az);
        gyro_mag[t] = sqrt(gx * gx + gy * gy + gz * gz);
        acc_dyn_mag[t] = sqrt(dax * dax + day * day + daz * daz);

        double av = ax * g_hat[0] + ay * g_hat[1] + az * g_hat[2];
        double ahx = ax - av * g_hat[0];
        double ahy = ay - av * g_hat[1];
        double ahz = az - av * g_hat[2];
        acc_vert[t] = av;
        acc_horiz[t] = sqrt(ahx * ahx + ahy * ahy + ahz * ahz);

        double gv = gx * g_hat[0] + gy * g_hat[1] + gz * g_hat[2];
        double ghx = gx - gv * g_hat[0];
        double ghy = gy - gv * g_hat[1];
        double ghz = gz - gv * g_hat[2];
        gyro_vert[t] = gv;
        gyro_horiz[t] = sqrt(ghx * ghx + ghy * ghy + ghz * ghz);

        acc_dyn_dot_gyro[t] = dax * gx + day * gy + daz * gz;
    }

    // 3. 7 * 43 = 301 channel features.
    channel_feature_block(inv, 7, out_331);

    // 4. 30 scalar rotation-invariant features.
    static double jerk[kWindowSamples - 1];
    static double alpha[kWindowSamples - 1];
    double j_max = 0.0, a_max = 0.0;
    for (int t = 0; t < kWindowSamples - 1; ++t) {
        double dax = static_cast<double>(win_6x128[0 * kWindowSamples + t + 1]) -
                     static_cast<double>(win_6x128[0 * kWindowSamples + t]);
        double day = static_cast<double>(win_6x128[1 * kWindowSamples + t + 1]) -
                     static_cast<double>(win_6x128[1 * kWindowSamples + t]);
        double daz = static_cast<double>(win_6x128[2 * kWindowSamples + t + 1]) -
                     static_cast<double>(win_6x128[2 * kWindowSamples + t]);
        jerk[t] = sqrt(dax * dax + day * day + daz * daz);
        if (t == 0 || jerk[t] > j_max) j_max = jerk[t];

        double dgx = static_cast<double>(win_6x128[3 * kWindowSamples + t + 1]) -
                     static_cast<double>(win_6x128[3 * kWindowSamples + t]);
        double dgy = static_cast<double>(win_6x128[4 * kWindowSamples + t + 1]) -
                     static_cast<double>(win_6x128[4 * kWindowSamples + t]);
        double dgz = static_cast<double>(win_6x128[5 * kWindowSamples + t + 1]) -
                     static_cast<double>(win_6x128[5 * kWindowSamples + t]);
        alpha[t] = sqrt(dgx * dgx + dgy * dgy + dgz * dgz);
        if (t == 0 || alpha[t] > a_max) a_max = alpha[t];
    }

    double j_mean = mean_arr(jerk, kWindowSamples - 1);
    double j_std = std_arr(jerk, kWindowSamples - 1, j_mean);
    sort_doubles(jerk, kWindowSamples - 1);
    double j_q90 = quantile_sorted(jerk, kWindowSamples - 1, 0.90);

    double a_mean = mean_arr(alpha, kWindowSamples - 1);
    double a_std = std_arr(alpha, kWindowSamples - 1, a_mean);
    sort_doubles(alpha, kWindowSamples - 1);
    double a_q90 = quantile_sorted(alpha, kWindowSamples - 1, 0.90);

    double dot_mean = mean_arr(acc_dyn_dot_gyro, kWindowSamples);
    double dot_std = std_arr(acc_dyn_dot_gyro, kWindowSamples, dot_mean);
    double dot_min = acc_dyn_dot_gyro[0], dot_max = acc_dyn_dot_gyro[0];
    for (int t = 1; t < kWindowSamples; ++t) {
        if (acc_dyn_dot_gyro[t] < dot_min) dot_min = acc_dyn_dot_gyro[t];
        if (acc_dyn_dot_gyro[t] > dot_max) dot_max = acc_dyn_dot_gyro[t];
    }

    double corr_vh = safe_corr(acc_vert, acc_horiz, kWindowSamples);
    double corr_dg = safe_corr(acc_dyn_mag, gyro_mag, kWindowSamples);

    static double sorted_buf[kWindowSamples];
    for (int t = 0; t < kWindowSamples; ++t) sorted_buf[t] = acc_mag[t];
    sort_doubles(sorted_buf, kWindowSamples);
    double aq10 = quantile_sorted(sorted_buf, kWindowSamples, 0.10);
    double aq25 = quantile_sorted(sorted_buf, kWindowSamples, 0.25);
    double aq50 = quantile_sorted(sorted_buf, kWindowSamples, 0.50);
    double aq75 = quantile_sorted(sorted_buf, kWindowSamples, 0.75);
    double aq90 = quantile_sorted(sorted_buf, kWindowSamples, 0.90);
    double aiqr = aq75 - aq25;

    for (int t = 0; t < kWindowSamples; ++t) sorted_buf[t] = gyro_mag[t];
    sort_doubles(sorted_buf, kWindowSamples);
    double gq10 = quantile_sorted(sorted_buf, kWindowSamples, 0.10);
    double gq25 = quantile_sorted(sorted_buf, kWindowSamples, 0.25);
    double gq50 = quantile_sorted(sorted_buf, kWindowSamples, 0.50);
    double gq75 = quantile_sorted(sorted_buf, kWindowSamples, 0.75);
    double gq90 = quantile_sorted(sorted_buf, kWindowSamples, 0.90);
    double giqr = gq75 - gq25;

    double av_std = std_arr(acc_vert, kWindowSamples, mean_arr(acc_vert, kWindowSamples));
    double ad_std = std_arr(acc_dyn_mag, kWindowSamples, mean_arr(acc_dyn_mag, kWindowSamples));
    double r_av_ad = safe_ratio(av_std, ad_std, kGravityEps, 2.0);

    double gv_e = 0.0, gm_e = 0.0, ah_e = 0.0, ad_e = 0.0;
    for (int t = 0; t < kWindowSamples; ++t) {
        gv_e += gyro_vert[t] * gyro_vert[t];
        gm_e += gyro_mag[t] * gyro_mag[t];
        ah_e += acc_horiz[t] * acc_horiz[t];
        ad_e += acc_dyn_mag[t] * acc_dyn_mag[t];
    }
    double r_gv_gm = safe_ratio(gv_e / kWindowSamples, gm_e / kWindowSamples, kGravityEps, 1.0);
    double r_ah_ad = safe_ratio(ah_e / kWindowSamples, ad_e / kWindowSamples, kGravityEps, 1.0);

    float* s = out_331 + 7 * kChannelFeatureCount;
    int idx = 0;
    s[idx++] = static_cast<float>(grav_norm);
    s[idx++] = static_cast<float>(j_mean);
    s[idx++] = static_cast<float>(j_std);
    s[idx++] = static_cast<float>(j_max);
    s[idx++] = static_cast<float>(j_q90);
    s[idx++] = static_cast<float>(a_mean);
    s[idx++] = static_cast<float>(a_std);
    s[idx++] = static_cast<float>(a_max);
    s[idx++] = static_cast<float>(a_q90);
    s[idx++] = static_cast<float>(dot_mean);
    s[idx++] = static_cast<float>(dot_std);
    s[idx++] = static_cast<float>(dot_min);
    s[idx++] = static_cast<float>(dot_max);
    s[idx++] = static_cast<float>(corr_vh);
    s[idx++] = static_cast<float>(corr_dg);
    s[idx++] = static_cast<float>(aq10);
    s[idx++] = static_cast<float>(aq25);
    s[idx++] = static_cast<float>(aq50);
    s[idx++] = static_cast<float>(aq75);
    s[idx++] = static_cast<float>(aq90);
    s[idx++] = static_cast<float>(aiqr);
    s[idx++] = static_cast<float>(gq10);
    s[idx++] = static_cast<float>(gq25);
    s[idx++] = static_cast<float>(gq50);
    s[idx++] = static_cast<float>(gq75);
    s[idx++] = static_cast<float>(gq90);
    s[idx++] = static_cast<float>(giqr);
    s[idx++] = static_cast<float>(r_av_ad);
    s[idx++] = static_cast<float>(r_gv_gm);
    s[idx++] = static_cast<float>(r_ah_ad);

    for (int i = 0; i < kOrientRobustFeatureCount; ++i) {
        if (!isfinite(out_331[i])) return false;
    }
    return true;
}

inline bool extract_hybrid_v1(const float* win_6x128, float* out_589) {
    return extract_baseline_v06(win_6x128, out_589) &&
           extract_orient_robust_v1(win_6x128, out_589 + kBaselineFeatureCount);
}

}  // namespace features
}  // namespace aerion
