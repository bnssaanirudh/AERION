#pragma once
#include <cmath>
#include <stdint.h>

#ifdef AERION_USE_ORIENT_ROBUST
#include "weights_orient_robust.h"
#else
#include "weights.h"
#endif
#include "features.h"

#ifndef AERION_N_FEATURES
#define AERION_N_FEATURES 258
#endif
#ifndef AERION_HIDDEN
#define AERION_HIDDEN 96
#endif
#ifndef AERION_LATENT_DIM
#define AERION_LATENT_DIM 8
#endif
#ifndef AERION_PREPROCESS_CODE
#define AERION_PREPROCESS_CODE 0
#endif
#ifndef AERION_HAS_FULL_PREFIXES
#define AERION_HAS_FULL_PREFIXES 0
#endif
#ifndef AERION_SAMPLE_EXPECTED_CLASS
#define AERION_SAMPLE_EXPECTED_CLASS 4
#endif

namespace aerion {

inline bool extract_configured_features(const float* win_6x128, float* out_features) {
#if AERION_PREPROCESS_CODE == 0
    return features::extract_baseline_v06(win_6x128, out_features);
#elif AERION_PREPROCESS_CODE == 1
    return features::extract_orient_robust_v1(win_6x128, out_features);
#elif AERION_PREPROCESS_CODE == 2
    return features::extract_hybrid_v1(win_6x128, out_features);
#else
    (void)win_6x128;
    (void)out_features;
    return false;
#endif
}

// Encodes up to `out_dim` latent bytes (8 for base-only legacy weights, 48 for full-prefix).
inline void encode_dims(const float* feat, int8_t* q, int out_dim) {
    float h[AERION_HIDDEN];
    for (int j = 0; j < AERION_HIDDEN; ++j) {
        float s = param_b1[j];
        for (int i = 0; i < AERION_N_FEATURES; ++i) {
            float f = (feat[i] - param_mean[i]) / param_std[i];
            s += std::fmax( -10.f, std::fmin(10.f, f)) * param_w1[i * AERION_HIDDEN + j];
        }
        h[j] = std::tanh(s);
    }
    const int n = out_dim < AERION_LATENT_DIM ? out_dim : AERION_LATENT_DIM;
    for (int j = 0; j < n; ++j) {
        float s = param_b2[j];
        for (int i = 0; i < AERION_HIDDEN; ++i) {
            s += h[i] * param_w2[i * AERION_LATENT_DIM + j];
        }
        float z = std::tanh(s);
        float clipped = std::fmax(-1.f, std::fmin(1.f, z));
        q[j] = static_cast<int8_t>(std::nearbyint(clipped * 127.f));
    }
}

// Backward-compatible base 8-byte encoder.
inline void encode(const float* feat, int8_t* q) {
    encode_dims(feat, q, 8);
}

// Full 48-byte encoder (requires AERION_LATENT_DIM == 48).
inline void encode_full(const float* feat, int8_t* q48) {
    encode_dims(feat, q48, AERION_LATENT_DIM);
}

inline int argmax_head(const int8_t* q, int prefix, const float* w, const float* b) {
    int best = 0;
    float highest = -INFINITY;
    for (int j = 0; j < 6; ++j) {
        float s = b[j];
        for (int i = 0; i < prefix; ++i) {
            s += (static_cast<float>(q[i]) / 127.f) * w[i * 6 + j];
        }
        if (s > highest) {
            best = j;
            highest = s;
        }
    }
    return best;
}

// Backward-compatible base 8-byte classifier.
inline int classify(const int8_t* q) {
    return argmax_head(q, 8, param_w8, param_b8);
}

// Prefix-selectable classifier supporting 8, 24, and 48 bytes.
// Returns -1 if the requested prefix is unsupported by the exported header.
inline int classify_prefix(const int8_t* q, int prefix_bytes) {
    if (prefix_bytes == 8) return argmax_head(q, 8, param_w8, param_b8);
#if AERION_HAS_FULL_PREFIXES
    if (prefix_bytes == 24) return argmax_head(q, 24, param_w24, param_b24);
    if (prefix_bytes == 48) return argmax_head(q, 48, param_w48, param_b48);
#endif
    return -1;
}

// Full onboard pipeline: raw window (6x128) -> features -> int8 latent -> prefix class.
inline bool encode_window(const float* win_6x128, int8_t* q_out, int out_dim = 8, float* feat_scratch = nullptr) {
    static float static_feat[AERION_N_FEATURES];
    float* feat = feat_scratch ? feat_scratch : static_feat;
    if (!extract_configured_features(win_6x128, feat)) return false;
    encode_dims(feat, q_out, out_dim);
    return true;
}

}  // namespace aerion
