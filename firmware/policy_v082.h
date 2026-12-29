#pragma once
// AERION v0.8.2 — Zero-allocation deterministic policy executor for ESP32.
// Mirrors aerion/policy_v082.py (LinkEstimator + ExpectedUtilityPolicy).
// No heap allocations, no exceptions, bounded retries (max 2).
#include <stdint.h>
#include <math.h>

namespace aerion {
namespace policy_v082 {

static const uint16_t kWireOverhead = 60;
static const int kMaxRetryCap = 2;

enum ReasonCode : uint8_t {
    REASON_OK_UTILITY = 0,
    REASON_FALLBACK_NO_BUDGET = 1,
    REASON_FALLBACK_HIGH_LOSS = 2,
    REASON_FALLBACK_CONSEC_LOSS = 3,
    REASON_CONSERVATIVE_UNCERTAINTY = 4,
    REASON_HYSTERESIS_HOLD = 5,
    REASON_BUDGET_CAPPED = 6,
    REASON_RETRY_POSITIVE_EV = 7,
    REASON_RETRY_BUDGET_INSUFFICIENT = 8,
    REASON_RECONNECT_PROBE = 9,
};

struct LinkSnapshot {
    float rtt_ms;
    float rttvar_ms;
    float jitter_ms;
    float delivery_one_way_ms;
    float loss_mean;
    float loss_std;
    float loss_ucb;
    float bitrate_bps;
    int32_t n_obs;
    int32_t n_loss_obs;
    int32_t consecutive_losses;
    int32_t stale_count;
    bool is_uncertain;
};

struct PolicyParams {
    float edge0, edge1, edge2;
    float gain_8_to_24[4];
    float gain_8_to_48[4];
    float gain_24_to_48[4];
    float lambda_bw;
    float lambda_lat;
    float lambda_rtx;
    float k_sigma;
    float k_sigma_uncertain;
    int32_t max_retry_cap;
    float hysteresis_margin;
    int32_t hysteresis_cooldown;
    float fallback_loss_ucb;
    int32_t fallback_consec_losses;
    int32_t fallback_probe_interval;
    bool enable_fallback;
    float retry_overhead_slack_ms;
};

struct Decision {
    uint8_t selected_bytes; // 0 = local fallback, else 8/24/48
    bool use_fallback;
    uint8_t max_retries;
    float retry_timeout_ms;
    float est_delivery_ms[3];
    float expected_utility[3];
    bool hysteresis_applied;
    bool conservative_mode;
    ReasonCode reason_code;
};

inline float clampf(float x, float lo, float hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

inline int bin_idx(float conf, const PolicyParams& p) {
    if (conf < p.edge0) return 0;
    if (conf < p.edge1) return 1;
    if (conf < p.edge2) return 2;
    return 3;
}

inline float delivery_ucb_ms(const LinkSnapshot& s, uint16_t wire_bytes, float k_sig) {
    float bps = s.bitrate_bps < 1000.0f ? 1000.0f : s.bitrate_bps;
    float ser_ms = (static_cast<float>(wire_bytes) * 8.0f * 1000.0f) / bps;
    float base_prop = s.delivery_one_way_ms < 1.0f ? 1.0f : s.delivery_one_way_ms;
    float j = s.jitter_ms > s.rttvar_ms * 0.5f ? s.jitter_ms : s.rttvar_ms * 0.5f;
    if (j < 1.0f) j = 1.0f;
    return ser_ms + base_prop + k_sig * j;
}

class ExpectedUtilityExecutor {
public:
    explicit ExpectedUtilityExecutor(const PolicyParams& params)
        : params_(params), prev_bytes_(8), cooldown_(0), fallback_streak_(0) {}

    void reset() {
        prev_bytes_ = 8;
        cooldown_ = 0;
        fallback_streak_ = 0;
    }

    Decision decide(float conf8, float conf24, const LinkSnapshot& s, float budget_ms, bool use_hysteresis = true) {
        static const uint8_t kDims[3] = {8, 24, 48};
        const PolicyParams& cfg = params_;
        float budget = budget_ms < 0.0f ? 0.0f : budget_ms;
        bool conservative = s.is_uncertain;
        float k_sig = conservative ? cfg.k_sigma_uncertain : cfg.k_sigma;

        int b8 = bin_idx(conf8, cfg);
        int b24 = bin_idx(conf24, cfg);
        float a8 = clampf(conf8, 0.0f, 1.0f);
        float a24 = clampf(a8 + cfg.gain_8_to_24[b8], 0.0f, 1.0f);
        float cand48a = a8 + cfg.gain_8_to_48[b8];
        float cand48b = a24 + cfg.gain_24_to_48[b24];
        float a48 = clampf(cand48a > cand48b ? cand48a : cand48b, 0.0f, 1.0f);
        float exp_acc[3] = {a8, a24, a48};

        float p_loss = clampf(conservative ? s.loss_ucb : s.loss_mean, 0.0f, 0.95f);
        float fallback_val = cfg.enable_fallback ? (a8 - 0.02f > 0.0f ? a8 - 0.02f : 0.0f) : 0.0f;
        int retry_cap = cfg.max_retry_cap;
        if (retry_cap < 0) retry_cap = 0;
        if (retry_cap > kMaxRetryCap) retry_cap = kMaxRetryCap;

        Decision d;
        d.hysteresis_applied = false;
        d.conservative_mode = conservative;
        bool feasible[3] = {false, false, false};
        int n_feasible = 0;
        uint8_t opt_r[3] = {0, 0, 0};
        float opt_to[3] = {12.0f, 12.0f, 12.0f};

        for (int i = 0; i < 3; ++i) {
            uint16_t wb = kDims[i] + kWireOverhead;
            float del_ms = delivery_ucb_ms(s, wb, k_sig);
            d.est_delivery_ms[i] = del_ms;

            float est_rtt = s.rtt_ms + k_sig * s.rttvar_ms;
            if (del_ms * 2.0f > est_rtt) est_rtt = del_ms * 2.0f;
            float retry_to = est_rtt + cfg.retry_overhead_slack_ms;
            if (retry_to < 12.0f) retry_to = 12.0f;
            opt_to[i] = retry_to;

            if (del_ms > budget) {
                d.expected_utility[i] = -1.0f;
                continue;
            }

            int max_r = 0;
            for (int r = 1; r <= retry_cap; ++r) {
                if (static_cast<float>(r) * retry_to + del_ms <= budget) max_r = r;
            }

            int best_r = 0;
            float best_u = -1e9f;
            for (int r = 0; r <= max_r; ++r) {
                float p_pow = 1.0f;
                float exp_attempts = 0.0f;
                for (int k = 0; k <= r; ++k) {
                    exp_attempts += p_pow;
                    p_pow *= p_loss;
                }
                float pr = 1.0f - p_pow;
                float exp_wire = static_cast<float>(wb) * exp_attempts;
                float q_val = pr * exp_acc[i] + (1.0f - pr) * fallback_val;
                float bw_cost = cfg.lambda_bw * (exp_wire / 108.0f);
                float lat_cost = cfg.lambda_lat * (del_ms / (budget > 1.0f ? budget : 1.0f));
                float rtx_cost = cfg.lambda_rtx * (exp_attempts - 1.0f);
                float u = q_val - bw_cost - lat_cost - rtx_cost;
                if (u > best_u) {
                    best_u = u;
                    best_r = r;
                }
            }
            opt_r[i] = static_cast<uint8_t>(best_r);
            d.expected_utility[i] = best_u;
            feasible[i] = true;
            n_feasible += 1;
        }

        if (n_feasible == 0) {
            if (cooldown_ > 0) cooldown_ -= 1;
            d.selected_bytes = cfg.enable_fallback ? 0 : 8;
            d.use_fallback = cfg.enable_fallback;
            d.max_retries = 0;
            d.retry_timeout_ms = opt_to[0];
            d.reason_code = REASON_FALLBACK_NO_BUDGET;
            return d;
        }
        if (cfg.enable_fallback && s.consecutive_losses >= cfg.fallback_consec_losses) {
            if (cfg.fallback_probe_interval > 0 && fallback_streak_ >= cfg.fallback_probe_interval) {
                fallback_streak_ = 0;
                d.selected_bytes = 8;
                d.use_fallback = false;
                d.max_retries = 0;
                d.retry_timeout_ms = opt_to[0];
                d.conservative_mode = true;
                d.reason_code = REASON_RECONNECT_PROBE;
                return d;
            }
            fallback_streak_ += 1;
            d.selected_bytes = 0;
            d.use_fallback = true;
            d.max_retries = 0;
            d.retry_timeout_ms = opt_to[0];
            d.conservative_mode = true;
            d.reason_code = REASON_FALLBACK_CONSEC_LOSS;
            return d;
        }
        if (cfg.enable_fallback && s.n_loss_obs >= 6 && s.loss_ucb >= cfg.fallback_loss_ucb) {
            if (cfg.fallback_probe_interval > 0 && fallback_streak_ >= cfg.fallback_probe_interval) {
                fallback_streak_ = 0;
                d.selected_bytes = 8;
                d.use_fallback = false;
                d.max_retries = 0;
                d.retry_timeout_ms = opt_to[0];
                d.conservative_mode = true;
                d.reason_code = REASON_RECONNECT_PROBE;
                return d;
            }
            fallback_streak_ += 1;
            d.selected_bytes = 0;
            d.use_fallback = true;
            d.max_retries = 0;
            d.retry_timeout_ms = opt_to[0];
            d.conservative_mode = true;
            d.reason_code = REASON_FALLBACK_HIGH_LOSS;
            return d;
        }
        fallback_streak_ = 0;

        bool eligible[3] = {feasible[0], feasible[1], feasible[2]};
        bool capped_unc = false;
        if (conservative && eligible[2] && n_feasible > 1) {
            eligible[2] = false;
            capped_unc = true;
        }

        int best_i = -1;
        for (int i = 0; i < 3; ++i) {
            if (!eligible[i]) continue;
            if (best_i < 0 || d.expected_utility[i] > d.expected_utility[best_i]) {
                best_i = i;
            }
        }

        ReasonCode reason = REASON_OK_UTILITY;
        if (capped_unc) reason = REASON_CONSERVATIVE_UNCERTAINTY;
        else if (n_feasible < 3) reason = REASON_BUDGET_CAPPED;

        int prev_i = prev_bytes_ == 8 ? 0 : (prev_bytes_ == 24 ? 1 : 2);
        if (use_hysteresis && kDims[best_i] != prev_bytes_ && eligible[prev_i]) {
            float margin = d.expected_utility[best_i] - d.expected_utility[prev_i];
            if (cooldown_ > 0 || margin < cfg.hysteresis_margin) {
                best_i = prev_i;
                d.hysteresis_applied = true;
                reason = REASON_HYSTERESIS_HOLD;
            }
        }

        if (kDims[best_i] != prev_bytes_) {
            prev_bytes_ = kDims[best_i];
            cooldown_ = cfg.hysteresis_cooldown;
        } else if (cooldown_ > 0) {
            cooldown_ -= 1;
        }

        if (reason == REASON_OK_UTILITY) {
            if (opt_r[best_i] > 0) reason = REASON_RETRY_POSITIVE_EV;
            else if (retry_cap > 0 && p_loss > 0.01f) reason = REASON_RETRY_BUDGET_INSUFFICIENT;
        }

        d.selected_bytes = kDims[best_i];
        d.use_fallback = false;
        d.max_retries = opt_r[best_i];
        d.retry_timeout_ms = opt_to[best_i];
        d.reason_code = reason;
        return d;
    }

private:
    PolicyParams params_;
    uint8_t prev_bytes_;
    int32_t cooldown_;
    int32_t fallback_streak_;
};

} // namespace policy_v082
} // namespace aerion
