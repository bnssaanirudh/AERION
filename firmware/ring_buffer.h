#pragma once
#include <cmath>
#include <stdint.h>

namespace aerion {

using std::isfinite;

static const uint32_t kSamplePeriodUs = 20000;      // 50 Hz
static const uint32_t kMaxGapUs = 100000;           // 100 ms gap resets window (matches HHAR rule)
static const uint32_t kJitterThresholdUs = 5000;    // +/-5 ms irregular sample flag

struct ImuSample {
    uint32_t timestamp_us;
    float acc_g[3];
    float gyro_rad_s[3];
    uint8_t valid;
};

struct BufferStats {
    uint32_t total_pushed;
    uint32_t dropped_invalid;
    uint32_t missing_samples;
    uint32_t timing_irregularities;
    uint32_t window_resets;
    uint32_t max_jitter_us;
    uint32_t last_timestamp_us;
    bool has_last;
};

// Bounded, static, zero-heap ring buffer for contiguous 50 Hz IMU windows.
template <int CAPACITY = 128>
class ImuRingBuffer {
public:
    ImuRingBuffer() { reset_all(); }

    void reset_all() {
        head_ = 0;
        count_ = 0;
        stats_.total_pushed = 0;
        stats_.dropped_invalid = 0;
        stats_.missing_samples = 0;
        stats_.timing_irregularities = 0;
        stats_.window_resets = 0;
        stats_.max_jitter_us = 0;
        stats_.last_timestamp_us = 0;
        stats_.has_last = false;
    }

    void clear_window() {
        head_ = 0;
        count_ = 0;
        stats_.window_resets += 1;
    }

    // Returns true if sample was accepted into the contiguous window buffer.
    bool push(const ImuSample& s) {
        if (!s.valid || !is_finite_sample(s)) {
            stats_.dropped_invalid += 1;
            if (count_ > 0) clear_window();
            stats_.has_last = false;
            return false;
        }

        if (stats_.has_last) {
            uint32_t dt = s.timestamp_us - stats_.last_timestamp_us;
            if (dt == 0 || dt > kMaxGapUs) {
                // Large gap or non-monotonic clock jump: reset contiguous window.
                if (dt > kMaxGapUs) {
                    stats_.missing_samples += (dt / kSamplePeriodUs > 1) ? (dt / kSamplePeriodUs - 1) : 1;
                }
                clear_window();
            } else {
                uint32_t jitter = (dt > kSamplePeriodUs) ? (dt - kSamplePeriodUs) : (kSamplePeriodUs - dt);
                if (jitter > stats_.max_jitter_us) stats_.max_jitter_us = jitter;
                if (jitter > kJitterThresholdUs) stats_.timing_irregularities += 1;
            }
        }

        samples_[head_] = s;
        head_ = (head_ + 1) % CAPACITY;
        if (count_ < CAPACITY) count_ += 1;
        stats_.total_pushed += 1;
        stats_.last_timestamp_us = s.timestamp_us;
        stats_.has_last = true;
        return true;
    }

    int size() const { return count_; }
    bool full() const { return count_ == CAPACITY; }
    const BufferStats& stats() const { return stats_; }

    // Export oldest->newest samples into row-major float[6][CAPACITY] matching Python layout:
    //   channels 0..2 = acc_g[0..2], channels 3..5 = gyro_rad_s[0..2].
    bool export_window(float* out_6xcap) const {
        if (count_ != CAPACITY) return false;
        int start = head_;  // When full, head_ points to oldest element.
        for (int t = 0; t < CAPACITY; ++t) {
            const ImuSample& s = samples_[(start + t) % CAPACITY];
            out_6xcap[0 * CAPACITY + t] = s.acc_g[0];
            out_6xcap[1 * CAPACITY + t] = s.acc_g[1];
            out_6xcap[2 * CAPACITY + t] = s.acc_g[2];
            out_6xcap[3 * CAPACITY + t] = s.gyro_rad_s[0];
            out_6xcap[4 * CAPACITY + t] = s.gyro_rad_s[1];
            out_6xcap[5 * CAPACITY + t] = s.gyro_rad_s[2];
        }
        return true;
    }

    // Consume the current window (resetting count while preserving stats & last timestamp).
    void consume() {
        head_ = 0;
        count_ = 0;
    }

private:
    static bool is_finite_sample(const ImuSample& s) {
        return isfinite(s.acc_g[0]) && isfinite(s.acc_g[1]) && isfinite(s.acc_g[2]) &&
               isfinite(s.gyro_rad_s[0]) && isfinite(s.gyro_rad_s[1]) && isfinite(s.gyro_rad_s[2]);
    }

    ImuSample samples_[CAPACITY];
    int head_;
    int count_;
    BufferStats stats_;
};

}  // namespace aerion
