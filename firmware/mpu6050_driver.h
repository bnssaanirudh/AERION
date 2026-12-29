#pragma once
#include <math.h>
#include <stdint.h>
#include "ring_buffer.h"

#ifdef ARDUINO
#include <Wire.h>
#endif

namespace aerion {

static const float kDegToRad = 0.017453292519943295f;

enum AccelRange : uint8_t {
    ACCEL_RANGE_2G = 0,   // 16384 LSB/g
    ACCEL_RANGE_4G = 1,   // 8192 LSB/g
    ACCEL_RANGE_8G = 2,   // 4096 LSB/g
    ACCEL_RANGE_16G = 3,  // 2048 LSB/g
};

enum GyroRange : uint8_t {
    GYRO_RANGE_250DPS = 0,   // 131.0 LSB/(deg/s)
    GYRO_RANGE_500DPS = 1,   // 65.5 LSB/(deg/s)
    GYRO_RANGE_1000DPS = 2,  // 32.8 LSB/(deg/s)
    GYRO_RANGE_2000DPS = 3,  // 16.4 LSB/(deg/s)
};

inline float accel_lsb_per_g(AccelRange range) {
    switch (range) {
        case ACCEL_RANGE_2G: return 16384.0f;
        case ACCEL_RANGE_4G: return 8192.0f;
        case ACCEL_RANGE_8G: return 4096.0f;
        case ACCEL_RANGE_16G: return 2048.0f;
    }
    return 8192.0f;
}

inline float gyro_lsb_per_dps(GyroRange range) {
    switch (range) {
        case GYRO_RANGE_250DPS: return 131.0f;
        case GYRO_RANGE_500DPS: return 65.5f;
        case GYRO_RANGE_1000DPS: return 32.8f;
        case GYRO_RANGE_2000DPS: return 16.4f;
    }
    return 65.5f;
}

struct MpuCalibration {
    float acc_bias_g[3];
    float gyro_bias_rad_s[3];
    bool calibrated;
};

inline MpuCalibration default_calibration() {
    MpuCalibration cal = {{0.f, 0.f, 0.f}, {0.f, 0.f, 0.f}, false};
    return cal;
}

// Convert raw signed 16-bit MPU6050 readings [ax,ay,az,gx,gy,gz] to g and rad/s.
// Host-testable without Arduino/I2C hardware.
inline void mpu_raw_to_units(
    const int16_t raw[6],
    AccelRange acc_range,
    GyroRange gyro_range,
    const MpuCalibration& cal,
    float acc_g[3],
    float gyro_rad_s[3]
) {
    const float a_scale = 1.0f / accel_lsb_per_g(acc_range);
    const float g_scale = kDegToRad / gyro_lsb_per_dps(gyro_range);
    for (int i = 0; i < 3; ++i) {
        acc_g[i] = static_cast<float>(raw[i]) * a_scale - cal.acc_bias_g[i];
        gyro_rad_s[i] = static_cast<float>(raw[i + 3]) * g_scale - cal.gyro_bias_rad_s[i];
    }
}

#ifdef ARDUINO
struct MpuConfig {
    int sda_pin;
    int scl_pin;
    uint8_t i2c_addr;
    uint32_t clock_hz;
    AccelRange acc_range;
    GyroRange gyro_range;
};

inline MpuConfig default_mpu_config() {
    MpuConfig cfg = {21, 22, 0x68, 400000, ACCEL_RANGE_4G, GYRO_RANGE_500DPS};
    return cfg;
}

class Mpu6050Driver {
public:
    static const uint8_t kRegSmplrtDiv = 0x19;
    static const uint8_t kRegConfig = 0x1A;
    static const uint8_t kRegGyroConfig = 0x1B;
    static const uint8_t kRegAccelConfig = 0x1C;
    static const uint8_t kRegAccelXoutH = 0x3B;
    static const uint8_t kRegPwrMgmt1 = 0x6B;
    static const uint8_t kRegWhoAmI = 0x75;

    Mpu6050Driver() : cfg_(default_mpu_config()), cal_(default_calibration()), healthy_(false), who_am_i_(0), errors_(0), consecutive_errors_(0) {}

    bool begin(const MpuConfig& cfg = default_mpu_config()) {
        cfg_ = cfg;
        Wire.begin(cfg_.sda_pin, cfg_.scl_pin, cfg_.clock_hz);
        if (!read_reg(kRegWhoAmI, who_am_i_)) {
            healthy_ = false;
            return false;
        }
        // Standard MPU6050 WHO_AM_I is 0x68 (clones/variants occasionally report 0x70/0x72/0x98).
        if (who_am_i_ == 0x00 || who_am_i_ == 0xFF) {
            healthy_ = false;
            return false;
        }
        // Wake sensor and select PLL with X-axis gyroscope reference.
        if (!write_reg(kRegPwrMgmt1, 0x01)) { healthy_ = false; return false; }
        delay(50);
        // DLPF_CFG = 4 -> ~20 Hz bandwidth (anti-aliasing for 50 Hz sampling), 1 kHz internal rate.
        if (!write_reg(kRegConfig, 0x04)) { healthy_ = false; return false; }
        // Sample rate = 1000 / (1 + 19) = 50 Hz.
        if (!write_reg(kRegSmplrtDiv, 19)) { healthy_ = false; return false; }
        if (!write_reg(kRegGyroConfig, static_cast<uint8_t>(cfg_.gyro_range << 3))) { healthy_ = false; return false; }
        if (!write_reg(kRegAccelConfig, static_cast<uint8_t>(cfg_.acc_range << 3))) { healthy_ = false; return false; }
        healthy_ = true;
        consecutive_errors_ = 0;
        return true;
    }

    // Stationary flat calibration (+Z facing up): removes gyro bias and non-gravity acc bias.
    bool calibrate(int n_samples = 100, uint32_t timeout_ms = 5000) {
        if (!healthy_ || n_samples <= 0) return false;
        double acc_sum[3] = {0.0, 0.0, 0.0};
        double gyro_sum[3] = {0.0, 0.0, 0.0};
        MpuCalibration zero_cal = default_calibration();
        int got = 0;
        uint32_t start_ms = millis();
        while (got < n_samples && (millis() - start_ms) < timeout_ms) {
            int16_t raw[6];
            if (read_raw(raw)) {
                float a[3], g[3];
                mpu_raw_to_units(raw, cfg_.acc_range, cfg_.gyro_range, zero_cal, a, g);
                for (int i = 0; i < 3; ++i) {
                    acc_sum[i] += a[i];
                    gyro_sum[i] += g[i];
                }
                ++got;
            }
            delay(20);
        }
        if (got < n_samples / 2) return false;
        for (int i = 0; i < 3; ++i) {
            cal_.acc_bias_g[i] = static_cast<float>(acc_sum[i] / got);
            cal_.gyro_bias_rad_s[i] = static_cast<float>(gyro_sum[i] / got);
        }
        // Preserve +1g gravity reading on Z axis when calibrated flat face-up.
        cal_.acc_bias_g[2] -= 1.0f;
        cal_.calibrated = true;
        return true;
    }

    bool read_sample(ImuSample& out) {
        out.timestamp_us = micros();
        out.valid = 0;
        if (!healthy_) return false;
        int16_t raw[6];
        if (!read_raw(raw)) {
            errors_ += 1;
            consecutive_errors_ += 1;
            if (consecutive_errors_ >= 10) healthy_ = false;
            return false;
        }
        consecutive_errors_ = 0;
        mpu_raw_to_units(raw, cfg_.acc_range, cfg_.gyro_range, cal_, out.acc_g, out.gyro_rad_s);
        out.valid = 1;
        return true;
    }

    bool healthy() const { return healthy_; }
    uint8_t who_am_i() const { return who_am_i_; }
    uint32_t error_count() const { return errors_; }
    const MpuCalibration& calibration() const { return cal_; }

private:
    bool write_reg(uint8_t reg, uint8_t val) {
        Wire.beginTransmission(cfg_.i2c_addr);
        Wire.write(reg);
        Wire.write(val);
        return Wire.endTransmission() == 0;
    }

    bool read_reg(uint8_t reg, uint8_t& val) {
        Wire.beginTransmission(cfg_.i2c_addr);
        Wire.write(reg);
        if (Wire.endTransmission(false) != 0) return false;
        if (Wire.requestFrom(cfg_.i2c_addr, static_cast<uint8_t>(1)) != 1) return false;
        val = Wire.read();
        return true;
    }

    bool read_raw(int16_t raw[6]) {
        Wire.beginTransmission(cfg_.i2c_addr);
        Wire.write(kRegAccelXoutH);
        if (Wire.endTransmission(false) != 0) return false;
        if (Wire.requestFrom(cfg_.i2c_addr, static_cast<uint8_t>(14)) != 14) return false;
        uint8_t buf[14];
        for (int i = 0; i < 14; ++i) buf[i] = Wire.read();
        raw[0] = static_cast<int16_t>((buf[0] << 8) | buf[1]);
        raw[1] = static_cast<int16_t>((buf[2] << 8) | buf[3]);
        raw[2] = static_cast<int16_t>((buf[4] << 8) | buf[5]);
        // buf[6..7] is die temperature (skipped for IMU window).
        raw[3] = static_cast<int16_t>((buf[8] << 8) | buf[9]);
        raw[4] = static_cast<int16_t>((buf[10] << 8) | buf[11]);
        raw[5] = static_cast<int16_t>((buf[12] << 8) | buf[13]);
        return true;
    }

    MpuConfig cfg_;
    MpuCalibration cal_;
    bool healthy_;
    uint8_t who_am_i_;
    uint32_t errors_;
    uint32_t consecutive_errors_;
};
#endif

}  // namespace aerion
