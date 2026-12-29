#include "inference.h"
#include "mpu6050_driver.h"
#include "ring_buffer.h"
#include "wifi_transport.h"

#ifndef AERION_MODEL_CODE
#define AERION_MODEL_CODE 0
#endif
#ifndef AERION_DEADLINE_MS
#define AERION_DEADLINE_MS 150
#endif
#ifndef AERION_I2C_SDA
#define AERION_I2C_SDA 21
#endif
#ifndef AERION_I2C_SCL
#define AERION_I2C_SCL 22
#endif
#ifndef AERION_MPU_ADDR
#define AERION_MPU_ADDR 0x68
#endif

// Static, bounded global buffers (zero heap allocation in acquisition/inference loop).
static aerion::ImuRingBuffer<128> g_ring;
static aerion::Mpu6050Driver g_mpu;
#if defined(ARDUINO) && defined(AERION_ENABLE_WIFI)
static aerion::WifiUdpTransport g_wifi;
#endif
static float g_window[6 * 128];
static float g_features[AERION_N_FEATURES];
static int8_t g_latent[AERION_LATENT_DIM];
static uint32_t g_next_sample_us = 0;
static uint32_t g_last_retry_ms = 0;
static uint32_t g_windows_emitted = 0;

static void print_prefix_result(const char* tag, const int8_t* q, uint32_t feat_us, uint32_t enc_us) {
    int c8 = aerion::classify_prefix(q, 8);
    int c24 = aerion::classify_prefix(q, 24);
    int c48 = aerion::classify_prefix(q, 48);
    const aerion::BufferStats& st = g_ring.stats();
    Serial.printf(
        "%s win=%lu c8=%d c24=%d c48=%d feat_us=%lu enc_us=%lu miss=%lu drop=%lu jitter_max=%lu resets=%lu\n",
        tag,
        static_cast<unsigned long>(g_windows_emitted),
        c8, c24, c48,
        static_cast<unsigned long>(feat_us),
        static_cast<unsigned long>(enc_us),
        static_cast<unsigned long>(st.missing_samples),
        static_cast<unsigned long>(st.dropped_invalid),
        static_cast<unsigned long>(st.max_jitter_us),
        static_cast<unsigned long>(st.window_resets)
    );
    Serial.print("Q ");
    for (int i = 0; i < AERION_LATENT_DIM; ++i) {
        if (i) Serial.print(',');
        Serial.print(static_cast<int>(q[i]));
    }
    Serial.println();
}

static void handle_serial_command() {
    if (!Serial.available()) return;
    int cmd = Serial.peek();

    // 'R' + 3072-byte float32[6][128] row-major raw window (host-replay mode).
    if (cmd == 'R') {
        Serial.read();
        size_t need = sizeof(g_window);
        if (Serial.readBytes(reinterpret_cast<char*>(g_window), need) != need) {
            Serial.println("ERR incomplete_window");
            return;
        }
        uint32_t t0 = micros();
        bool ok = aerion::extract_configured_features(g_window, g_features);
        uint32_t t1 = micros();
        if (!ok) {
            Serial.println("ERR invalid_features");
            return;
        }
        aerion::encode_full(g_features, g_latent);
        uint32_t t2 = micros();
        g_windows_emitted += 1;
        print_prefix_result("REPLAY", g_latent, t1 - t0, t2 - t1);
        return;
    }

    // 'F' + AERION_N_FEATURES * 4 byte unnormalized feature frame (explicit feature mode).
    if (cmd == 'F') {
        Serial.read();
        size_t need = sizeof(g_features);
        if (Serial.readBytes(reinterpret_cast<char*>(g_features), need) != need) {
            Serial.println("ERR incomplete_frame");
            return;
        }
        aerion::encode_full(g_features, g_latent);
        Serial.println(aerion::classify(g_latent));
        return;
    }

    // 'C': trigger stationary flat MPU6050 recalibration.
    if (cmd == 'C') {
        Serial.read();
        bool ok = g_mpu.calibrate(100, 5000);
        g_ring.clear_window();
        Serial.printf("CAL ok=%d who=0x%02X\n", ok ? 1 : 0, g_mpu.who_am_i());
        return;
    }

    // Backward-compatible v0.6 fallback: raw unprefixed float32[AERION_N_FEATURES] frame.
    if (Serial.readBytes(reinterpret_cast<char*>(g_features), sizeof(g_features)) != sizeof(g_features)) {
        Serial.println("incomplete frame");
        return;
    }
    aerion::encode(g_features, g_latent);
    Serial.println(aerion::classify(g_latent));
}

void setup() {
    Serial.begin(115200);
    Serial.setTimeout(500);
    Serial.printf(
        "AERION model=%s pre=%s feat=%d latent=%d self-test class %d (expected %d)\n",
        AERION_MODEL_ID,
        AERION_PREPROCESS_VERSION,
        AERION_N_FEATURES,
        AERION_LATENT_DIM,
        aerion::classify(sample_code),
        AERION_SAMPLE_EXPECTED_CLASS
    );
#ifndef AERION_DISABLE_MPU
    aerion::MpuConfig cfg = aerion::default_mpu_config();
    cfg.sda_pin = AERION_I2C_SDA;
    cfg.scl_pin = AERION_I2C_SCL;
    cfg.i2c_addr = AERION_MPU_ADDR;
    if (g_mpu.begin(cfg)) {
        Serial.printf("MPU6050 ready addr=0x%02X who=0x%02X sda=%d scl=%d\n", cfg.i2c_addr, g_mpu.who_am_i(), cfg.sda_pin, cfg.scl_pin);
    } else {
        Serial.println("MPU6050 absent; replay mode active (will retry I2C)");
    }
#else
    Serial.println("MPU6050 disabled by build flag; replay mode active");
#endif
#if defined(ARDUINO) && defined(AERION_ENABLE_WIFI)
    if (g_wifi.begin()) {
        Serial.println("Wi-Fi UDP v2 transport initialized (no hardcoded credentials)");
        g_wifi.sync_clock(150);
    } else {
        Serial.println("Wi-Fi credentials not configured; local serial/fallback mode active");
    }
#endif
    g_next_sample_us = micros() + aerion::kSamplePeriodUs;
}

void loop() {
    handle_serial_command();

#ifndef AERION_DISABLE_MPU
    if (!g_mpu.healthy()) {
        if (millis() - g_last_retry_ms >= 5000) {
            g_last_retry_ms = millis();
            aerion::MpuConfig cfg = aerion::default_mpu_config();
            cfg.sda_pin = AERION_I2C_SDA;
            cfg.scl_pin = AERION_I2C_SCL;
            cfg.i2c_addr = AERION_MPU_ADDR;
            if (g_mpu.begin(cfg)) {
                Serial.printf("MPU6050 recovered who=0x%02X\n", g_mpu.who_am_i());
                g_next_sample_us = micros() + aerion::kSamplePeriodUs;
            }
        }
        return;
    }

    uint32_t now_us = micros();
    if (static_cast<int32_t>(now_us - g_next_sample_us) >= 0) {
        g_next_sample_us += aerion::kSamplePeriodUs;
        // Guard against long stalls causing a burst catch-up loop.
        if (static_cast<int32_t>(now_us - g_next_sample_us) >= static_cast<int32_t>(aerion::kSamplePeriodUs)) {
            g_next_sample_us = now_us + aerion::kSamplePeriodUs;
        }
        aerion::ImuSample s;
        if (g_mpu.read_sample(s)) {
            g_ring.push(s);
            if (g_ring.full()) {
                g_ring.export_window(g_window);
                g_ring.consume();
                uint32_t t0 = micros();
                bool ok = aerion::extract_configured_features(g_window, g_features);
                uint32_t t1 = micros();
                if (ok) {
                    aerion::encode_full(g_features, g_latent);
                    uint32_t t2 = micros();
                    g_windows_emitted += 1;
#if defined(ARDUINO) && defined(AERION_ENABLE_WIFI)
                    uint8_t gw_cls = 0;
                    uint16_t send_prefix = (AERION_HAS_FULL_PREFIXES ? 24 : 8);
                    bool sent_ok = g_wifi.send_latent(
                        g_windows_emitted,
                        static_cast<uint8_t>(AERION_MODEL_CODE),
                        g_latent,
                        send_prefix,
                        AERION_DEADLINE_MS,
                        gw_cls
                    );
                    if ((g_windows_emitted % 25) == 0) g_wifi.send_telemetry();
                    if (!sent_ok) {
                        print_prefix_result("LOCAL_FALLBACK", g_latent, t1 - t0, t2 - t1);
                    } else {
                        Serial.printf("WIFI win=%lu prefix=%u gw_cls=%u\n", static_cast<unsigned long>(g_windows_emitted), send_prefix, gw_cls);
                    }
#else
                    print_prefix_result("LIVE", g_latent, t1 - t0, t2 - t1);
#endif
                } else {
                    Serial.println("ERR live_feature_extraction");
                }
            }
        }
    }
#endif
}
