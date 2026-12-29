#include "inference.h"
#include "mpu6050_driver.h"
#include "ring_buffer.h"
#include "wifi_transport.h"
#if defined(AERION_ENABLE_TLS)
#include "tls_transport.h"
#endif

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
#if defined(AERION_ENABLE_TLS)
static aerion::WifiTlsTransport g_wifi;
#else
static aerion::WifiUdpTransport g_wifi;
#endif
#endif
static float g_window[6 * 128];
static float g_features[AERION_N_FEATURES];
static int8_t g_latent[AERION_LATENT_DIM];
static uint32_t g_next_sample_us = 0;
static uint32_t g_last_retry_ms = 0;
static uint32_t g_windows_emitted = 0;
static bool g_stream_raw = false;
static uint32_t g_last_raw_us = 0;

static void print_prefix_result(const char* tag, const int8_t* q, uint32_t feat_us, uint32_t enc_us) {
    uint32_t tc0 = micros();
    int c8 = aerion::classify_prefix(q, 8);
    int c24 = aerion::classify_prefix(q, 24);
    int c48 = aerion::classify_prefix(q, 48);
    uint32_t cls_us = micros() - tc0;
    const aerion::BufferStats& st = g_ring.stats();
    uint32_t free_heap = 0;
#if defined(ESP32)
    free_heap = ESP.getFreeHeap();
#endif
    Serial.printf(
        "%s win=%lu c8=%d c24=%d c48=%d feat_us=%lu enc_us=%lu cls_us=%lu heap=%lu miss=%lu drop=%lu jitter_max=%lu resets=%lu\n",
        tag,
        static_cast<unsigned long>(g_windows_emitted),
        c8, c24, c48,
        static_cast<unsigned long>(feat_us),
        static_cast<unsigned long>(enc_us),
        static_cast<unsigned long>(cls_us),
        static_cast<unsigned long>(free_heap),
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

static void print_hil_info() {
    const char* chip = "unknown";
    int rev = 0;
    uint32_t mac32 = 0, heap = 0, min_heap = 0, max_alloc = 0;
#if defined(ESP32)
    chip = ESP.getChipModel();
    rev = ESP.getChipRevision();
    mac32 = static_cast<uint32_t>(ESP.getEfuseMac() & 0xFFFFFFFFu);
    heap = ESP.getFreeHeap();
    min_heap = ESP.getMinFreeHeap();
    max_alloc = ESP.getMaxAllocHeap();
#endif
    int mpu_ok = 0;
    uint8_t who = 0;
#ifndef AERION_DISABLE_MPU
    mpu_ok = g_mpu.healthy() ? 1 : 0;
    who = g_mpu.who_am_i();
#endif
    int wifi_en = 0;
#if defined(ARDUINO) && defined(AERION_ENABLE_WIFI)
    wifi_en = 1;
#endif
    Serial.printf(
        "INFO chip=%s rev=%d mac=%08lX model=%s model_code=%d pre=%s feat=%d latent=%d heap=%lu min_heap=%lu max_alloc=%lu mpu_ok=%d who=0x%02X sda=%d scl=%d addr=0x%02X wifi=%d\n",
        chip, rev, static_cast<unsigned long>(mac32),
        AERION_MODEL_ID, static_cast<int>(AERION_MODEL_CODE),
        AERION_PREPROCESS_VERSION, AERION_N_FEATURES, AERION_LATENT_DIM,
        static_cast<unsigned long>(heap),
        static_cast<unsigned long>(min_heap),
        static_cast<unsigned long>(max_alloc),
        mpu_ok, who, AERION_I2C_SDA, AERION_I2C_SCL, AERION_MPU_ADDR, wifi_en
    );
}

static void print_hil_stats() {
    const aerion::BufferStats& st = g_ring.stats();
    uint32_t mpu_err = 0, heap = 0, min_heap = 0;
#ifndef AERION_DISABLE_MPU
    mpu_err = g_mpu.error_count();
#endif
#if defined(ESP32)
    heap = ESP.getFreeHeap();
    min_heap = ESP.getMinFreeHeap();
#endif
    uint32_t ws = 0, wr = 0, wa = 0, wf = 0, wc = 0;
#if defined(ARDUINO) && defined(AERION_ENABLE_WIFI)
    ws = g_wifi.stats.windows_sent;
    wr = g_wifi.stats.retries;
    wa = g_wifi.stats.acks;
    wf = g_wifi.stats.local_fallbacks;
    wc = g_wifi.stats.reconnects;
#endif
    Serial.printf(
        "STATS win=%lu pushed=%lu miss=%lu drop=%lu irreg=%lu jitter_max=%lu resets=%lu mpu_err=%lu heap=%lu min_heap=%lu wifi_sent=%lu wifi_rtx=%lu wifi_ack=%lu wifi_fb=%lu wifi_reconn=%lu\n",
        static_cast<unsigned long>(g_windows_emitted),
        static_cast<unsigned long>(st.total_pushed),
        static_cast<unsigned long>(st.missing_samples),
        static_cast<unsigned long>(st.dropped_invalid),
        static_cast<unsigned long>(st.timing_irregularities),
        static_cast<unsigned long>(st.max_jitter_us),
        static_cast<unsigned long>(st.window_resets),
        static_cast<unsigned long>(mpu_err),
        static_cast<unsigned long>(heap),
        static_cast<unsigned long>(min_heap),
        static_cast<unsigned long>(ws),
        static_cast<unsigned long>(wr),
        static_cast<unsigned long>(wa),
        static_cast<unsigned long>(wf),
        static_cast<unsigned long>(wc)
    );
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

    // 'I': board, firmware, sensor, and heap identification snapshot.
    if (cmd == 'I') {
        Serial.read();
        print_hil_info();
        return;
    }

    // 'S': sampling, ring-buffer, heap, and Wi-Fi diagnostics snapshot.
    if (cmd == 'S') {
        Serial.read();
        print_hil_stats();
        return;
    }

    // 'U': single IMU unit-verification read (g and rad/s).
    if (cmd == 'U') {
        Serial.read();
#ifndef AERION_DISABLE_MPU
        aerion::ImuSample s;
        bool ok = g_mpu.read_sample(s);
        float amag = ok ? sqrtf(s.acc_g[0]*s.acc_g[0] + s.acc_g[1]*s.acc_g[1] + s.acc_g[2]*s.acc_g[2]) : 0.0f;
        float gmag = ok ? sqrtf(s.gyro_rad_s[0]*s.gyro_rad_s[0] + s.gyro_rad_s[1]*s.gyro_rad_s[1] + s.gyro_rad_s[2]*s.gyro_rad_s[2]) : 0.0f;
        Serial.printf(
            "UNIT ok=%d who=0x%02X ax=%.4f ay=%.4f az=%.4f amag=%.4f gx=%.4f gy=%.4f gz=%.4f gmag=%.4f\n",
            ok ? 1 : 0, g_mpu.who_am_i(),
            s.acc_g[0], s.acc_g[1], s.acc_g[2], amag,
            s.gyro_rad_s[0], s.gyro_rad_s[1], s.gyro_rad_s[2], gmag
        );
#else
        Serial.println("UNIT ok=0 who=0x00 disabled=1");
#endif
        return;
    }

    // 'D': toggle raw 50 Hz timing-delta & unit stream for HIL stability checks.
    if (cmd == 'D') {
        Serial.read();
        g_stream_raw = !g_stream_raw;
        g_last_raw_us = 0;
        Serial.printf("STREAM_RAW on=%d\n", g_stream_raw ? 1 : 0);
        return;
    }

    // 'W': Wi-Fi association and NTP-style clock sync diagnostic.
    if (cmd == 'W') {
        Serial.read();
#if defined(ARDUINO) && defined(AERION_ENABLE_WIFI)
        bool synced = g_wifi.sync_clock(200);
        char ip_buf[20];
        g_wifi.copy_local_ip(ip_buf, sizeof(ip_buf));
        Serial.printf(
            "WIFI_STAT ok=%d connected=%d rssi=%ld ip=%s offset_ms=%.2f rtt_ms=%.2f sync=%lu sent=%lu rtx=%lu ack=%lu fb=%lu reconn=%lu\n",
            synced ? 1 : 0,
            g_wifi.connected() ? 1 : 0,
            static_cast<long>(g_wifi.rssi()),
            ip_buf,
            g_wifi.clock.offset_ms,
            g_wifi.clock.rtt_ms,
            static_cast<unsigned long>(g_wifi.stats.sync_count),
            static_cast<unsigned long>(g_wifi.stats.windows_sent),
            static_cast<unsigned long>(g_wifi.stats.retries),
            static_cast<unsigned long>(g_wifi.stats.acks),
            static_cast<unsigned long>(g_wifi.stats.local_fallbacks),
            static_cast<unsigned long>(g_wifi.stats.reconnects)
        );
#else
        Serial.println("WIFI_STAT ok=0 disabled=1");
#endif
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
        Serial.println("Wi-Fi transport initialized (locally provisioned credentials)");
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
            if (g_stream_raw) {
                uint32_t dt_us = g_last_raw_us ? (s.timestamp_us - g_last_raw_us) : aerion::kSamplePeriodUs;
                g_last_raw_us = s.timestamp_us;
                Serial.printf("SAMPLE dt_us=%lu ax=%.4f ay=%.4f az=%.4f gx=%.4f gy=%.4f gz=%.4f\n",
                              static_cast<unsigned long>(dt_us),
                              s.acc_g[0], s.acc_g[1], s.acc_g[2],
                              s.gyro_rad_s[0], s.gyro_rad_s[1], s.gyro_rad_s[2]);
            }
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
