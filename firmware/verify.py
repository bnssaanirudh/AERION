"""Host parity verifier for AERION v0.6 baseline and v0.7.2 orient_robust_v1 firmware.

Default (no flags) runs the original v0.6 base-encoder check against
evidence/encoder.npz and evidence/test_latents.npz.

With --model orient_robust_uci_clean, compiles and verifies:
  - C++ orient_robust_v1 feature extraction (aerion_features.h) vs Python
  - C++ 8/24/48-byte int8 encoding & classification (inference.h) vs Python
  - Bounded 128-sample ring buffer behavior (ring_buffer.h)
  - MPU6050 raw-to-units & calibration conversion (mpu6050_driver.h)
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from aerion.data import load_har  # noqa: E402
from aerion.model import DIMS, Encoder  # noqa: E402
from aerion.preprocess import extract_features  # noqa: E402
from aerion.registry import DEFAULT_MODEL_ID, load_model  # noqa: E402


def verify_baseline():
    model, mean, std = Encoder.load(REPO_ROOT / "evidence/encoder.npz")
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / "verify_v06"
        subprocess.run(
            ["g++", "-std=c++11", "-O2", "-I", str(ROOT), "-x", "c++", "-", "-o", str(exe)],
            input=b"""
#include <cstdio>
#include <cstring>
#include "inference.h"
int main(int argc, char**) {
  int8_t q[8]; float f[258];
  while (argc==1 ? std::fread(q,8,1,stdin)==1 : std::fread(f,sizeof(f),1,stdin)==1) {
    if (argc>1) { aerion::encode(f,q); std::fwrite(q,8,1,stdout); }
    std::putchar(aerion::classify(q));
  }
}
""",
            check=True,
        )
        with np.load(REPO_ROOT / "evidence/test_latents.npz", allow_pickle=False) as z:
            q = z["q"][:, :8]
        got = np.frombuffer(subprocess.check_output([str(exe)], input=q.tobytes()), np.uint8)
        expected = model.predict_latent(q).argmax(1)
        np.testing.assert_array_equal(got, expected)
        x = (mean + std * np.random.default_rng(2026).normal(size=(256, 258))).astype(np.float32)
        result = np.frombuffer(subprocess.check_output([str(exe), "features"], input=x.tobytes()), np.int8).reshape(-1, 9)
        expected_q = model.encode(np.clip((x - mean) / std, -10, 10))[:, :8]
        delta = int(np.abs(result[:, :8].astype(int) - expected_q).max())
        assert delta <= 1, f"max code delta exceeded: {delta}"
        np.testing.assert_array_equal(result[:, 8], model.predict_latent(expected_q).argmax(1))
        report = {
            "mode": "baseline_v0.6",
            "real_latent_labels_matched": int(len(got)),
            "synthetic_feature_labels_matched": int(len(x)),
            "max_code_delta": delta,
        }
        print(json.dumps(report))
        return report


def _synthetic_windows(n=64, seed=2026):
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 2.56, 128, dtype=np.float32)
    x = np.empty((n, 6, 128), dtype=np.float32)
    for i in range(n):
        g_dir = rng.normal(size=3)
        g_dir /= np.linalg.norm(g_dir)
        freq = 0.6 + 0.35 * (i % 7)
        amp = 0.05 + 0.25 * (i % 5)
        phase = rng.uniform(0, 2 * np.pi)
        x[i, 0:3] = g_dir[:, None] + amp * np.sin(2 * np.pi * freq * t + phase)[None, :] * rng.normal(size=(3, 1)).astype(np.float32)
        x[i, 3:6] = 0.5 * np.cos(2 * np.pi * freq * t + phase)[None, :] * rng.normal(size=(3, 1)).astype(np.float32)
    return x


def verify_orient_robust(model_id: str, uci_har_path: str | None = None, n_windows: int = 128):
    loaded = load_model(model_id, root=REPO_ROOT)
    assert loaded.preprocess_config.version == "orient_robust_v1", loaded.preprocess_config.version
    n_feat = loaded.preprocess_config.n_features

    if uci_har_path and Path(uci_har_path).exists():
        _, test, _ = load_har(uci_har_path)
        idx = np.linspace(0, len(test[0]) - 1, min(n_windows, len(test[0])), dtype=int)
        windows = test[0][idx].astype(np.float32)
        window_source = f"real_uci_har_test:{len(windows)}"
    else:
        windows = _synthetic_windows(n=n_windows, seed=2026)
        window_source = f"synthetic_fallback:{len(windows)}"

    latents_path = loaded.resolved_path.with_name("test_latents.npz")
    with np.load(latents_path, allow_pickle=False) as z:
        saved_q = z["q"].astype(np.int8)

    py_feats = extract_features(windows, loaded.preprocess_config)
    py_q = loaded.encode_features(py_feats)

    cpp_src = r"""
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include "inference.h"
#include "ring_buffer.h"
#include "mpu6050_driver.h"

static void test_ring_buffer() {
    aerion::ImuRingBuffer<128> rb;
    float win[6 * 128];
    // 1. Normal 128 contiguous 50 Hz samples.
    for (int i = 0; i < 128; ++i) {
        aerion::ImuSample s = {static_cast<uint32_t>(i * 20000), {1.f, 0.f, static_cast<float>(i)}, {0.1f, 0.2f, 0.3f}, 1};
        assert(rb.push(s));
    }
    assert(rb.full());
    assert(rb.export_window(win));
    assert(win[2 * 128 + 0] == 0.f);
    assert(win[2 * 128 + 127] == 127.f);
    assert(rb.stats().missing_samples == 0);

    // 2. Gap > 100 ms resets window and increments missing_samples.
    rb.consume();
    aerion::ImuSample s1 = {128 * 20000, {0.f, 0.f, 1.f}, {0.f, 0.f, 0.f}, 1};
    assert(rb.push(s1));
    aerion::ImuSample s_gap = {128 * 20000 + 200000, {0.f, 0.f, 1.f}, {0.f, 0.f, 0.f}, 1};
    assert(rb.push(s_gap));
    assert(rb.size() == 1);
    assert(rb.stats().missing_samples >= 1);
    assert(rb.stats().window_resets >= 1);

    // 3. Timing irregularity (+/- 8 ms jitter) tracked.
    aerion::ImuSample s_jit = {128 * 20000 + 228000, {0.f, 0.f, 1.f}, {0.f, 0.f, 0.f}, 1};
    assert(rb.push(s_jit));
    assert(rb.stats().timing_irregularities == 1);
    assert(rb.stats().max_jitter_us == 8000);

    // 4. Non-finite sample dropped and resets active window.
    aerion::ImuSample s_bad = {128 * 20000 + 248000, {NAN, 0.f, 1.f}, {0.f, 0.f, 0.f}, 1};
    assert(!rb.push(s_bad));
    assert(rb.stats().dropped_invalid == 1);
    assert(rb.size() == 0);
}

static void test_mpu_conversion() {
    int16_t raw[6] = {0, 0, 8192, 0, 0, 655};
    aerion::MpuCalibration cal = aerion::default_calibration();
    float a[3], g[3];
    aerion::mpu_raw_to_units(raw, aerion::ACCEL_RANGE_4G, aerion::GYRO_RANGE_500DPS, cal, a, g);
    assert(fabsf(a[2] - 1.0f) < 1e-5f);
    assert(fabsf(g[2] - (10.0f * aerion::kDegToRad)) < 1e-4f);
    cal.acc_bias_g[2] = 0.05f;
    cal.gyro_bias_rad_s[2] = 0.01f;
    aerion::mpu_raw_to_units(raw, aerion::ACCEL_RANGE_4G, aerion::GYRO_RANGE_500DPS, cal, a, g);
    assert(fabsf(a[2] - 0.95f) < 1e-5f);
    assert(fabsf(g[2] - (10.0f * aerion::kDegToRad - 0.01f)) < 1e-4f);
}

int main(int argc, char** argv) {
    if (argc > 1 && strcmp(argv[1], "selftest") == 0) {
        test_ring_buffer();
        test_mpu_conversion();
        int c = aerion::classify(sample_code);
        assert(c == AERION_SAMPLE_EXPECTED_CLASS);
        puts("OK");
        return 0;
    }
    if (argc > 1 && strcmp(argv[1], "latents") == 0) {
        int8_t q[48];
        while (fread(q, 48, 1, stdin) == 1) {
            uint8_t out[3] = {
                static_cast<uint8_t>(aerion::classify_prefix(q, 8)),
                static_cast<uint8_t>(aerion::classify_prefix(q, 24)),
                static_cast<uint8_t>(aerion::classify_prefix(q, 48)),
            };
            fwrite(out, 3, 1, stdout);
        }
        return 0;
    }
    // Default: read raw float32[6][128] windows, emit float32[331] + int8[48] + uint8[3] classes.
    float win[6 * 128];
    float feat[AERION_N_FEATURES];
    int8_t q[48];
    while (fread(win, sizeof(win), 1, stdin) == 1) {
        if (!aerion::extract_configured_features(win, feat)) return 2;
        aerion::encode_full(feat, q);
        uint8_t cls[3] = {
            static_cast<uint8_t>(aerion::classify_prefix(q, 8)),
            static_cast<uint8_t>(aerion::classify_prefix(q, 24)),
            static_cast<uint8_t>(aerion::classify_prefix(q, 48)),
        };
        fwrite(feat, sizeof(feat), 1, stdout);
        fwrite(q, 48, 1, stdout);
        fwrite(cls, 3, 1, stdout);
    }
    return 0;
}
""".encode("utf-8")

    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / "verify_v07"
        subprocess.run(
            ["g++", "-std=c++11", "-O2", "-DAERION_USE_ORIENT_ROBUST=1", "-I", str(ROOT), "-x", "c++", "-", "-o", str(exe)],
            input=cpp_src,
            check=True,
        )
        # 1. Host unit tests (ring buffer, MPU6050 conversion, embedded self-test).
        out_st = subprocess.check_output([str(exe), "selftest"], text=True).strip()
        assert out_st == "OK", out_st

        # 2. All saved 2,947 real latent codes across 8/24/48-byte heads.
        lat_raw = subprocess.check_output([str(exe), "latents"], input=saved_q.tobytes())
        cpp_lat_cls = np.frombuffer(lat_raw, dtype=np.uint8).reshape(-1, 3)
        latent_matches = {}
        for col, d in enumerate(DIMS):
            exp = loaded.model.predict_latent(saved_q[:, :d]).argmax(1)
            np.testing.assert_array_equal(cpp_lat_cls[:, col], exp)
            latent_matches[str(d)] = int(len(exp))

        # 3. Full raw window -> features -> int8 latent -> 8/24/48-byte classes.
        raw_out = subprocess.check_output([str(exe)], input=windows.astype(np.float32).tobytes())
        rec_size = n_feat * 4 + 48 + 3
        assert len(raw_out) == len(windows) * rec_size
        cpp_feats = np.empty((len(windows), n_feat), dtype=np.float32)
        cpp_q = np.empty((len(windows), 48), dtype=np.int8)
        cpp_cls = np.empty((len(windows), 3), dtype=np.uint8)
        for i in range(len(windows)):
            off = i * rec_size
            cpp_feats[i] = np.frombuffer(raw_out[off:off + n_feat * 4], dtype=np.float32)
            cpp_q[i] = np.frombuffer(raw_out[off + n_feat * 4:off + n_feat * 4 + 48], dtype=np.int8)
            cpp_cls[i] = np.frombuffer(raw_out[off + n_feat * 4 + 48:off + rec_size], dtype=np.uint8)

        abs_err = np.abs(cpp_feats.astype(np.float64) - py_feats.astype(np.float64))
        max_abs_err = float(abs_err.max())
        mean_abs_err = float(abs_err.mean())
        assert max_abs_err < 1e-4, f"feature max_abs_err={max_abs_err} exceeded tolerance 1e-4"

        code_delta = int(np.abs(cpp_q.astype(int) - py_q.astype(int)).max())
        assert code_delta <= 1, f"latent code delta={code_delta} exceeded tolerance 1"

        window_class_matches = {}
        for col, d in enumerate(DIMS):
            exp = loaded.model.predict_latent(py_q[:, :d]).argmax(1)
            matches = int(np.sum(cpp_cls[:, col] == exp))
            window_class_matches[str(d)] = {
                "matched": matches,
                "total": int(len(exp)),
                "rate": float(matches / len(exp)),
            }

        report = {
            "mode": "orient_robust_v1",
            "model_id": model_id,
            "window_source": window_source,
            "n_features": n_feat,
            "feature_parity": {
                "max_abs_err": max_abs_err,
                "mean_abs_err": mean_abs_err,
                "tolerance": 1e-4,
            },
            "max_code_delta": code_delta,
            "saved_latent_labels_matched": latent_matches,
            "window_class_agreement": window_class_matches,
            "ring_buffer_tests": "PASS",
            "mpu6050_conversion_tests": "PASS",
        }
        print(json.dumps(report, indent=2))
        return report


def main():
    p = argparse.ArgumentParser(description="Verify C++ firmware parity against Python.")
    p.add_argument("--model", default=DEFAULT_MODEL_ID)
    p.add_argument("--uci-har", default=None, help="Optional path to uci_har.zip for real window parity.")
    p.add_argument("--windows", type=int, default=128)
    p.add_argument("--output", default=None, help="Optional JSON report path.")
    a = p.parse_args()

    if a.model == DEFAULT_MODEL_ID:
        report = verify_baseline()
    else:
        report = verify_orient_robust(a.model, uci_har_path=a.uci_har, n_windows=a.windows)

    if a.output:
        dest = Path(a.output)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
