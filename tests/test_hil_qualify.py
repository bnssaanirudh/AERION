"""Unit tests for AERION v0.8 Physical Hardware Qualification Suite."""
import unittest
import numpy as np
from aerion.hil_qualify import (
    build_pending_report,
    collect_firmware_hashes,
    evaluate_memory_soak,
    evaluate_replay_responses,
    evaluate_sampling_stream,
    evaluate_stationary_units,
    evaluate_whoami,
    parse_kv_line,
    pct_summary,
)


class TestHilQualify(unittest.TestCase):
    def test_parse_kv_line(self):
        tag, kv = parse_kv_line("INFO chip=ESP32 rev=3 mac=AABBCCDD who=0x68 heap=240123")
        self.assertEqual(tag, "INFO")
        self.assertEqual(kv["who"], "0x68")
        self.assertEqual(kv["heap"], "240123")

    def test_pct_summary(self):
        s = pct_summary([10.0, 20.0, 30.0, 40.0, 50.0, float("nan")])
        self.assertEqual(s["count"], 5)
        self.assertAlmostEqual(s["p50"], 30.0)
        self.assertIsNone(pct_summary([])["p50"])

    def test_evaluate_whoami(self):
        self.assertEqual(evaluate_whoami("0x68")["status"], "PASS")
        self.assertTrue(evaluate_whoami("0x68")["standard_mpu6050"])
        self.assertEqual(evaluate_whoami("0x70")["status"], "PASS")
        self.assertFalse(evaluate_whoami("0x70")["standard_mpu6050"])
        self.assertEqual(evaluate_whoami("0x00")["status"], "FAIL")
        self.assertEqual(evaluate_whoami("0xFF")["status"], "FAIL")

    def test_evaluate_stationary_units(self):
        ok = {"ok": "1", "ax": "0.01", "ay": "-0.02", "az": "1.01", "amag": "1.0102", "gx": "0.01", "gy": "-0.01", "gz": "0.00", "gmag": "0.0141"}
        self.assertEqual(evaluate_stationary_units(ok)["status"], "PASS")
        bad_g = dict(ok, gmag="0.80")
        self.assertEqual(evaluate_stationary_units(bad_g)["status"], "FAIL")
        bad_nan = dict(ok, ax="nan")
        self.assertEqual(evaluate_stationary_units(bad_nan)["status"], "FAIL")
        self.assertEqual(evaluate_stationary_units({"ok": "0"})["status"], "FAIL")

    def test_evaluate_sampling_stream(self):
        lines = [f"SAMPLE dt_us={20000 + (i % 3 - 1) * 400} ax=0.0 ay=0.0 az=1.0 gx=0.0 gy=0.0 gz=0.0" for i in range(60)]
        res = evaluate_sampling_stream(lines, target_hz=50.0)
        self.assertEqual(res["status"], "PASS")
        self.assertAlmostEqual(res["actual_hz"], 50.0, delta=0.5)
        self.assertLess(res["jitter_us"]["p99"], 1000.0)

        bad_lines = [f"SAMPLE dt_us={35000} ax=0.0 ay=0.0 az=1.0 gx=0.0 gy=0.0 gz=0.0" for _ in range(10)]
        self.assertEqual(evaluate_sampling_stream(bad_lines, target_hz=50.0)["status"], "FAIL")

    def test_evaluate_replay_responses(self):
        py_q = np.array([[i - 24 for i in range(48)], [10] * 48], dtype=np.int8)
        py_preds = {8: np.array([1, 2]), 24: np.array([1, 2]), 48: np.array([1, 2])}
        rows = [
            ("REPLAY win=1 c8=1 c24=1 c48=1 feat_us=4200 enc_us=900 cls_us=120 heap=235000", "Q " + ",".join(str(x) for x in py_q[0])),
            ("REPLAY win=2 c8=2 c24=2 c48=2 feat_us=4400 enc_us=950 cls_us=130 heap=235000", "Q " + ",".join(str(x) for x in py_q[1])),
        ]
        res = evaluate_replay_responses(rows, py_q, py_preds)
        self.assertEqual(res["status"], "PASS")
        self.assertEqual(res["exact_q_rows"], 2)
        self.assertEqual(res["max_q_abs_error"], 0)
        self.assertAlmostEqual(res["feat_us"]["p50"], 4300.0)
        self.assertAlmostEqual(res["cls_us"]["p50"], 125.0)

    def test_evaluate_memory_soak(self):
        good = [{"heap": "240000", "min_heap": "220000", "miss": "0", "resets": "0", "mpu_err": "0"},
                {"heap": "239800", "min_heap": "220000", "miss": "1", "resets": "0", "mpu_err": "0"}]
        self.assertEqual(evaluate_memory_soak(good)["status"], "PASS")
        leak = [{"heap": "240000", "min_heap": "200000"}, {"heap": "210000", "min_heap": "180000"}]
        self.assertEqual(evaluate_memory_soak(leak)["status"], "FAIL")

    def test_collect_firmware_hashes_and_pending_honesty(self):
        hashes = collect_firmware_hashes(".")
        self.assertIn("firmware/firmware.ino", hashes)
        self.assertIn("firmware/policy_v082.h", hashes)
        self.assertEqual(len(hashes["firmware/firmware.ino"]), 64)

        scan = {"pyserial_available": False, "all_ports": [], "esp32_candidates": [], "hardware_detected": False}
        rep = build_pending_report(scan, env="esp32dev_orient_robust", model_id="orient_robust_uci_clean")
        self.assertEqual(rep["evidence_type"], "hardware_pending_scaffold")
        self.assertEqual(rep["summary"]["pending_hardware"], 15)
        self.assertIsNone(rep["board_id"])


if __name__ == "__main__":
    unittest.main()
