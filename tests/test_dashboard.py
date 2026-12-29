import csv
import io
import json
import threading
import unittest
import urllib.error
import urllib.request
from aerion.dashboard import create_server


class DashboardBackendTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = create_server("127.0.0.1", 0)
        cls.port = cls.server.server_port
        cls.base = f"http://127.0.0.1:{cls.port}"
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=5)

    def _get(self, path):
        with urllib.request.urlopen(self.base + path, timeout=10) as r:
            return r.status, r.headers.get("Content-Type", ""), r.read()

    def _post(self, path, origin=None):
        headers = {"Origin": origin or self.base}
        req = urllib.request.Request(self.base + path, method="POST", headers=headers, data=b"")
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status, r.read().decode("utf-8")

    def test_html_and_core_apis(self):
        status, ctype, body = self._get("/")
        self.assertEqual(status, 200)
        self.assertIn("text/html", ctype)
        html = body.decode("utf-8")
        self.assertIn("AERION", html)
        self.assertIn("PHYSICAL ESP32", html)

        _, _, ov_raw = self._get("/api/overview")
        ov = json.loads(ov_raw)
        self.assertEqual(ov["default_model_id"], "v0.6_baseline")
        self.assertEqual(ov["data_sources"]["physical_esp32"], "pending_hardware")
        statuses = {d["device_id"]: d["status"] for d in ov["devices"]}
        self.assertEqual(statuses["esp32-mpu6050-01"], "pending_hardware")
        self.assertEqual(statuses["local-udp-loopback"], "online")

        for key in ("frozen", "combined", "holdout", "network", "loopback", "parity"):
            st, _, raw = self._get(f"/api/evidence/{key}")
            self.assertEqual(st, 200)
            self.assertIsInstance(json.loads(raw), dict)

        _, _, models_raw = self._get("/api/models")
        models = json.loads(models_raw)
        self.assertEqual(models["default_model_id"], "v0.6_baseline")
        self.assertGreaterEqual(len(models["models"]), 8)

    def test_security_and_error_handling(self):
        # Cross-origin POST rejected with 403.
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            self._post("/run/clean/1", origin="http://evil.example")
        self.assertEqual(ctx.exception.code, 403)

        # Invalid model rejected explicitly with 400.
        with self.assertRaises(urllib.error.HTTPError) as ctx2:
            self._post("/run/clean/1?model=nonexistent_model_99")
        self.assertEqual(ctx2.exception.code, 400)

        # Unknown evidence key returns 404.
        with self.assertRaises(urllib.error.HTTPError) as ctx3:
            self._get("/api/evidence/does_not_exist")
        self.assertEqual(ctx3.exception.code, 404)

    def test_live_run_v06_and_v07_history_and_exports(self):
        # Run with default v0.6_baseline.
        st1, body1 = self._post("/run/drop_ack/1")
        self.assertEqual(st1, 200)
        lines1 = [json.loads(ln) for ln in body1.strip().splitlines() if ln]
        self.assertEqual(len(lines1), 25)
        summary1 = lines1[-1]
        self.assertEqual(summary1["inferences"], 24)
        self.assertGreater(summary1["retries"], 0)
        self.assertEqual(summary1["duplicates"], summary1["retries"])
        self.assertEqual(summary1["model_id"], "v0.6_baseline")

        # Run with v0.7.1 orient_robust_uci_clean candidate.
        st2, body2 = self._post("/run/clean/1?model=orient_robust_uci_clean")
        self.assertEqual(st2, 200)
        summary2 = json.loads(body2.strip().splitlines()[-1])
        self.assertEqual(summary2["inferences"], 24)
        self.assertEqual(summary2["confirmed"], 24)
        self.assertEqual(summary2["model_id"], "orient_robust_uci_clean")

        # Check history + JSON export + CSV export.
        _, _, hraw = self._get("/api/history")
        hist = json.loads(hraw)["history"]
        self.assertGreaterEqual(len(hist), 2)
        self.assertEqual({h["model_id"] for h in hist[-2:]}, {"v0.6_baseline", "orient_robust_uci_clean"})

        _, _, jraw = self._get("/api/export/history.json")
        self.assertEqual(len(json.loads(jraw)["history"]), len(hist))

        _, ctype, craw = self._get("/api/export/history.csv")
        self.assertIn("text/csv", ctype)
        rows = list(csv.DictReader(io.StringIO(craw.decode("utf-8"))))
        self.assertEqual(len(rows), len(hist))

    def test_sensor_sample_endpoint_never_fabricates(self):
        st, _, raw = self._get("/api/sensors/sample?index=0")
        self.assertEqual(st, 200)
        d = json.loads(raw)
        if d["available"]:
            self.assertEqual(d["data_source"], "recorded_replay")
            self.assertEqual(len(d["acc"]), 3)
            self.assertEqual(len(d["acc"][0]), 128)
            self.assertEqual(len(d["gyro"]), 3)
            self.assertEqual(len(d["gyro"][0]), 128)
        else:
            self.assertEqual(d["data_source"], "unavailable")


if __name__ == "__main__":
    unittest.main()
