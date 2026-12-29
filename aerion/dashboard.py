"""Local edge-intelligence & network operations monitor.

Serves the interactive dark ops dashboard on 127.0.0.1:9126 (configurable),
preserving the exact v0.6 streaming UDP experiment endpoint (POST /run/<fault>/<retry>)
while exposing read-only APIs backed strictly by actual live events and committed
evidence files. Never fabricates sensor waveforms or hardware telemetry.
"""
import argparse
import csv
from datetime import datetime, timezone
import io
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import signal
import threading
import time
from urllib.parse import parse_qs, urlparse
import numpy as np
from .data import CLASSES, load_har
from .live import FAULTS, trial
from .model import Encoder
from .registry import DEFAULT_MODEL_ID, ModelCompatibilityError, load_model, registry_manifest

REPO_ROOT = Path(__file__).resolve().parent.parent
EVIDENCE_DIR = REPO_ROOT / "evidence"
V07_DIR = EVIDENCE_DIR / "v0.7"
CLASS_NAMES = CLASSES

_EVIDENCE_FILES = {
    "frozen": V07_DIR / "benchmark_frozen_transfer.json",
    "combined": V07_DIR / "benchmark_combined_subject_disjoint.json",
    "holdout": V07_DIR / "benchmark_hhar_device_holdout.json",
    "network": V07_DIR / "net_impairment_v073.json",
    "loopback": V07_DIR / "virtual_esp32_loopback_v073.json",
    "parity": V07_DIR / "firmware_parity_orient_robust.json",
    "parity_v06": EVIDENCE_DIR / "parity.json",
    "status": V07_DIR / "status.json",
}


class DashboardState:
    def __init__(self, root: Path = REPO_ROOT):
        self.root = Path(root)
        self.lock = threading.Lock()
        self.history: list[dict] = []
        self._models_cache: dict[str, tuple] = {}
        self._uci_test_cache = None
        self._uci_checked = False
        # Preload default v0.6 model and its 24 evenly spaced test latents (exact v0.6 behavior).
        self.started_s = time.monotonic()
        self.shutting_down = False
        m, _, _ = Encoder.load(self.root / "evidence/encoder.npz")
        with np.load(self.root / "evidence/test_latents.npz", allow_pickle=False) as z:
            idx = np.linspace(0, len(z["q"]) - 1, 24, dtype=int)
            q, y = z["q"][idx], z["y"][idx]
        self._models_cache[DEFAULT_MODEL_ID] = (m, q, y, "baseline_v0.6")

    def get_model_bundle(self, model_id: str | None = None):
        key = model_id or DEFAULT_MODEL_ID
        with self.lock:
            if key in self._models_cache:
                return key, self._models_cache[key]
        loaded = load_model(key, root=self.root)
        lat_path = loaded.resolved_path.with_name("test_latents.npz")
        with np.load(lat_path, allow_pickle=False) as z:
            idx = np.linspace(0, len(z["q"]) - 1, 24, dtype=int)
            q, y = z["q"][idx], z["y"][idx]
        bundle = (loaded.model, q, y, loaded.preprocess_config.version)
        with self.lock:
            self._models_cache[loaded.spec.model_id] = bundle
        return loaded.spec.model_id, bundle

    def load_uci_test_windows(self):
        with self.lock:
            if self._uci_checked:
                return self._uci_test_cache
            self._uci_checked = True
            uci_path = self.root / "uci_har.zip"
            if not uci_path.exists():
                self._uci_test_cache = None
                return None
            try:
                _, test, digest = load_har(uci_path)
                self._uci_test_cache = (test[0], test[1], test[2], digest)
            except Exception:
                self._uci_test_cache = None
            return self._uci_test_cache

    def record_run(self, model_id: str, preprocess_version: str, result: dict):
        entry = {
            "id": len(self.history) + 1,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "data_source": "recorded_replay_udp_loopback",
            "model_id": model_id,
            "preprocess_version": preprocess_version,
            "fault": result["fault"],
            "retry": bool(result["retry"]),
            "budget_ms": int(result["budget_ms"]),
            "windows": int(result["windows"]),
            "confirmed": int(result["confirmed"]),
            "inferences": int(result["inferences"]),
            "retries": int(result["retries"]),
            "duplicates": int(result["duplicates"]),
            "application_bytes": int(result["application_bytes"]),
        }
        with self.lock:
            self.history.append(entry)
        return entry

    def get_history(self) -> list[dict]:
        with self.lock:
            return list(self.history)

    def read_json(self, key: str):
        path = _EVIDENCE_FILES.get(key)
        if path is None or not path.exists():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    def overview(self) -> dict:
        status = self.read_json("status") or {}
        uci = self.load_uci_test_windows()
        return {
            "aerion_version": "0.7.4",
            "default_model_id": DEFAULT_MODEL_ID,
            "classes": CLASS_NAMES,
            "data_sources": {
                "live_udp_loopback": "recorded_replay",
                "network_impairment_bench": "simulation",
                "physical_esp32": "pending_hardware",
            },
            "devices": [
                {
                    "device_id": "local-udp-loopback",
                    "kind": "Virtual UDP Loopback",
                    "data_source": "recorded_replay",
                    "status": "online",
                    "transport": "127.0.0.1 UDP",
                    "notes": "Same-host monotonic clock; recorded UCI HAR test windows.",
                },
                {
                    "device_id": "esp32-mpu6050-01",
                    "kind": "Physical ESP32 + MPU6050",
                    "data_source": "physical_sensor",
                    "status": "pending_hardware",
                    "transport": "Wi-Fi UDP v2",
                    "notes": "Firmware compiled in CI; no physical board currently attached.",
                },
            ],
            "raw_sensor_replay_available": uci is not None,
            "raw_sensor_window_count": int(len(uci[0])) if uci is not None else 0,
            "experiments_recorded_this_session": len(self.get_history()),
            "models": registry_manifest()["models"],
            "datasets_verified": status.get("datasets_verified", {}),
            "github_ci_verified_runs": status.get("github_ci_verified_runs", {}),
        }


def _history_to_csv(rows: list[dict]) -> str:
    cols = [
        "id", "timestamp_utc", "data_source", "model_id", "preprocess_version",
        "fault", "retry", "budget_ms", "windows", "confirmed", "inferences",
        "retries", "duplicates", "application_bytes",
    ]
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=cols)
    writer.writeheader()
    for row in rows:
        writer.writerow({k: row.get(k, "") for k in cols})
    return buf.getvalue()


class Monitor(BaseHTTPRequestHandler):
    def log_message(self, format, *args):  # noqa: A002
        return

    def _send_json(self, payload, status=200, filename: str | None = None):
        body = json.dumps(payload, indent=2).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        if filename:
            self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
        self.end_headers()
        self.wfile.write(body)

    def _send_csv(self, text: str, filename: str):
        body = text.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/csv; charset=utf-8")
        self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path
        qs = parse_qs(parsed.query)
        state: DashboardState = self.server.state

        if path == "/":
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(Path(__file__).with_name("monitor.html").read_bytes())
            return

        if path == "/healthz":
            return self._send_json({
                "status": "ok",
                "version": "0.9",
                "uptime_s": round(max(0.0, time.monotonic() - state.started_s), 3),
                "history_count": len(state.get_history()),
            })

        if path == "/readyz":
            ready = (DEFAULT_MODEL_ID in state._models_cache) and (not state.shutting_down)
            return self._send_json({
                "ready": ready,
                "model_loaded": DEFAULT_MODEL_ID in state._models_cache,
                "shutting_down": state.shutting_down,
            }, status=200 if ready else 503)

        if path == "/api/overview":
            return self._send_json(state.overview())

        if path == "/api/models":
            return self._send_json(registry_manifest())

        if path == "/api/history":
            return self._send_json({"history": state.get_history()})

        if path == "/api/export/history.json":
            return self._send_json({"history": state.get_history()}, filename="aerion_experiment_history.json")

        if path == "/api/export/history.csv":
            return self._send_csv(_history_to_csv(state.get_history()), filename="aerion_experiment_history.csv")

        if path == "/api/sensors/sample":
            uci = state.load_uci_test_windows()
            if uci is None:
                return self._send_json({
                    "available": False,
                    "data_source": "unavailable",
                    "reason": "uci_har.zip is not present locally; no synthetic waveform substituted.",
                })
            raw_idx = qs.get("index", ["0"])[0]
            try:
                idx = int(raw_idx) % len(uci[0])
            except ValueError:
                return self._send_json({"error": "invalid index"}, status=400)
            win = uci[0][idx]
            lbl = int(uci[1][idx])
            subj = int(uci[2][idx])
            return self._send_json({
                "available": True,
                "data_source": "recorded_replay",
                "dataset": "UCI_HAR_test",
                "dataset_sha256": uci[3],
                "index": idx,
                "total_windows": int(len(uci[0])),
                "subject": subj,
                "class_id": lbl,
                "activity": CLASS_NAMES[lbl],
                "sample_rate_hz": 50.0,
                "acc_units": "g",
                "gyro_units": "rad/s",
                "acc": [[round(float(v), 5) for v in win[c]] for c in (0, 1, 2)],
                "gyro": [[round(float(v), 5) for v in win[c]] for c in (3, 4, 5)],
            })

        if path.startswith("/api/evidence/"):
            key = path.split("/", 3)[3]
            if key not in _EVIDENCE_FILES:
                return self._send_json({"error": f"unknown evidence key: {key}"}, status=404)
            data = state.read_json(key)
            if data is None:
                return self._send_json({"error": f"evidence artifact missing: {key}"}, status=404)
            return self._send_json(data)

        return self.send_error(404)

    def do_POST(self):
        host = f"127.0.0.1:{self.server.server_port}"
        if self.headers.get("Host") != host or self.headers.get("Origin") != "http://" + host:
            return self.send_error(403)
        parsed = urlparse(self.path)
        parts = parsed.path.split("/")
        if len(parts) != 4 or parts[1] != "run" or parts[2] not in FAULTS or parts[3] not in ("0", "1"):
            return self.send_error(400)
        qs = parse_qs(parsed.query)
        req_model = qs.get("model", [None])[0]
        state: DashboardState = self.server.state
        try:
            model_id, (model, q, y, pre_ver) = state.get_model_bundle(req_model)
        except (ModelCompatibilityError, FileNotFoundError) as exc:
            return self._send_json({"error": str(exc)}, status=400)

        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson")
        self.end_headers()

        def emit(event):
            self.wfile.write((json.dumps(event) + "\n").encode("utf-8"))
            self.wfile.flush()
            time.sleep(0.12)

        try:
            result = trial(model, q, y, parts[2], parts[3] == "1", on_event=emit)
            result["model_id"] = model_id
            result["preprocess_version"] = pre_ver
            result["data_source"] = "recorded_replay_udp_loopback"
            state.record_run(model_id, pre_ver, result)
            emit(result)
        except (BrokenPipeError, ConnectionResetError):
            pass


def create_server(host: str = "127.0.0.1", port: int = 9126) -> HTTPServer:
    server = HTTPServer((host, port), Monitor)
    server.state = DashboardState()
    return server


def main():
    p = argparse.ArgumentParser(description="Run AERION local edge-ops dashboard.")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=9126)
    a = p.parse_args()
    with create_server(a.host, a.port) as server:
        def _handle_stop(_sig, _frame):
            server.state.shutting_down = True
            threading.Thread(target=server.shutdown, daemon=True).start()
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                signal.signal(sig, _handle_stop)
            except (ValueError, OSError):
                pass
        print(f"http://{a.host}:{server.server_port}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
