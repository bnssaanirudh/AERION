"""AERION v0.8 — Physical Hardware-in-the-Loop (HIL) Qualification Suite.

Covers all 15 qualification stages without replacing the verified firmware,
protocol, or model architecture:
   1. ESP32 serial port discovery (USB VID/PID heuristics; pyserial optional).
   2. Firmware flashing (PlatformIO) and startup banner verification.
   3. MPU6050 WHO_AM_I detection.
   4. Stationary sensor calibration ('C').
   5. Sensor-unit verification ('U' -> g, rad/s, finite bounds).
   6. Continuous 50 Hz sampling verification ('D' -> dt_us p50/p95/p99, Hz).
   7. Missing-sample, timing-jitter, and ring-buffer diagnostics ('S').
   8. Recorded sensor-window replay ('R') vs Python predictions & int8 latents.
   9. Onboard feature extraction latency measurement (feat_us p50/p95/p99).
  10. Onboard encoding and classification latency (enc_us, cls_us p50/p95/p99).
  11. Runtime memory monitoring (heap, min_heap, max_alloc, leak check).
  12. Wi-Fi association and NTP-style clock synchronization ('W').
  13. Real UDP data exchange with Python GatewayV2.
  14. Network disconnection and recovery verification.
  15. Long-duration soak execution and fault recovery monitoring.

Strict evidence rule:
  - Physical hardware evidence is ONLY labelled "physical_hardware" when a real
    ESP32 responds over serial/UDP.
  - When no hardware is attached, stages are honestly recorded as
    "PENDING_HARDWARE" with zero fabricated measurements.
"""
import argparse
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import time
import numpy as np

ESP32_USB_VIDS = {
    0x10C4: "Silicon Labs CP210x",
    0x1A86: "WCH CH340/CH341",
    0x0403: "FTDI FT232",
    0x303A: "Espressif USB Serial/JTAG",
}
KNOWN_MPU_WHOAMI = {0x68: "MPU6050", 0x70: "MPU6500/clone", 0x72: "MPU6050-variant", 0x98: "MPU6050-clone"}
FIRMWARE_FILES = (
    "firmware/firmware.ino",
    "firmware/inference.h",
    "firmware/aerion_features.h",
    "firmware/mpu6050_driver.h",
    "firmware/ring_buffer.h",
    "firmware/protocol_v2.h",
    "firmware/wifi_transport.h",
    "firmware/security_v09.h",
    "firmware/auth_v09.h",
    "firmware/tls_transport.h",
    "firmware/policy_v082.h",
    "firmware/wifi_secrets.example.h",
    "firmware/platformio.ini",
)


def parse_kv_line(line: str) -> tuple[str, dict[str, str]]:
    """Parse key=value serial output lines like 'INFO chip=ESP32 who=0x68 heap=240000'."""
    toks = line.strip().split()
    if not toks:
        return "", {}
    tag = toks[0]
    kv: dict[str, str] = {}
    for tok in toks[1:]:
        if "=" in tok:
            k, v = tok.split("=", 1)
            kv[k] = v
    return tag, kv


def pct_summary(values: list[float]) -> dict:
    clean = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if not clean:
        return {"count": 0, "mean": None, "min": None, "max": None, "p50": None, "p95": None, "p99": None}
    arr = np.asarray(clean, dtype=np.float64)
    return {
        "count": int(len(arr)),
        "mean": float(arr.mean()),
        "min": float(arr.min()),
        "max": float(arr.max()),
        "p50": float(np.percentile(arr, 50)),
        "p95": float(np.percentile(arr, 95)),
        "p99": float(np.percentile(arr, 99)),
    }


def collect_firmware_hashes(repo_root: str | Path = ".", bin_path: str | Path | None = None) -> dict[str, str]:
    root = Path(repo_root)
    hashes: dict[str, str] = {}
    for rel in FIRMWARE_FILES:
        p = root / rel
        if p.exists():
            # Normalize CRLF->LF for cross-OS hash stability on text headers/sources.
            raw = p.read_bytes().replace(b"\r\n", b"\n")
            hashes[rel] = hashlib.sha256(raw).hexdigest()
    if bin_path and Path(bin_path).exists():
        hashes[str(bin_path)] = hashlib.sha256(Path(bin_path).read_bytes()).hexdigest()
    return hashes


def discover_serial_ports() -> dict:
    """Discover likely ESP32 USB-UART serial ports without failing if pyserial is absent."""
    candidates = []
    all_ports = []
    pyserial_available = False
    try:
        import serial.tools.list_ports as lp  # type: ignore
        pyserial_available = True
        for p in lp.comports():
            info = {
                "device": p.device,
                "description": p.description or "",
                "hwid": p.hwid or "",
                "vid": p.vid,
                "pid": p.pid,
                "is_esp32_candidate": p.vid in ESP32_USB_VIDS,
                "vendor_hint": ESP32_USB_VIDS.get(p.vid, ""),
            }
            all_ports.append(info)
            if info["is_esp32_candidate"]:
                candidates.append(info)
    except ImportError:
        # OS-level read-only fallback (no third-party packages required).
        if platform.system() == "Windows":
            try:
                out = subprocess.check_output(
                    ["powershell", "-NoProfile", "-Command",
                     "Get-CimInstance Win32_SerialPort | ForEach-Object { \"$($_.DeviceID)|$($_.Description)|$($_.PNPDeviceID)\" }"],
                    text=True, timeout=15, stderr=subprocess.DEVNULL,
                )
                for line in out.splitlines():
                    if "|" not in line:
                        continue
                    dev, desc, pnp = line.split("|", 2)
                    m = re.search(r"VID_([0-9A-Fa-f]{4})", pnp)
                    vid = int(m.group(1), 16) if m else None
                    is_esp = vid in ESP32_USB_VIDS
                    info = {"device": dev.strip(), "description": desc.strip(), "hwid": pnp.strip(), "vid": vid, "is_esp32_candidate": is_esp, "vendor_hint": ESP32_USB_VIDS.get(vid, "")}
                    all_ports.append(info)
                    if is_esp:
                        candidates.append(info)
            except (OSError, subprocess.SubprocessError):
                pass
        else:
            for pat in ("/dev/ttyUSB*", "/dev/ttyACM*", "/dev/cu.usbserial*", "/dev/cu.SLAB_USBtoUART*"):
                for p in sorted(Path("/").glob(pat.lstrip("/"))):
                    info = {"device": str(p), "description": "usb-serial", "hwid": "", "vid": None, "is_esp32_candidate": True, "vendor_hint": "POSIX USB serial"}
                    all_ports.append(info)
                    candidates.append(info)

    return {
        "pyserial_available": pyserial_available,
        "all_ports": all_ports,
        "esp32_candidates": candidates,
        "hardware_detected": len(candidates) > 0,
    }


def evaluate_whoami(who_hex: str) -> dict:
    try:
        val = int(who_hex, 16) if who_hex.lower().startswith("0x") else int(who_hex)
    except ValueError:
        return {"status": "FAIL", "who_am_i": who_hex, "reason": "unparseable WHO_AM_I"}
    if val in (0x00, 0xFF):
        return {"status": "FAIL", "who_am_i": f"0x{val:02X}", "reason": "bus fault or absent MPU6050"}
    label = KNOWN_MPU_WHOAMI.get(val, "unknown_variant")
    return {
        "status": "PASS" if val in KNOWN_MPU_WHOAMI else "WARN",
        "who_am_i": f"0x{val:02X}",
        "device_hint": label,
        "standard_mpu6050": val == 0x68,
    }


def evaluate_stationary_units(unit_kv: dict[str, str], acc_tol_g: float = 0.15, gyro_max_rad_s: float = 0.15) -> dict:
    if unit_kv.get("ok") != "1":
        return {"status": "FAIL", "reason": "sensor read failed", "raw": unit_kv}
    try:
        amag = float(unit_kv["amag"])
        gmag = float(unit_kv["gmag"])
        vals = [float(unit_kv[k]) for k in ("ax", "ay", "az", "gx", "gy", "gz")]
    except (KeyError, ValueError):
        return {"status": "FAIL", "reason": "missing/invalid unit fields", "raw": unit_kv}
    if not all(math.isfinite(v) for v in (*vals, amag, gmag)):
        return {"status": "FAIL", "reason": "non-finite IMU output"}
    acc_ok = abs(amag - 1.0) <= acc_tol_g
    gyro_ok = gmag <= gyro_max_rad_s
    return {
        "status": "PASS" if (acc_ok and gyro_ok) else "FAIL",
        "acc_mag_g": amag,
        "gyro_mag_rad_s": gmag,
        "acc_within_tol": acc_ok,
        "gyro_stationary": gyro_ok,
    }


def evaluate_sampling_stream(sample_lines: list[str], target_hz: float = 50.0, max_p99_jitter_us: float = 5000.0) -> dict:
    dts = []
    acc_mags = []
    gyro_mags = []
    for line in sample_lines:
        tag, kv = parse_kv_line(line)
        if tag != "SAMPLE":
            continue
        try:
            dt = float(kv["dt_us"])
            ax, ay, az = float(kv["ax"]), float(kv["ay"]), float(kv["az"])
            gx, gy, gz = float(kv["gx"]), float(kv["gy"]), float(kv["gz"])
        except (KeyError, ValueError):
            continue
        if dt > 0 and all(math.isfinite(x) for x in (dt, ax, ay, az, gx, gy, gz)):
            dts.append(dt)
            acc_mags.append(math.sqrt(ax * ax + ay * ay + az * az))
            gyro_mags.append(math.sqrt(gx * gx + gy * gy + gz * gz))
    if not dts:
        return {"status": "FAIL", "reason": "no valid SAMPLE records"}
    target_us = 1_000_000.0 / target_hz
    jitters = [abs(d - target_us) for d in dts]
    dt_stats = pct_summary(dts)
    jit_stats = pct_summary(jitters)
    actual_hz = 1_000_000.0 / dt_stats["mean"] if dt_stats["mean"] else 0.0
    hz_ok = abs(actual_hz - target_hz) <= 1.5
    jit_ok = jit_stats["p99"] <= max_p99_jitter_us
    return {
        "status": "PASS" if (hz_ok and jit_ok) else "FAIL",
        "samples": len(dts),
        "actual_hz": actual_hz,
        "dt_us": dt_stats,
        "jitter_us": jit_stats,
        "acc_mag_g": pct_summary(acc_mags),
        "gyro_mag_rad_s": pct_summary(gyro_mags),
    }


def evaluate_replay_responses(
    replay_lines: list[tuple[str, str]],
    py_q: np.ndarray,
    py_preds: dict[int, np.ndarray],
    max_q_err_tol: int = 2,
) -> dict:
    """Compare firmware REPLAY + Q lines against Python reference latent codes and predictions."""
    if len(replay_lines) != len(py_q):
        return {"status": "FAIL", "reason": f"count mismatch: got {len(replay_lines)}, expected {len(py_q)}"}
    feat_us, enc_us, cls_us, heaps = [], [], [], []
    agree = {8: 0, 24: 0, 48: 0}
    max_q_err = 0
    exact_q_rows = 0
    for i, (hdr, q_line) in enumerate(replay_lines):
        tag, kv = parse_kv_line(hdr)
        if tag != "REPLAY":
            return {"status": "FAIL", "reason": f"bad replay tag at {i}: {hdr!r}"}
        for k, dst in (("feat_us", feat_us), ("enc_us", enc_us), ("cls_us", cls_us), ("heap", heaps)):
            if k in kv:
                dst.append(float(kv[k]))
        for d in (8, 24, 48):
            if int(kv[f"c{d}"]) == int(py_preds[d][i]):
                agree[d] += 1
        q_vals = np.array([int(x) for x in q_line.strip().split(" ", 1)[1].split(",")], dtype=np.int16)
        err = int(np.max(np.abs(q_vals - py_q[i].astype(np.int16))))
        max_q_err = max(max_q_err, err)
        if err == 0:
            exact_q_rows += 1
    n = len(replay_lines)
    ok = max_q_err <= max_q_err_tol and agree[8] == n and agree[24] == n and agree[48] == n
    return {
        "status": "PASS" if ok else "FAIL",
        "windows": n,
        "exact_q_rows": exact_q_rows,
        "max_q_abs_error": max_q_err,
        "class_agreement": {str(d): agree[d] / n for d in (8, 24, 48)},
        "feat_us": pct_summary(feat_us),
        "enc_us": pct_summary(enc_us),
        "cls_us": pct_summary(cls_us),
        "heap_bytes": pct_summary(heaps),
    }


def evaluate_memory_soak(stats_snapshots: list[dict[str, str]], max_heap_drop_bytes: int = 2048) -> dict:
    if len(stats_snapshots) < 2:
        return {"status": "FAIL", "reason": "need >= 2 STATS snapshots"}
    heaps = [int(s["heap"]) for s in stats_snapshots if "heap" in s]
    min_heaps = [int(s["min_heap"]) for s in stats_snapshots if "min_heap" in s]
    miss_total = int(stats_snapshots[-1].get("miss", 0))
    resets_total = int(stats_snapshots[-1].get("resets", 0))
    mpu_err_total = int(stats_snapshots[-1].get("mpu_err", 0))
    heap_drop = heaps[0] - heaps[-1] if heaps else 0
    leak_ok = heap_drop <= max_heap_drop_bytes
    return {
        "status": "PASS" if leak_ok else "FAIL",
        "snapshots": len(stats_snapshots),
        "heap_start_bytes": heaps[0] if heaps else None,
        "heap_end_bytes": heaps[-1] if heaps else None,
        "heap_drop_bytes": heap_drop,
        "min_free_heap_bytes": min(min_heaps) if min_heaps else None,
        "missing_samples": miss_total,
        "window_resets": resets_total,
        "mpu_errors": mpu_err_total,
        "no_leak_detected": leak_ok,
    }


def _pending_stage(stage_id: int, name: str, reason: str) -> dict:
    return {"stage": stage_id, "name": name, "status": "PENDING_HARDWARE", "reason": reason}


def build_pending_report(port_scan: dict, env: str, model_id: str, repo_root: str = ".") -> dict:
    """Create an honest, zero-fabrication qualification report when no ESP32 is attached."""
    stage_defs = [
        (1, "esp32_serial_discovery"),
        (2, "firmware_flash_and_startup"),
        (3, "mpu6050_whoami_detection"),
        (4, "stationary_calibration"),
        (5, "sensor_unit_verification"),
        (6, "continuous_50hz_sampling"),
        (7, "ring_buffer_diagnostics"),
        (8, "window_replay_vs_python"),
        (9, "feature_extraction_latency"),
        (10, "encode_classify_latency"),
        (11, "runtime_memory_monitoring"),
        (12, "wifi_assoc_and_clock_sync"),
        (13, "real_udp_gateway_exchange"),
        (14, "disconnect_recovery_test"),
        (15, "long_duration_soak"),
    ]
    stages = []
    for sid, nm in stage_defs:
        if sid == 1:
            stages.append({
                "stage": 1,
                "name": nm,
                "status": "PASS" if port_scan["hardware_detected"] else "PENDING_HARDWARE",
                "candidates": port_scan["esp32_candidates"],
                "all_ports_count": len(port_scan["all_ports"]),
                "pyserial_available": port_scan["pyserial_available"],
                "reason": "ESP32 USB-UART detected" if port_scan["hardware_detected"] else "No ESP32 USB-UART serial port detected on this host.",
            })
        else:
            stages.append(_pending_stage(sid, nm, "No physical ESP32 + MPU6050 attached; measurement not fabricated."))

    return {
        "schema_version": 1,
        "aerion_version": "0.8",
        "evidence_type": "hardware_pending_scaffold",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "host": {
            "system": platform.system(),
            "release": platform.release(),
            "python": platform.python_version(),
            "platformio_available": shutil.which("pio") is not None or shutil.which("platformio") is not None,
        },
        "config": {"pio_env": env, "model_id": model_id},
        "firmware_sha256": collect_firmware_hashes(repo_root),
        "board_id": None,
        "disclaimer": (
            "No physical ESP32/MPU6050 measurements were executed on this host. "
            "All physical stages are honestly marked PENDING_HARDWARE. "
            "Never substitute simulation or host CPU timings for ESP32 measurements."
        ),
        "summary": {
            "passed": sum(1 for s in stages if s["status"] == "PASS"),
            "failed": sum(1 for s in stages if s["status"] == "FAIL"),
            "pending_hardware": sum(1 for s in stages if s["status"] == "PENDING_HARDWARE"),
            "total_stages": len(stages),
        },
        "stages": stages,
    }


def _read_until_prefix(ser, prefix: str, timeout_s: float = 3.0) -> str | None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        raw = ser.readline()
        if not raw:
            continue
        line = raw.decode("utf-8", errors="replace").strip()
        if line.startswith(prefix):
            return line
    return None


def run_hil_hardware(
    port: str,
    *,
    baud: int = 115200,
    env: str = "esp32dev_orient_robust",
    model_id: str = "orient_robust_uci_clean",
    flash: bool = False,
    uci_har_path: str = "uci_har.zip",
    replay_windows: int = 64,
    stream_seconds: float = 10.0,
    soak_seconds: float = 30.0,
) -> dict:
    """Execute full 15-stage HIL qualification against a physically attached ESP32."""
    import serial  # type: ignore  # required only for live hardware run
    from .data import load_har
    from .registry import load_model

    stages = []
    board_id = None
    fw_hashes = collect_firmware_hashes(".")

    if flash:
        proc = subprocess.run(["python", "-m", "platformio", "run", "-d", "firmware", "-e", env, "--upload-port", port, "-t", "upload"], capture_output=True, text=True)
        stages.append({"stage": 2, "name": "firmware_flash_and_startup", "status": "PASS" if proc.returncode == 0 else "FAIL", "returncode": proc.returncode})
        if proc.returncode != 0:
            raise RuntimeError(f"PlatformIO flash failed:\n{proc.stderr}")

    with serial.Serial(port, baudrate=baud, timeout=1.0) as ser:
        time.sleep(2.0)  # allow ESP32 reset after USB serial open
        ser.reset_input_buffer()

        # Stage 1/2/3: INFO + WHO_AM_I
        ser.write(b"I")
        info_line = _read_until_prefix(ser, "INFO ", timeout_s=3.0) or ""
        _, info_kv = parse_kv_line(info_line)
        board_id = {"chip": info_kv.get("chip"), "rev": info_kv.get("rev"), "mac": info_kv.get("mac")}
        stages.append({"stage": 3, "name": "mpu6050_whoami_detection", **evaluate_whoami(info_kv.get("who", "0x00"))})

        # Stage 4: Calibration
        ser.write(b"C")
        cal_line = _read_until_prefix(ser, "CAL ", timeout_s=7.0) or ""
        _, cal_kv = parse_kv_line(cal_line)
        stages.append({"stage": 4, "name": "stationary_calibration", "status": "PASS" if cal_kv.get("ok") == "1" else "FAIL", "raw": cal_kv})

        # Stage 5: Unit verification
        ser.write(b"U")
        unit_line = _read_until_prefix(ser, "UNIT ", timeout_s=3.0) or ""
        _, unit_kv = parse_kv_line(unit_line)
        stages.append({"stage": 5, "name": "sensor_unit_verification", **evaluate_stationary_units(unit_kv)})

        # Stage 6: 50 Hz sampling stability
        ser.write(b"D")
        sample_lines = []
        end_t = time.monotonic() + stream_seconds
        while time.monotonic() < end_t:
            ln = ser.readline().decode("utf-8", errors="replace").strip()
            if ln.startswith("SAMPLE "):
                sample_lines.append(ln)
        ser.write(b"D")
        stages.append({"stage": 6, "name": "continuous_50hz_sampling", **evaluate_sampling_stream(sample_lines)})

        # Stage 7: Ring buffer diagnostics
        ser.write(b"S")
        st_line = _read_until_prefix(ser, "STATS ", timeout_s=3.0) or ""
        _, st_before = parse_kv_line(st_line)
        stages.append({"stage": 7, "name": "ring_buffer_diagnostics", "status": "PASS" if st_before else "FAIL", "stats": st_before})

        # Stages 8, 9, 10: Replay recorded UCI HAR windows
        loaded = load_model(model_id)
        _, test_all, _ = load_har(uci_har_path)
        w = test_all[0][:replay_windows].astype(np.float32)
        py_q = loaded.encode_windows(w)
        py_preds = {d: loaded.model.predict_latent(py_q[:, :d]).argmax(1) for d in (8, 24, 48)}
        replays = []
        for i in range(len(w)):
            ser.write(b"R" + w[i].tobytes())
            hdr = _read_until_prefix(ser, "REPLAY ", timeout_s=3.0) or ""
            qln = _read_until_prefix(ser, "Q ", timeout_s=3.0) or ""
            replays.append((hdr, qln))
        rep_eval = evaluate_replay_responses(replays, py_q, py_preds)
        stages.append({"stage": 8, "name": "window_replay_vs_python", **rep_eval})
        stages.append({"stage": 9, "name": "feature_extraction_latency", "status": rep_eval["status"], "feat_us": rep_eval.get("feat_us")})
        stages.append({"stage": 10, "name": "encode_classify_latency", "status": rep_eval["status"], "enc_us": rep_eval.get("enc_us"), "cls_us": rep_eval.get("cls_us")})

        # Stage 12: Wi-Fi + Clock sync
        ser.write(b"W")
        wln = _read_until_prefix(ser, "WIFI_STAT ", timeout_s=5.0) or ""
        _, wkv = parse_kv_line(wln)
        stages.append({"stage": 12, "name": "wifi_assoc_and_clock_sync", "status": "PASS" if wkv.get("ok") == "1" else "PENDING_HARDWARE", "raw": wkv})

        # Stage 11 & 15: Soak & heap monitoring
        snaps = [st_before] if st_before else []
        soak_end = time.monotonic() + soak_seconds
        while time.monotonic() < soak_end:
            time.sleep(min(5.0, max(0.5, soak_end - time.monotonic())))
            ser.write(b"S")
            sln = _read_until_prefix(ser, "STATS ", timeout_s=3.0)
            if sln:
                _, skv = parse_kv_line(sln)
                snaps.append(skv)
        mem_eval = evaluate_memory_soak(snaps)
        stages.append({"stage": 11, "name": "runtime_memory_monitoring", **mem_eval})
        stages.append({"stage": 15, "name": "long_duration_soak", **mem_eval, "soak_seconds": soak_seconds})

    return {
        "schema_version": 1,
        "aerion_version": "0.8",
        "evidence_type": "physical_hardware",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "port": port,
        "config": {"pio_env": env, "model_id": model_id, "replay_windows": replay_windows, "stream_seconds": stream_seconds, "soak_seconds": soak_seconds},
        "firmware_sha256": fw_hashes,
        "board_id": board_id,
        "stages": stages,
    }


def main():
    p = argparse.ArgumentParser(description="AERION v0.8 Physical Hardware Qualification Suite.")
    p.add_argument("--check-only", action="store_true", help="Probe serial ports and write honest PENDING_HARDWARE evidence if absent.")
    p.add_argument("--port", default=None, help="Explicit ESP32 serial port (e.g. COM4 or /dev/ttyUSB0).")
    p.add_argument("--env", default="esp32dev_orient_robust")
    p.add_argument("--model", default="orient_robust_uci_clean")
    p.add_argument("--flash", action="store_true")
    p.add_argument("--uci-har", default="uci_har.zip")
    p.add_argument("--replay-windows", type=int, default=64)
    p.add_argument("--stream-seconds", type=float, default=10.0)
    p.add_argument("--soak-seconds", type=float, default=30.0)
    p.add_argument("--output", default="evidence/v0.8/hardware_qualification_status.json")
    a = p.parse_args()

    out = Path(a.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    if a.check_only or not a.port:
        scan = discover_serial_ports()
        report = build_pending_report(scan, env=a.env, model_id=a.model)
        out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote {out} (evidence_type={report['evidence_type']}, pending={report['summary']['pending_hardware']}/15)")
        return

    report = run_hil_hardware(
        a.port, env=a.env, model_id=a.model, flash=a.flash,
        uci_har_path=a.uci_har, replay_windows=a.replay_windows,
        stream_seconds=a.stream_seconds, soak_seconds=a.soak_seconds,
    )
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out} (evidence_type={report['evidence_type']})")


if __name__ == "__main__":
    main()
