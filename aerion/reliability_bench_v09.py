"""AERION v0.9 — Reproducible reliability, fuzzing, memory, CPU & recovery soak benchmark.

Evidence type: strictly tagged "host_reliability_soak" (NOT physical ESP32 Wi-Fi).
"""
import argparse
import json
from pathlib import Path
import secrets
import tempfile
import time
import tracemalloc
import numpy as np
from .gateway_v09 import HardenedGatewayV09
from .protocol_v2 import MSG_DATA_LATENT, PacketV2, model_code_for
from .registry import DEFAULT_MODEL_ID, load_model
from .security_v09 import scan_for_secrets


def run_reliability_soak(total_packets: int = 10_000, n_devices: int = 8, seed: int = 2026) -> dict:
    rng = np.random.default_rng(seed)
    loaded = load_model(DEFAULT_MODEL_ID)
    mcode = model_code_for(loaded.spec.model_id)
    psk = secrets.token_bytes(32)
    now_ms = [1_000_000]
    now_s = [100.0]

    with tempfile.TemporaryDirectory() as td:
        ckpt = Path(td) / "gw_state.json"
        gw = HardenedGatewayV09(
            loaded, psk, require_auth=True, session_ttl_s=600.0,
            max_devices=16, max_cache_entries=512, max_pps_per_device=5000,
            checkpoint_path=ckpt, clock_ms_fn=lambda: now_ms[0], clock_s_fn=lambda: now_s[0],
        )

        # Create n_devices concurrent authenticated sessions
        devs = []
        for d in range(n_devices):
            did = f"esp32-{d:02d}"
            sess, _ = gw.create_device_session(did, secrets.token_bytes(16))
            devs.append([did, sess, 0, 1])  # id, session, seq, window

        # Fixed sample latent codes
        with np.load(loaded.resolved_path.with_name("test_latents.npz"), allow_pickle=False) as z:
            sample_q = z["q"][:64].astype(np.int8)

        tracemalloc.start()
        t_wall0 = time.perf_counter()
        t_cpu0 = time.process_time()
        mem_start = tracemalloc.get_traced_memory()[0]
        mem_mid = mem_start
        max_dedup = 0
        max_sessions = 0
        last_valid_env = None
        last_valid_dup_pkt = None
        restart_ok = False
        reconnect_ok = False

        for i in range(total_packets):
            now_ms[0] += 5
            now_s[0] += 0.005
            if i == total_packets // 2:
                mem_mid = tracemalloc.get_traced_memory()[0]
                # Mid-soak gateway restart recovery check
                gw.save_checkpoint(ckpt)
                gw2 = HardenedGatewayV09(
                    loaded, psk, require_auth=True, session_ttl_s=600.0,
                    max_devices=16, max_cache_entries=512, max_pps_per_device=5000,
                    checkpoint_path=ckpt, clock_ms_fn=lambda: now_ms[0], clock_s_fn=lambda: now_s[0],
                )
                if last_valid_dup_pkt is not None:
                    # Send previously accepted window under new session on restarted gateway -> MUST duplicate-suppress
                    d0 = devs[0]
                    s_new, _ = gw2.create_device_session(d0[0], secrets.token_bytes(16))
                    dup_env = gw2.sessions.wrap(s_new, 0, last_valid_dup_pkt)
                    _, ev = gw2.handle_packet(dup_env, source_id=d0[0])
                    restart_ok = (ev["status"] == "duplicate")
                    # Keep running on restarted gateway with fresh sessions for all devices
                    devs = [[d[0], gw2.create_device_session(d[0], secrets.token_bytes(16))[0], 0, d[3]] for d in devs]
                    gw = gw2
                    reconnect_ok = (gw.sessions.active_count == n_devices)

            roll = float(rng.random())
            if roll < 0.08:
                # Malformed/fuzzed garbage bytes
                bad_len = int(rng.integers(0, 140))
                gw.handle_packet(rng.bytes(bad_len), source_id="fuzzer")
            elif roll < 0.13 and last_valid_env is not None:
                # Replay exact authenticated envelope
                gw.handle_packet(last_valid_env, source_id="replay-attacker")
            else:
                d = devs[i % n_devices]
                seq = d[2]
                d[2] += 1
                if roll < 0.18:
                    # Intentional duplicate window on fresh seq -> idempotency check
                    win = max(1, d[3] - 1)
                else:
                    win = d[3]
                    d[3] += 1
                q = sample_q[i % len(sample_q), :8].tobytes()
                inner = PacketV2(MSG_DATA_LATENT, mcode, 100 + (i % n_devices), win, now_ms[0] + 150, q).encode()
                env = gw.sessions.wrap(d[1], seq, inner)
                _, ev = gw.handle_packet(env, source_id=d[0])
                if ev.get("status") == "accepted":
                    last_valid_env = env
                    if i % n_devices == 0:
                        last_valid_dup_pkt = inner

            h = gw.health()
            max_dedup = max(max_dedup, h["dedup_size"])
            max_sessions = max(max_sessions, h["active_sessions"])

        wall_s = time.perf_counter() - t_wall0
        cpu_s = time.process_time() - t_cpu0
        mem_end, mem_peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        gw.request_shutdown()
        rd = gw.readiness()
        hl = gw.health()
        secrets_found = scan_for_secrets(".")

    return {
        "schema_version": 1,
        "aerion_version": "0.9",
        "evidence_type": "host_reliability_soak",
        "disclaimer": "Host Python reliability soak & fuzz benchmark. Not physical ESP32 Wi-Fi or production load certification.",
        "config": {"total_packets": total_packets, "n_devices": n_devices, "seed": seed, "max_cache_entries": 512, "max_devices": 16},
        "performance": {
            "wall_s": round(wall_s, 4),
            "cpu_s": round(cpu_s, 4),
            "cpu_utilization_ratio": round(cpu_s / max(1e-6, wall_s), 4),
            "packets_per_sec": round(total_packets / max(1e-6, wall_s), 1),
        },
        "memory": {
            "tracemalloc_start_bytes": mem_start,
            "tracemalloc_mid_bytes": mem_mid,
            "tracemalloc_end_bytes": mem_end,
            "tracemalloc_peak_bytes": mem_peak,
            "growth_mid_to_end_bytes": mem_end - mem_mid,
            "max_dedup_cache_entries": max_dedup,
            "max_active_sessions": max_sessions,
            "cache_bounded": max_dedup <= 512,
            "sessions_bounded": max_sessions <= 16,
        },
        "recovery": {
            "gateway_restart_dedup_preserved": restart_ok,
            "all_devices_reconnected": reconnect_ok,
            "readiness_after_shutdown": rd["ready"],
        },
        "counters": hl["counters"],
        "secret_scan_findings": secrets_found,
    }


def main():
    p = argparse.ArgumentParser(description="Run AERION v0.9 reliability soak benchmark.")
    p.add_argument("--packets", type=int, default=10_000)
    p.add_argument("--devices", type=int, default=8)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--output", default="evidence/v0.9/reliability_v09.json")
    a = p.parse_args()
    out = Path(a.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    rep = run_reliability_soak(a.packets, a.devices, a.seed)
    out.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out} ({rep['performance']['packets_per_sec']} pkt/s, restart_ok={rep['recovery']['gateway_restart_dedup_preserved']}, secrets={len(rep['secret_scan_findings'])})")


if __name__ == "__main__":
    main()
