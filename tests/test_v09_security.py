"""AERION v0.9 — Reliability, security, fuzzing, state-transition & multi-device tests."""
import json
from pathlib import Path
import secrets
import tempfile
import unittest
from urllib.request import urlopen
from urllib.error import HTTPError
import threading
import numpy as np
from aerion.config import SystemConfig
from aerion.dashboard import create_server
from aerion.gateway_v09 import HardenedGatewayV09
from aerion.protocol_v2 import (
    ACK_ACCEPTED,
    ACK_DUPLICATE,
    MSG_DATA_LATENT,
    PacketV2,
    model_code_for,
    unpack_ack,
)
from aerion.registry import DEFAULT_MODEL_ID, load_model
from aerion.security_v09 import (
    ReplayWindow,
    SecurityError,
    SessionManager,
    StructuredLogger,
    hkdf_sha256,
    safe_deadline_delta_ms,
    scan_for_secrets,
    unwrap_u32_ms,
    validate_psk,
    validate_wifi_credentials,
)


class TestV09SecurityAndReliability(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.loaded = load_model(DEFAULT_MODEL_ID)
        cls.mcode = model_code_for(cls.loaded.spec.model_id)
        cls.psk = secrets.token_bytes(32)
        with np.load(cls.loaded.resolved_path.with_name("test_latents.npz"), allow_pickle=False) as z:
            cls.sample_q = z["q"][:8].astype(np.int8)

    def _make_gw(self, clock_ms=None, clock_s=None, **kw):
        now_ms = clock_ms or (lambda: 1000)
        now_s = clock_s or (lambda: 10.0)
        return HardenedGatewayV09(self.loaded, self.psk, clock_ms_fn=now_ms, clock_s_fn=now_s, **kw)

    def test_hkdf_and_credential_policies(self):
        k1 = hkdf_sha256(self.psk, b"salt1", b"info", 32)
        k2 = hkdf_sha256(self.psk, b"salt2", b"info", 32)
        self.assertEqual(len(k1), 32)
        self.assertNotEqual(k1, k2)
        with self.assertRaises(SecurityError):
            validate_psk(b"short")
        with self.assertRaises(SecurityError):
            validate_psk(b"password" * 2) if False else validate_psk(b"changeme")
        with self.assertRaises(SecurityError):
            validate_wifi_credentials("MyWifi", "password")
        validate_wifi_credentials("LabWiFi-24G", "SuperStrong!Pass99")

    def test_clock_rollover_and_discontinuity(self):
        # uint32 millis() rollover from 0xFFFFFFF0 -> 0x00000020 (+48 ms)
        unwrapped = unwrap_u32_ms(0xFFFFFFF0, 0x00000020)
        self.assertEqual(unwrapped, 0x100000020)
        self.assertEqual(safe_deadline_delta_ms(1150, 1000), 150)
        with self.assertRaises(SecurityError):
            safe_deadline_delta_ms(10_000_000, 1000)
        with self.assertRaises(SecurityError):
            safe_deadline_delta_ms(-1, 1000)

    def test_replay_window_out_of_order_and_stale(self):
        rw = ReplayWindow(64)
        self.assertTrue(rw.check_and_record(10))
        self.assertFalse(rw.check_and_record(10))  # exact replay
        self.assertTrue(rw.check_and_record(5))    # out-of-order inside window
        self.assertFalse(rw.check_and_record(5))   # duplicate inside window
        self.assertTrue(rw.check_and_record(100))
        self.assertFalse(rw.check_and_record(20))  # too old (>64 behind 100)

    def test_session_auth_tamper_expiry_and_eviction(self):
        t = [0.0]
        sm = SessionManager(self.psk, ttl_s=10.0, max_devices=2, clock_fn=lambda: t[0])
        s1, _ = sm.create_session("d1", secrets.token_bytes(16))
        s2, _ = sm.create_session("d2", secrets.token_bytes(16))
        inner = PacketV2(MSG_DATA_LATENT, self.mcode, 1, 1, 2000, self.sample_q[0, :8].tobytes()).encode()
        env = sm.wrap(s1, 0, inner)
        # Tamper last byte (MAC tag)
        tampered = env[:-1] + bytes([env[-1] ^ 0xFF])
        with self.assertRaises(SecurityError) as ctx:
            sm.unwrap_and_verify(tampered)
        self.assertEqual(ctx.exception.code, "ERR_BAD_MAC")
        # Bounded eviction when d3 joins
        sm.create_session("d3", secrets.token_bytes(16))
        self.assertEqual(sm.active_count, 2)
        self.assertEqual(sm.evictions, 1)
        # Session expiration
        t[0] = 20.0
        env2 = sm.wrap(s2, 0, inner)
        with self.assertRaises(SecurityError) as ctx2:
            sm.unwrap_and_verify(env2)
        self.assertEqual(ctx2.exception.code, "ERR_SESSION_EXPIRED")

    def test_protocol_fuzz_2000_inputs(self):
        rng = np.random.default_rng(909)
        gw = self._make_gw()
        sess, _ = gw.create_device_session("fuzz-dev", secrets.token_bytes(16))
        valid_inner = PacketV2(MSG_DATA_LATENT, self.mcode, 1, 1, 1150, self.sample_q[0, :8].tobytes()).encode()
        valid_env = gw.sessions.wrap(sess, 0, valid_inner)
        for i in range(2000):
            if i % 3 == 0:
                blob = rng.bytes(int(rng.integers(0, 180)))
            elif i % 3 == 1:
                # Bit-flip mutation of valid envelope
                arr = bytearray(valid_env)
                arr[int(rng.integers(0, len(arr)))] ^= int(rng.integers(1, 256))
                blob = bytes(arr)
            else:
                # Truncation / oversize
                cut = int(rng.integers(0, len(valid_env)))
                blob = valid_env[:cut] if i % 2 == 0 else valid_env + rng.bytes(30)
            _, ev = gw.handle_packet(blob, source_id="fuzzer")
            self.assertEqual(ev["status"], "rejected")

    def test_multi_device_and_gateway_restart_recovery(self):
        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "ckpt.json"
            t_ms = [1000]
            gw = self._make_gw(clock_ms=lambda: t_ms[0], checkpoint_path=ckpt)
            devs = [(f"esp-{i}", gw.create_device_session(f"esp-{i}", secrets.token_bytes(16))[0]) for i in range(8)]
            saved_pkt = None
            for i, (did, sess) in enumerate(devs):
                inner = PacketV2(MSG_DATA_LATENT, self.mcode, i + 1, 1, t_ms[0] + 150, self.sample_q[i, :8].tobytes()).encode()
                ack_w, ev = gw.handle_packet(gw.sessions.wrap(sess, 0, inner), source_id=did)
                self.assertEqual(ev["status"], "accepted")
                # Responses are bidirectionally authenticated in ASV9
                self.assertEqual(ack_w[:4], b"ASV9")
                ack_inner = ack_w[23:-16]
                self.assertEqual(unpack_ack(PacketV2.decode(ack_inner).payload)["status"], ACK_ACCEPTED)
                if i == 0:
                    saved_pkt = inner
            gw.save_checkpoint(ckpt)
            # Restart gateway -> duplicate must still be suppressed idempotently!
            gw2 = self._make_gw(clock_ms=lambda: t_ms[0], checkpoint_path=ckpt)
            self.assertEqual(gw2.counters["checkpoint_reloads"], 1)
            s_new, _ = gw2.create_device_session("esp-0", secrets.token_bytes(16))
            ack_w2, ev2 = gw2.handle_packet(gw2.sessions.wrap(s_new, 0, saved_pkt), source_id="esp-0")
            self.assertEqual(ev2["status"], "duplicate")
            self.assertEqual(ack_w2[:4], b"ASV9")
            self.assertEqual(unpack_ack(PacketV2.decode(ack_w2[23:-16]).payload)["status"], ACK_DUPLICATE)
            # Corrupt checkpoint safely recovered
            ckpt.write_text("{corrupt-json", encoding="utf-8")
            gw3 = self._make_gw(clock_ms=lambda: t_ms[0], checkpoint_path=ckpt)
            self.assertEqual(gw3.counters["corrupt_checkpoints"], 1)

    def test_randomized_state_transitions_and_backpressure(self):
        rng = np.random.default_rng(42)
        t_s = [1.0]
        t_ms = [1000]
        gw = self._make_gw(clock_ms=lambda: t_ms[0], clock_s=lambda: t_s[0], max_cache_entries=32, max_devices=4, max_pps_per_device=10)
        sessions = {}
        seqs = {}
        wins = {}
        for _ in range(250):
            t_ms[0] += int(rng.integers(5, 40))
            t_s[0] += float(rng.uniform(0.01, 0.25))
            op = str(rng.choice(["join", "send", "replay", "bad", "health"]))
            did = f"dev-{int(rng.integers(0, 6))}"
            if op == "join":
                s, _ = gw.create_device_session(did, secrets.token_bytes(16))
                sessions[did] = s
                seqs[did] = 0
                wins.setdefault(did, 1)
            elif op == "send" and did in sessions:
                seq = seqs[did]
                seqs[did] += 1
                win = wins[did]
                if rng.random() > 0.2:
                    wins[did] += 1
                inner = PacketV2(MSG_DATA_LATENT, self.mcode, 1, win, t_ms[0] + 150, self.sample_q[0, :8].tobytes()).encode()
                gw.handle_packet(gw.sessions.wrap(sessions[did], seq, inner), source_id=did)
            elif op == "replay" and did in sessions:
                inner = PacketV2(MSG_DATA_LATENT, self.mcode, 1, 1, t_ms[0] + 150, self.sample_q[0, :8].tobytes()).encode()
                gw.handle_packet(gw.sessions.wrap(sessions[did], 0, inner), source_id=did)
            elif op == "bad":
                gw.handle_packet(rng.bytes(int(rng.integers(1, 50))), source_id=did)
            h = gw.health()
            self.assertLessEqual(h["dedup_size"], 32)
            self.assertLessEqual(h["active_sessions"], 4)
        gw.request_shutdown()
        self.assertFalse(gw.readiness()["ready"])

    def test_structured_logger_redacts_secrets(self):
        lg = StructuredLogger(max_entries=5)
        rec = lg.log("ERROR", "auth_fail", device_id="d1", wifi_pass="secret123", psk="abcdef")
        self.assertEqual(rec["wifi_pass"], "[REDACTED]")
        self.assertEqual(rec["psk"], "[REDACTED]")
        self.assertEqual(len(lg), 1)

    def test_dashboard_health_ready_and_security_headers(self):
        srv = create_server("127.0.0.1", 0)
        port = srv.server_port
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            with urlopen(f"http://127.0.0.1:{port}/healthz", timeout=3) as resp:
                self.assertEqual(resp.status, 200)
                self.assertEqual(resp.headers.get("X-Content-Type-Options"), "nosniff")
                self.assertEqual(resp.headers.get("X-Frame-Options"), "DENY")
                data = json.loads(resp.read().decode())
                self.assertEqual(data["status"], "ok")
            with urlopen(f"http://127.0.0.1:{port}/readyz", timeout=3) as resp:
                self.assertEqual(resp.status, 200)
                self.assertTrue(json.loads(resp.read().decode())["ready"])
            srv.state.shutting_down = True
            with self.assertRaises(HTTPError) as ctx:
                urlopen(f"http://127.0.0.1:{port}/readyz", timeout=3)
            self.assertEqual(ctx.exception.code, 503)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_repo_has_no_hardcoded_secrets_and_valid_config(self):
        self.assertEqual(scan_for_secrets("."), [])
        cfg = SystemConfig().validate()
        self.assertEqual(cfg.transport.protocol_version, 2)


if __name__ == "__main__":
    unittest.main()
