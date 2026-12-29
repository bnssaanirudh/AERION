"""AERION v1.0.0-rc2 — Embedded security integration & golden-vector tests."""
import json
from pathlib import Path
import secrets
import tempfile
import unittest
from aerion.gateway_v09 import HardenedGatewayV09
from aerion.protocol_v2 import MSG_DATA_LATENT, PacketV2, model_code_for
from aerion.registry import DEFAULT_MODEL_ID, load_model
from aerion.security_v09 import (
    DeviceSession,
    ReplayWindow,
    SecurityError,
    SessionManager,
    decode_auth_hello,
    decode_auth_ok,
    encode_auth_hello,
    encode_auth_ok,
    hkdf_sha256,
    unwrap_u32_ms,
)

VECTORS_PATH = Path(__file__).resolve().parent / "golden_asv9_vectors.json"


class TestRc2EmbeddedSecurity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.vec = json.loads(VECTORS_PATH.read_text(encoding="utf-8"))
        cls.loaded = load_model(DEFAULT_MODEL_ID)
        cls.mcode = model_code_for(cls.loaded.spec.model_id)

    def test_golden_vectors_python_exact_match(self):
        v = self.vec
        psk = bytes.fromhex(v["psk_hex"])
        cn = bytes.fromhex(v["client_nonce_hex"])
        sn = bytes.fromhex(v["server_nonce_hex"])
        sid = bytes.fromhex(v["session_id_hex"])
        dev = v["device_id"]

        key = hkdf_sha256(psk, cn + sn, b"AERION-V09-SESS:" + dev.encode("utf-8"), 32)
        self.assertEqual(key.hex(), v["session_key_hex"])

        hello = encode_auth_hello(psk, dev, cn)
        self.assertEqual(hello.hex(), v["auth_hello_hex"])
        self.assertEqual(decode_auth_hello(psk, hello), (dev, cn))

        ok_w = encode_auth_ok(psk, sid, cn, sn, v["ttl_s"])
        self.assertEqual(ok_w.hex(), v["auth_ok_hex"])
        parsed = decode_auth_ok(psk, ok_w, cn)
        self.assertEqual(parsed["session_id"], sid)
        self.assertEqual(parsed["server_nonce"], sn)
        self.assertEqual(parsed["ttl_s"], v["ttl_s"])
        with self.assertRaises(SecurityError):
            decode_auth_ok(psk, ok_w, bytes.fromhex(v["wrong_nonce_hex"]))

        sm = SessionManager(psk, ttl_s=v["ttl_s"], clock_fn=lambda: 0.0)
        sess = DeviceSession(sid, dev, key, 0.0, float(v["ttl_s"]), 0.0, ReplayWindow(64))
        inner = bytes.fromhex(v["inner_v2_hex"])
        env = sm.wrap(sess, v["seq"], inner)
        self.assertEqual(env.hex(), v["envelope_hex"])

        sm._sessions[sid] = sess
        _, got_seq, got_inner = sm.unwrap_and_verify(env)
        self.assertEqual(got_seq, v["seq"])
        self.assertEqual(got_inner, inner)

        # Replay, tampered MAC, tampered payload, truncated, bad magic must ALL reject
        for bad_key in ("envelope_hex", "tampered_mac_hex", "tampered_payload_hex", "truncated_hex", "bad_magic_hex"):
            with self.assertRaises(SecurityError):
                sm.unwrap_and_verify(bytes.fromhex(v[bad_key]))

        # uint32 rollover matches golden constant
        self.assertEqual(unwrap_u32_ms(0xFFFFFFF0, 0x00000020), 0x100000020)

    def test_udp_handshake_no_silent_downgrade_and_legacy_dev_mode(self):
        psk = bytes.fromhex(self.vec["psk_hex"])
        gw = HardenedGatewayV09(self.loaded, psk, require_auth=True, wrap_responses=True, clock_ms_fn=lambda: 1000, clock_s_fn=lambda: 10.0)
        inner = PacketV2(MSG_DATA_LATENT, self.mcode, 1, 1, 1150, bytes(8)).encode()

        # Legacy unauthenticated PacketV2 MUST be rejected by default (no silent downgrade!).
        resp, ev = gw.handle_packet(inner, source_id="legacy-dev")
        self.assertIsNone(resp)
        self.assertEqual(ev["status"], "rejected")

        # Wrong-PSK ASH9 handshake MUST be rejected.
        bad_hello = encode_auth_hello(secrets.token_bytes(32), "esp32-AA", secrets.token_bytes(16))
        resp_b, ev_b = gw.handle_packet(bad_hello, source_id="attacker")
        self.assertIsNone(resp_b)
        self.assertEqual(ev_b["code"], "ERR_BAD_MAC")

        # Valid ASH9 -> ASO9 handshake -> bidirectional ASV9 data/ACK exchange.
        cn = secrets.token_bytes(16)
        hello = encode_auth_hello(psk, "esp32-01", cn)
        ok_wire, ev_ok = gw.handle_packet(hello, source_id="esp32-01")
        self.assertEqual(ev_ok["status"], "auth_ok")
        ok = decode_auth_ok(psk, ok_wire, cn)
        key = hkdf_sha256(psk, cn + ok["server_nonce"], b"AERION-V09-SESS:esp32-01", 32)
        client_sm = SessionManager(psk, ttl_s=ok["ttl_s"], clock_fn=lambda: 0.0)
        client_sess = DeviceSession(ok["session_id"], "esp32-01", key, 0.0, 999.0, 0.0, ReplayWindow(64))
        client_sm._sessions[ok["session_id"]] = client_sess
        ack_wire, ev_data = gw.handle_packet(client_sm.wrap(client_sess, 0, inner), source_id="esp32-01")
        self.assertEqual(ev_data["status"], "accepted")
        # Gateway response verifies cleanly with client session key & replay window.
        _, ack_seq, ack_inner = client_sm.unwrap_and_verify(ack_wire)
        self.assertEqual(ack_seq, 0)
        self.assertEqual(PacketV2.decode(ack_inner).msg_type, 2)

        # Explicit legacy dev mode accepts raw PacketV2 ONLY when explicitly configured.
        gw_dev = HardenedGatewayV09(self.loaded, psk, require_auth=False, clock_ms_fn=lambda: 1000, clock_s_fn=lambda: 10.0)
        _, ev_dev = gw_dev.handle_packet(inner, source_id="legacy-dev")
        self.assertEqual(ev_dev["status"], "accepted")

    def test_security_header_zero_heap_and_no_embedded_secrets(self):
        sec_h = Path("firmware/security_v09.h").read_text(encoding="utf-8")
        for forbidden in ("String ", "malloc(", "calloc(", "realloc(", "new ", "std::vector"):
            self.assertNotIn(forbidden, sec_h)
        wifi_ex = Path("firmware/wifi_secrets.example.h").read_text(encoding="utf-8")
        self.assertIn('#define AERION_PSK_HEX   ""', wifi_ex)
        # Ensure restart recovery works with fresh ASH9 handshake
        psk = bytes.fromhex(self.vec["psk_hex"])
        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "gw.json"
            gw1 = HardenedGatewayV09(self.loaded, psk, checkpoint_path=ckpt, clock_ms_fn=lambda: 1000, clock_s_fn=lambda: 10.0)
            cn1 = secrets.token_bytes(16)
            ok1 = decode_auth_ok(psk, gw1.handle_packet(encode_auth_hello(psk, "esp-r", cn1))[0], cn1)
            k1 = hkdf_sha256(psk, cn1 + ok1["server_nonce"], b"AERION-V09-SESS:esp-r", 32)
            s1 = DeviceSession(ok1["session_id"], "esp-r", k1, 0.0, 999.0, 0.0, ReplayWindow(64))
            inner = PacketV2(MSG_DATA_LATENT, self.mcode, 7, 42, 1150, bytes(8)).encode()
            _, ev1 = gw1.handle_packet(gw1.sessions.wrap(s1, 0, inner))
            self.assertEqual(ev1["status"], "accepted")
            gw1.save_checkpoint(ckpt)

            gw2 = HardenedGatewayV09(self.loaded, psk, checkpoint_path=ckpt, clock_ms_fn=lambda: 1000, clock_s_fn=lambda: 10.0)
            # Old session envelope MUST fail on restarted gateway (keys not persisted)
            _, ev_old = gw2.handle_packet(gw1.sessions.wrap(s1, 1, inner))
            self.assertEqual(ev_old["status"], "rejected")
            # Fresh ASH9 handshake succeeds and dedup cache still flags window 42 as duplicate!
            cn2 = secrets.token_bytes(16)
            ok2 = decode_auth_ok(psk, gw2.handle_packet(encode_auth_hello(psk, "esp-r", cn2))[0], cn2)
            k2 = hkdf_sha256(psk, cn2 + ok2["server_nonce"], b"AERION-V09-SESS:esp-r", 32)
            s2 = DeviceSession(ok2["session_id"], "esp-r", k2, 0.0, 999.0, 0.0, ReplayWindow(64))
            _, ev_dup = gw2.handle_packet(gw2.sessions.wrap(s2, 0, inner))
            self.assertEqual(ev_dup["status"], "duplicate")


if __name__ == "__main__":
    unittest.main()
