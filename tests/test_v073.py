from pathlib import Path
import unittest
import numpy as np
from aerion.net_bench_v073 import STRATEGIES, simulate_scenario
from aerion.protocol_v2 import (
    ACK_ACCEPTED,
    ACK_MODEL_MISMATCH,
    ClockSyncEstimator,
    FLAG_RETRY,
    MSG_ACK,
    MSG_DATA_LATENT,
    MSG_SYNC_REQ,
    MSG_SYNC_RESP,
    MSG_TELEMETRY,
    PacketV2,
    pack_ack,
    pack_sync_req,
    pack_sync_resp,
    pack_telemetry,
    unpack_ack,
    unpack_sync_req,
    unpack_sync_resp,
    unpack_telemetry,
)
from aerion.registry import load_model
from aerion.v2_transport import GatewayV2, run_virtual_esp32_trial


class ProtocolV2Tests(unittest.TestCase):
    def test_frame_roundtrip_and_corruption(self):
        p = PacketV2(
            msg_type=MSG_DATA_LATENT,
            model_code=1,
            stream=42,
            window=7,
            deadline_ms=123456789,
            payload=b"\x01\x02\x03\x04\x05\x06\x07\x08",
            flags=FLAG_RETRY,
            layer_or_frag=0,
        )
        wire = p.encode()
        self.assertEqual(PacketV2.decode(wire), p)
        # Flip one bit -> CRC fails.
        bad = bytearray(wire)
        bad[-1] ^= 0x01
        with self.assertRaises(ValueError):
            PacketV2.decode(bytes(bad))
        # Truncated frame -> rejected.
        with self.assertRaises(ValueError):
            PacketV2.decode(wire[:-2])

    def test_control_payload_roundtrips(self):
        ack = pack_ack(987654, 3, 24, ACK_ACCEPTED, 1)
        self.assertEqual(len(ack), 17)
        self.assertEqual(
            unpack_ack(ack),
            {"rx_gw_ms": 987654, "class_id": 3, "prefix_bytes": 24, "status": ACK_ACCEPTED, "model_code": 1},
        )
        req = pack_sync_req(1111)
        self.assertEqual(unpack_sync_req(req), 1111)
        resp = pack_sync_resp(1111, 13456, 13457)
        self.assertEqual(unpack_sync_resp(resp), (1111, 13456, 13457))
        tlm = pack_telemetry(100, 5, 2, 1, 180)
        self.assertEqual(len(tlm), 20)
        self.assertEqual(
            unpack_telemetry(tlm),
            {"windows_total": 100, "retries": 5, "reconnects": 2, "local_fallbacks": 1, "heap_free_kb": 180},
        )

    def test_clock_sync_estimator_positive_and_negative_offsets(self):
        est = ClockSyncEstimator()
        # True offset = +12345 ms, one-way delay = 10 ms (RTT = 20 ms), server proc = 2 ms.
        off, rtt = est.observe(1000, 13355, 13357, 1022)
        self.assertAlmostEqual(rtt, 20.0, places=6)
        self.assertAlmostEqual(off, 12345.0, places=6)
        self.assertEqual(est.to_gateway_ms(2000), 14345)

        est_neg = ClockSyncEstimator()
        off2, rtt2 = est_neg.observe(5000, 4510, 4510, 5020)
        self.assertAlmostEqual(rtt2, 20.0, places=6)
        self.assertAlmostEqual(off2, -500.0, places=6)

    def test_no_dynamic_allocation_in_v073_headers(self):
        forbidden = ("malloc(", "calloc(", "realloc(", "free(", "new ", "delete ", "std::vector", "String ")
        for fname in ("protocol_v2.h", "wifi_transport.h"):
            content = (Path("firmware") / fname).read_text(encoding="utf-8")
            for token in forbidden:
                self.assertNotIn(token, content, f"unexpected {token!r} in {fname}")


class VirtualEsp32AndNetBenchTests(unittest.TestCase):
    def test_virtual_esp32_clean_retry_dup_disconnect_and_mismatch(self):
        loaded = load_model("orient_robust_uci_clean")
        with np.load(loaded.resolved_path.with_name("test_latents.npz"), allow_pickle=False) as z:
            q, y = z["q"][:8], z["y"][:8]

        # 1. Clean with large simulated gateway clock skew (+12,345 ms).
        r_clean = run_virtual_esp32_trial(loaded, q, y, fault="clean", gw_clock_offset_ms=12345, adaptive=True)
        self.assertEqual(r_clean["evidence_type"], "virtual_esp32_udp_loopback")
        self.assertEqual(r_clean["confirmed"], 8)
        self.assertEqual(r_clean["local_fallbacks"], 0)
        self.assertEqual(r_clean["gateway_stats"]["inferences"], 8)
        self.assertAlmostEqual(r_clean["clock_sync"]["offset_ms"], 12345.0, delta=5.0)

        # 2. Drop first DATA -> bounded retry recovers all windows!
        r_drop = run_virtual_esp32_trial(loaded, q, y, fault="drop_first_data", adaptive=True)
        self.assertEqual(r_drop["confirmed"], 8)
        self.assertEqual(r_drop["retries"], 8)
        self.assertEqual(r_drop["gateway_stats"]["inferences"], 8)

        # 3. Drop first ACK -> retry hits duplicate suppression (no repeated inference!).
        r_ack = run_virtual_esp32_trial(loaded, q, y, fault="drop_first_ack", adaptive=True)
        self.assertEqual(r_ack["confirmed"], 8)
        self.assertEqual(r_ack["gateway_stats"]["inferences"], 8)
        self.assertEqual(r_ack["gateway_stats"]["duplicates"], 8)

        # 4. Disconnection -> local fallback triggers cleanly for every window.
        r_disc = run_virtual_esp32_trial(loaded, q, y, fault="disconnect", budget_ms=60, adaptive=True)
        self.assertEqual(r_disc["confirmed"], 0)
        self.assertEqual(r_disc["local_fallbacks"], 8)

        # 5. Model code mismatch rejected explicitly by gateway.
        r_mm = run_virtual_esp32_trial(loaded, q[:2], y[:2], fault="clean", override_model_code=0, adaptive=True)
        self.assertEqual(r_mm["confirmed"], 0)
        self.assertEqual(r_mm["gateway_stats"]["model_mismatches"], 2)
        self.assertEqual(r_mm["events"][0]["ack_status"], ACK_MODEL_MISMATCH)

    def test_simulated_net_bench_reproducible(self):
        loaded = load_model("orient_robust_uci_clean")
        with np.load(loaded.resolved_path.with_name("test_latents.npz"), allow_pickle=False) as z:
            q, y = z["q"][:120], z["y"][:120]
        a = simulate_scenario(loaded, q, y, name="t", bitrate_bps=128000, one_way_ms=20.0, jitter_ms=5.0, loss_prob=0.1, seed=42)
        b = simulate_scenario(loaded, q, y, name="t", bitrate_bps=128000, one_way_ms=20.0, jitter_ms=5.0, loss_prob=0.1, seed=42)
        for strat in STRATEGIES:
            self.assertEqual(a["strategies"][strat]["deadline_success_rate"], b["strategies"][strat]["deadline_success_rate"])
            self.assertEqual(a["strategies"][strat]["wire_bytes_per_window"], b["strategies"][strat]["wire_bytes_per_window"])
        self.assertGreater(a["strategies"]["raw_sensor"]["wire_bytes_per_window"], 3000)
        self.assertLess(a["strategies"]["fixed_8b"]["wire_bytes_per_window"], 100)


if __name__ == "__main__":
    unittest.main()
