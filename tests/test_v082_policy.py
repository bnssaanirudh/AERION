"""Regression tests for AERION v0.8.2 adaptive quality-deadline-bandwidth policy."""
import math
import unittest
import numpy as np
from aerion.policy_v082 import (
    CalibratorParams,
    ExpectedUtilityPolicy,
    LinkEstimator,
    LinkSnapshot,
    MAX_RETRY_CAP,
    PolicyConfig,
    REASON_CODES,
    calibration_metrics,
    fit_calibrator,
)
from aerion.protocol_v2 import WIRE_OVERHEAD


def _make_calibrator(gain_24=0.05, gain_48=0.08):
    return CalibratorParams(
        temperatures=(1.5, 1.5, 1.5),
        conf_edges=(0.55, 0.75, 0.90),
        gain_8_to_24=(gain_24, gain_24 * 0.6, gain_24 * 0.2, 0.0),
        gain_8_to_48=(gain_48, gain_48 * 0.6, gain_48 * 0.2, 0.0),
        gain_24_to_48=(gain_48 - gain_24, (gain_48 - gain_24) * 0.6, 0.0, 0.0),
        val_metrics_before={},
        val_metrics_after={},
        val_n=200,
        model_id="unit_test",
    )


def _confident_snap(**overrides) -> LinkSnapshot:
    base = dict(
        rtt_ms=40.0,
        rttvar_ms=4.0,
        jitter_ms=3.0,
        delivery_one_way_ms=20.0,
        delivery_var_ms=9.0,
        loss_mean=0.05,
        loss_std=0.03,
        loss_ucb=0.10,
        bitrate_bps=128_000.0,
        n_obs=25,
        n_loss_obs=25,
        consecutive_losses=0,
        stale_count=0,
        invalid_feedback_count=0,
        is_uncertain=False,
    )
    base.update(overrides)
    return LinkSnapshot(**base)


class TestPolicyV082(unittest.TestCase):
    def test_invalid_and_missing_feedback_safe(self):
        est = LinkEstimator()
        self.assertFalse(est.observe_delivery(delivered=True, rtt_ms=float("nan"), one_way_ms=-5.0, bitrate_sample_bps=float("inf")))
        self.assertFalse(est.observe_delivery(delivered="bad"))  # type: ignore[arg-type]
        for _ in range(5):
            est.observe_missing_feedback()
        snap = est.snapshot()
        self.assertTrue(math.isfinite(snap.rtt_ms))
        self.assertTrue(math.isfinite(snap.loss_mean))
        self.assertTrue(math.isfinite(snap.bitrate_bps))
        self.assertGreaterEqual(snap.invalid_feedback_count, 2)
        self.assertTrue(snap.is_uncertain)

    def test_temperature_calibration_reduces_overconfidence_nll(self):
        rng = np.random.default_rng(7)
        n = 400
        y = rng.integers(0, 6, size=n)
        # Construct genuinely overconfident logits (~70% acc, >95% mean conf)
        logits = rng.normal(0.0, 1.0, size=(n, 6))
        logits[np.arange(n), y] += 1.4
        raw_logits = logits * 4.0
        raw_logits -= raw_logits.max(axis=1, keepdims=True)
        ex = np.exp(raw_logits)
        p = ex / ex.sum(axis=1, keepdims=True)

        cal = fit_calibrator((p, p, p), y, model_id="synth")
        before = calibration_metrics(p, y)
        cp = cal.calibrate_probs((p, p, p))[0]
        after = calibration_metrics(cp, y)
        self.assertTrue(np.allclose(cp.sum(axis=1), 1.0))
        self.assertLess(after["nll"], before["nll"])
        self.assertLess(after["ece"], before["ece"])
        self.assertLess(after["brier"], before["brier"])

    def test_never_exceeds_budget_and_bounded_retries(self):
        pol = ExpectedUtilityPolicy(_make_calibrator(0.10, 0.15), PolicyConfig())
        for bps in (2_000, 8_000, 16_000, 32_000, 128_000, 512_000):
            for budget in (15.0, 30.0, 50.0, 100.0, 150.0, 300.0):
                for unc in (False, True):
                    snap = _confident_snap(bitrate_bps=float(bps), is_uncertain=unc, loss_mean=0.2, loss_ucb=0.3)
                    dec = pol.decide(conf8=0.50, conf24=0.55, conf48=None, snap=snap, budget_ms=budget)
                    self.assertLessEqual(dec.max_retries, MAX_RETRY_CAP)
                    self.assertGreaterEqual(dec.max_retries, 0)
                    self.assertIn(dec.reason_code, REASON_CODES)
                    self.assertTrue(dec.explanation)
                    if not dec.use_fallback:
                        k_sig = pol.config.k_sigma_uncertain if unc else pol.config.k_sigma
                        est_del = snap.delivery_ucb_ms(dec.selected_bytes + WIRE_OVERHEAD, k_sigma=k_sig)
                        self.assertLessEqual(est_del, budget + 1e-6)

    def test_uncertainty_conservatism_caps_48b(self):
        pol = ExpectedUtilityPolicy(_make_calibrator(0.06, 0.16), PolicyConfig())
        snap_unc = _confident_snap(is_uncertain=True, loss_std=0.18, loss_ucb=0.35, n_obs=2)
        dec = pol.decide(conf8=0.45, conf24=0.50, conf48=None, snap=snap_unc, budget_ms=200.0, use_hysteresis=False)
        self.assertFalse(dec.use_fallback)
        self.assertIn(dec.selected_bytes, (8, 24))
        self.assertTrue(dec.conservative_mode)
        self.assertEqual(dec.reason_code, "conservative_uncertainty")

    def test_hysteresis_reduces_switching(self):
        cal = _make_calibrator(0.08, 0.12)
        snap = _confident_snap(loss_mean=0.05, loss_ucb=0.09)
        p_hyst = ExpectedUtilityPolicy(cal, PolicyConfig(hysteresis_margin=0.015, hysteresis_cooldown=2))
        p_raw = ExpectedUtilityPolicy(cal, PolicyConfig(hysteresis_margin=0.015, hysteresis_cooldown=2))
        # Oscillating confidence around threshold
        trace = [0.50 if i % 2 == 0 else 0.96 for i in range(40)]
        out_h = [p_hyst.decide(conf8=c, conf24=c, conf48=None, snap=snap, budget_ms=150.0, use_hysteresis=True).selected_bytes for c in trace]
        out_r = [p_raw.decide(conf8=c, conf24=c, conf48=None, snap=snap, budget_ms=150.0, use_hysteresis=False).selected_bytes for c in trace]
        sw_h = sum(out_h[i] != out_h[i - 1] for i in range(1, len(out_h)))
        sw_r = sum(out_r[i] != out_r[i - 1] for i in range(1, len(out_r)))
        self.assertLess(sw_h, sw_r)

    def test_fallback_under_blackout_and_tight_budget(self):
        pol = ExpectedUtilityPolicy(_make_calibrator(), PolicyConfig(enable_fallback=True))
        d_consec = pol.decide(conf8=0.7, conf24=0.8, conf48=None, snap=_confident_snap(consecutive_losses=5), budget_ms=150.0)
        self.assertTrue(d_consec.use_fallback)
        self.assertEqual(d_consec.selected_bytes, 0)
        self.assertEqual(d_consec.reason_code, "fallback_consecutive_loss")

        d_loss = pol.decide(conf8=0.7, conf24=0.8, conf48=None, snap=_confident_snap(loss_ucb=0.80, n_loss_obs=15), budget_ms=150.0)
        self.assertTrue(d_loss.use_fallback)
        self.assertEqual(d_loss.reason_code, "fallback_high_loss")

        d_bud = pol.decide(conf8=0.7, conf24=0.8, conf48=None, snap=_confident_snap(bitrate_bps=4_000.0), budget_ms=50.0)
        self.assertTrue(d_bud.use_fallback)
        self.assertEqual(d_bud.reason_code, "fallback_no_budget")

    def test_reconnect_probe_prevents_permanent_fallback(self):
        pol = ExpectedUtilityPolicy(_make_calibrator(), PolicyConfig(enable_fallback=True, fallback_probe_interval=3))
        blackout = _confident_snap(consecutive_losses=5)
        reasons = [pol.decide(conf8=0.7, conf24=0.8, conf48=None, snap=blackout, budget_ms=150.0).reason_code for _ in range(4)]
        self.assertEqual(reasons, ["fallback_consecutive_loss"] * 3 + ["reconnect_probe"])

    def test_determinism_identical_decisions(self):
        cal = _make_calibrator()
        cfg = PolicyConfig()
        p1, p2 = ExpectedUtilityPolicy(cal, cfg), ExpectedUtilityPolicy(cal, cfg)
        snap = _confident_snap()
        for c in (0.48, 0.72, 0.94, 0.51, 0.88):
            d1 = p1.decide(conf8=c, conf24=c + 0.03, conf48=None, snap=snap, budget_ms=120.0)
            d2 = p2.decide(conf8=c, conf24=c + 0.03, conf48=None, snap=snap, budget_ms=120.0)
            self.assertEqual(d1, d2)


if __name__ == "__main__":
    unittest.main()
