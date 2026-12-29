"""AERION v0.8.2 — Adaptive Quality–Deadline–Bandwidth Optimization.

Implements:
  1. Online causal delivery-time, RTT, jitter, bandwidth, and loss estimation
     with Beta-Binomial uncertainty and invalid/missing feedback handling.
  2. Validation-only per-head temperature scaling and empirical marginal-gain
     calibration (never reads test labels).
  3. Expected utility estimation for 8, 24, and 48-byte representations.
  4. Hard budget enforcement under stated estimator assumptions.
  5. Deadline-aware bounded retransmission decisions (never unbounded).
  6. Hysteresis to suppress unstable representation switching.
  7. Adaptive local fallback under poor connectivity or exhausted budget.
  8. Conservative behavior when link estimates are uncertain.
  9. Deterministic, embedded-compatible policy executor mirroring firmware/policy_v082.h.
 10. Structured, interpretable explanations for every transmission decision.
"""
from dataclasses import dataclass, asdict
import json
import math
from pathlib import Path
import numpy as np
from .model import DIMS
from .protocol_v2 import WIRE_OVERHEAD

MAX_RETRY_CAP = 2
REASON_CODES = (
    "ok_utility",
    "fallback_no_budget",
    "fallback_high_loss",
    "fallback_consecutive_loss",
    "conservative_uncertainty",
    "hysteresis_hold",
    "budget_capped",
    "retry_positive_ev",
    "retry_budget_insufficient",
    "reconnect_probe",
)


@dataclass(frozen=True)
class LinkSnapshot:
    rtt_ms: float
    rttvar_ms: float
    jitter_ms: float
    delivery_one_way_ms: float
    delivery_var_ms: float
    loss_mean: float
    loss_std: float
    loss_ucb: float
    bitrate_bps: float
    n_obs: int
    n_loss_obs: int
    consecutive_losses: int
    stale_count: int
    invalid_feedback_count: int
    is_uncertain: bool

    def delivery_ucb_ms(self, wire_bytes: int, k_sigma: float = 2.0) -> float:
        """Conservative upper-bound one-way delivery time (serialization + prop + jitter)."""
        bps = max(1000.0, self.bitrate_bps)
        ser_ms = (wire_bytes * 8.0 * 1000.0) / bps
        base_prop = max(1.0, self.delivery_one_way_ms)
        margin = k_sigma * max(self.jitter_ms, self.rttvar_ms * 0.5, 1.0)
        return ser_ms + base_prop + margin


class LinkEstimator:
    """Online causal estimator for RTT, jitter, delivery time, bandwidth, and loss.

    All updates validate finiteness and bounds so missing or corrupted feedback
    cannot poison state with NaN, Inf, or negative durations.
    """

    def __init__(
        self,
        *,
        init_rtt_ms: float = 50.0,
        init_jitter_ms: float = 12.0,
        init_bitrate_bps: float = 64_000.0,
        ewma_alpha: float = 0.20,
        prior_alpha: float = 1.0,
        prior_beta: float = 4.0,
        loss_decay: float = 0.96,
        min_confident_obs: int = 8,
        stale_threshold: int = 4,
    ):
        self.alpha = float(ewma_alpha)
        self.loss_decay = float(loss_decay)
        self.min_confident_obs = int(min_confident_obs)
        self.stale_threshold = int(stale_threshold)

        self.rtt_ms = float(init_rtt_ms)
        self.rttvar_ms = float(init_rtt_ms) * 0.25
        self.jitter_ms = float(init_jitter_ms)
        self.delivery_one_way_ms = float(init_rtt_ms) * 0.5
        self.delivery_var_ms = float(init_jitter_ms) ** 2
        self.bitrate_bps = float(init_bitrate_bps)
        self.last_one_way_ms: float | None = None

        self.loss_alpha = float(prior_alpha)
        self.loss_beta = float(prior_beta)
        self.n_obs = 0
        self.n_loss_obs = 0
        self.consecutive_losses = 0
        self.stale_count = 0
        self.invalid_feedback_count = 0

    def observe_delivery(
        self,
        *,
        delivered: bool,
        rtt_ms: float | None = None,
        one_way_ms: float | None = None,
        wire_bytes: int | None = None,
        bitrate_sample_bps: float | None = None,
    ) -> bool:
        """Update link state from one causal window outcome.

        Returns False if any supplied numeric measurement was invalid/rejected
        (loss flag is still processed when valid bool).
        """
        if not isinstance(delivered, (bool, np.bool_)):
            self.invalid_feedback_count += 1
            self.stale_count += 1
            return False

        # Exponentially decay Beta posterior so estimator adapts to regime shifts.
        self.loss_alpha = max(0.5, self.loss_alpha * self.loss_decay)
        self.loss_beta = max(0.5, self.loss_beta * self.loss_decay)
        self.n_loss_obs += 1
        if delivered:
            self.loss_beta += 1.0
            self.consecutive_losses = 0
        else:
            self.loss_alpha += 1.0
            self.consecutive_losses += 1
            # Missing ACK/delivery increases staleness of delay/BW estimates.
            self.stale_count += 1
            return True

        valid = True
        a = self.alpha
        if rtt_ms is not None:
            if not (isinstance(rtt_ms, (int, float, np.floating, np.integer)) and math.isfinite(float(rtt_ms)) and 0.0 < float(rtt_ms) <= 10_000.0):
                self.invalid_feedback_count += 1
                valid = False
            else:
                r = float(rtt_ms)
                diff = abs(r - self.rtt_ms)
                self.rttvar_ms = (1.0 - 0.25) * self.rttvar_ms + 0.25 * diff
                self.rtt_ms = (1.0 - a) * self.rtt_ms + a * r
                self.stale_count = 0
                self.n_obs += 1
                if one_way_ms is None:
                    one_way_ms = r * 0.5

        if one_way_ms is not None:
            if not (isinstance(one_way_ms, (int, float, np.floating, np.integer)) and math.isfinite(float(one_way_ms)) and 0.0 < float(one_way_ms) <= 10_000.0):
                self.invalid_feedback_count += 1
                valid = False
            else:
                ow = float(one_way_ms)
                # Strip serialization estimate if wire_bytes is known to track propagation delay.
                prop = ow
                if wire_bytes is not None and wire_bytes > 0 and self.bitrate_bps > 0:
                    ser = (wire_bytes * 8.0 * 1000.0) / max(1000.0, self.bitrate_bps)
                    prop = max(1.0, ow - ser)
                if self.last_one_way_ms is not None:
                    jdiff = abs(prop - self.last_one_way_ms)
                    self.jitter_ms = (1.0 - a) * self.jitter_ms + a * jdiff
                self.last_one_way_ms = prop
                d_err = prop - self.delivery_one_way_ms
                self.delivery_one_way_ms = max(1.0, (1.0 - a) * self.delivery_one_way_ms + a * prop)
                self.delivery_var_ms = max(1.0, (1.0 - a) * self.delivery_var_ms + a * (d_err * d_err))
                if rtt_ms is None:
                    self.stale_count = 0
                    self.n_obs += 1

        if bitrate_sample_bps is not None:
            if not (isinstance(bitrate_sample_bps, (int, float, np.floating, np.integer)) and math.isfinite(float(bitrate_sample_bps)) and 1000.0 <= float(bitrate_sample_bps) <= 100_000_000.0):
                self.invalid_feedback_count += 1
                valid = False
            else:
                self.bitrate_bps = (1.0 - a) * self.bitrate_bps + a * float(bitrate_sample_bps)
        elif wire_bytes is not None and one_way_ms is not None and valid and one_way_ms > 0.2:
            # Conservative effective bitrate lower-bound update only when ACK carries timing.
            # Subtracts estimated baseline propagation (min 1 ms) to avoid collapsing propagation into bps.
            net_ser = max(0.2, float(one_way_ms) - max(1.0, self.delivery_one_way_ms * 0.8))
            est_bps = (wire_bytes * 8.0 * 1000.0) / net_ser
            est_bps = min(10_000_000.0, max(2_000.0, est_bps))
            self.bitrate_bps = (1.0 - a * 0.5) * self.bitrate_bps + (a * 0.5) * est_bps

        return valid

    def observe_missing_feedback(self) -> None:
        """Record a missing or corrupted ACK without fabricating a RTT measurement."""
        self.stale_count += 1
        self.loss_alpha = max(0.5, self.loss_alpha * self.loss_decay)
        self.loss_beta = max(0.5, self.loss_beta * self.loss_decay)
        self.n_loss_obs += 1
        self.loss_alpha += 0.5  # milder than confirmed loss, still pushes uncertainty conservatively

    def snapshot(self) -> LinkSnapshot:
        s = self.loss_alpha + self.loss_beta
        loss_mean = self.loss_alpha / s
        loss_var = (self.loss_alpha * self.loss_beta) / (s * s * (s + 1.0))
        loss_std = math.sqrt(max(0.0, loss_var))
        loss_ucb = min(0.95, loss_mean + 1.64 * loss_std)
        uncertain = (
            self.n_obs < self.min_confident_obs
            or self.stale_count >= self.stale_threshold
            or self.consecutive_losses >= 2
            or loss_std > 0.14
        )
        return LinkSnapshot(
            rtt_ms=self.rtt_ms,
            rttvar_ms=self.rttvar_ms,
            jitter_ms=self.jitter_ms,
            delivery_one_way_ms=self.delivery_one_way_ms,
            delivery_var_ms=self.delivery_var_ms,
            loss_mean=loss_mean,
            loss_std=loss_std,
            loss_ucb=loss_ucb,
            bitrate_bps=self.bitrate_bps,
            n_obs=self.n_obs,
            n_loss_obs=self.n_loss_obs,
            consecutive_losses=self.consecutive_losses,
            stale_count=self.stale_count,
            invalid_feedback_count=self.invalid_feedback_count,
            is_uncertain=uncertain,
        )


def _apply_temperature(probs: np.ndarray, temperature: float) -> np.ndarray:
    """Apply temperature scaling to probability array (exact equivalence to logit/T)."""
    t = max(0.05, min(20.0, float(temperature)))
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-12, 1.0)
    log_p = np.log(p) / t
    log_p -= log_p.max(axis=1, keepdims=True)
    ex = np.exp(log_p)
    out = ex / ex.sum(axis=1, keepdims=True)
    return np.nan_to_num(out, nan=1.0 / out.shape[1])


def calibration_metrics(probs: np.ndarray, y: np.ndarray, n_bins: int = 15) -> dict:
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-12, 1.0)
    y = np.asarray(y, dtype=np.int64)
    n = len(y)
    pred = p.argmax(axis=1)
    conf = p.max(axis=1)
    correct = (pred == y).astype(np.float64)

    nll = float(-np.log(p[np.arange(n), y]).mean())
    onehot = np.zeros_like(p)
    onehot[np.arange(n), y] = 1.0
    brier = float(np.sum((p - onehot) ** 2, axis=1).mean())

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bins = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        if hi == 1.0:
            mask = (conf >= lo) & (conf <= hi)
        else:
            mask = (conf >= lo) & (conf < hi)
        cnt = int(mask.sum())
        if cnt == 0:
            continue
        b_conf = float(conf[mask].mean())
        b_acc = float(correct[mask].mean())
        ece += (cnt / n) * abs(b_acc - b_conf)
        bins.append({"lo": float(lo), "hi": float(hi), "count": cnt, "conf": b_conf, "acc": b_acc})

    return {
        "accuracy": float(correct.mean()),
        "mean_conf": float(conf.mean()),
        "conf_acc_gap": float(conf.mean() - correct.mean()),
        "nll": nll,
        "brier": brier,
        "ece": float(ece),
        "bins": bins,
    }


def _fit_temperature_nll(probs: np.ndarray, y: np.ndarray) -> float:
    """Deterministic coarse-to-fine grid search minimizing NLL on validation data."""
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-12, 1.0)
    y = np.asarray(y, dtype=np.int64)
    log_p = np.log(p)
    idx = np.arange(len(y))

    def nll_at(temp: float) -> float:
        lp = log_p / temp
        lp -= lp.max(axis=1, keepdims=True)
        lse = np.log(np.exp(lp).sum(axis=1))
        return float((lse - lp[idx, y]).mean())

    # Coarse log-spaced grid in [0.25, 6.0]
    grid = np.geomspace(0.25, 6.0, 60)
    best_t = float(min(grid, key=nll_at))
    # Two refinement passes
    for span in (0.35, 0.08):
        lo = max(0.1, best_t * (1.0 - span))
        hi = min(10.0, best_t * (1.0 + span))
        fine = np.linspace(lo, hi, 41)
        best_t = float(min(fine, key=nll_at))
    return best_t


@dataclass(frozen=True)
class CalibratorParams:
    temperatures: tuple[float, float, float]
    # Empirical validation accuracy by head and confidence bin (3 heads x 4 bins)
    conf_edges: tuple[float, ...]
    # Empirical validation expected accuracy when upgrading from (8->24, 8->48, 24->48)
    # conditioned on calibrated source-head confidence bin (4 bins each), shrunk toward 0.
    gain_8_to_24: tuple[float, ...]
    gain_8_to_48: tuple[float, ...]
    gain_24_to_48: tuple[float, ...]
    val_metrics_before: dict
    val_metrics_after: dict
    val_n: int
    model_id: str

    def to_dict(self) -> dict:
        return asdict(self)

    def calibrate_probs(self, probs: tuple[np.ndarray, np.ndarray, np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return (
            _apply_temperature(probs[0], self.temperatures[0]),
            _apply_temperature(probs[1], self.temperatures[1]),
            _apply_temperature(probs[2], self.temperatures[2]),
        )

    def _bin_idx(self, conf: float) -> int:
        c = float(conf)
        for i, edge in enumerate(self.conf_edges):
            if c < edge:
                return i
        return len(self.conf_edges)

    def expected_accuracies(self, conf8: float, conf24: float, conf48: float | None = None) -> dict[int, float]:
        """Expected calibrated accuracy for 8/24/48 B using ONLY source confidence + val priors."""
        b8 = self._bin_idx(conf8)
        b24 = self._bin_idx(conf24)
        a8 = max(0.0, min(1.0, float(conf8)))
        if conf48 is not None:
            a24 = max(0.0, min(1.0, float(conf24)))
            a48 = max(0.0, min(1.0, float(conf48)))
        else:
            # Embedded-safe mode when only 8 B / 24 B heads were computed locally.
            a24 = max(0.0, min(1.0, a8 + self.gain_8_to_24[b8]))
            a48 = max(0.0, min(1.0, max(a8 + self.gain_8_to_48[b8], a24 + self.gain_24_to_48[b24])))
        return {8: a8, 24: a24, 48: a48}


def _shrunk_gain_by_bin(
    src_conf: np.ndarray,
    src_correct: np.ndarray,
    dst_correct: np.ndarray,
    edges: tuple[float, ...],
    prior_strength: float = 20.0,
) -> tuple[float, ...]:
    global_gain = float((dst_correct - src_correct).mean())
    n_bins = len(edges) + 1
    out = []
    idx = np.digitize(src_conf, edges)
    for b in range(n_bins):
        mask = idx == b
        cnt = int(mask.sum())
        if cnt == 0:
            out.append(global_gain)
        else:
            local = float((dst_correct[mask] - src_correct[mask]).mean())
            shrunk = (cnt * local + prior_strength * global_gain) / (cnt + prior_strength)
            out.append(float(shrunk))
    return tuple(out)


def fit_calibrator(
    val_probs: tuple[np.ndarray, np.ndarray, np.ndarray],
    val_y: np.ndarray,
    *,
    model_id: str,
    conf_edges: tuple[float, ...] = (0.55, 0.75, 0.90),
    prior_strength: float = 20.0,
) -> CalibratorParams:
    """Fit temperature scaling and marginal gain table strictly on VALIDATION windows."""
    y = np.asarray(val_y, dtype=np.int64)
    temps = []
    before = {}
    after = {}
    cal_list = []
    for d, p in zip(DIMS, val_probs):
        before[str(d)] = calibration_metrics(p, y)
        t = _fit_temperature_nll(p, y)
        temps.append(t)
        cp = _apply_temperature(p, t)
        cal_list.append(cp)
        after[str(d)] = calibration_metrics(cp, y)

    c8, c24, c48 = cal_list
    ok8 = (c8.argmax(1) == y).astype(np.float64)
    ok24 = (c24.argmax(1) == y).astype(np.float64)
    ok48 = (c48.argmax(1) == y).astype(np.float64)
    conf8 = c8.max(1)
    conf24 = c24.max(1)

    return CalibratorParams(
        temperatures=(temps[0], temps[1], temps[2]),
        conf_edges=conf_edges,
        gain_8_to_24=_shrunk_gain_by_bin(conf8, ok8, ok24, conf_edges, prior_strength),
        gain_8_to_48=_shrunk_gain_by_bin(conf8, ok8, ok48, conf_edges, prior_strength),
        gain_24_to_48=_shrunk_gain_by_bin(conf24, ok24, ok48, conf_edges, prior_strength),
        val_metrics_before=before,
        val_metrics_after=after,
        val_n=int(len(y)),
        model_id=model_id,
    )


@dataclass(frozen=True)
class PolicyConfig:
    lambda_bw: float = 0.015       # wire-byte cost normalized to 108 B
    lambda_lat: float = 0.015      # normalized delivery_ucb / budget_ms
    lambda_rtx: float = 0.008      # expected extra retransmission cost
    k_sigma: float = 1.5           # delivery upper-bound sigma multiplier
    k_sigma_uncertain: float = 2.5 # conservative multiplier when link estimate is uncertain
    max_retry_cap: int = MAX_RETRY_CAP
    hysteresis_margin: float = 0.008
    hysteresis_cooldown: int = 2
    fallback_loss_ucb: float = 0.72
    fallback_consec_losses: int = 4
    fallback_probe_interval: int = 4  # emit 1 minimal 8B probe after N skipped fallback windows
    enable_fallback: bool = True
    retry_overhead_slack_ms: float = 8.0


@dataclass(frozen=True)
class PolicyDecision:
    selected_bytes: int            # 0 when local fallback replaces TX, else 8/24/48
    use_fallback: bool
    max_retries: int               # strictly 0..MAX_RETRY_CAP
    retry_timeout_ms: float
    budget_ms: float
    est_delivery_ms: dict
    p_success_no_retry: dict
    p_success_with_retry: dict
    expected_utility: dict
    hysteresis_applied: bool
    conservative_mode: bool
    reason_code: str
    explanation: str

    def to_dict(self) -> dict:
        return asdict(self)


class ExpectedUtilityPolicy:
    """Deterministic, embedded-compatible adaptive quality-deadline-bandwidth policy."""

    def __init__(self, calibrator: CalibratorParams, config: PolicyConfig | None = None):
        self.calibrator = calibrator
        self.config = config or PolicyConfig()
        if self.config.max_retry_cap < 0 or self.config.max_retry_cap > MAX_RETRY_CAP:
            raise ValueError(f"max_retry_cap must be in 0..{MAX_RETRY_CAP}")
        self.prev_bytes: int = 8
        self.cooldown: int = 0
        self.fallback_streak: int = 0

    def reset(self) -> None:
        self.prev_bytes = 8
        self.cooldown = 0
        self.fallback_streak = 0

    def _allowed_retries(self, snap: LinkSnapshot, wire_bytes: int, budget_ms: float, k_sig: float) -> tuple[int, float]:
        """Return (max_retries, retry_timeout_ms) strictly fitting inside budget_ms."""
        est_one_way = snap.delivery_ucb_ms(wire_bytes, k_sigma=k_sig)
        est_rtt = max(snap.rtt_ms + k_sig * snap.rttvar_ms, est_one_way * 2.0)
        retry_to = max(12.0, est_rtt + self.config.retry_overhead_slack_ms)
        if self.config.max_retry_cap == 0:
            return 0, retry_to
        # First retry starts at retry_to and must deliver within budget_ms.
        max_r = 0
        for r in range(1, self.config.max_retry_cap + 1):
            total_needed = r * retry_to + est_one_way
            if total_needed <= budget_ms:
                max_r = r
        return max_r, retry_to

    def decide(
        self,
        *,
        conf8: float,
        conf24: float,
        conf48: float | None,
        snap: LinkSnapshot,
        budget_ms: float,
        use_hysteresis: bool = True,
    ) -> PolicyDecision:
        cfg = self.config
        budget = max(0.0, float(budget_ms))
        k_sig = cfg.k_sigma_uncertain if snap.is_uncertain else cfg.k_sigma
        conservative = bool(snap.is_uncertain)

        exp_acc = self.calibrator.expected_accuracies(conf8, conf24, conf48)
        est_del: dict[int, float] = {}
        p_ok_0: dict[int, float] = {}
        p_ok_r: dict[int, float] = {}
        opt_r: dict[int, int] = {}
        opt_to: dict[int, float] = {}
        utilities: dict[int, float] = {}

        p_loss = min(0.95, max(0.0, snap.loss_ucb if conservative else snap.loss_mean))
        fallback_val = max(0.0, exp_acc[8] - 0.02) if cfg.enable_fallback else 0.0

        feasible: list[int] = []
        for d in DIMS:
            wb = d + WIRE_OVERHEAD
            del_ms = snap.delivery_ucb_ms(wb, k_sigma=k_sig)
            est_del[d] = del_ms
            p0 = 1.0 - p_loss
            p_ok_0[d] = p0

            max_r, retry_to = self._allowed_retries(snap, wb, budget, k_sig)
            opt_to[d] = retry_to

            if del_ms > budget:
                p_ok_r[d] = 0.0
                opt_r[d] = 0
                utilities[d] = -1.0
                continue

            # Pick optimal retry count r in 0..max_r maximizing expected utility.
            best_r = 0
            best_u = -1e9
            best_pr = p0
            for r in range(0, max_r + 1):
                pr = 1.0 - (p_loss ** (r + 1))
                exp_attempts = sum(p_loss ** k for k in range(r + 1))
                exp_wire = wb * exp_attempts
                # Quality term + conservative fallback value when unrecovered.
                q_val = pr * exp_acc[d] + (1.0 - pr) * fallback_val
                bw_cost = cfg.lambda_bw * (exp_wire / 108.0)
                lat_cost = cfg.lambda_lat * (del_ms / max(1.0, budget))
                rtx_cost = cfg.lambda_rtx * (exp_attempts - 1.0)
                u = q_val - bw_cost - lat_cost - rtx_cost
                if u > best_u:
                    best_u = u
                    best_r = r
                    best_pr = pr

            opt_r[d] = best_r
            p_ok_r[d] = best_pr
            utilities[d] = best_u
            feasible.append(d)

        # Check fallback triggers under exhausted budget or severe link failure.
        if not feasible:
            self.cooldown = max(0, self.cooldown - 1)
            return PolicyDecision(
                selected_bytes=0 if cfg.enable_fallback else 8,
                use_fallback=cfg.enable_fallback,
                max_retries=0,
                retry_timeout_ms=opt_to[8],
                budget_ms=budget,
                est_delivery_ms=est_del,
                p_success_no_retry=p_ok_0,
                p_success_with_retry=p_ok_r,
                expected_utility=utilities,
                hysteresis_applied=False,
                conservative_mode=conservative,
                reason_code="fallback_no_budget",
                explanation=(
                    f"No representation fits {budget:.1f}ms budget "
                    f"(8B UCB={est_del[8]:.1f}ms, k={k_sig:.1f}); "
                    f"{'local fallback' if cfg.enable_fallback else 'best-effort 8B skipped'}."
                ),
            )

        if cfg.enable_fallback and snap.consecutive_losses >= cfg.fallback_consec_losses:
            if cfg.fallback_probe_interval > 0 and self.fallback_streak >= cfg.fallback_probe_interval:
                self.fallback_streak = 0
                return PolicyDecision(
                    selected_bytes=8,
                    use_fallback=False,
                    max_retries=0,
                    retry_timeout_ms=opt_to[8],
                    budget_ms=budget,
                    est_delivery_ms=est_del,
                    p_success_no_retry=p_ok_0,
                    p_success_with_retry=p_ok_r,
                    expected_utility=utilities,
                    hysteresis_applied=False,
                    conservative_mode=True,
                    reason_code="reconnect_probe",
                    explanation=(
                        f"Reconnect probe 8B after {cfg.fallback_probe_interval} fallback windows "
                        f"(consec_losses={snap.consecutive_losses}, del_ucb={est_del[8]:.1f}/{budget:.1f}ms)."
                    ),
                )
            self.fallback_streak += 1
            return PolicyDecision(
                selected_bytes=0,
                use_fallback=True,
                max_retries=0,
                retry_timeout_ms=opt_to[8],
                budget_ms=budget,
                est_delivery_ms=est_del,
                p_success_no_retry=p_ok_0,
                p_success_with_retry=p_ok_r,
                expected_utility=utilities,
                hysteresis_applied=False,
                conservative_mode=True,
                reason_code="fallback_consecutive_loss",
                explanation=(
                    f"{snap.consecutive_losses} consecutive losses (>= {cfg.fallback_consec_losses}); "
                    f"routing to local fallback."
                ),
            )

        if cfg.enable_fallback and snap.n_loss_obs >= 6 and snap.loss_ucb >= cfg.fallback_loss_ucb:
            if cfg.fallback_probe_interval > 0 and self.fallback_streak >= cfg.fallback_probe_interval:
                self.fallback_streak = 0
                return PolicyDecision(
                    selected_bytes=8,
                    use_fallback=False,
                    max_retries=0,
                    retry_timeout_ms=opt_to[8],
                    budget_ms=budget,
                    est_delivery_ms=est_del,
                    p_success_no_retry=p_ok_0,
                    p_success_with_retry=p_ok_r,
                    expected_utility=utilities,
                    hysteresis_applied=False,
                    conservative_mode=True,
                    reason_code="reconnect_probe",
                    explanation=(
                        f"Reconnect probe 8B after {cfg.fallback_probe_interval} fallback windows "
                        f"(loss_ucb={snap.loss_ucb:.2f}, del_ucb={est_del[8]:.1f}/{budget:.1f}ms)."
                    ),
                )
            self.fallback_streak += 1
            return PolicyDecision(
                selected_bytes=0,
                use_fallback=True,
                max_retries=0,
                retry_timeout_ms=opt_to[8],
                budget_ms=budget,
                est_delivery_ms=est_del,
                p_success_no_retry=p_ok_0,
                p_success_with_retry=p_ok_r,
                expected_utility=utilities,
                hysteresis_applied=False,
                conservative_mode=True,
                reason_code="fallback_high_loss",
                explanation=(
                    f"Loss UCB {snap.loss_ucb:.2f} >= {cfg.fallback_loss_ucb:.2f} "
                    f"(n={snap.n_loss_obs}); routing to local fallback."
                ),
            )
        self.fallback_streak = 0

        # Conservative cap under uncertainty: disallow jumping straight to 48 B when estimates are noisy.
        eligible = list(feasible)
        capped_by_uncertainty = False
        if conservative and 48 in eligible and len(eligible) > 1:
            eligible.remove(48)
            capped_by_uncertainty = True

        best_d = max(eligible, key=lambda d: (utilities[d], -d))
        hyst_applied = False
        reason = "ok_utility"
        if capped_by_uncertainty:
            reason = "conservative_uncertainty"
        elif len(feasible) < 3:
            reason = "budget_capped"

        if use_hysteresis and best_d != self.prev_bytes and self.prev_bytes in eligible:
            margin = utilities[best_d] - utilities[self.prev_bytes]
            if self.cooldown > 0 or margin < cfg.hysteresis_margin:
                best_d = self.prev_bytes
                hyst_applied = True
                reason = "hysteresis_hold"

        if best_d != self.prev_bytes:
            self.prev_bytes = best_d
            self.cooldown = cfg.hysteresis_cooldown
        elif self.cooldown > 0:
            self.cooldown -= 1

        chosen_r = opt_r[best_d]
        if reason == "ok_utility":
            if chosen_r > 0:
                reason = "retry_positive_ev"
            elif self.config.max_retry_cap > 0 and p_loss > 0.01:
                reason = "retry_budget_insufficient"

        expl = (
            f"Selected {best_d}B (U={utilities[best_d]:.4f}, E[acc]={exp_acc[best_d]:.3f}, "
            f"del_ucb={est_del[best_d]:.1f}/{budget:.1f}ms, loss={p_loss:.2f}, "
            f"retries={chosen_r}, to={opt_to[best_d]:.1f}ms"
            f"{', uncertain' if conservative else ''}"
            f"{', hyst' if hyst_applied else ''}) [{reason}]"
        )
        return PolicyDecision(
            selected_bytes=best_d,
            use_fallback=False,
            max_retries=chosen_r,
            retry_timeout_ms=opt_to[best_d],
            budget_ms=budget,
            est_delivery_ms=est_del,
            p_success_no_retry=p_ok_0,
            p_success_with_retry=p_ok_r,
            expected_utility=utilities,
            hysteresis_applied=hyst_applied,
            conservative_mode=conservative,
            reason_code=reason,
            explanation=expl,
        )


def export_policy_header(cal: CalibratorParams, cfg: PolicyConfig, out_path: str | Path) -> None:
    """Emit deterministic C++ constants for firmware/policy_v082.h compatibility."""
    lines = [
        "#pragma once",
        "// Auto-generated calibration constants for AERION v0.8.2",
        f"// model_id: {cal.model_id}  val_n: {cal.val_n}",
        "#include <stdint.h>",
        "",
        "namespace aerion {",
        "namespace policy_v082_cfg {",
        f"static const float kTemp8 = {cal.temperatures[0]:.8f}f;",
        f"static const float kTemp24 = {cal.temperatures[1]:.8f}f;",
        f"static const float kTemp48 = {cal.temperatures[2]:.8f}f;",
        f"static const float kEdge0 = {cal.conf_edges[0]:.6f}f;",
        f"static const float kEdge1 = {cal.conf_edges[1]:.6f}f;",
        f"static const float kEdge2 = {cal.conf_edges[2]:.6f}f;",
        "static const float kGain8To24[4] = {" + ", ".join(f"{v:.8f}f" for v in cal.gain_8_to_24) + "};",
        "static const float kGain8To48[4] = {" + ", ".join(f"{v:.8f}f" for v in cal.gain_8_to_48) + "};",
        "static const float kGain24To48[4] = {" + ", ".join(f"{v:.8f}f" for v in cal.gain_24_to_48) + "};",
        f"static const float kLambdaBw = {cfg.lambda_bw:.6f}f;",
        f"static const float kLambdaLat = {cfg.lambda_lat:.6f}f;",
        f"static const float kLambdaRtx = {cfg.lambda_rtx:.6f}f;",
        f"static const float kSigma = {cfg.k_sigma:.6f}f;",
        f"static const float kSigmaUncertain = {cfg.k_sigma_uncertain:.6f}f;",
        f"static const float kHysteresisMargin = {cfg.hysteresis_margin:.6f}f;",
        f"static const int kHysteresisCooldown = {cfg.hysteresis_cooldown};",
        f"static const int kMaxRetryCap = {cfg.max_retry_cap};",
        f"static const float kFallbackLossUcb = {cfg.fallback_loss_ucb:.6f}f;",
        f"static const int kFallbackConsecLosses = {cfg.fallback_consec_losses};",
        f"static const int kFallbackProbeInterval = {cfg.fallback_probe_interval};",
        f"static const float kRetryOverheadSlackMs = {cfg.retry_overhead_slack_ms:.6f}f;",
        "} // namespace policy_v082_cfg",
        "} // namespace aerion",
        "",
    ]
    Path(out_path).write_text("\n".join(lines), encoding="utf-8")


def save_calibration_json(cal: CalibratorParams, cfg: PolicyConfig, out_path: str | Path) -> None:
    payload = {"schema_version": 1, "aerion_version": "0.8.2", "calibration": cal.to_dict(), "config": asdict(cfg)}
    Path(out_path).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
