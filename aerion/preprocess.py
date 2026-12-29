"""Versioned sensor preprocessing pipelines with optional SO(3) rotation invariance.

Preserves the v0.6 baseline feature extractor (aerion.data.features) unchanged.
All inertial windows use shape (N, 6, 128) at 50 Hz:
  channels 0:3 -> total acceleration (x, y, z) in units of g (m/s^2 / 9.80665)
  channels 3:6 -> body gyroscope (x, y, z) in units of rad/s
"""
from dataclasses import dataclass, asdict
import hashlib
import json
import numpy as np
from .data import features as baseline_features

SCHEMA_VERSION = 1
G_TO_MPS2 = 9.80665
SAMPLE_RATE_HZ = 50.0
WINDOW_SAMPLES = 128
EPS = 1e-6

# Feature band edges matching aerion.data.features for direct comparability.
FFT_BANDS = ((1, 3), (3, 6), (6, 12), (12, 24), (24, 48), (48, 65))

PREPROCESS_VERSIONS = ("baseline_v0.6", "orient_robust_v1", "hybrid_v1")

# Channel order for the 7 rotation-invariant virtual channels in orient_robust_v1.
INVARIANT_CHANNELS = (
    "acc_mag",       # ||a(t)||_2 (g)
    "gyro_mag",      # ||g(t)||_2 (rad/s)
    "acc_vert",      # a(t) . g_hat (g)
    "acc_horiz",     # ||a(t) - (a(t).g_hat) g_hat||_2 (g)
    "acc_dyn_mag",   # ||a(t) - mean_t(a(t))||_2 (g)
    "gyro_vert",     # g(t) . g_hat (rad/s)
    "gyro_horiz",    # ||g(t) - (g(t).g_hat) g_hat||_2 (rad/s)
)

BASELINE_N_FEATURES = 258
# 7 channels * (16 bin means + 16 bin stds + 5 stats + 6 FFT bands) + 30 scalar stats = 331.
ORIENT_ROBUST_CHANNEL_FEATURES = len(INVARIANT_CHANNELS) * 43
ORIENT_ROBUST_SCALAR_FEATURES = 30
ORIENT_ROBUST_N_FEATURES = ORIENT_ROBUST_CHANNEL_FEATURES + ORIENT_ROBUST_SCALAR_FEATURES
HYBRID_N_FEATURES = BASELINE_N_FEATURES + ORIENT_ROBUST_N_FEATURES


@dataclass(frozen=True)
class PreprocessConfig:
    """Explicit, serializable preprocessing configuration and version."""
    version: str = "baseline_v0.6"
    sample_rate_hz: float = SAMPLE_RATE_HZ
    window_samples: int = WINDOW_SAMPLES
    acc_units: str = "g"
    gyro_units: str = "rad/s"
    gravity_eps: float = EPS
    schema_version: int = SCHEMA_VERSION

    def __post_init__(self):
        if self.version not in PREPROCESS_VERSIONS:
            raise ValueError(f"unknown preprocess version: {self.version!r}; expected one of {PREPROCESS_VERSIONS}")
        if self.sample_rate_hz <= 0 or not np.isfinite(self.sample_rate_hz):
            raise ValueError("sample_rate_hz must be positive and finite")
        if self.window_samples != WINDOW_SAMPLES:
            raise ValueError(f"expected window_samples={WINDOW_SAMPLES}, got {self.window_samples}")
        if self.acc_units != "g" or self.gyro_units != "rad/s":
            raise ValueError("expected acc_units='g' and gyro_units='rad/s'")
        if self.gravity_eps <= 0 or not np.isfinite(self.gravity_eps):
            raise ValueError("gravity_eps must be positive and finite")

    @property
    def n_features(self) -> int:
        if self.version == "baseline_v0.6":
            return BASELINE_N_FEATURES
        if self.version == "orient_robust_v1":
            return ORIENT_ROBUST_N_FEATURES
        return HYBRID_N_FEATURES

    @property
    def invariant_slice(self):
        """Slice (start, stop) of strictly SO(3) rotation-invariant features, or None."""
        if self.version == "baseline_v0.6":
            return None
        if self.version == "orient_robust_v1":
            return (0, ORIENT_ROBUST_N_FEATURES)
        return (BASELINE_N_FEATURES, HYBRID_N_FEATURES)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["n_features"] = self.n_features
        d["invariant_slice"] = list(self.invariant_slice) if self.invariant_slice else None
        return d

    def fingerprint(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    @classmethod
    def from_dict(cls, data: dict) -> "PreprocessConfig":
        if not data:
            return cls(version="baseline_v0.6")
        return cls(
            version=data["version"],
            sample_rate_hz=float(data.get("sample_rate_hz", SAMPLE_RATE_HZ)),
            window_samples=int(data.get("window_samples", WINDOW_SAMPLES)),
            acc_units=data.get("acc_units", "g"),
            gyro_units=data.get("gyro_units", "rad/s"),
            gravity_eps=float(data.get("gravity_eps", EPS)),
            schema_version=int(data.get("schema_version", SCHEMA_VERSION)),
        )


def _validate_windows(x):
    arr = np.asarray(x, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[1:] != (6, WINDOW_SAMPLES):
        raise ValueError(f"expected N x 6 x {WINDOW_SAMPLES}, got {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError("non-finite values in input sensor windows")
    return arr


def _channel_feature_block(channels: np.ndarray) -> np.ndarray:
    """Compute baseline-style temporal bins + global stats + FFT log-power bands.

    Input shape: (N, C, 128), float64 or float32. Returns (N, C * 43) float64.
    """
    n, c, _ = channels.shape
    bins = channels.reshape(n, c, 16, 8)
    centered = channels - channels.mean(axis=-1, keepdims=True)
    mag = np.abs(np.fft.rfft(centered, axis=-1)) ** 2 / (WINDOW_SAMPLES ** 2)
    bands = np.stack([np.log1p(mag[..., a:b].sum(-1)) for a, b in FFT_BANDS], axis=-1)
    stats = np.stack([
        channels.mean(-1),
        channels.std(-1),
        channels.min(-1),
        channels.max(-1),
        np.sqrt(np.mean(np.diff(channels, axis=-1) ** 2, axis=-1)),
    ], axis=-1)
    return np.concatenate([bins.mean(-1), bins.std(-1), stats, bands], axis=-1).reshape(n, -1)


def _safe_corr(a: np.ndarray, b: np.ndarray, eps: float = EPS) -> np.ndarray:
    """Row-wise Pearson correlation returning 0 when either signal is near constant."""
    ac = a - a.mean(axis=-1, keepdims=True)
    bc = b - b.mean(axis=-1, keepdims=True)
    denom = np.sqrt((ac * ac).sum(axis=-1) * (bc * bc).sum(axis=-1))
    out = np.zeros(len(a), dtype=np.float64)
    valid = denom > eps
    out[valid] = np.clip((ac[valid] * bc[valid]).sum(axis=-1) / denom[valid], -1.0, 1.0)
    return out


def _safe_ratio(num: np.ndarray, den: np.ndarray, eps: float = EPS, cap: float = 2.0) -> np.ndarray:
    out = np.zeros_like(num, dtype=np.float64)
    valid = den > eps
    out[valid] = np.clip(num[valid] / den[valid], 0.0, cap)
    return out


def orient_robust_features(x, gravity_eps: float = EPS) -> np.ndarray:
    """Extract 331 strictly SO(3) rotation-invariant features from (N, 6, 128) windows.

    Computes all geometric intermediates in float64 to preserve precision when
    projecting onto the estimated gravity axis before casting output to float32.
    """
    arr = _validate_windows(x).astype(np.float64)
    n = len(arr)
    acc = arr[:, 0:3, :]   # (N, 3, 128) in g
    gyro = arr[:, 3:6, :]  # (N, 3, 128) in rad/s

    # Window-level gravity vector estimate (transforms equivariantly under SO(3)).
    grav_vec = acc.mean(axis=-1)  # (N, 3)
    grav_norm = np.linalg.norm(grav_vec, axis=-1)  # (N,)
    g_hat = np.zeros_like(grav_vec)
    valid_g = grav_norm >= gravity_eps
    g_hat[valid_g] = grav_vec[valid_g] / grav_norm[valid_g, None]

    # Dynamic acceleration (gravity-mean removed, equivariant under SO(3)).
    acc_dyn = acc - grav_vec[:, :, None]

    # 7 strictly SO(3) rotation-invariant 128-sample channels.
    acc_mag = np.linalg.norm(acc, axis=1)
    gyro_mag = np.linalg.norm(gyro, axis=1)

    acc_vert = np.einsum("nct,nc->nt", acc, g_hat)
    acc_horiz_vec = acc - acc_vert[:, None, :] * g_hat[:, :, None]
    acc_horiz = np.linalg.norm(acc_horiz_vec, axis=1)

    acc_dyn_mag = np.linalg.norm(acc_dyn, axis=1)

    gyro_vert = np.einsum("nct,nc->nt", gyro, g_hat)
    gyro_horiz_vec = gyro - gyro_vert[:, None, :] * g_hat[:, :, None]
    gyro_horiz = np.linalg.norm(gyro_horiz_vec, axis=1)

    inv_channels = np.stack([
        acc_mag,
        gyro_mag,
        acc_vert,
        acc_horiz,
        acc_dyn_mag,
        gyro_vert,
        gyro_horiz,
    ], axis=1)  # (N, 7, 128)

    ch_feats = _channel_feature_block(inv_channels)  # (N, 301)

    # Rotation-invariant vector derivative & cross-sensor scalar statistics (30 features).
    acc_jerk_mag = np.linalg.norm(np.diff(acc, axis=-1), axis=1)    # (N, 127)
    gyro_alpha_mag = np.linalg.norm(np.diff(gyro, axis=-1), axis=1) # (N, 127)
    acc_dyn_dot_gyro = np.einsum("nct,nct->nt", acc_dyn, gyro)      # (N, 128)

    acc_q = np.quantile(acc_mag, [0.10, 0.25, 0.50, 0.75, 0.90], axis=-1).T   # (N, 5)
    acc_iqr = (acc_q[:, 3] - acc_q[:, 1])[:, None]                            # (N, 1)
    gyro_q = np.quantile(gyro_mag, [0.10, 0.25, 0.50, 0.75, 0.90], axis=-1).T # (N, 5)
    gyro_iqr = (gyro_q[:, 3] - gyro_q[:, 1])[:, None]                         # (N, 1)

    acc_vert_std_ratio = _safe_ratio(acc_vert.std(axis=-1), acc_dyn_mag.std(axis=-1), eps=gravity_eps, cap=2.0)
    gyro_vert_energy_ratio = _safe_ratio(np.mean(gyro_vert ** 2, axis=-1), np.mean(gyro_mag ** 2, axis=-1), eps=gravity_eps, cap=1.0)
    acc_horiz_energy_ratio = _safe_ratio(np.mean(acc_horiz ** 2, axis=-1), np.mean(acc_dyn_mag ** 2, axis=-1), eps=gravity_eps, cap=1.0)

    scalar_feats = np.concatenate([
        grav_norm[:, None],                                           # 1
        np.stack([
            acc_jerk_mag.mean(-1),
            acc_jerk_mag.std(-1),
            acc_jerk_mag.max(-1),
            np.quantile(acc_jerk_mag, 0.90, axis=-1),
        ], axis=-1),                                                  # 4
        np.stack([
            gyro_alpha_mag.mean(-1),
            gyro_alpha_mag.std(-1),
            gyro_alpha_mag.max(-1),
            np.quantile(gyro_alpha_mag, 0.90, axis=-1),
        ], axis=-1),                                                  # 4
        np.stack([
            acc_dyn_dot_gyro.mean(-1),
            acc_dyn_dot_gyro.std(-1),
            acc_dyn_dot_gyro.min(-1),
            acc_dyn_dot_gyro.max(-1),
        ], axis=-1),                                                  # 4
        _safe_corr(acc_vert, acc_horiz, eps=gravity_eps)[:, None],    # 1
        _safe_corr(acc_dyn_mag, gyro_mag, eps=gravity_eps)[:, None],  # 1
        acc_q, acc_iqr,                                               # 6
        gyro_q, gyro_iqr,                                             # 6
        acc_vert_std_ratio[:, None],                                  # 1
        gyro_vert_energy_ratio[:, None],                              # 1
        acc_horiz_energy_ratio[:, None],                              # 1
    ], axis=-1)

    if scalar_feats.shape != (n, ORIENT_ROBUST_SCALAR_FEATURES):
        raise RuntimeError(f"unexpected scalar feature shape: {scalar_feats.shape}")

    out = np.concatenate([ch_feats, scalar_feats], axis=-1).astype(np.float32)
    if not np.isfinite(out).all():
        raise ValueError("non-finite values produced by orient_robust_features")
    return out


def extract_features(x, config: PreprocessConfig | None = None) -> np.ndarray:
    """Extract features using the specified PreprocessConfig (defaults to v0.6 baseline)."""
    cfg = config or PreprocessConfig()
    arr = _validate_windows(x)
    if cfg.version == "baseline_v0.6":
        out = baseline_features(arr)
    elif cfg.version == "orient_robust_v1":
        out = orient_robust_features(arr, gravity_eps=cfg.gravity_eps)
    elif cfg.version == "hybrid_v1":
        base = baseline_features(arr)
        rob = orient_robust_features(arr, gravity_eps=cfg.gravity_eps)
        out = np.concatenate([base, rob], axis=-1).astype(np.float32)
    else:
        raise ValueError(f"unsupported preprocess version: {cfg.version!r}")
    if out.shape != (len(arr), cfg.n_features):
        raise RuntimeError(f"feature count mismatch: got {out.shape}, expected {(len(arr), cfg.n_features)}")
    if not np.isfinite(out).all():
        raise ValueError("non-finite feature values")
    return out


def fit_normalizer(train_features: np.ndarray, split_name: str = "train", min_std: float = 1e-4):
    """Fit mean/std strictly on training features to prevent normalization leakage."""
    if split_name != "train":
        raise ValueError(f"normalizer must be fit on 'train' split only, got {split_name!r}")
    arr = np.asarray(train_features, dtype=np.float32)
    if arr.ndim != 2 or len(arr) < 1:
        raise ValueError("expected non-empty 2D training feature matrix")
    if not np.isfinite(arr).all():
        raise ValueError("non-finite values in training features")
    mean = arr.mean(axis=0).astype(np.float32)
    std = np.maximum(arr.std(axis=0), min_std).astype(np.float32)
    if not (np.isfinite(mean).all() and np.isfinite(std).all()):
        raise ValueError("non-finite normalization parameters")
    return mean, std


def apply_normalizer(features: np.ndarray, mean: np.ndarray, std: np.ndarray, clip: float = 10.0) -> np.ndarray:
    """Apply pre-fit training mean/std with symmetric clipping matching v0.6."""
    arr = np.asarray(features, dtype=np.float32)
    out = np.clip((arr - mean) / std, -clip, clip).astype(np.float32)
    if not np.isfinite(out).all():
        raise ValueError("non-finite normalized features")
    return out


def normalizer_digest(mean: np.ndarray, std: np.ndarray) -> str:
    h = hashlib.sha256()
    h.update(np.asarray(mean, dtype=np.float32).tobytes())
    h.update(np.asarray(std, dtype=np.float32).tobytes())
    return h.hexdigest()
