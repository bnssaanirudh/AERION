"""Deterministic sensor augmentations applied exclusively to training data.

Supports:
  - Uniform random SO(3) 3D rotations (Shoemake quaternion sampling), applied
    jointly to accelerometer and gyroscope triads to preserve physical alignment.
  - Additive Gaussian sensor noise (separate acc [g] and gyro [rad/s] scales).
  - Optional multiplicative gain jitter and constant gyro bias offset.
  - Sampling-rate perturbation via linear time-warping back to 128 samples.
"""
from dataclasses import dataclass, asdict
import numpy as np

WINDOW_SAMPLES = 128


@dataclass(frozen=True)
class AugmentConfig:
    enabled: bool = False
    rotation_prob: float = 0.0
    acc_noise_std: float = 0.0
    gyro_noise_std: float = 0.0
    rate_jitter: float = 0.0
    scale_jitter: float = 0.0
    gyro_bias_std: float = 0.0

    def __post_init__(self):
        if not 0.0 <= self.rotation_prob <= 1.0:
            raise ValueError("rotation_prob must be in [0, 1]")
        for name in ("acc_noise_std", "gyro_noise_std", "scale_jitter", "gyro_bias_std"):
            val = getattr(self, name)
            if val < 0.0 or not np.isfinite(val):
                raise ValueError(f"{name} must be finite and >= 0")
        if not 0.0 <= self.rate_jitter < 0.5:
            raise ValueError("rate_jitter must be in [0, 0.5)")

    def to_dict(self) -> dict:
        return asdict(self)


def random_so3_matrices(count: int, rng: np.random.Generator) -> np.ndarray:
    """Sample `count` uniform random proper 3D rotation matrices R in SO(3).

    Uses Shoemake's uniform unit-quaternion parameterization so det(R) = +1
    and R^T R = I exactly (up to floating-point precision).
    """
    if count < 0:
        raise ValueError("count must be >= 0")
    if count == 0:
        return np.zeros((0, 3, 3), dtype=np.float64)
    u1 = rng.random(count)
    u2 = rng.random(count) * (2.0 * np.pi)
    u3 = rng.random(count) * (2.0 * np.pi)

    s1 = np.sqrt(1.0 - u1)
    s2 = np.sqrt(u1)
    x = s1 * np.sin(u2)
    y = s1 * np.cos(u2)
    z = s2 * np.sin(u3)
    w = s2 * np.cos(u3)

    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z

    r = np.empty((count, 3, 3), dtype=np.float64)
    r[:, 0, 0] = 1.0 - 2.0 * (yy + zz)
    r[:, 0, 1] = 2.0 * (xy - wz)
    r[:, 0, 2] = 2.0 * (xz + wy)
    r[:, 1, 0] = 2.0 * (xy + wz)
    r[:, 1, 1] = 1.0 - 2.0 * (xx + zz)
    r[:, 1, 2] = 2.0 * (yz - wx)
    r[:, 2, 0] = 2.0 * (xz - wy)
    r[:, 2, 1] = 2.0 * (yz + wx)
    r[:, 2, 2] = 1.0 - 2.0 * (xx + yy)
    return r


def rotate_windows(x: np.ndarray, rotations: np.ndarray) -> np.ndarray:
    """Apply per-window 3x3 rotation matrices jointly to acc (0:3) and gyro (3:6)."""
    arr = np.asarray(x, dtype=np.float64)
    rot = np.asarray(rotations, dtype=np.float64)
    if arr.ndim != 3 or arr.shape[1] != 6:
        raise ValueError(f"expected (N, 6, T), got {arr.shape}")
    if rot.shape != (len(arr), 3, 3):
        raise ValueError(f"expected ({len(arr)}, 3, 3) rotations, got {rot.shape}")
    out = np.empty_like(arr)
    out[:, 0:3, :] = np.einsum("nij,njt->nit", rot, arr[:, 0:3, :])
    out[:, 3:6, :] = np.einsum("nij,njt->nit", rot, arr[:, 3:6, :])
    return out.astype(np.float32)


def resample_rate_jitter(x: np.ndarray, rate_factors: np.ndarray) -> np.ndarray:
    """Perturb effective sampling rate per window via centered linear interpolation.

    factor > 1.0 simulates a faster effective sequence (compressed in time, clamped
    to window edges); factor < 1.0 simulates a slower sequence (stretched, zoomed).
    """
    arr = np.asarray(x, dtype=np.float64)
    n, c, t = arr.shape
    factors = np.asarray(rate_factors, dtype=np.float64)
    if factors.shape != (n,):
        raise ValueError(f"expected ({n},) rate_factors, got {factors.shape}")
    base_idx = np.arange(t, dtype=np.float64)
    center = (t - 1) * 0.5
    out = np.empty_like(arr)
    for i in range(n):
        f = factors[i]
        if f == 1.0:
            out[i] = arr[i]
            continue
        query = np.clip(center + (base_idx - center) * f, 0.0, t - 1.0)
        for ch in range(c):
            out[i, ch] = np.interp(query, base_idx, arr[i, ch])
    return out.astype(np.float32)


def augment_windows(
    x: np.ndarray,
    config: AugmentConfig,
    seed: int = 2026,
    split_name: str = "train",
) -> np.ndarray:
    """Deterministically augment sensor windows; strictly restricted to training split."""
    if split_name != "train":
        raise ValueError(f"augmentation is permitted on 'train' split only, got {split_name!r}")
    arr = np.asarray(x, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[1:] != (6, WINDOW_SAMPLES):
        raise ValueError(f"expected N x 6 x {WINDOW_SAMPLES}, got {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError("non-finite values in input windows")
    if not config.enabled:
        return arr.copy()

    rng = np.random.default_rng(seed)
    out = arr.astype(np.float64, copy=True)
    n = len(out)

    # 1. Sampling-rate perturbation (done before noise so noise stays white at target rate).
    if config.rate_jitter > 0.0:
        factors = rng.uniform(1.0 - config.rate_jitter, 1.0 + config.rate_jitter, size=n)
        out = resample_rate_jitter(out, factors).astype(np.float64)

    # 2. Joint SO(3) 3D rotation of accelerometer and gyroscope triads.
    if config.rotation_prob > 0.0:
        apply_mask = rng.random(n) < config.rotation_prob
        idx = np.flatnonzero(apply_mask)
        if len(idx):
            rot = random_so3_matrices(len(idx), rng)
            out[idx] = rotate_windows(out[idx], rot).astype(np.float64)

    # 3. Multiplicative per-sensor gain jitter (cross-device calibration mismatch).
    if config.scale_jitter > 0.0:
        acc_gain = rng.uniform(1.0 - config.scale_jitter, 1.0 + config.scale_jitter, size=(n, 1, 1))
        gyro_gain = rng.uniform(1.0 - config.scale_jitter, 1.0 + config.scale_jitter, size=(n, 1, 1))
        out[:, 0:3, :] *= acc_gain
        out[:, 3:6, :] *= gyro_gain

    # 4. Constant per-window gyroscope bias offset (drift across sensors).
    if config.gyro_bias_std > 0.0:
        bias = rng.normal(0.0, config.gyro_bias_std, size=(n, 3, 1))
        out[:, 3:6, :] += bias

    # 5. Additive Gaussian sensor noise.
    if config.acc_noise_std > 0.0:
        out[:, 0:3, :] += rng.normal(0.0, config.acc_noise_std, size=(n, 3, WINDOW_SAMPLES))
    if config.gyro_noise_std > 0.0:
        out[:, 3:6, :] += rng.normal(0.0, config.gyro_noise_std, size=(n, 3, WINDOW_SAMPLES))

    res = out.astype(np.float32)
    if not np.isfinite(res).all():
        raise ValueError("non-finite values produced during augmentation")
    return res
