"""Explicit model registry and compatibility validation for AERION v0.6 / v0.7.1.

Keeps v0.6_baseline (evidence/encoder.npz, baseline_v0.6, 258 features) as the
default deployed model while enabling explicit opt-in selection of v0.7.1
experimental checkpoints across the Python sender, gateway, simulator, and
inference pipeline.
"""
from dataclasses import dataclass, asdict
import hashlib
from pathlib import Path
import numpy as np
from .model import DIMS, Encoder
from .preprocess import (
    BASELINE_N_FEATURES,
    HYBRID_N_FEATURES,
    ORIENT_ROBUST_N_FEATURES,
    PreprocessConfig,
    apply_normalizer,
    extract_features,
)

DEFAULT_MODEL_ID = "v0.6_baseline"


class ModelCompatibilityError(ValueError):
    """Raised when a model checkpoint, feature matrix, or preprocess config mismatch."""


@dataclass(frozen=True)
class ModelSpec:
    model_id: str
    version: str
    checkpoint_path: str
    expected_sha256: str
    preprocess_version: str
    n_features: int
    latent_dims: tuple
    trains_on_hhar: bool
    protocol: str
    status: str
    embedded_parity: bool
    notes: str = ""

    def to_dict(self) -> dict:
        d = asdict(self)
        d["latent_dims"] = list(self.latent_dims)
        d["is_default"] = self.model_id == DEFAULT_MODEL_ID
        return d


MODEL_REGISTRY: dict[str, ModelSpec] = {
    "v0.6_baseline": ModelSpec(
        model_id="v0.6_baseline",
        version="0.6",
        checkpoint_path="evidence/encoder.npz",
        expected_sha256="27d5f48f556a0fe7689a9e00562d28e81312f5ee7d932016b2e0e41048017db8",
        preprocess_version="baseline_v0.6",
        n_features=BASELINE_N_FEATURES,
        latent_dims=DIMS,
        trains_on_hhar=False,
        protocol="v0.6_baseline",
        status="default",
        embedded_parity=True,
        notes="Default deployed model; C++ parity and ESP32 build covered by firmware/.",
    ),
    "orient_robust_uci_clean": ModelSpec(
        model_id="orient_robust_uci_clean",
        version="0.7.1",
        checkpoint_path="evidence/v0.7/orient_robust_uci_clean/encoder.npz",
        expected_sha256="af92e6a537f3a3898449a521fecc3d31a8594ed0a7d713517d58b3e91d538cb9",
        preprocess_version="orient_robust_v1",
        n_features=ORIENT_ROBUST_N_FEATURES,
        latent_dims=DIMS,
        trains_on_hhar=False,
        protocol="subject_disjoint",
        status="candidate_passes_targets",
        embedded_parity=False,
        notes="Passes +5 pp HHAR / <=2 pp UCI HAR target on 8/24/48 B; retained experimental pending C++ port.",
    ),
    "hybrid_uci_clean": ModelSpec(
        model_id="hybrid_uci_clean",
        version="0.7.1",
        checkpoint_path="evidence/v0.7/hybrid_uci_clean/encoder.npz",
        expected_sha256="26075708c36486a0261a7b93946609958a24ddeb6ec0b59f7464ec7eb8011108",
        preprocess_version="hybrid_v1",
        n_features=HYBRID_N_FEATURES,
        latent_dims=DIMS,
        trains_on_hhar=False,
        protocol="subject_disjoint",
        status="experimental",
        embedded_parity=False,
        notes="Passes targets on 24/48 B; misses 8 B HHAR gain target (+2.09 pp).",
    ),
    "orient_robust_uci_aug": ModelSpec(
        model_id="orient_robust_uci_aug",
        version="0.7.1",
        checkpoint_path="evidence/v0.7/orient_robust_uci_only/encoder.npz",
        expected_sha256="ba8252ffa44f2b23829911ec2f56f9a2bd6cf17ab357cd628ad902fa40b0a261",
        preprocess_version="orient_robust_v1",
        n_features=ORIENT_ROBUST_N_FEATURES,
        latent_dims=DIMS,
        trains_on_hhar=False,
        protocol="subject_disjoint",
        status="experimental",
        embedded_parity=False,
        notes="Strong HHAR transfer (+26.4 to +31.4 pp) but UCI HAR regresses under aggressive noise.",
    ),
    "hybrid_uci_aug": ModelSpec(
        model_id="hybrid_uci_aug",
        version="0.7.1",
        checkpoint_path="evidence/v0.7/hybrid_uci_only/encoder.npz",
        expected_sha256="41ebba9da42bcb40f71d1dcd7df3799eddece07d25be23bd05516acb2dc85fd8",
        preprocess_version="hybrid_v1",
        n_features=HYBRID_N_FEATURES,
        latent_dims=DIMS,
        trains_on_hhar=False,
        protocol="subject_disjoint",
        status="experimental",
        embedded_parity=False,
        notes="Highest frozen HHAR macro-F1 (0.5938 at 48 B) but UCI HAR regresses under aggressive noise.",
    ),
    "orient_robust_combined": ModelSpec(
        model_id="orient_robust_combined",
        version="0.7.1",
        checkpoint_path="evidence/v0.7/orient_robust_combined/encoder.npz",
        expected_sha256="ff26009a0d4d7f6ed8ac85c2808a1b50ebf1d1d95fa615321bfbaa357ce26266",
        preprocess_version="orient_robust_v1",
        n_features=ORIENT_ROBUST_N_FEATURES,
        latent_dims=DIMS,
        trains_on_hhar=True,
        protocol="combined_subject_disjoint",
        status="experimental",
        embedded_parity=False,
        notes="Trained on UCI HAR + HHAR; manifest-bound evaluation only.",
    ),
    "hybrid_combined": ModelSpec(
        model_id="hybrid_combined",
        version="0.7.1",
        checkpoint_path="evidence/v0.7/hybrid_combined/encoder.npz",
        expected_sha256="67ac636ea8fcb1616050e96a940032a49caf94bea796209d70001a2cf6bc5337",
        preprocess_version="hybrid_v1",
        n_features=HYBRID_N_FEATURES,
        latent_dims=DIMS,
        trains_on_hhar=True,
        protocol="combined_subject_disjoint",
        status="experimental",
        embedded_parity=False,
        notes="Trained on UCI HAR + HHAR; manifest-bound evaluation only.",
    ),
    "orient_robust_hhar_device_holdout": ModelSpec(
        model_id="orient_robust_hhar_device_holdout",
        version="0.7.1",
        checkpoint_path="evidence/v0.7/orient_robust_hhar_device_holdout/encoder.npz",
        expected_sha256="c34c243cf4c97dce1ad03eee7d778a3c8b184f2e4e5145d8708252e4d8ba5096",
        preprocess_version="orient_robust_v1",
        n_features=ORIENT_ROBUST_N_FEATURES,
        latent_dims=DIMS,
        trains_on_hhar=True,
        protocol="device_holdout",
        status="experimental",
        embedded_parity=False,
        notes="Double-disjoint HHAR device holdout (nexus4_1, lgwatch_1); manifest-bound evaluation only.",
    ),
}


@dataclass
class LoadedModel:
    """Loaded encoder checkpoint paired with its validated preprocessing configuration."""
    spec: ModelSpec
    model: Encoder
    mean: np.ndarray
    std: np.ndarray
    preprocess_config: PreprocessConfig
    metadata: dict
    resolved_path: Path

    def encode_features(self, features: np.ndarray, preprocess_config=None) -> np.ndarray:
        """Validate feature/preprocess compatibility, normalize, and encode to (N, 48) int8."""
        validate_feature_compatibility(self, features, preprocess_config=preprocess_config)
        norm = apply_normalizer(features, self.mean, self.std)
        return self.model.encode(norm)

    def encode_windows(self, windows: np.ndarray, preprocess_config=None) -> np.ndarray:
        """Extract features with the validated preprocessing config and encode to (N, 48) int8."""
        cfg = resolve_preprocess_config(self, preprocess_config)
        feats = extract_features(windows, cfg)
        return self.encode_features(feats, preprocess_config=cfg)

    def infer_windows(self, windows: np.ndarray, prefix: int = 8, preprocess_config=None) -> list[dict]:
        """End-to-end window -> features -> int8 latent prefix -> class prediction."""
        if prefix not in DIMS:
            raise ModelCompatibilityError(f"unsupported prefix size {prefix}; expected one of {DIMS}")
        q = self.encode_windows(windows, preprocess_config=preprocess_config)
        probs = self.model.predict_latent(q[:, :prefix])
        return [
            {
                "model_id": self.spec.model_id,
                "preprocess_version": self.preprocess_config.version,
                "prefix_bytes": int(prefix),
                "class_id": int(p.argmax()),
                "confidence": float(p.max()),
                "probabilities": [float(v) for v in p],
            }
            for p in probs
        ]

    def infer_features(self, features: np.ndarray, prefix: int = 8, preprocess_config=None) -> list[dict]:
        """Validate feature compatibility and classify using the requested prefix."""
        if prefix not in DIMS:
            raise ModelCompatibilityError(f"unsupported prefix size {prefix}; expected one of {DIMS}")
        q = self.encode_features(features, preprocess_config=preprocess_config)
        probs = self.model.predict_latent(q[:, :prefix])
        return [
            {
                "model_id": self.spec.model_id,
                "preprocess_version": self.preprocess_config.version,
                "prefix_bytes": int(prefix),
                "class_id": int(p.argmax()),
                "confidence": float(p.max()),
                "probabilities": [float(v) for v in p],
            }
            for p in probs
        ]


def list_models() -> list[ModelSpec]:
    return list(MODEL_REGISTRY.values())


def get_model_spec(model_id: str) -> ModelSpec:
    if model_id not in MODEL_REGISTRY:
        raise ModelCompatibilityError(
            f"unknown model_id {model_id!r}; registered models: {sorted(MODEL_REGISTRY)}"
        )
    return MODEL_REGISTRY[model_id]


def _coerce_preprocess(cfg) -> PreprocessConfig:
    if isinstance(cfg, PreprocessConfig):
        return cfg
    if isinstance(cfg, str):
        try:
            return PreprocessConfig(version=cfg)
        except ValueError as exc:
            raise ModelCompatibilityError(str(exc)) from exc
    if isinstance(cfg, dict):
        try:
            return PreprocessConfig.from_dict(cfg)
        except (KeyError, TypeError, ValueError) as exc:
            raise ModelCompatibilityError(str(exc)) from exc
    raise ModelCompatibilityError(f"invalid preprocess configuration type: {type(cfg).__name__}")


def resolve_preprocess_config(loaded: LoadedModel, override=None) -> PreprocessConfig:
    """Validate optional preprocessing override against a loaded model."""
    if override is None:
        return loaded.preprocess_config
    req = _coerce_preprocess(override)
    if req.fingerprint() != loaded.preprocess_config.fingerprint():
        raise ModelCompatibilityError(
            f"incompatible preprocess config for model {loaded.spec.model_id!r}: "
            f"model expects {loaded.preprocess_config.version!r} ({loaded.preprocess_config.n_features} features), "
            f"got {req.version!r} ({req.n_features} features)"
        )
    return loaded.preprocess_config


def validate_feature_compatibility(loaded: LoadedModel, features: np.ndarray, preprocess_config=None):
    """Explicitly reject incompatible feature shapes, non-finite values, or preprocess configs."""
    if preprocess_config is not None:
        resolve_preprocess_config(loaded, preprocess_config)
    arr = np.asarray(features, dtype=np.float32)
    if arr.ndim != 2:
        raise ModelCompatibilityError(f"expected 2D feature matrix (N, F), got shape {arr.shape}")
    expected_f = loaded.preprocess_config.n_features
    if arr.shape[1] != expected_f or len(loaded.mean) != expected_f or len(loaded.std) != expected_f:
        raise ModelCompatibilityError(
            f"feature dimension mismatch for model {loaded.spec.model_id!r} "
            f"({loaded.preprocess_config.version}): got {arr.shape[1]} features, "
            f"expected {expected_f}"
        )
    if not np.isfinite(arr).all():
        raise ModelCompatibilityError("non-finite values in input feature matrix")


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def load_model(
    model_id_or_path: str | Path | None = None,
    preprocess=None,
    verify_sha256: bool = True,
    root: str | Path = ".",
) -> LoadedModel:
    """Load a registered model by ID (default: v0.6_baseline) or explicit checkpoint path."""
    root_path = Path(root)
    if model_id_or_path is None:
        model_id_or_path = DEFAULT_MODEL_ID

    raw_ref = str(model_id_or_path)
    if raw_ref in MODEL_REGISTRY:
        spec = MODEL_REGISTRY[raw_ref]
        ckpt_path = root_path / spec.checkpoint_path
        if not ckpt_path.exists():
            raise FileNotFoundError(f"checkpoint not found for {spec.model_id!r}: {ckpt_path}")
        if verify_sha256:
            actual_sha = _file_sha256(ckpt_path)
            if actual_sha != spec.expected_sha256:
                raise ModelCompatibilityError(
                    f"checkpoint SHA-256 mismatch for {spec.model_id!r}: "
                    f"expected {spec.expected_sha256}, got {actual_sha}"
                )
        model, mean, std, meta = Encoder.load_with_metadata(ckpt_path)
        meta_cfg = PreprocessConfig.from_dict(meta.get("preprocess_config"))
        if meta_cfg.version != spec.preprocess_version:
            raise ModelCompatibilityError(
                f"checkpoint metadata preprocess mismatch for {spec.model_id!r}: "
                f"registry={spec.preprocess_version!r}, metadata={meta_cfg.version!r}"
            )
        if len(mean) != spec.n_features or len(std) != spec.n_features:
            raise ModelCompatibilityError(
                f"checkpoint normalizer length mismatch for {spec.model_id!r}: "
                f"registry={spec.n_features}, checkpoint={len(mean)}"
            )
        loaded = LoadedModel(spec, model, mean, std, meta_cfg, meta, ckpt_path)
        resolve_preprocess_config(loaded, preprocess)
        return loaded

    # Explicit checkpoint path (must exist on disk).
    ckpt_path = Path(model_id_or_path)
    if not ckpt_path.exists():
        raise ModelCompatibilityError(
            f"unknown model_id or missing checkpoint path: {raw_ref!r}; "
            f"registered models: {sorted(MODEL_REGISTRY)}"
        )
    model, mean, std, meta = Encoder.load_with_metadata(ckpt_path)
    meta_cfg = PreprocessConfig.from_dict(meta.get("preprocess_config"))
    if len(mean) != meta_cfg.n_features or len(std) != meta_cfg.n_features:
        raise ModelCompatibilityError(
            f"checkpoint {ckpt_path} normalizer size ({len(mean)}) does not match "
            f"preprocess {meta_cfg.version!r} ({meta_cfg.n_features})"
        )
    spec = ModelSpec(
        model_id=ckpt_path.stem,
        version=str(meta.get("aerion_version", "unknown")),
        checkpoint_path=str(ckpt_path),
        expected_sha256=_file_sha256(ckpt_path) if verify_sha256 else "",
        preprocess_version=meta_cfg.version,
        n_features=meta_cfg.n_features,
        latent_dims=DIMS,
        trains_on_hhar=bool(meta.get("trains_on_hhar", False)),
        protocol=str(meta.get("protocol", "unknown")),
        status="custom",
        embedded_parity=False,
    )
    loaded = LoadedModel(spec, model, mean, std, meta_cfg, meta, ckpt_path)
    resolve_preprocess_config(loaded, preprocess)
    return loaded


def registry_manifest() -> dict:
    return {
        "default_model_id": DEFAULT_MODEL_ID,
        "models": [spec.to_dict() for spec in list_models()],
    }
