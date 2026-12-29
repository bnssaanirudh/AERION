"""Unified, validated system configuration for AERION (model, preprocessing,
deadlines, transport, device, and experiment parameters).
"""
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from .preprocess import PreprocessConfig
from .protocol_v2 import MODEL_CODE_BY_ID
from .registry import DEFAULT_MODEL_ID, ModelCompatibilityError, get_model_spec


@dataclass(frozen=True)
class ModelConfig:
    model_id: str = DEFAULT_MODEL_ID
    preprocess_version: str = "baseline_v0.6"


@dataclass(frozen=True)
class DeadlineConfig:
    budget_ms: int = 150
    ack_margin_ms: int = 5
    clock_uncertainty_cap_ms: int = 50


@dataclass(frozen=True)
class TransportConfig:
    protocol_version: int = 2
    max_retries: int = 1
    adaptive_base_threshold: float = 0.85
    adaptive_mid_threshold: float = 0.92
    host: str = "127.0.0.1"
    udp_port: int = 9130
    dashboard_port: int = 9126


@dataclass(frozen=True)
class DeviceConfig:
    sample_rate_hz: float = 50.0
    window_samples: int = 128
    i2c_sda: int = 21
    i2c_scl: int = 22
    i2c_addr: int = 0x68
    accel_range_g: int = 4
    gyro_range_dps: int = 500


@dataclass(frozen=True)
class ExperimentConfig:
    seed: int = 2026
    epochs: int = 70
    output_dir: str = "evidence/v0.7"
    data_source: str = "recorded_replay"


@dataclass(frozen=True)
class SystemConfig:
    schema_version: int = 1
    model: ModelConfig = ModelConfig()
    deadlines: DeadlineConfig = DeadlineConfig()
    transport: TransportConfig = TransportConfig()
    device: DeviceConfig = DeviceConfig()
    experiment: ExperimentConfig = ExperimentConfig()

    def validate(self) -> "SystemConfig":
        spec = get_model_spec(self.model.model_id)
        if spec.preprocess_version != self.model.preprocess_version:
            raise ModelCompatibilityError(
                f"config preprocess mismatch for {self.model.model_id!r}: "
                f"model expects {spec.preprocess_version!r}, config has {self.model.preprocess_version!r}"
            )
        if self.model.model_id not in MODEL_CODE_BY_ID:
            raise ModelCompatibilityError(f"model_id {self.model.model_id!r} missing from protocol_v2.MODEL_CODE_BY_ID")
        # Validate preprocess config itself.
        PreprocessConfig(version=self.model.preprocess_version, sample_rate_hz=self.device.sample_rate_hz, window_samples=self.device.window_samples)
        if self.deadlines.budget_ms <= 0 or self.deadlines.ack_margin_ms < 0 or self.deadlines.clock_uncertainty_cap_ms < 0:
            raise ValueError("invalid deadline configuration")
        if self.deadlines.ack_margin_ms >= self.deadlines.budget_ms:
            raise ValueError("ack_margin_ms must be strictly less than budget_ms")
        if self.transport.protocol_version not in (1, 2):
            raise ValueError("protocol_version must be 1 or 2")
        if not 0 <= self.transport.max_retries <= 3:
            raise ValueError("max_retries must be in [0, 3]")
        for thr in (self.transport.adaptive_base_threshold, self.transport.adaptive_mid_threshold):
            if not 0.0 <= thr <= 1.01:
                raise ValueError("adaptive thresholds must be in [0, 1.01]")
        for port in (self.transport.udp_port, self.transport.dashboard_port):
            if not 1 <= port <= 65535:
                raise ValueError(f"invalid port: {port}")
        if self.device.accel_range_g not in (2, 4, 8, 16):
            raise ValueError("accel_range_g must be one of 2, 4, 8, 16")
        if self.device.gyro_range_dps not in (250, 500, 1000, 2000):
            raise ValueError("gyro_range_dps must be one of 250, 500, 1000, 2000")
        if not 0 <= self.device.i2c_addr <= 0x7F:
            raise ValueError("i2c_addr must be a 7-bit address")
        if self.experiment.epochs < 1:
            raise ValueError("epochs must be >= 1")
        if self.experiment.data_source not in ("recorded_replay", "simulation", "physical_sensor"):
            raise ValueError("data_source must be recorded_replay, simulation, or physical_sensor")
        return self

    def to_dict(self) -> dict:
        return asdict(self)

    def save(self, path):
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        return dest

    @classmethod
    def from_dict(cls, data: dict) -> "SystemConfig":
        cfg = cls(
            schema_version=int(data.get("schema_version", 1)),
            model=ModelConfig(**data.get("model", {})),
            deadlines=DeadlineConfig(**data.get("deadlines", {})),
            transport=TransportConfig(**data.get("transport", {})),
            device=DeviceConfig(**data.get("device", {})),
            experiment=ExperimentConfig(**data.get("experiment", {})),
        )
        return cfg.validate()

    @classmethod
    def from_file(cls, path) -> "SystemConfig":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
