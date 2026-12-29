import json
from pathlib import Path
import tempfile
import unittest
from aerion.config import SystemConfig
from aerion.protocol_v2 import MODEL_CODE_BY_ID, model_code_for
from aerion.registry import DEFAULT_MODEL_ID, MODEL_REGISTRY, ModelCompatibilityError
from firmware.export import export_model


class ConfigAndAuditTests(unittest.TestCase):
    def test_shipped_configs_load_and_validate(self):
        c06 = SystemConfig.from_file("configs/default_v06.json")
        self.assertEqual(c06.model.model_id, DEFAULT_MODEL_ID)
        self.assertEqual(c06.model.preprocess_version, "baseline_v0.6")

        c07 = SystemConfig.from_file("configs/orient_robust_v071.json")
        self.assertEqual(c07.model.model_id, "orient_robust_uci_clean")
        self.assertEqual(c07.model.preprocess_version, "orient_robust_v1")

    def test_config_rejects_incompatible_and_invalid_values(self):
        raw = json.loads(Path("configs/default_v06.json").read_text(encoding="utf-8"))
        raw["model"]["preprocess_version"] = "orient_robust_v1"
        with self.assertRaises(ModelCompatibilityError):
            SystemConfig.from_dict(raw)

        bad_dev = json.loads(Path("configs/default_v06.json").read_text(encoding="utf-8"))
        bad_dev["device"]["accel_range_g"] = 3
        with self.assertRaises(ValueError):
            SystemConfig.from_dict(bad_dev)

        bad_dl = json.loads(Path("configs/default_v06.json").read_text(encoding="utf-8"))
        bad_dl["deadlines"]["ack_margin_ms"] = bad_dl["deadlines"]["budget_ms"]
        with self.assertRaises(ValueError):
            SystemConfig.from_dict(bad_dl)

    def test_registry_and_protocol_v2_model_codes_match_1to1(self):
        self.assertEqual(set(MODEL_REGISTRY.keys()), set(MODEL_CODE_BY_ID.keys()))
        self.assertEqual(MODEL_CODE_BY_ID[DEFAULT_MODEL_ID], 0)
        self.assertEqual(len(set(MODEL_CODE_BY_ID.values())), len(MODEL_CODE_BY_ID))

    def test_firmware_export_emits_matching_model_code(self):
        with tempfile.TemporaryDirectory() as tmp:
            for mid in ("v0.6_baseline", "orient_robust_uci_clean"):
                out = Path(tmp) / f"{mid}.h"
                export_model(mid, output_path=out, full_prefixes=(mid != "v0.6_baseline"))
                text = out.read_text(encoding="utf-8")
                self.assertIn(f"#define AERION_MODEL_CODE {model_code_for(mid)}", text)


if __name__ == "__main__":
    unittest.main()
