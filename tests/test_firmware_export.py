from pathlib import Path
import tempfile
import unittest
from firmware.export import export_model


class FirmwareExportTests(unittest.TestCase):
    def test_export_baseline_v06_preserves_legacy_interface(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "weights.h"
            info = export_model("v0.6_baseline", output_path=out, full_prefixes=False)
            self.assertEqual(info["n_features"], 258)
            self.assertEqual(info["latent_dim"], 8)
            self.assertEqual(info["expected_class"], 4)
            text = out.read_text(encoding="utf-8")
            for sym in ("param_w1", "param_b1", "param_w2", "param_b2", "param_w8", "param_b8", "param_mean", "param_std", "sample_code"):
                self.assertIn(sym, text)
            self.assertNotIn("param_w24", text)

    def test_export_orient_robust_v1_full_prefixes(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "weights_orient_robust.h"
            info = export_model("orient_robust_uci_clean", output_path=out, full_prefixes=True)
            self.assertEqual(info["n_features"], 331)
            self.assertEqual(info["latent_dim"], 48)
            self.assertEqual(info["preprocess_version"], "orient_robust_v1")
            text = out.read_text(encoding="utf-8")
            for sym in (
                "#define AERION_PREPROCESS_CODE 1",
                "#define AERION_N_FEATURES 331",
                "#define AERION_LATENT_DIM 48",
                "#define AERION_HAS_FULL_PREFIXES 1",
                "param_w24",
                "param_b24",
                "param_w48",
                "param_b48",
            ):
                self.assertIn(sym, text)

    def test_no_dynamic_allocation_in_embedded_headers(self):
        forbidden = ("malloc(", "calloc(", "realloc(", "free(", "new ", "delete ", "std::vector", "String ")
        fw = Path("firmware")
        for fname in ("aerion_features.h", "inference.h", "ring_buffer.h", "mpu6050_driver.h", "firmware.ino"):
            content = (fw / fname).read_text(encoding="utf-8")
            for token in forbidden:
                self.assertNotIn(token, content, f"unexpected dynamic allocation token {token!r} in {fname}")


if __name__ == "__main__":
    unittest.main()
