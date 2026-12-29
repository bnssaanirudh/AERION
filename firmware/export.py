"""Generate flash-resident weights and deterministic device self-tests.

Default (no flags) exports the v0.6 baseline (258 features, base 8-byte head)
to firmware/weights.h identically to v0.6.

With --model <registry_id_or_path> --full-prefixes, exports the selected
model (e.g. orient_robust_uci_clean, 331 features) with all 8/24/48-byte heads.
"""
import argparse
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from aerion.protocol_v2 import model_code_for  # noqa: E402
from aerion.registry import DEFAULT_MODEL_ID, load_model  # noqa: E402


def _write_float_array(out, name: str, arr: np.ndarray):
    flat = np.asarray(arr, dtype=np.float32).flatten()
    print(f"static const float param_{name}[] = {{", file=out)
    for chunk in np.array_split(flat, max(1, flat.size // 8)):
        print(",".join(f"{float(v):.9e}f" for v in chunk) + ",", file=out)
    print("};", file=out)


def _preprocess_code(version: str) -> int:
    if version == "baseline_v0.6":
        return 0
    if version == "orient_robust_v1":
        return 1
    if version == "hybrid_v1":
        return 2
    raise ValueError(f"unsupported preprocess version for firmware export: {version!r}")


def export_model(model_ref: str | None = None, output_path: Path | None = None, full_prefixes: bool = False):
    loaded = load_model(model_ref or DEFAULT_MODEL_ID, root=REPO_ROOT)
    out_file = Path(output_path) if output_path else (ROOT / "weights.h")
    out_file.parent.mkdir(parents=True, exist_ok=True)

    pre_ver = loaded.preprocess_config.version
    n_features = int(loaded.preprocess_config.n_features)
    hidden = int(loaded.model.p["b1"].shape[0])
    latent_dim = 48 if full_prefixes else 8
    pre_code = _preprocess_code(pre_ver)

    latents_path = loaded.resolved_path.with_name("test_latents.npz")
    with np.load(latents_path, allow_pickle=False) as z:
        sample_q = z["q"][0, :latent_dim].astype(np.int8)
    expected_class = int(loaded.model.predict_latent(sample_q[:8].reshape(1, -1)).argmax(1)[0])

    with out_file.open("w", encoding="utf-8") as out:
        print("#pragma once", file=out)
        print("#include <stdint.h>", file=out)
        print(f'#define AERION_MODEL_ID "{loaded.spec.model_id}"', file=out)
        print(f'#define AERION_MODEL_CODE {model_code_for(loaded.spec.model_id)}', file=out)
        print(f'#define AERION_PREPROCESS_VERSION "{pre_ver}"', file=out)
        print(f"#define AERION_PREPROCESS_CODE {pre_code}", file=out)
        print(f"#define AERION_N_FEATURES {n_features}", file=out)
        print(f"#define AERION_HIDDEN {hidden}", file=out)
        print(f"#define AERION_LATENT_DIM {latent_dim}", file=out)
        print(f"#define AERION_HAS_FULL_PREFIXES {1 if full_prefixes else 0}", file=out)
        print(f"#define AERION_SAMPLE_EXPECTED_CLASS {expected_class}", file=out)

        _write_float_array(out, "w1", loaded.model.p["w1"])
        _write_float_array(out, "b1", loaded.model.p["b1"])
        _write_float_array(out, "w2", loaded.model.p["w2"][:, :latent_dim])
        _write_float_array(out, "b2", loaded.model.p["b2"][:latent_dim])
        _write_float_array(out, "w8", loaded.model.p["w8"])
        _write_float_array(out, "b8", loaded.model.p["b8"])
        if full_prefixes:
            _write_float_array(out, "w24", loaded.model.p["w24"])
            _write_float_array(out, "b24", loaded.model.p["b24"])
            _write_float_array(out, "w48", loaded.model.p["w48"])
            _write_float_array(out, "b48", loaded.model.p["b48"])
        _write_float_array(out, "mean", loaded.mean)
        _write_float_array(out, "std", loaded.std)
        print(
            "static const int8_t sample_code[] = {"
            + ",".join(str(int(v)) for v in sample_q)
            + "};",
            file=out,
        )
    return {
        "model_id": loaded.spec.model_id,
        "preprocess_version": pre_ver,
        "n_features": n_features,
        "hidden": hidden,
        "latent_dim": latent_dim,
        "full_prefixes": bool(full_prefixes),
        "expected_class": expected_class,
        "output": str(out_file),
    }


def main():
    p = argparse.ArgumentParser(description="Export AERION encoder weights to a C++ header.")
    p.add_argument("--model", default=None, help=f"Registry model ID or checkpoint path (default: {DEFAULT_MODEL_ID}).")
    p.add_argument("--output", default=None, help="Output header path (default: firmware/weights.h).")
    p.add_argument("--full-prefixes", action="store_true", help="Export full 48-dim latent and 8/24/48-byte heads.")
    a = p.parse_args()
    info = export_model(a.model, a.output, full_prefixes=a.full_prefixes)
    print(
        f"Exported {info['model_id']} ({info['preprocess_version']}, "
        f"{info['n_features']} features, latent={info['latent_dim']}) -> {info['output']}"
    )


if __name__ == "__main__":
    main()
