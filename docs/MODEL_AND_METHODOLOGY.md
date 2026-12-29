# Neural Network Architecture, Datasets & Experimental Methodology

## 1. Encoder & Nested Representation Architecture

AERION uses a compact, quantization-aware **tanh MLP encoder** (`aerion/model.py`) paired with **three jointly trained linear classification heads** operating on prefixes of a single 48-dimensional `int8` latent vector:

- **Input:** `6 × 128` inertial window (3-axis accelerometer in `g`, 3-axis gyroscope in `rad/s`, 50 Hz = 2.56 s) → deterministic feature extractor → training-only z-score normalization.
  - `baseline_v0.6`: **258** temporal/statistical/spectral features.
  - `orient_robust_v1`: **331** SO(3) rotation-invariant features (acceleration/gyroscope magnitudes, gravity-relative projections, invariant spectra & quantiles).
  - `hybrid_v1`: **589** concatenated baseline + orientation-robust features.
- **Encoder:** `Linear(N_feat → 96) → tanh → Linear(96 → 48) → tanh → uniform int8 quantization` with **straight-through estimator (STE)** gradients.
- **Joint Prefix Heads:** `Linear(8 → 6)`, `Linear(24 → 6)`, `Linear(48 → 6)` trained with equal cross-entropy loss (`L = (L_8 + L_24 + L_48) / 3`).
- **Optimization:** Adam, seed `2026`, 70 epochs, checkpoint selected strictly by **mean validation macro-F1** across all three heads.

## 2. Dataset Provenance & Pinned SHA-256 Hashes

Raw datasets are **never committed** to Git.

| Dataset | Official URL | Bytes | SHA-256 |
| :--- | :--- | :--- | :--- |
| UCI HAR | `https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip` | `61,005,872` | `c00b803081a5c797cd5e4b83700a9810b38d53d9d84e01917e090e1fdbc81031` |
| HHAR | `https://archive.ics.uci.edu/static/public/344/heterogeneity+activity+recognition.zip` (`Activity recognition exp.zip`) | `777,127,275` | `d4c0c53b195b523859bf71f5a349d164c7a604a321ff6b0972fbed6e03b46582` |

### Split Partitioning & Leakage Prevention
- **UCI HAR subject-disjoint split:** Train `5,577` windows (`16` subjects), Validation `1,775` windows (`5` subjects), Test `2,947` windows (`9` subjects, official holdout).
- **Manifest-bound evaluation (`aerion/benchmark_v07.py`):** Every v0.7+ run verifies dataset SHA-256, zero train/val/test subject overlap, and zero window-fingerprint overlap. Frozen-model HHAR transfer results are strictly separated from HHAR-trained experiments.
- **Validation-only policy & calibration tuning (`aerion/eval_v082.py`):** Temperature scaling and utility-policy weights are fit exclusively on the 5-subject validation split (`1,775` windows) and evaluated on the untouched 9-subject test split (`2,947` windows).

## 3. Verified Headline Results (Cross-Device Transfer, `evidence/v0.7/`)

| Model | UCI HAR Macro-F1 (8 / 24 / 48 B) | Frozen HHAR Macro-F1 (8 / 24 / 48 B) | HHAR Gain vs v0.6 |
| :--- | :--- | :--- | :--- |
| `v0.6_baseline` *(default)* | `0.9177 / 0.9177 / 0.9166` | `0.2289 / 0.2246 / 0.2271` | baseline |
| `orient_robust_uci_clean` | `0.9039 / 0.8991 / 0.9000` | **`0.3950 / 0.3787 / 0.3939`** | **`+16.61 / +15.40 / +16.68 pp`** |
| `hybrid_uci_clean` | `0.9490 / 0.9472 / 0.9493` | `0.2498 / 0.3189 / 0.3167` | `+2.09 / +9.43 / +8.96 pp` |
| `hybrid_uci_aug` | `0.7359 / 0.8279 / 0.8512` | **`0.5305 / 0.5892 / 0.5938`** | **`+30.16 / +36.46 / +36.67 pp`** |

*Note:* `orient_robust_uci_clean` met the v0.7.1 promotion targets (`>= +5 pp` HHAR, `<= 2 pp` UCI HAR regression) across all three prefix sizes (`8/24/48 B`), but `v0.6_baseline` remains default pending explicit approval and physical hardware verification.
