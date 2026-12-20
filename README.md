# Tokamak_disruption — FAIR-MAST Causal Disruption Early-Warning Benchmark

Reproducible code, shot-list metadata, and verified benchmark results for causal tokamak disruption early warning on the open **UKAEA FAIR-MAST** archive, evaluating:

1. **Final-15 ms training-time censoring** combined with extended prediction horizons (`15–150 ms` binary classification and exponential proximity regression) under strictly causal **1 ms streaming** (`K=3` confirming ticks / 2 ms confirmation span).
2. **`2×2×2` factorial ablation** (`Censoring ∈ {0, 15} ms` × `Horizon ∈ {50, 150} ms` × `Target ∈ {binary, exponential}`) and a **`0–30 ms` censoring-window sweep**, with **10,000-resample paired discharge-level bootstrap CIs**.
3. **Chronological campaign-transfer evaluation** (`M5–M7` train → `M8` validation → `M8/M9` test) at both 10 ms-stride window and 1 ms streaming resolution.
4. **Metric-Adapted `HSM-Cluster` 100-cell regime maps** with per-cell local logistic models and physical regime interpretability.
5. **Current-quench proxy sensitivity** across `70% / 80% / 90%` plasma-current ($I_p$) drop thresholds.

> **Repository scope:** This repository contains **code, scripts, non-manuscript technical notes, shot-list metadata, and aggregated JSON/CSV benchmark outputs only**. No manuscript drafts or submission documents are hosted here.

---

## Licensing & Attribution

- **Source code & scripts in this repository:** Licensed under the **MIT License** (see [`LICENSE`](LICENSE)).
- **UKAEA FAIR-MAST experimental data archive:** Separately licensed under **Creative Commons Attribution-ShareAlike 4.0 International (CC BY-SA 4.0)**, except where otherwise indicated by UKAEA ([mastapp.site](https://mastapp.site/)).
- **MIT PSFC DisruptionPy:** Software used for reference shot verification is licensed under the **MIT License** (`v0.14.0`, DOI: `10.5281/zenodo.19051387`).

---

## Quick Start for Reviewers

No multi-GB raw FAIR-MAST download is needed to inspect and verify all reported benchmark tables, ablations, bootstrap CIs, and regime maps:

```bash
# 1. Verify all files and print the full benchmark summary
python launch_review.py --mode summary

# 2. Check repository integrity
python launch_review.py --mode verify
```

On Windows PowerShell:

```powershell
.\launch_review.ps1
```

### Re-running the Full Pipeline from Local FAIR-MAST Data

Install dependencies (tested on Python 3.12.4):

```bash
pip install -r requirements.txt
```

Download the 6,124 balanced MAST discharges listed in `metadata/shotlist_balanced_6124.txt` from the UKAEA FAIR-MAST open data service (`https://mastapp.site/`), place them under `<DATA_ROOT>/data/mast/csv/`, and run:

```bash
python launch_review.py --mode run --step v3 --data-root /path/to/DATA_ROOT
```

---

## Verified Key Results (`results/`)

### 1. Strictly Causal 1 ms Streaming — Random Split (`K=3` confirming ticks, 10% Val FPR, 429 disruptive / 437 non-disruptive test shots)

| Model | Test FPR (%) | MDR@20ms (%) | Actionable Warnings (`>=20 ms`) | Median Warning Time (ms) |
|---|---:|---:|---:|---:|
| `HGB_binary_uncensored` (conventional) | 11.44 | 93.24 | 29 / 429 (6.76%) | 4.0 |
| `HGB_regB_censored_clf` (modified) | 13.27 | **56.18** | **188 / 429 (43.82%)** | **110.0** |
| `HSM_bin5_uncensored_local` (conventional) | 10.07 | 95.10 | 21 / 429 (4.90%) | 4.5 |
| `HSM_regB5_censored_local` (modified) | 12.59 | **61.54** | **165 / 429 (38.46%)** | **71.0** |

Combined training-time censoring and extended prediction targets yield a **6.48×** increase in actionable warnings (`>=20 ms`) for `HistGradientBoosting` and **7.86×** for `HSM-Cluster` (`-31` to `-37` percentage points in `MDR@20ms`).

### 2. Isolating Final-15 ms Censoring (`2×2×2` Factorial Ablation on HGB, 10,000-resample Paired Bootstrap)

Holding horizon and target fixed, **final-15 ms censoring alone** accounts for the largest single reduction in `MDR@20ms` (`p < 0.0001` across all four pairs):

- `H=50 ms`, binary classification: **−21.45 pp** (`92.31% → 70.86%`, 95% CI `[-25.64, -17.48] pp`)
- `H=50 ms`, exponential regression: **−25.64 pp** (`99.77% → 74.13%`, 95% CI `[-30.07, -21.45] pp`)
- `H=150 ms`, binary classification: **−19.11 pp** (`75.29% → 56.18%`, 95% CI `[-23.08, -15.38] pp`)
- `H=150 ms`, exponential regression: **−29.37 pp** (`91.61% → 62.24%`, 95% CI `[-33.80, -25.17] pp`)

### 3. Chronological 1 ms Streaming (`M5–M7` → `M8` → `M8/M9`, 678 disruptive / 187 non-disruptive test shots)

Under strict forward-in-time campaign transfer (`K=3`, 10% Val FPR), modified training still delivers a **15.5×** gain in actionable warnings for HGB (`124/678` for `HGB_regB_censored_reg`, `MDR@20ms = 81.71%`, `17/187 = 9.09%` FPR; and `115/678` for `HGB_regB_censored_clf`, `MDR@20ms = 83.04%`, `16/187 = 8.56%` FPR, vs `8/678` for uncensored `HGB_binary_uncensored`) while transparently exposing campaign drift.

### 4. Current-Quench Proxy Sensitivity (`70% / 80% / 90%` $I_p$-drop)

Shifting the current-quench proxy threshold from 80% to 70% or 90% shifts proxy timestamps by a median of only **±1.0 ms**, changing `MDR@20ms` by `< 0.8 pp`.

---

## Repository Layout

| Path | Description |
|---|---|
| `launch_review.py` / `launch_review.ps1` | Easy reviewer launcher (`--mode summary`, `--mode verify`, `--mode run`) |
| `scripts/hsm_cluster_core.py` | Self-contained Python implementation of the capacity-balanced `HSM-Cluster` algorithm |
| `scripts/audit_mast_labels.py` | Audits FAIR-MAST catalog proxies, DisruptionPy reference shots, and splits |
| `scripts/build_enriched_windows.py` | Builds causal 10 ms-stride enriched feature windows |
| `scripts/run_hsm_risk_map.py` | Unsupervised & metric-adapted `HSM-Cluster` risk-map baseline |
| `scripts/run_early_warning_censoring.py` | Regime A vs Regime B early-warning censoring benchmark |
| `scripts/run_dynamical_bank.py` | Multi-scale dynamical feature bank evaluation |
| `scripts/run_hgb_and_chrono_benchmark.py` | HGB and chronological campaign-transfer window benchmark |
| `scripts/run_streaming_1ms_eval.py` | Strictly causal 1 ms streaming evaluation (`K=1`, `K=3`, Two-Trigger OR) |
| `scripts/run_v3_experiments.py` | `2×2×2` factorial ablation, `0–30 ms` sweep, 10k paired bootstrap, $I_p$-drop sensitivity, chronological 1 ms streaming |
| `scripts/analyze_hsm_regime_physics.py` | 100-cell `HSM-Cluster` regime physics analysis and diagnostic figure generation |
| `results/` | Verified JSON/CSV benchmark outputs and regime-map diagnostic figures (`*.png`) |
| `metadata/` | Balanced shot list (`6,124` IDs), tight labels, current-quench proxy timestamps, and train normalization stats |
| `docs/` | Technical label rules (`LABEL_RULES.md`) and open MAST feature map (`MAST_FEATURE_MAP.md`) |

---

## References & Acknowledgements

- **UKAEA FAIR-MAST Open Data Service:** Jackson et al. (2025), *An Open Data Service for Supporting Research in Machine Learning on Tokamak Data*, IEEE Transactions on Plasma Science, 53(9):2440–2449. DOI: [10.1109/TPS.2025.3583419](https://doi.org/10.1109/TPS.2025.3583419).
- **MAST ML Benchmarks:** Sharma et al. (2025), *Developing Open Machine Learning Benchmarks for Tokamak Event Prediction from MAST*, 30th IAEA Fusion Energy Conference.
- **DisruptionPy:** MIT Plasma Science and Fusion Center, `v0.14.0` (2026-03-20), DOI: [10.5281/zenodo.19051387](https://doi.org/10.5281/zenodo.19051387).
