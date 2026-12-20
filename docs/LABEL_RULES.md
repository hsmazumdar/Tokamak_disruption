# LABEL_RULES — tightened open-MAST disruption labels & channel gates

**Frozen:** 2026-09-12 IST  
**Applies to:** `features_6124_tight.npz` / `results/mast_train_6124_tight`  
**Does not change:** legacy `features_6124.npz` / `results/mast_train_6124` (6081 baseline)

## Label definition (open catalog only)

1. **Primary proxy (unchanged):**  
   `y_true = 1` if `equi_max_li3_time < 0.15` s else `0`  
   Source: MAST level2 shots parquet (`https://mastapp.site/parquet/level2/shots`), same as `build_mast_balanced_shotlist.py`.

2. **Uncertain-band exclusion (new):**  
   Drop shots with `equi_max_li3_time ∈ [0.12, 0.18)` from the **entire** tight dataset (train/val/test).  
   Rationale: hard threshold neighbors are the most label-noisy; ExclusionPy references sit far from 0.15 and remain valid.

3. **No invented expert labels.** Text keywords / `shot_useful` / `shot_abort` are **not** used as y.

4. **Catalog time missing:** If a shot has a historical `y_true` but no live `equi_max_li3_time` in `--catalog-meta`, band exclusion is **not** applied (cannot re-measure); shot may still be kept if channel gates pass. (≈39 such used shots under current parquet drift.)

## Channel / missingness gates

1. **Critical set (unchanged):** require `cov(ip) > 0`, `cov(li) > 0`, `cov(q95) > 0` else skip `critical_all_nan`.

2. **Minimum coverage (new):** require **≥ 10 of 12** mapped channels with `cov > 0` (any real samples). Else skip `insufficient_channel_coverage`.  
   - Milder than requiring all 12 (which would drop most Ohmic `p_nbi`-missing shots).  
   - Still removes shots with ≥3 fully missing channels instead of silent multi-channel zero-fill.

3. **Within kept channels:** keep linear interp for partial NaNs; remaining all-NaN after interp → 0 (documented residual). **No** per-channel missingness mask features (scope control).

4. **Inverted-Ip:** keep `|ip|` and sign-flip of `dip_dt` when median raw Ip < −1 kA.

## Feature map

Unchanged 12 signals × 12 times = 144-d — see `MAST_FEATURE_MAP.md`.

## Reproducible build command

```powershell
.\.venv_train\Scripts\python.exe build_mast_features.py `
  --shots-file data\mast\shotlist_balanced_6124.txt `
  --labels-file data\mast\labels_shotlist_balanced_6124.csv `
  --catalog-meta data\mast\processed\catalog_meta_6124.csv `
  --min-channels-gt0 10 `
  --label-exclude-lo 0.12 --label-exclude-hi 0.18 `
  --out data\mast\processed\features_6124_tight.npz `
  --norm-out data\mast\processed\norm_stats_mast_train_6124_tight.json `
  --report-out data\mast\processed\features_build_report_6124_tight.json `
  --labels-out data\mast\processed\labels_6124_tight.csv `
  --progress-every 250
```

## Paper caveat (required)

Labels remain an **automatic catalog proxy**, not expert disruption annotations. Report metrics under this definition; do not claim ITPA/DisruptionPy gold labels beyond the six validated reference shots.

## G1-A disrupt clock (frozen 13 Sep 2026 IST — Option C Gate 1 GO)

**Class label `y` (unchanged):** `equi_max_li3_time < 0.15` with tight band exclusion `[0.12, 0.18)` and channel gates (critical `{ip,li,q95}`, ≥10/12 real channels).

**Warning / window clock `t_disrupt` (NEW):** for `y=1`, use open Ip quench proxy
`t_ip_80` = first time after |Ip| peak where |Ip| < 0.8 × peak(|Ip|), computed from `data/mast/csv/<shot>.csv`.
Fallback if unavailable: `plasma_end_time` from catalog.
For `y=0`, no disrupt time (non-disrupt windows only).

**Do not** use `equi_max_li3_time` as `t_disrupt` for warning-time training/eval after this freeze.
See `LABEL_UPGRADE_AUDIT.md` and `STEP9_GATE1_LABEL_STATUS.md`.
