# MAST-only feature map (Step 2)

Frozen premise: see `PAPER_PREMISE.md`. This map uses **open MAST / DisruptionPy signals only**. It does **not** use ADITYA Table II, ADITYA weights, or ADITYA normalization stats.

## Shot set & labels

| Item | Path / value |
|------|----------------|
| Balanced publish list | `data/mast/shotlist_publish_300.txt` (300 IDs) |
| Labels | `data/mast/labels_publish_300.csv` (`shot_id`, `y_true`) |
| Balance | 150 disrupted (`y_true=1`) + 150 non-disrupted (`y_true=0`) |
| Label rule | Auto proxy: `equi_max_li3_time < 0.15` s (from MAST level2 shots parquet) |
| Builder | `build_mast_balanced_shotlist.py` (seed 42); validated vs DisruptionPy reference shots |
| Campaigns (300) | M7:73, M6:69, M5:62, M8:51, M9:38, Unknown:7 |

## Available open channels

Each shot CSV under `data/mast/csv/<shot_id>.csv` (and matching `.nc` under `raw/`) has **36 columns**, including:

`idx, time, shot, time_domain, ip, ip_prog, dip_dt, dipprog_dt, n_e, n_e_core, dn_dt, greenwald_fraction, q95, beta_n, beta_p, beta_t, li, kappa, a_minor, wmhd, p_nbi, p_rad, sxr, d_alpha, t_e_core, bphi_rmag, bvac_rmag, gas_total_injected, gas_inboard_total, gas_outboard_total, rmagx, rmagz, tribot, tritop, v_loop_dynamic, v_loop_static`

Header coverage on the 300-shot set: **100%** for the 12 selected signals below (all 300 have CSVs).

## Selected MAST-only map (12 signals → 144 features)

Layout (parameter-major, same style as `prepare_for_ensemble_ann.py`):

`[p1(t0)..p1(t11), …, p12(t0)..p12(t11)]` with 12 uniformly subsampled times over the shot window (−0.1…0.5 s, 1 ms → 600 pts).

| # | Signal | Meaning | Source (CSV / DisruptionPy) | Why included | Header coverage (300) | Notes on data quality |
|---|--------|---------|-----------------------------|--------------|------------------------|------------------------|
| 1 | `ip` | Plasma current | `ip` | Core disruption / shot identity | 100% | ~15.6% empty samples avg; **\|Ip\|** applied (7/300 inverted sign) |
| 2 | `n_e` | Line-avg electron density | `n_e` | Density limit / Greenwald context | 100% | 26/300 all-NaN; mean empty-frac ~0.33 |
| 3 | `q95` | Safety factor at 95% flux | `q95` | MHD stability | 100% | 1/300 all-NaN; mean empty-frac ~0.44 |
| 4 | `beta_n` | Normalized beta | `beta_n` | Pressure / stability | 100% | same as q95/li (EFIT-linked) |
| 5 | `li` | Internal inductance | `li` | Current profile; label proxy uses max-li3 time | 100% | EFIT-linked |
| 6 | `kappa` | Elongation | `kappa` | Shape | 100% | EFIT-linked |
| 7 | `greenwald_fraction` | n / n_GW | `greenwald_fraction` | Density-limit proximity | 100% | 26/300 all-NaN (tracks `n_e`) |
| 8 | `dip_dt` | dIp/dt | `dip_dt` | Current quench / precursor | 100% | Sign flipped when Ip inverted + abs |
| 9 | `wmhd` | Stored MHD energy | `wmhd` | Energy content / collapse | 100% | EFIT-linked |
| 10 | `p_nbi` | NBI power | `p_nbi` | Heating / auxiliary | 100% | **32/300 all-NaN** (often Ohmic); filled via interp/0 |
| 11 | `sxr` | Soft X-ray | `sxr` | Radiation / impurity proxy | 100% | 5/300 all-NaN |
| 12 | `d_alpha` | D-alpha | `d_alpha` | Edge recycling / MARFE-like | 100% | 3/300 all-NaN |

**Feature builder:** `build_mast_features.py` → `data/mast/processed/features.npz`  
**Normalization:** `data/mast/processed/norm_stats_mast_train.json` from the **MAST train split only** (70% stratified). Not Aditya.

### PAPER_TO_DISPY / prototype map (legacy, for reference only)

`prepare_for_ensemble_ann.py` still contains `PAPER_TO_DISPY_PARAMS` (historical Aditya-label → DisruptionPy name aliases such as `Ip5→ip`, `GIM→gas_total_injected`). **Do not use that as the training feature source for this paper.** The live MAST-only list is `MAST_PARAM_NAMES` in `build_mast_features.py` (= former `DEFAULT_PARAM_NAMES`).

## Optional extras (not in the 12, high coverage)

Useful for ablation / later papers: `a_minor`, `p_rad`, `t_e_core`, `v_loop_dynamic`, `bvac_rmag`, `gas_total_injected`, `n_e_core`, `dn_dt`.

## Inverted-Ip population

Archive-wide note in `data/mast/inverted_ip_shots_summary.txt`:

- 6227 shots in full list; 6206 with CSV; **211 inverted-Ip** (shot IDs roughly 13469–22625)

On the **300 publish set** (measured by median Ip < −1 kA): **7 shots** are inverted. Builder defaults to `|Ip|` and flips `dip_dt` for those.

## Quality summary (Step 2 build)

See `STEP2_STATUS.md` and `data/mast/processed/features_build_report.json`.

## Tightened build (6124_tight) — Step 5

See **`LABEL_RULES.md`** and **`LABEL_CHANNEL_AUDIT.md`**.

| Item | Value |
|------|-------|
| Shot list | same `shotlist_balanced_6124.txt` |
| Extra gates | `min_channels_gt0 ≥ 10`; exclude `equi_max_li3_time ∈ [0.12, 0.18)` |
| Catalog meta | `data/mast/processed/catalog_meta_6124.csv` |
| Features out | `data/mast/processed/features_6124_tight.npz` |
| Norm | `norm_stats_mast_train_6124_tight.json` (train-only) |
| Results | `results/mast_train_6124_tight/` |
| Legacy baseline | `features_6124.npz` / `results/mast_train_6124` **unchanged** |

Inverted-Ip `|ip|` + `dip_dt` flip unchanged. No missingness-mask features. Partial-NaN interp→0 still applied **inside** kept channels.
