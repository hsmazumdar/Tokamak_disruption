#!/usr/bin/env python
"""V3 Experimental Validation on i9Win10:
1. 2x2x2 Factorial Ablation (Censoring {0,15}ms x Horizon {50,150}ms x Target {Clf,Reg}) on HGB
   evaluated on exact random-split 1 ms strictly causal streaming (K=3 confirming tick, 10% & 5% val FPR).
2. Censoring-Window Sweep ({0, 5, 10, 15, 20, 30} ms) on HGB_clf (150ms) and HGB_reg (tau=120ms).
3. Paired Discharge-Level Bootstrap CIs (10,000 resamples, seed 42) on 429 random-split disruptive test shots.
4. Chronological 1 ms Streaming Evaluation (M5-M7 -> M8 -> M8/M9; 678 disruptive, 187 non-disruptive)
   for uncensored vs censored HGB_clf, HGB_reg, HSM_bin5, HSM_regB5.
5. Proxy Label 70% / 80% / 90% Ip-Drop Sensitivity Check on the 429 random-split disruptive test shots.
"""
from __future__ import annotations
import json, sys, time, warnings
from datetime import datetime
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")

from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.preprocessing import StandardScaler

BASE = Path(r"G:\PaperSubmissions2026\IPR_Fusion\IPR_Fusion_Paper\NewWorkMay2026")
EXP = BASE / "hsm_cluster_exp"
CSV_DIR = BASE / "data" / "mast" / "csv"
PROC = BASE / "data" / "mast" / "processed"
OUT_JSON = EXP / "v3_ablation_and_chrono1ms_results.json"
LOG_PATH = EXP / "v3_experiments_log.txt"

sys.path.insert(0, str(EXP))
import run_hsm_risk_map as R
R.HSM_SRC = Path(__file__).resolve().parent / "hsm_cluster_core.py"
if not Path(R.HSM_SRC).exists():
    for drv in "GDEFHIK":
        c = Path(drv + ":\\_June2026\\Clustering23072026\\HSM_MegaCluster_push\\run_experiments.py")
        if c.exists():
            R.HSM_SRC = c
            break
import run_streaming_1ms_eval as S

EPS = 1e-9
C_HSM = 100
SEEDS_5 = [42, 101, 202, 303, 404]
WIDTHS_5 = {42: (32, 16), 101: (48, 16), 202: (24, 16), 303: (64, 16), 404: (40, 16)}
N_BOOT_SINGLE = 1000
N_BOOT_PAIRED = 10000

LOGF = open(LOG_PATH, "w", encoding="utf-8")
def log(*a):
    s = f"{datetime.now().strftime('%H:%M:%S')} " + " ".join(str(x) for x in a)
    print(s, flush=True)
    LOGF.write(s + "\n")
    LOGF.flush()

T0 = time.perf_counter()
log("=== Starting V3 Experiments ===")

# Load enriched dataset & train-only stats
d = np.load(S.ENRICHED_NPZ, allow_pickle=True)
S100_raw = d["summary_enriched"].astype(np.float64)
y50 = d["y"].astype(int)
tr_rand = d["train_idx"].astype(int)
va_rand = d["val_idx"].astype(int)
te_rand = d["test_idx"].astype(int)
sid_all = d["shot_ids"].astype(int)
sy = d["shot_y"].astype(int)
t_end = d["t_end"].astype(float)
t_dis = d["t_disrupt"].astype(float)
dt = t_dis - t_end
isd = sy == 1

base_norm = json.loads(S.NORM_JSON.read_text(encoding="utf-8"))
extra_stats = json.loads(S.ENRICHED_META_JSON.read_text(encoding="utf-8"))["train_only_stats"]
pend_map = S.load_plasma_end_map()
mu12, sd12, mu_e, sd_e, val_shots_rand, test_shots_rand = S.load_train_summary_stats()
bundle_rand = joblib.load(S.MODELS_PKL)
x_scaler_rand = bundle_rand["x_scaler"]
X_rand = x_scaler_rand.transform(S100_raw)

log(f"Loaded S100={S100_raw.shape}; random val={len(val_shots_rand)}, test={len(test_shots_rand)}")

def get_split_shots(idx):
    sids = sid_all[idx]; sy_i = sy[idx]; td_i = t_dis[idx]
    uniq, first = np.unique(sids, return_index=True)
    return [
        {"shot_id": int(uniq[i]), "shot_y": int(sy_i[first[i]]), "t_disrupt": float(td_i[first[i]])}
        for i in range(len(uniq))
    ]

def eval_vectors(fa_vec: np.ndarray, wt_vec: np.ndarray, seed: int = 2026):
    det = np.isfinite(wt_vec)
    a20 = det & (wt_vec >= 20.0)
    a30 = det & (wt_vec >= 30.0)
    a50 = det & (wt_vec >= 50.0)
    n_neg = int(fa_vec.size)
    n_pos = int(wt_vec.size)
    n_fa = int(fa_vec.sum())
    n_a20 = int(a20.sum())
    n_a50 = int(a50.sum())
    n_det = int(det.sum())

    fpr = float(fa_vec.mean()) * 100.0
    mdr_any = float((~det).mean()) * 100.0
    mdr20 = float((~a20).mean()) * 100.0
    mdr30 = float((~a30).mean()) * 100.0
    mdr50 = float((~a50).mean()) * 100.0
    wts = wt_vec[det]
    med_wt = float(np.median(wts)) if wts.size else float("nan")
    iqr_wt = float(np.percentile(wts, 75) - np.percentile(wts, 25)) if wts.size else float("nan")

    rng = np.random.default_rng(seed)
    b_fpr = np.empty(N_BOOT_SINGLE); b_mdr = np.empty(N_BOOT_SINGLE)
    b_m20 = np.empty(N_BOOT_SINGLE); b_m50 = np.empty(N_BOOT_SINGLE)
    b_wt = np.empty(N_BOOT_SINGLE)
    for b in range(N_BOOT_SINGLE):
        in_ = rng.integers(0, n_neg, size=n_neg)
        ip_ = rng.integers(0, n_pos, size=n_pos)
        b_fpr[b] = fa_vec[in_].mean() * 100.0
        wb = wt_vec[ip_]
        db = np.isfinite(wb)
        b_mdr[b] = (~db).mean() * 100.0
        b_m20[b] = (~(db & (wb >= 20.0))).mean() * 100.0
        b_m50[b] = (~(db & (wb >= 50.0))).mean() * 100.0
        b_wt[b] = np.median(wb[db]) if db.any() else np.nan

    ci = lambda a: [round(float(np.nanpercentile(a, 2.5)), 2), round(float(np.nanpercentile(a, 97.5)), 2)]
    return {
        "fpr_pct": round(fpr, 2),
        "fpr_ci95": ci(b_fpr),
        "n_fa": n_fa,
        "n_neg": n_neg,
        "mdr_any_pct": round(mdr_any, 2),
        "mdr_any_ci95": ci(b_mdr),
        "mdr_20ms_pct": round(mdr20, 2),
        "mdr_20ms_ci95": ci(b_m20),
        "mdr_30ms_pct": round(mdr30, 2),
        "mdr_50ms_pct": round(mdr50, 2),
        "mdr_50ms_ci95": ci(b_m50),
        "n_warn_ge20ms": n_a20,
        "n_warn_ge50ms": n_a50,
        "n_detected": n_det,
        "n_pos": n_pos,
        "median_wt_ms": round(med_wt, 2) if np.isfinite(med_wt) else None,
        "median_wt_ci95": ci(b_wt) if np.isfinite(med_wt) else None,
        "iqr_wt_ms": round(iqr_wt, 2) if np.isfinite(iqr_wt) else None,
    }

def evaluate_model_1ms(val_recs, test_recs, mname, ks=(3,), fprs=(0.10, 0.05)):
    out = {}
    wt_store = {}
    for k in ks:
        neg_v, _ = S.precompute_k_series(val_recs, mname, k)
        neg_t, pos_t = S.precompute_k_series(test_recs, mname, k)
        k_res = {}
        for fpr_t in fprs:
            tag = f"fpr{int(round(fpr_t * 100)):02d}"
            tau = S.pick_tau_single(neg_v, fpr_t)
            val_fpr = float((neg_v >= tau).mean()) * 100.0
            fa_vec = (neg_t >= tau).astype(np.float64)
            wt_vec = np.full(len(pos_t), np.nan, dtype=np.float64)
            for i, (mk, tk, td) in enumerate(pos_t):
                if mk.size == 0:
                    continue
                hits = np.flatnonzero(mk >= tau)
                if hits.size > 0:
                    wt_vec[i] = (td - tk[hits[0]]) * 1000.0
            r = eval_vectors(fa_vec, wt_vec, seed=2026)
            r["tau"] = float(tau)
            r["val_fpr_pct"] = round(val_fpr, 2)
            k_res[tag] = r
            wt_store[(k, tag)] = (tau, fa_vec, wt_vec)
        out[f"K{k}"] = k_res
    return out, wt_store

# ==============================================================================
# PART 1 & 2: Train 2x2x2 Factorial Ablation + Censoring Sweep HGB models
# ==============================================================================
log("--- Part 1 & 2: Training 2x2x2 Factorial + Censoring Sweep HGB models ---")
hgb_models = {}

def fit_hgb(censor_ms: int, horizon_ms: int, target_type: str):
    c_s = censor_ms / 1000.0
    h_s = horizon_ms / 1000.0
    tau_s = 0.040 if horizon_ms == 50 else 0.120
    keep = tr_rand[~(isd[tr_rand] & (dt[tr_rand] < c_s - EPS))] if censor_ms > 0 else tr_rand
    if target_type == "clf":
        ylab = (isd & (dt >= c_s - EPS) & (dt <= h_s + EPS)).astype(int)
        m = HistGradientBoostingClassifier(
            max_iter=300, max_depth=8, learning_rate=0.05, min_samples_leaf=50, random_state=42
        ).fit(X_rand[keep], ylab[keep])
        return ("clf", m, int(len(keep)), int(ylab[keep].sum()))
    else:
        ylab = np.where(isd & (dt >= c_s - EPS), np.exp(-(dt - c_s) / tau_s), 0.0)
        ylab = np.clip(ylab, 0.0, 1.0)
        m = HistGradientBoostingRegressor(
            max_iter=300, max_depth=8, learning_rate=0.05, min_samples_leaf=50, random_state=42
        ).fit(X_rand[keep], ylab[keep])
        return ("reg", m, int(len(keep)), int((ylab[keep] > 0).sum()))

factorial_specs = []
for c_ms in (0, 15):
    for h_ms in (50, 150):
        for ttype in ("clf", "reg"):
            name = f"fac_c{c_ms:02d}_h{h_ms}_{ttype}"
            t1 = time.perf_counter()
            kind, mdl, n_keep, n_pos_tr = fit_hgb(c_ms, h_ms, ttype)
            hgb_models[name] = (kind, mdl)
            factorial_specs.append({
                "name": name, "censor_ms": c_ms, "horizon_ms": h_ms,
                "tau_ms": 40 if h_ms == 50 else 120, "target_type": ttype,
                "train_windows": n_keep, "train_pos_or_nz": n_pos_tr,
            })
            log(f"  Trained {name} (n={n_keep}, pos={n_pos_tr}) in {time.perf_counter()-t1:.1f}s")

sweep_specs = []
for c_ms in (0, 5, 10, 15, 20, 30):
    for ttype in ("clf", "reg"):
        fac_alias = f"fac_c{c_ms:02d}_h150_{ttype}"
        name = f"sweep_c{c_ms:02d}_h150_{ttype}"
        if fac_alias in hgb_models:
            hgb_models[name] = hgb_models[fac_alias]
            n_keep = next(x["train_windows"] for x in factorial_specs if x["name"] == fac_alias)
            n_pos_tr = next(x["train_pos_or_nz"] for x in factorial_specs if x["name"] == fac_alias)
        else:
            t1 = time.perf_counter()
            kind, mdl, n_keep, n_pos_tr = fit_hgb(c_ms, 150, ttype)
            hgb_models[name] = (kind, mdl)
            log(f"  Trained {name} (n={n_keep}, pos={n_pos_tr}) in {time.perf_counter()-t1:.1f}s")
        sweep_specs.append({
            "name": name, "censor_ms": c_ms, "horizon_ms": 150, "target_type": ttype,
            "train_windows": n_keep, "train_pos_or_nz": n_pos_tr,
        })

# Stream random-split VAL and TEST once, scoring all HGB ablation/sweep + key bundle_rand models
bundle_model_names = [
    "HGB_binary_uncensored", "HGB_regB_censored_reg", "HGB_regB_censored_clf",
    "HSM_bin5_uncensored_local", "HSM_regB5_censored_head", "HSM_regB5_censored_local",
]
unique_hgb_names = list(dict.fromkeys([s["name"] for s in factorial_specs] + [s["name"] for s in sweep_specs]))

def stream_rand_split(split_name, shots):
    t0 = time.perf_counter()
    recs = []
    tot_ticks = 0
    for i, sh in enumerate(shots):
        sid = sh["shot_id"]; sy_i = sh["shot_y"]; td_i = sh["t_disrupt"]
        tp = pend_map.get(sid, float("nan"))
        t_ticks, S100 = S.extract_shot_1ms_features(
            sid, sy_i, td_i, tp, base_norm, extra_stats, mu12, sd12, mu_e, sd_e
        )
        tot_ticks += int(t_ticks.size)
        scores = {}
        if S100.shape[0] == 0:
            for nm in unique_hgb_names + bundle_model_names:
                scores[nm] = np.empty(0, dtype=np.float32)
        else:
            Xq = x_scaler_rand.transform(S100)
            for nm in unique_hgb_names:
                kind, mdl = hgb_models[nm]
                sc = mdl.predict_proba(Xq)[:, 1] if kind == "clf" else mdl.predict(Xq)
                scores[nm] = sc.astype(np.float32)
            # Bundle models
            scores["HGB_binary_uncensored"] = bundle_rand["hgb_bin"].predict_proba(Xq)[:, 1].astype(np.float32)
            scores["HGB_regB_censored_reg"] = bundle_rand["hgb_regB_reg"].predict(Xq).astype(np.float32)
            scores["HGB_regB_censored_clf"] = bundle_rand["hgb_regB_clf"].predict_proba(Xq)[:, 1].astype(np.float32)
            bm = bundle_rand["bin_maps"]
            scores["HSM_bin5_uncensored_local"] = np.mean(
                [S.hsm_local(m["P"], m["z_sc"].transform(S.penult(m["enc"], Xq))) for m in bm], axis=0
            ).astype(np.float32)
            rm = bundle_rand["regB_maps"]
            scores["HSM_regB5_censored_head"] = np.mean(
                [m["enc"].predict(Xq) for m in rm], axis=0
            ).astype(np.float32)
            scores["HSM_regB5_censored_local"] = np.mean(
                [S.hsm_local(m["P"], m["z_sc"].transform(S.penult(m["enc"], Xq))) for m in rm], axis=0
            ).astype(np.float32)
        recs.append({
            "shot_id": sid, "shot_y": sy_i, "t_disrupt": td_i,
            "t_ticks": t_ticks.astype(np.float64), "scores": scores,
        })
        if (i + 1) % 250 == 0 or (i + 1) == len(shots):
            log(f"  [RAND {split_name}] {i+1}/{len(shots)} shots, {tot_ticks:,} ticks ({time.perf_counter()-t0:.1f}s)")
    return recs, tot_ticks

log("Streaming Random-split VAL & TEST at 1 ms ...")
rand_val_recs, rand_val_ticks = stream_rand_split("VAL", val_shots_rand)
rand_test_recs, rand_test_ticks = stream_rand_split("TEST", test_shots_rand)

factorial_results = []
wt_stores_rand = {}
for spec in factorial_specs:
    nm = spec["name"]
    res, wts = evaluate_model_1ms(rand_val_recs, rand_test_recs, nm, ks=(3,), fprs=(0.10, 0.05))
    wt_stores_rand[nm] = wts
    r10 = res["K3"]["fpr10"]; r05 = res["K3"]["fpr05"]
    log(f"  [FAC] {nm:<20} | @10%: FPR={r10['fpr_pct']:4.1f}% MDR20={r10['mdr_20ms_pct']:5.2f}% ({r10['n_warn_ge20ms']}/429) MDR50={r10['mdr_50ms_pct']:5.2f}% WT={r10['median_wt_ms']}ms | @5%: MDR20={r05['mdr_20ms_pct']:5.2f}% ({r05['n_warn_ge20ms']}/429)")
    factorial_results.append({**spec, "metrics": res})

sweep_results = []
for spec in sweep_specs:
    nm = spec["name"]
    res, _ = evaluate_model_1ms(rand_val_recs, rand_test_recs, nm, ks=(3,), fprs=(0.10, 0.05))
    r10 = res["K3"]["fpr10"]; r05 = res["K3"]["fpr05"]
    log(f"  [SWP] {nm:<22} | @10%: FPR={r10['fpr_pct']:4.1f}% MDR20={r10['mdr_20ms_pct']:5.2f}% ({r10['n_warn_ge20ms']}/429) MDR50={r10['mdr_50ms_pct']:5.2f}% WT={r10['median_wt_ms']}ms | @5%: MDR20={r05['mdr_20ms_pct']:5.2f}%")
    sweep_results.append({**spec, "metrics": res})

bundle_check_results = {}
for nm in bundle_model_names:
    res, wts = evaluate_model_1ms(rand_val_recs, rand_test_recs, nm, ks=(3,), fprs=(0.10, 0.05))
    wt_stores_rand[nm] = wts
    bundle_check_results[nm] = res

# ==============================================================================
# PART 3: Paired Discharge-Level Bootstrap CIs (10,000 resamples, seed 42)
# ==============================================================================
log("--- Part 3: Paired Discharge-Level Bootstrap CIs (10,000 resamples, seed 42) ---")
def paired_boot_mdr20(wt_a: np.ndarray, wt_b: np.ndarray, n_boot=N_BOOT_PAIRED, seed=42):
    """Delta = MDR20(A) - MDR20(B) in percentage points (negative means A has lower MDR@20ms)."""
    a20 = np.isfinite(wt_a) & (wt_a >= 20.0)
    b20 = np.isfinite(wt_b) & (wt_b >= 20.0)
    miss_a = (~a20).astype(np.float64)
    miss_b = (~b20).astype(np.float64)
    diff_per_shot = (miss_a - miss_b) * 100.0
    delta = float(diff_per_shot.mean())
    rng = np.random.default_rng(seed)
    n = diff_per_shot.size
    idx = rng.integers(0, n, size=(n_boot, n))
    b_deltas = diff_per_shot[idx].mean(axis=1)
    lo, hi = np.percentile(b_deltas, [2.5, 97.5])
    # Two-sided bootstrap p-value (proportion crossing 0, doubled, capped at 1.0)
    p_pos = float((b_deltas >= 0.0).mean())
    p_neg = float((b_deltas <= 0.0).mean())
    p_two = min(1.0, 2.0 * min(p_pos, p_neg))
    return {
        "mdr20_A_pct": round(float(miss_a.mean()) * 100.0, 2),
        "mdr20_B_pct": round(float(miss_b.mean()) * 100.0, 2),
        "delta_A_minus_B_pp": round(delta, 2),
        "ci95_pp": [round(float(lo), 2), round(float(hi), 2)],
        "p_two_sided": round(p_two, 4),
        "n_both_warn": int((a20 & b20).sum()),
        "n_A_only_warn": int((a20 & ~b20).sum()),
        "n_B_only_warn": int((~a20 & b20).sum()),
        "n_neither_warn": int((~a20 & ~b20).sum()),
    }

paired_comparisons = [
    ("HGB_regB_censored_clf", "HSM_regB5_censored_local"),
    ("HSM_regB5_censored_local", "HSM_regB5_censored_head"),
    ("HGB_regB_censored_clf", "HGB_regB_censored_reg"),
    ("fac_c15_h150_clf", "fac_c00_h150_clf"),
    ("fac_c15_h150_reg", "fac_c00_h150_reg"),
    ("fac_c15_h50_clf", "fac_c00_h50_clf"),
    ("fac_c15_h50_reg", "fac_c00_h50_reg"),
]
paired_results = {}
for mA, mB in paired_comparisons:
    key = f"{mA}__vs__{mB}"
    paired_results[key] = {}
    for tag in ("fpr10", "fpr05"):
        _, _, wtA = wt_stores_rand[mA][(3, tag)]
        _, _, wtB = wt_stores_rand[mB][(3, tag)]
        pr = paired_boot_mdr20(wtA, wtB, n_boot=N_BOOT_PAIRED, seed=42)
        paired_results[key][tag] = pr
        log(f"  [PAIR {tag}] {mA} - {mB}: delta={pr['delta_A_minus_B_pp']:+.2f} pp, 95% CI {pr['ci95_pp']}, p={pr['p_two_sided']:.4f} (Aonly={pr['n_A_only_warn']}, Bonly={pr['n_B_only_warn']})")

# ==============================================================================
# PART 5 (while rand_test_recs is in RAM!): 70% / 80% / 90% Ip-Drop Sensitivity
# ==============================================================================
log("--- Part 5: 70% / 80% / 90% Ip-Drop Proxy Sensitivity Check ---")
dt_csv = pd.read_csv(PROC / "disrupt_times_tight.csv")
dt_map = dt_csv.set_index("shot_id").to_dict(orient="index")

# Inspect Ip drop times for all 429 random-split disruptive test shots
pos_test_recs = [r for r in rand_test_recs if r["shot_y"] == 1]
shifts_70 = []; shifts_90 = []; check_80_diff = []
ip_times_per_shot = []
for rec in pos_test_recs:
    sid = rec["shot_id"]
    td = rec["t_disrupt"]
    fp = CSV_DIR / f"{sid}.csv"
    df_ip = pd.read_csv(fp, usecols=["time", "ip"])
    t_arr = df_ip["time"].to_numpy(dtype=np.float64)
    ip_arr = np.abs(df_ip["ip"].to_numpy(dtype=np.float64))
    fin = np.isfinite(ip_arr) & np.isfinite(t_arr)
    t_arr = t_arr[fin]; ip_arr = ip_arr[fin]
    if t_arr.size < 5:
        ip_times_per_shot.append((np.nan, np.nan, np.nan))
        continue
    i_pk = int(np.argmax(ip_arr))
    ip_pk = float(ip_arr[i_pk])
    # First time after peak where |Ip| drops below (1 - drop_frac) * ip_pk
    post_t = t_arr[i_pk:]; post_ip = ip_arr[i_pk:]
    def first_drop(drop_frac):
        idx = np.flatnonzero(post_ip <= (1.0 - drop_frac) * ip_pk)
        return float(post_t[idx[0]]) if idx.size else np.nan
    t70 = first_drop(0.70)
    t80 = first_drop(0.80)
    t90 = first_drop(0.90)
    ip_times_per_shot.append((t70, t80, t90))
    if np.isfinite(t70) and np.isfinite(t80):
        shifts_70.append((t70 - t80) * 1000.0)
    if np.isfinite(t90) and np.isfinite(t80):
        shifts_90.append((t90 - t80) * 1000.0)
    row_dt = dt_map.get(sid)
    if row_dt is not None and np.isfinite(row_dt.get("t_ip_80", np.nan)) and np.isfinite(t80):
        check_80_diff.append((t80 - float(row_dt["t_ip_80"])) * 1000.0)

def pct_stats(arr):
    a = np.asarray(arr, float)
    if a.size == 0:
        return None
    return {
        "n": int(a.size),
        "median_ms": round(float(np.median(a)), 2),
        "iqr_ms": [round(float(np.percentile(a, 25)), 2), round(float(np.percentile(a, 75)), 2)],
        "mean_ms": round(float(np.mean(a)), 2),
        "p05_p95_ms": [round(float(np.percentile(a, 5)), 2), round(float(np.percentile(a, 95)), 2)],
    }

ip_sens_models = [
    "HGB_binary_uncensored", "HGB_regB_censored_clf",
    "HSM_bin5_uncensored_local", "HSM_regB5_censored_local",
]
ip_sens_eval = {}
for mname in ip_sens_models:
    tau10, _, _ = wt_stores_rand[mname][(3, "fpr10")]
    ip_sens_eval[mname] = {}
    for drop_idx, label in ((0, "drop70"), (1, "drop80"), (2, "drop90")):
        wt_list = []
        for rec, t_trip in zip(pos_test_recs, ip_times_per_shot):
            t_ref = t_trip[drop_idx]
            if not np.isfinite(t_ref):
                continue
            s = rec["scores"][mname].astype(np.float64)
            t = rec["t_ticks"]
            mk = S.trailing_min_k(s, 3)
            tk = t[2:]
            # Strictly before t_ref
            m_before = tk < t_ref
            mk_b = mk[m_before]; tk_b = tk[m_before]
            hits = np.flatnonzero(mk_b >= tau10)
            if hits.size > 0:
                wt_list.append((t_ref - tk_b[hits[0]]) * 1000.0)
            else:
                wt_list.append(np.nan)
        wt_arr = np.asarray(wt_list, float)
        det = np.isfinite(wt_arr)
        a20 = det & (wt_arr >= 20.0)
        ip_sens_eval[mname][label] = {
            "n_shots": int(wt_arr.size),
            "mdr_20ms_pct": round(float((~a20).mean()) * 100.0, 2),
            "n_warn_ge20ms": int(a20.sum()),
            "median_wt_ms": round(float(np.median(wt_arr[det])), 2) if det.any() else None,
        }
    log(f"  [IP-SENS @10%FPR] {mname:<26} 70%={ip_sens_eval[mname]['drop70']['mdr_20ms_pct']}% | 80%={ip_sens_eval[mname]['drop80']['mdr_20ms_pct']}% | 90%={ip_sens_eval[mname]['drop90']['mdr_20ms_pct']}%")

ip_sensitivity = {
    "shift_t70_minus_t80": pct_stats(shifts_70),
    "shift_t90_minus_t80": pct_stats(shifts_90),
    "verify_t80_minus_csv_tip80": pct_stats(check_80_diff),
    "models_at_val10pct_fpr": ip_sens_eval,
}
log("  [IP-SHIFT] t70-t80:", ip_sensitivity["shift_t70_minus_t80"], "| t90-t80:", ip_sensitivity["shift_t90_minus_t80"], "| t80-csv:", ip_sensitivity["verify_t80_minus_csv_tip80"])

# Free random-split streaming records before Part 4
del rand_val_recs, rand_test_recs

# ==============================================================================
# PART 4: Chronological 1 ms Streaming Evaluation (M5-M7 -> M8 -> M8/M9)
# ==============================================================================
log("--- Part 4: Chronological 1 ms Streaming Evaluation ---")
unique_shots = np.sort(np.unique(sid_all))
n_shots = len(unique_shots)
n_tr_s = int(round(0.70 * n_shots))
n_va_s = int(round(0.15 * n_shots))
tr_shots_c = set(unique_shots[:n_tr_s].tolist())
va_shots_c = set(unique_shots[n_tr_s:n_tr_s + n_va_s].tolist())
te_shots_c = set(unique_shots[n_tr_s + n_va_s:].tolist())
tr_chrono = np.flatnonzero(np.isin(sid_all, list(tr_shots_c)))
va_chrono = np.flatnonzero(np.isin(sid_all, list(va_shots_c)))
te_chrono = np.flatnonzero(np.isin(sid_all, list(te_shots_c)))

val_shots_chrono = get_split_shots(va_chrono)
test_shots_chrono = get_split_shots(te_chrono)
log(f"Chrono shots: tr={len(tr_shots_c)}, va={len(val_shots_chrono)}, te={len(test_shots_chrono)}")

x_scaler_chrono = StandardScaler().fit(S100_raw[tr_chrono])
X_chrono = x_scaler_chrono.transform(S100_raw)
keepB_c = tr_chrono[~(isd[tr_chrono] & (dt[tr_chrono] < 0.015 - EPS))]
yB = (isd & (dt >= 0.015 - EPS) & (dt <= 0.150 + EPS)).astype(int)
ysB = np.clip(np.where(isd & (dt >= 0.015 - EPS), np.exp(-(dt - 0.015) / 0.12), 0.0), 0.0, 1.0)

hsm = R.load_hsm()
def hsm_fit(Z, fit_idx, ylab):
    Ztr = np.ascontiguousarray(Z[fit_idx]); ytr = ylab[fit_idx]
    t0 = time.perf_counter()
    labels, rt, nmin, nmax, _g = hsm.hsm_python(Ztr, C_HSM, K=R.HSM_KNN, w=R.HSM_W, rho=R.HSM_RHO, seed=42)
    labels = np.asarray(labels, int)
    cents = R.centroids_of(Ztr, labels, C_HSM)
    risk, _, _ = R.laplace_risk(labels, ytr, C_HSM)
    models = []
    for c in range(C_HSM):
        m = labels == c; yc = ytr[m]
        if yc.sum() < R.MIN_POS_LOCAL or (len(yc) - yc.sum()) < R.MIN_NEG_LOCAL:
            models.append(None); continue
        models.append(LogisticRegression(C=1.0, max_iter=2000).fit(Ztr[m], yc))
    return {"cents": cents, "risk": risk, "models": models, "fit_s": time.perf_counter() - t0}

t1 = time.perf_counter()
c_hgb_bin = HistGradientBoostingClassifier(max_iter=300, max_depth=8, learning_rate=0.05, min_samples_leaf=50, random_state=42).fit(X_chrono[tr_chrono], y50[tr_chrono])
c_hgb_reg = HistGradientBoostingRegressor(max_iter=300, max_depth=8, learning_rate=0.05, min_samples_leaf=50, random_state=42).fit(X_chrono[keepB_c], ysB[keepB_c])
c_hgb_clf = HistGradientBoostingClassifier(max_iter=300, max_depth=8, learning_rate=0.05, min_samples_leaf=50, random_state=42).fit(X_chrono[keepB_c], yB[keepB_c])
log(f"Trained Chrono HGB (bin/reg/clf) in {time.perf_counter()-t1:.1f}s")

c_bin_maps = []
for s in SEEDS_5:
    hid = WIDTHS_5[s]
    t1 = time.perf_counter()
    enc = MLPClassifier(hidden_layer_sizes=hid, early_stopping=True, validation_fraction=0.1, random_state=s, max_iter=300).fit(X_chrono[tr_chrono], y50[tr_chrono])
    z_sc = StandardScaler().fit(S.penult(enc, X_chrono[tr_chrono]))
    Z_all = z_sc.transform(S.penult(enc, X_chrono))
    P = hsm_fit(Z_all, tr_chrono, y50)
    c_bin_maps.append({"seed": s, "enc": enc, "z_sc": z_sc, "P": P})
    log(f"  Chrono Bin5 s{s} {hid}: {time.perf_counter()-t1:.1f}s")

c_regB_maps = []
for s in SEEDS_5:
    hid = WIDTHS_5[s]
    t1 = time.perf_counter()
    enc = MLPRegressor(hidden_layer_sizes=hid, early_stopping=True, validation_fraction=0.1, random_state=s, max_iter=300).fit(X_chrono[keepB_c], ysB[keepB_c])
    z_sc = StandardScaler().fit(S.penult(enc, X_chrono[keepB_c]))
    Z_all = z_sc.transform(S.penult(enc, X_chrono))
    P = hsm_fit(Z_all, keepB_c, yB)
    c_regB_maps.append({"seed": s, "enc": enc, "z_sc": z_sc, "P": P})
    log(f"  Chrono RegB5 s{s} {hid}: {time.perf_counter()-t1:.1f}s")

chrono_model_names = [
    "HGB_binary_uncensored", "HGB_regB_censored_reg", "HGB_regB_censored_clf",
    "HSM_bin5_uncensored_head", "HSM_bin5_uncensored_local",
    "HSM_regB5_censored_head", "HSM_regB5_censored_local",
]

def stream_chrono_split(split_name, shots):
    t0 = time.perf_counter()
    recs = []
    tot_ticks = 0
    for i, sh in enumerate(shots):
        sid = sh["shot_id"]; sy_i = sh["shot_y"]; td_i = sh["t_disrupt"]
        tp = pend_map.get(sid, float("nan"))
        t_ticks, S100 = S.extract_shot_1ms_features(
            sid, sy_i, td_i, tp, base_norm, extra_stats, mu12, sd12, mu_e, sd_e
        )
        tot_ticks += int(t_ticks.size)
        if S100.shape[0] == 0:
            scores = {nm: np.empty(0, dtype=np.float32) for nm in chrono_model_names}
        else:
            Xq = x_scaler_chrono.transform(S100)
            scores = {
                "HGB_binary_uncensored": c_hgb_bin.predict_proba(Xq)[:, 1].astype(np.float32),
                "HGB_regB_censored_reg": c_hgb_reg.predict(Xq).astype(np.float32),
                "HGB_regB_censored_clf": c_hgb_clf.predict_proba(Xq)[:, 1].astype(np.float32),
                "HSM_bin5_uncensored_head": np.mean([m["enc"].predict_proba(Xq)[:, 1] for m in c_bin_maps], axis=0).astype(np.float32),
                "HSM_bin5_uncensored_local": np.mean([S.hsm_local(m["P"], m["z_sc"].transform(S.penult(m["enc"], Xq))) for m in c_bin_maps], axis=0).astype(np.float32),
                "HSM_regB5_censored_head": np.mean([m["enc"].predict(Xq) for m in c_regB_maps], axis=0).astype(np.float32),
                "HSM_regB5_censored_local": np.mean([S.hsm_local(m["P"], m["z_sc"].transform(S.penult(m["enc"], Xq))) for m in c_regB_maps], axis=0).astype(np.float32),
            }
        recs.append({
            "shot_id": sid, "shot_y": sy_i, "t_disrupt": td_i,
            "t_ticks": t_ticks.astype(np.float64), "scores": scores,
        })
        if (i + 1) % 250 == 0 or (i + 1) == len(shots):
            log(f"  [CHRONO {split_name}] {i+1}/{len(shots)} shots, {tot_ticks:,} ticks ({time.perf_counter()-t0:.1f}s)")
    return recs, tot_ticks

chrono_val_recs, chrono_val_ticks = stream_chrono_split("VAL", val_shots_chrono)
chrono_test_recs, chrono_test_ticks = stream_chrono_split("TEST", test_shots_chrono)

chrono_1ms_results = {}
for nm in chrono_model_names:
    res, _ = evaluate_model_1ms(chrono_val_recs, chrono_test_recs, nm, ks=(1, 3), fprs=(0.10, 0.05))
    chrono_1ms_results[nm] = res
    r10 = res["K3"]["fpr10"]; r05 = res["K3"]["fpr05"]
    log(f"  [CHRONO 1ms K3] {nm:<26} | @10%: FPR={r10['fpr_pct']:4.1f}% ({r10['n_fa']}/{r10['n_neg']}) MDR20={r10['mdr_20ms_pct']:5.2f}% ({r10['n_warn_ge20ms']}/{r10['n_pos']}) MDR50={r10['mdr_50ms_pct']:5.2f}% WT={r10['median_wt_ms']}ms | @5%: FPR={r05['fpr_pct']:4.1f}% ({r05['n_fa']}/{r05['n_neg']}) MDR20={r05['mdr_20ms_pct']:5.2f}%")

out = {
    "meta": {
        "generated_ist": datetime.now().strftime("%Y-%m-%d %H:%M:%S IST"),
        "total_runtime_s": round(time.perf_counter() - T0, 2),
        "k3_confirmation_audit": "Verified strictly causal in run_streaming_1ms_eval.py: trailing_min_k aligns to tk = t[k-1:], recording alarm at the 3rd confirming sample (2 ms span between 1st and 3rd ticks at 1 ms cadence).",
        "rand_val_ticks": rand_val_ticks,
        "rand_test_ticks": rand_test_ticks,
        "chrono_val_ticks": chrono_val_ticks,
        "chrono_test_ticks": chrono_test_ticks,
        "chrono_test_disruptive": sum(1 for s in test_shots_chrono if s["shot_y"] == 1),
        "chrono_test_nondisruptive": sum(1 for s in test_shots_chrono if s["shot_y"] == 0),
    },
    "factorial_2x2x2": factorial_results,
    "censoring_sweep": sweep_results,
    "bundle_check_1ms": bundle_check_results,
    "paired_bootstrap_10k": paired_results,
    "ip_drop_sensitivity": ip_sensitivity,
    "chronological_1ms_streaming": chrono_1ms_results,
}
OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
log("ALL V3 EXPERIMENTS COMPLETE in", out["meta"]["total_runtime_s"], "s ->", OUT_JSON)
LOGF.close()
