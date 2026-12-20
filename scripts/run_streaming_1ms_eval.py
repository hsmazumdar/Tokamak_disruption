#!/usr/bin/env python
"""Gap 3: Strictly causal 1 ms native-resolution streaming evaluation on MAST.
Calibrates all thresholds (single models + Two-Trigger OR Gates) strictly on the
full 1 ms streaming pass of the 866 random-split VAL shots, then evaluates on the
866 random-split TEST shots with 1,000-resample shot-level bootstrap 95% CIs.

Zero-leakage / strictly causal guarantees:
- Forward-fill ONLY (causal_ffill_2d) for all 25 channels (no np.interp lookahead).
- Trailing 50 ms windows at native 1 ms CSV ticks with t_end < t_disrupt.
- All normalizers/imputers/scalers/models loaded from train-only artifacts.
- All thresholds and Two-Trigger OR budgets calibrated strictly on VAL streaming pass.
"""
from __future__ import annotations
import argparse, csv, json, sys, time
from datetime import datetime
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

BASE = Path(r"G:\PaperSubmissions2026\IPR_Fusion\IPR_Fusion_Paper\NewWorkMay2026")
EXP = BASE / "hsm_cluster_exp"
CSV_DIR = BASE / "data" / "mast" / "csv"
PROC = BASE / "data" / "mast" / "processed"
CATALOG_CSV = PROC / "catalog_meta_6124.csv"
NORM_JSON = PROC / "norm_stats_mast_windows_50ms_tight_g1.json"
ENRICHED_META_JSON = EXP / "enriched_build_meta.json"
ENRICHED_NPZ = EXP / "enriched_features_tight_g1.npz"
MODELS_PKL = EXP / "gap2_random_models.pkl"
OUT_JSON = EXP / "streaming_1ms_results.json"
LOG_PATH = EXP / "streaming_1ms_log.txt"

sys.path.insert(0, str(EXP))
import run_hsm_risk_map as R

BASE_COLS = [
    "ip", "n_e", "q95", "beta_n", "li", "kappa",
    "greenwald_fraction", "dip_dt", "wmhd", "p_nbi", "sxr", "d_alpha",
]
EXTRA_COLS = [
    "p_rad", "v_loop_dynamic", "v_loop_static", "dn_dt",
    "beta_p", "beta_t", "rmagx", "rmagz", "a_minor",
    "t_e_core", "n_e_core", "ip_prog", "dipprog_dt",
]
ALL_COLS = BASE_COLS + EXTRA_COLS
N_TIME = 12
WINDOW_S = 0.050
MIN_T_END = -0.05
C_HSM = 100
KS = (1, 3, 10)
FPR_TARGETS = (0.05, 0.10)
N_BOOT = 1000

LOGF = None
def log(*a):
    s = f"{datetime.now().strftime('%H:%M:%S')} " + " ".join(str(x) for x in a)
    print(s, flush=True)
    if LOGF is not None:
        LOGF.write(s + "\n")
        LOGF.flush()

def causal_ffill_2d(arr: np.ndarray) -> np.ndarray:
    """Strictly causal forward-fill along axis 0 for a 2D array (T, C)."""
    out = arr.copy()
    T, C = out.shape
    for c in range(C):
        col = out[:, c]
        fin = np.isfinite(col)
        if fin.all() or not fin.any():
            continue
        idx = np.where(fin, np.arange(T), 0)
        np.maximum.accumulate(idx, out=idx)
        first_valid = int(np.argmax(fin))
        col[first_valid:] = col[idx[first_valid:]]
    return out

def summary_from_traj(X_traj: np.ndarray) -> np.ndarray:
    """X_traj: (N, 12_time, D_chan) -> (N, 4*D) [last, mean, slope, std] per channel."""
    W = np.transpose(X_traj, (0, 2, 1)).astype(np.float64)
    t = np.arange(N_TIME, dtype=np.float64)
    tc = t - t.mean()
    denom = float((tc ** 2).sum())
    last = W[:, :, -1]
    mean = W.mean(axis=2)
    slope = ((W - mean[:, :, None]) * tc[None, None, :]).sum(axis=2) / denom
    std = W.std(axis=2)
    return np.concatenate([last, mean, slope, std], axis=1)

def penult(m, Z: np.ndarray) -> np.ndarray:
    h = np.maximum(Z @ m.coefs_[0] + m.intercepts_[0], 0.0)
    return np.maximum(h @ m.coefs_[1] + m.intercepts_[1], 0.0)

def hsm_local(P: dict, Zq: np.ndarray) -> np.ndarray:
    D = R.sqdist_to_centroids(Zq, P["cents"])
    cell = np.argmin(D, axis=1)
    sc = np.empty(len(Zq), dtype=np.float64)
    for c in range(C_HSM):
        mm = cell == c
        if not mm.any():
            continue
        sc[mm] = P["risk"][c] if P["models"][c] is None else P["models"][c].predict_proba(Zq[mm])[:, 1]
    return sc

def load_plasma_end_map() -> dict[int, float]:
    out = {}
    with open(CATALOG_CSV, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            try:
                sid = int(float(row["shot_id"]))
            except Exception:
                continue
            v = row.get("plasma_end_time", "")
            try:
                out[sid] = float(v) if v not in ("", None) else float("nan")
            except Exception:
                out[sid] = float("nan")
    return out

def load_train_summary_stats():
    """Exact train-only summary standardizers matching build_enriched_windows.py."""
    d = np.load(ENRICHED_NPZ, allow_pickle=True)
    tr = d["train_idx"]
    X12_tr = d["X_traj_12"][tr]
    Xext_tr = d["X_traj_enriched"][tr, :, 12:]
    S12_raw = summary_from_traj(X12_tr)
    mu12 = S12_raw.mean(axis=0); sd12 = S12_raw.std(axis=0); sd12[sd12 < 1e-12] = 1.0
    Sext_raw = summary_from_traj(Xext_tr)
    mu_e = Sext_raw.mean(axis=0); sd_e = Sext_raw.std(axis=0); sd_e[sd_e < 1e-12] = 1.0

    # Unique shot metadata for val and test splits
    def get_split_shots(idx):
        sids = d["shot_ids"][idx]
        sy = d["shot_y"][idx]
        td = d["t_disrupt"][idx]
        uniq, first = np.unique(sids, return_index=True)
        return [
            {"shot_id": int(uniq[i]), "shot_y": int(sy[first[i]]), "t_disrupt": float(td[first[i]])}
            for i in range(len(uniq))
        ]

    val_shots = get_split_shots(d["val_idx"])
    test_shots = get_split_shots(d["test_idx"])
    return mu12, sd12, mu_e, sd_e, val_shots, test_shots

def extract_shot_1ms_features(
    shot_id: int,
    shot_y: int,
    t_disrupt: float,
    t_pend: float,
    base_norm: dict,
    extra_stats: dict,
    mu12: np.ndarray,
    sd12: np.ndarray,
    mu_e: np.ndarray,
    sd_e: np.ndarray,
):
    """Return (t_ticks, S100_raw) at native 1 ms resolution, strictly causal."""
    fp = CSV_DIR / f"{shot_id}.csv"
    df = pd.read_csv(fp, usecols=["time"] + ALL_COLS)
    t = df["time"].to_numpy(dtype=np.float64)
    if t.size < 2:
        return np.empty(0, dtype=np.float64), np.empty((0, 100), dtype=np.float32)

    raw_base = df[BASE_COLS].to_numpy(dtype=np.float64)
    raw_extra = df[EXTRA_COLS].to_numpy(dtype=np.float64)

    # Pre-programmed shot polarity convention (matches build_mast_windows + build_enriched_windows)
    ip = raw_base[:, 0]
    fin_ip = ip[np.isfinite(ip)]
    inv = bool(fin_ip.size and float(np.nanmedian(fin_ip)) < -1e3)
    raw_base[:, 0] = np.abs(ip)
    if inv:
        raw_base[:, BASE_COLS.index("dip_dt")] = -raw_base[:, BASE_COLS.index("dip_dt")]
        for cname in ("dipprog_dt", "v_loop_dynamic", "v_loop_static"):
            ci = EXTRA_COLS.index(cname)
            raw_extra[:, ci] = -raw_extra[:, ci]
        ci_ip = EXTRA_COLS.index("ip_prog")
        raw_extra[:, ci_ip] = np.abs(raw_extra[:, ci_ip])

    # Strictly causal forward-fill ONLY (no future interpolation)
    ff_base = causal_ffill_2d(raw_base)
    ff_extra = causal_ffill_2d(raw_extra)

    # Normalize base 12 channels (nan_fill=0.0 matching vectorize_slice, then train mean/std)
    base_norm_arr = np.empty_like(ff_base, dtype=np.float32)
    for ci, cname in enumerate(BASE_COLS):
        col = np.where(np.isfinite(ff_base[:, ci]), ff_base[:, ci], 0.0)
        mu = base_norm[cname]["mean"]
        sd = base_norm[cname]["std"] or 1.0
        base_norm_arr[:, ci] = ((col - mu) / sd).astype(np.float32)

    # Normalize extra 13 channels (train median impute, train [0.1%, 99.9%] clip, train mean/std)
    extra_norm_arr = np.empty_like(ff_extra, dtype=np.float32)
    for ci, cname in enumerate(EXTRA_COLS):
        st = extra_stats[cname]
        col = np.where(np.isfinite(ff_extra[:, ci]), ff_extra[:, ci], st["train_median"])
        col = np.clip(col, st["clip_p001"], st["clip_p999"])
        sd = st["train_std"] if (np.isfinite(st["train_std"]) and st["train_std"] >= 1e-12) else 1.0
        extra_norm_arr[:, ci] = ((col - st["train_mean"]) / sd).astype(np.float32)

    # Eligible native 1 ms ticks: strictly causal trailing 50 ms window
    t_lo = max(MIN_T_END, float(t[0]) + WINDOW_S)
    if shot_y == 1:
        t_hi = float(t_disrupt) - 1e-9
    else:
        t_hi = float(t_pend) if np.isfinite(t_pend) else float(t[-1])
        t_hi = min(t_hi, float(t[-1]))

    i_ends = np.flatnonzero((t >= t_lo - 1e-12) & (t <= t_hi + 1e-12))
    if shot_y == 1:
        i_ends = i_ends[t[i_ends] < float(t_disrupt)]
    if i_ends.size == 0:
        return np.empty(0, dtype=np.float64), np.empty((0, 100), dtype=np.float32)

    i_starts = np.searchsorted(t, t[i_ends] - WINDOW_S, side="left")
    i_starts = np.clip(i_starts, 0, i_ends)
    valid = (i_ends - i_starts + 1) >= 2
    i_ends = i_ends[valid]
    i_starts = i_starts[valid]
    if i_ends.size == 0:
        return np.empty(0, dtype=np.float64), np.empty((0, 100), dtype=np.float32)

    # Vectorized 12-point linear subsampling matching subsample_indices(n, 12)
    lens = (i_ends - i_starts + 1)[:, None]  # (M, 1)
    frac = np.linspace(0.0, 1.0, N_TIME)[None, :]  # (1, 12)
    rel = ((lens - 1) * frac).astype(np.int64)
    idx_2d = i_starts[:, None] + rel  # (M, 12)

    X12 = base_norm_arr[idx_2d]      # (M, 12, 12)
    Xext = extra_norm_arr[idx_2d]    # (M, 12, 13)

    S12 = ((summary_from_traj(X12) - mu12) / sd12).astype(np.float32)
    Sext = ((summary_from_traj(Xext) - mu_e) / sd_e).astype(np.float32)
    S100 = np.concatenate([S12, Sext], axis=1).astype(np.float32)
    return t[i_ends], S100

def trailing_min_k(arr: np.ndarray, k: int) -> np.ndarray:
    """For each tick i >= k-1, min(arr[i-k+1 : i+1]). Returns length len(arr)-(k-1) aligned to tick i >= k-1."""
    if k <= 1:
        return arr
    if arr.size < k:
        return np.empty(0, dtype=np.float64)
    # Sliding window view -> exact trailing K-tick minimum
    from numpy.lib.stride_tricks import sliding_window_view
    return sliding_window_view(arr, k).min(axis=1)

def score_all_models(bundle: dict, S100_raw: np.ndarray) -> dict[str, np.ndarray]:
    if S100_raw.shape[0] == 0:
        names = [
            "20MLP_25ch_uncensored", "HGB_binary_uncensored",
            "HGB_regB_censored_reg", "HGB_regB_censored_clf",
            "HSM_bin5_uncensored_head", "HSM_bin5_uncensored_local",
            "HSM_regB5_censored_head", "HSM_regB5_censored_local",
        ]
        return {k: np.empty(0, dtype=np.float64) for k in names}
    Xq = bundle["x_scaler"].transform(S100_raw)
    out = {}
    out["20MLP_25ch_uncensored"] = np.mean([m.predict_proba(Xq)[:, 1] for m in bundle["mlp20"]], axis=0)
    out["HGB_binary_uncensored"] = bundle["hgb_bin"].predict_proba(Xq)[:, 1]
    out["HGB_regB_censored_reg"] = bundle["hgb_regB_reg"].predict(Xq)
    out["HGB_regB_censored_clf"] = bundle["hgb_regB_clf"].predict_proba(Xq)[:, 1]

    bm = bundle["bin_maps"]
    out["HSM_bin5_uncensored_head"] = np.mean([m["enc"].predict_proba(Xq)[:, 1] for m in bm], axis=0)
    out["HSM_bin5_uncensored_local"] = np.mean(
        [hsm_local(m["P"], m["z_sc"].transform(penult(m["enc"], Xq))) for m in bm], axis=0
    )

    rm = bundle["regB_maps"]
    out["HSM_regB5_censored_head"] = np.mean([m["enc"].predict(Xq) for m in rm], axis=0)
    out["HSM_regB5_censored_local"] = np.mean(
        [hsm_local(m["P"], m["z_sc"].transform(penult(m["enc"], Xq))) for m in rm], axis=0
    )
    return out

def stream_split(
    split_name: str,
    shots: list[dict],
    pend_map: dict[int, float],
    bundle: dict,
    base_norm: dict,
    extra_stats: dict,
    mu12: np.ndarray,
    sd12: np.ndarray,
    mu_e: np.ndarray,
    sd_e: np.ndarray,
):
    """Stream all shots in a split, returning compact per-shot arrays for all models and K in KS."""
    t0 = time.perf_counter()
    model_names = [
        "20MLP_25ch_uncensored", "HGB_binary_uncensored",
        "HGB_regB_censored_reg", "HGB_regB_censored_clf",
        "HSM_bin5_uncensored_head", "HSM_bin5_uncensored_local",
        "HSM_regB5_censored_head", "HSM_regB5_censored_local",
    ]
    # Store per-shot: shot_y, t_disrupt, t_ticks, and per-model float32 score vector
    # 866 shots * ~500 ticks * 8 models * 4 bytes ~ 14 MB total! Super tiny in RAM!
    shot_records = []
    tot_ticks = 0
    zero_tick_shots = 0
    for i, sh in enumerate(shots):
        sid = sh["shot_id"]
        sy = sh["shot_y"]
        td = sh["t_disrupt"]
        tp = pend_map.get(sid, float("nan"))
        t_ticks, S100 = extract_shot_1ms_features(
            sid, sy, td, tp, base_norm, extra_stats, mu12, sd12, mu_e, sd_e
        )
        n_tk = int(t_ticks.size)
        tot_ticks += n_tk
        if n_tk == 0:
            zero_tick_shots += 1
        sc = score_all_models(bundle, S100)
        shot_records.append({
            "shot_id": sid,
            "shot_y": sy,
            "t_disrupt": td,
            "t_ticks": t_ticks.astype(np.float64),
            "scores": {m: sc[m].astype(np.float32) for m in model_names},
        })
        if (i + 1) % 200 == 0 or (i + 1) == len(shots):
            log(f"  [{split_name}] {i+1}/{len(shots)} shots, {tot_ticks:,} ticks ({time.perf_counter()-t0:.1f}s)")
    return shot_records, tot_ticks, zero_tick_shots

def precompute_k_series(shot_records: list[dict], model_name: str, k: int):
    """For each shot, precompute trailing-min-k score array and aligned timestamps."""
    neg_max = []
    pos_list = []
    for rec in shot_records:
        s = rec["scores"][model_name].astype(np.float64)
        t = rec["t_ticks"]
        mk = trailing_min_k(s, k)
        tk = t[k - 1:] if k > 1 else t
        if rec["shot_y"] == 0:
            neg_max.append(float(mk.max()) if mk.size else -np.inf)
        else:
            pos_list.append((mk, tk, rec["t_disrupt"]))
    return np.asarray(neg_max, dtype=np.float64), pos_list

def pick_tau_single(neg_max_val: np.ndarray, target_fpr: float) -> float:
    """Smallest threshold tau on val such that mean(neg_max_val >= tau) <= target_fpr."""
    n = neg_max_val.size
    # Allowed false alarms: floor(target_fpr * n)
    allowed = int(np.floor(target_fpr * n + 1e-12))
    s = np.sort(neg_max_val)[::-1]  # descending
    if allowed <= 0:
        return float(s[0]) + 1e-9
    if allowed >= n:
        return -np.inf
    # If s[allowed-1] > s[allowed], midpoint gives strictly <= allowed false alarms
    # If tied, step just above s[allowed] so strictly <= allowed
    if s[allowed - 1] > s[allowed]:
        return float(0.5 * (s[allowed - 1] + s[allowed]))
    return float(np.nextafter(s[allowed], np.inf))

def eval_single_with_boot(neg_max_te: np.ndarray, pos_list_te: list, tau: float, seed: int = 2026):
    fa_vec = (neg_max_te >= tau).astype(np.float64)
    n_pos = len(pos_list_te)
    wt_vec = np.full(n_pos, np.nan, dtype=np.float64)
    for i, (mk, tk, td) in enumerate(pos_list_te):
        if mk.size == 0:
            continue
        hits = np.flatnonzero(mk >= tau)
        if hits.size > 0:
            wt_vec[i] = (td - tk[hits[0]]) * 1000.0
    return summarize_vecs_with_boot(fa_vec, wt_vec, seed=seed)

def summarize_vecs_with_boot(fa_vec: np.ndarray, wt_vec: np.ndarray, seed: int = 2026):
    det = np.isfinite(wt_vec)
    a20 = det & (wt_vec >= 20.0)
    a30 = det & (wt_vec >= 30.0)

    fpr = float(fa_vec.mean()) * 100.0
    mdr_any = float((~det).mean()) * 100.0
    mdr20 = float((~a20).mean()) * 100.0
    mdr30 = float((~a30).mean()) * 100.0
    wts = wt_vec[det]
    med_wt = float(np.median(wts)) if wts.size else float("nan")
    iqr_wt = float(np.percentile(wts, 75) - np.percentile(wts, 25)) if wts.size else float("nan")

    rng = np.random.default_rng(seed)
    n_neg = fa_vec.size
    n_pos = wt_vec.size
    b_fpr = np.empty(N_BOOT); b_mdr = np.empty(N_BOOT)
    b_m20 = np.empty(N_BOOT); b_m30 = np.empty(N_BOOT)
    b_wt = np.empty(N_BOOT)
    for b in range(N_BOOT):
        in_ = rng.integers(0, n_neg, size=n_neg)
        ip_ = rng.integers(0, n_pos, size=n_pos)
        b_fpr[b] = fa_vec[in_].mean() * 100.0
        wb = wt_vec[ip_]
        db = np.isfinite(wb)
        b_mdr[b] = (~db).mean() * 100.0
        b_m20[b] = (~(db & (wb >= 20.0))).mean() * 100.0
        b_m30[b] = (~(db & (wb >= 30.0))).mean() * 100.0
        b_wt[b] = np.median(wb[db]) if db.any() else np.nan

    ci = lambda a: [round(float(np.nanpercentile(a, 2.5)), 2), round(float(np.nanpercentile(a, 97.5)), 2)]
    return {
        "fpr_pct": round(fpr, 2),
        "fpr_ci95": ci(b_fpr),
        "mdr_any_pct": round(mdr_any, 2),
        "mdr_any_ci95": ci(b_mdr),
        "mdr_20ms_pct": round(mdr20, 2),
        "mdr_20ms_ci95": ci(b_m20),
        "mdr_30ms_pct": round(mdr30, 2),
        "mdr_30ms_ci95": ci(b_m30),
        "median_wt_ms": round(med_wt, 2) if np.isfinite(med_wt) else None,
        "median_wt_ci95": ci(b_wt) if np.isfinite(med_wt) else None,
        "iqr_wt_ms": round(iqr_wt, 2) if np.isfinite(iqr_wt) else None,
        "n_neg_shots": int(n_neg),
        "n_pos_shots": int(n_pos),
        "n_detected": int(det.sum()),
        "n_detected_ge20ms": int(a20.sum()),
        "n_detected_ge30ms": int(a30.sum()),
    }

def calibrate_and_eval_or_gate(
    val_records: list[dict],
    test_records: list[dict],
    early_model: str,
    late_model: str,
    k: int,
    target_fpr: float,
    seed: int = 2026,
):
    """Calibrate Two-Trigger OR Gate (early >= tau_e OR late >= tau_l) strictly on VAL, eval on TEST."""
    neg_e_v, pos_e_v = precompute_k_series(val_records, early_model, k)
    neg_l_v, pos_l_v = precompute_k_series(val_records, late_model, k)
    n_neg_v = neg_e_v.size
    allowed_v = int(np.floor(target_fpr * n_neg_v + 1e-12))

    # Candidate early-branch FPR shares from 0% to target_fpr in 40 steps
    shares = np.linspace(0.0, target_fpr, 41)
    best = None
    for f_e in shares:
        tau_e = pick_tau_single(neg_e_v, float(f_e)) if f_e > 0 else float(np.max(neg_e_v) + 1.0)
        fa_e = neg_e_v >= tau_e
        rem_allowed = allowed_v - int(fa_e.sum())
        if rem_allowed < 0:
            continue
        # Among val non-disruptive shots NOT already triggered by early branch,
        # pick tau_l so at most rem_allowed additional shots fire
        rem_scores = neg_l_v[~fa_e]
        if rem_allowed == 0:
            tau_l = float(np.max(rem_scores) + 1e-6) if rem_scores.size else np.inf
        elif rem_allowed >= rem_scores.size:
            tau_l = -np.inf
        else:
            s = np.sort(rem_scores)[::-1]
            if s[rem_allowed - 1] > s[rem_allowed]:
                tau_l = float(0.5 * (s[rem_allowed - 1] + s[rem_allowed]))
            else:
                tau_l = float(np.nextafter(s[rem_allowed], np.inf))

        comb_fa_v = (neg_e_v >= tau_e) | (neg_l_v >= tau_l)
        if int(comb_fa_v.sum()) > allowed_v:
            continue

        # Score on val disruptive shots: minimize MDR@20ms, tie-break by MDR(any)
        n_pos_v = len(pos_e_v)
        n_a20 = 0; n_det = 0
        for i in range(n_pos_v):
            me, te, td = pos_e_v[i]
            ml, tl, _ = pos_l_v[i]
            he = np.flatnonzero(me >= tau_e)
            hl = np.flatnonzero(ml >= tau_l)
            t_al = np.inf
            if he.size:
                t_al = min(t_al, te[he[0]])
            if hl.size:
                t_al = min(t_al, tl[hl[0]])
            if np.isfinite(t_al):
                n_det += 1
                if (td - t_al) * 1000.0 >= 20.0:
                    n_a20 += 1
        mdr20_v = 1.0 - n_a20 / n_pos_v
        mdr_v = 1.0 - n_det / n_pos_v
        # Balanced objective: prioritize low MDR@20ms AND low MDR(any)
        # Specifically: minimize (mdr20_v + 0.5 * mdr_v) so we keep strong early warning AND catch late crashes
        key = (round(mdr20_v + 0.5 * mdr_v, 6), round(mdr20_v, 6), round(mdr_v, 6))
        if best is None or key < best[0]:
            best = (key, tau_e, tau_l, float(f_e), float(comb_fa_v.mean()) * 100.0, mdr20_v * 100.0, mdr_v * 100.0)

    _, tau_e, tau_l, f_e_chosen, val_fpr, val_m20, val_mdr = best

    # Evaluate frozen (tau_e, tau_l) on TEST streaming pass
    neg_e_t, pos_e_t = precompute_k_series(test_records, early_model, k)
    neg_l_t, pos_l_t = precompute_k_series(test_records, late_model, k)
    fa_vec = ((neg_e_t >= tau_e) | (neg_l_t >= tau_l)).astype(np.float64)
    n_pos_t = len(pos_e_t)
    wt_vec = np.full(n_pos_t, np.nan, dtype=np.float64)
    n_early_first = 0; n_late_first = 0
    for i in range(n_pos_t):
        me, te, td = pos_e_t[i]
        ml, tl, _ = pos_l_t[i]
        he = np.flatnonzero(me >= tau_e)
        hl = np.flatnonzero(ml >= tau_l)
        t_e = te[he[0]] if he.size else np.inf
        t_l = tl[hl[0]] if hl.size else np.inf
        t_al = min(t_e, t_l)
        if np.isfinite(t_al):
            wt_vec[i] = (td - t_al) * 1000.0
            if t_e <= t_l:
                n_early_first += 1
            else:
                n_late_first += 1

    res = summarize_vecs_with_boot(fa_vec, wt_vec, seed=seed)
    res["tau_early"] = float(tau_e)
    res["tau_late"] = float(tau_l)
    res["val_early_fpr_share"] = round(f_e_chosen * 100.0, 2)
    res["val_fpr_pct"] = round(val_fpr, 2)
    res["val_mdr_20ms_pct"] = round(val_m20, 2)
    res["val_mdr_any_pct"] = round(val_mdr, 2)
    res["test_triggered_early_first"] = int(n_early_first)
    res["test_triggered_late_first"] = int(n_late_first)
    return res

def main():
    global LOGF
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true", help="Quick 10-shot alignment check")
    args = ap.parse_args()

    LOGF = open(LOG_PATH, "w", encoding="utf-8")
    t_all = time.perf_counter()
    log("Loading train-only stats, catalog plasma_end_time, and gap2_random_models.pkl ...")
    base_norm = json.loads(NORM_JSON.read_text(encoding="utf-8"))
    extra_stats = json.loads(ENRICHED_META_JSON.read_text(encoding="utf-8"))["train_only_stats"]
    pend_map = load_plasma_end_map()
    mu12, sd12, mu_e, sd_e, val_shots, test_shots = load_train_summary_stats()
    bundle = joblib.load(MODELS_PKL)
    log(f"Loaded bundle keys={list(bundle.keys())}; val_shots={len(val_shots)}, test_shots={len(test_shots)}")

    if args.verify:
        # Verify feature extraction against enriched_features_tight_g1.npz on 10 val shots
        d = np.load(ENRICHED_NPZ, allow_pickle=True)
        va = d["val_idx"]
        sids_va = d["shot_ids"][va]
        tend_va = d["t_end"][va]
        S100_va = d["summary_enriched"][va]
        max_diffs_ext = []
        max_diffs_base = []
        for sh in val_shots[:10]:
            sid = sh["shot_id"]
            t_tk, S100_st = extract_shot_1ms_features(
                sid, sh["shot_y"], sh["t_disrupt"], pend_map.get(sid, float("nan")),
                base_norm, extra_stats, mu12, sd12, mu_e, sd_e
            )
            sel = np.flatnonzero(sids_va == sid)
            for idx_r in sel:
                te = tend_va[idx_r]
                j = int(np.argmin(np.abs(t_tk - te)))
                if abs(t_tk[j] - te) < 1e-4:
                    diff = np.abs(S100_st[j] - S100_va[idx_r])
                    max_diffs_base.append(float(diff[:48].max()))
                    max_diffs_ext.append(float(diff[48:].max()))
        log(f"VERIFY 10 val shots ({len(max_diffs_ext)} matched windows):")
        log(f"  Extra 52-D (causal ffill in both) median max-abs-diff = {np.median(max_diffs_ext):.6f}, p95 = {np.percentile(max_diffs_ext, 95):.6f}")
        log(f"  Base  48-D (causal ffill vs np.interp) median max-abs-diff = {np.median(max_diffs_base):.6f}, p95 = {np.percentile(max_diffs_base, 95):.6f}")
        return

    log("Streaming 866 VAL shots at 1 ms native resolution ...")
    val_records, val_ticks, val_zero = stream_split(
        "VAL", val_shots, pend_map, bundle, base_norm, extra_stats, mu12, sd12, mu_e, sd_e
    )
    log(f"VAL done: {val_ticks:,} ticks across {len(val_records)} shots (zero-tick={val_zero})")

    log("Streaming 866 TEST shots at 1 ms native resolution ...")
    test_records, test_ticks, test_zero = stream_split(
        "TEST", test_shots, pend_map, bundle, base_norm, extra_stats, mu12, sd12, mu_e, sd_e
    )
    log(f"TEST done: {test_ticks:,} ticks across {len(test_records)} shots (zero-tick={test_zero})")

    model_names = [
        "20MLP_25ch_uncensored", "HGB_binary_uncensored",
        "HGB_regB_censored_reg", "HGB_regB_censored_clf",
        "HSM_bin5_uncensored_head", "HSM_bin5_uncensored_local",
        "HSM_regB5_censored_head", "HSM_regB5_censored_local",
    ]

    results = {
        "generated_ist": datetime.now().strftime("%Y-%m-%d %H:%M:%S IST"),
        "protocol": {
            "resolution": "1 ms native CSV ticks",
            "window_ms": 50.0,
            "causal_fill": "strictly causal forward-fill (no np.interp lookahead)",
            "calibration": "strictly on 866 random-split VAL shots full 1 ms streaming pass",
            "evaluation": "866 random-split TEST shots full 1 ms streaming pass",
            "ks": list(KS),
            "fpr_targets_pct": [int(f * 100) for f in FPR_TARGETS],
            "bootstrap_resamples": N_BOOT,
        },
        "streaming_counts": {
            "val_shots": len(val_records),
            "val_ticks": int(val_ticks),
            "val_zero_tick_shots": int(val_zero),
            "test_shots": len(test_records),
            "test_ticks": int(test_ticks),
            "test_zero_tick_shots": int(test_zero),
            "total_ticks": int(val_ticks + test_ticks),
        },
        "models": {},
        "two_trigger_or_gates": {},
    }

    # Evaluate single models
    for m in model_names:
        results["models"][m] = {}
        for k in KS:
            neg_v, _ = precompute_k_series(val_records, m, k)
            neg_t, pos_t = precompute_k_series(test_records, m, k)
            k_key = f"K{k}"
            results["models"][m][k_key] = {}
            for tfpr in FPR_TARGETS:
                tau = pick_tau_single(neg_v, tfpr)
                val_fpr = float((neg_v >= tau).mean()) * 100.0
                ev = eval_single_with_boot(neg_t, pos_t, tau, seed=2026)
                ev["tau"] = float(tau)
                ev["val_fpr_pct"] = round(val_fpr, 2)
                f_key = f"FPR{int(tfpr*100):02d}"
                results["models"][m][k_key][f_key] = ev
        r10 = results["models"][m]["K3"]["FPR10"]
        r05 = results["models"][m]["K3"]["FPR05"]
        log(f"  {m:28s} | K3@10: FPR={r10['fpr_pct']:4.1f}% MDR={r10['mdr_any_pct']:4.1f}% M20={r10['mdr_20ms_pct']:4.1f}% M30={r10['mdr_30ms_pct']:4.1f}% WT={r10['median_wt_ms']}ms | K3@05: FPR={r05['fpr_pct']:4.1f}% MDR={r05['mdr_any_pct']:4.1f}% M20={r05['mdr_20ms_pct']:4.1f}%")

    # Evaluate Two-Trigger OR Gates (HSM + HGB apples-to-apples)
    or_specs = [
        ("TwoTrigger_OR_HSM_local", "HSM_regB5_censored_local", "HSM_bin5_uncensored_local"),
        ("TwoTrigger_OR_HSM_head", "HSM_regB5_censored_head", "HSM_bin5_uncensored_head"),
        ("TwoTrigger_OR_HGB_clf+bin", "HGB_regB_censored_clf", "HGB_binary_uncensored"),
        ("TwoTrigger_OR_HGB_reg+bin", "HGB_regB_censored_reg", "HGB_binary_uncensored"),
    ]
    for gname, early_m, late_m in or_specs:
        results["two_trigger_or_gates"][gname] = {"early_model": early_m, "late_model": late_m}
        for k in KS:
            k_key = f"K{k}"
            results["two_trigger_or_gates"][gname][k_key] = {}
            for tfpr in FPR_TARGETS:
                f_key = f"FPR{int(tfpr*100):02d}"
                ev = calibrate_and_eval_or_gate(val_records, test_records, early_m, late_m, k, tfpr, seed=2026)
                results["two_trigger_or_gates"][gname][k_key][f_key] = ev
        r10 = results["two_trigger_or_gates"][gname]["K3"]["FPR10"]
        r05 = results["two_trigger_or_gates"][gname]["K3"]["FPR05"]
        log(f"  {gname:28s} | K3@10: FPR={r10['fpr_pct']:4.1f}% MDR={r10['mdr_any_pct']:4.1f}% M20={r10['mdr_20ms_pct']:4.1f}% M30={r10['mdr_30ms_pct']:4.1f}% WT={r10['median_wt_ms']}ms | K3@05: FPR={r05['fpr_pct']:4.1f}% MDR={r05['mdr_any_pct']:4.1f}% M20={r05['mdr_20ms_pct']:4.1f}%")

    results["elapsed_seconds"] = round(time.perf_counter() - t_all, 1)
    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    log(f"Saved {OUT_JSON} in {results['elapsed_seconds']}s")

if __name__ == "__main__":
    main()
