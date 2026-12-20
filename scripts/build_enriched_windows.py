#!/usr/bin/env python
"""Build strictly causal enriched 50 ms trailing windows from raw MAST CSVs.
Aligned 1-to-1 with windows_50ms_tight_g1.npz (169,301 rows, exact shot splits).
All imputation medians, outlier clip bounds, and standardizers fit on train_idx ONLY.
"""
from __future__ import annotations
import json, time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd

BASE = Path(r"G:\PaperSubmissions2026\IPR_Fusion\IPR_Fusion_Paper\NewWorkMay2026")
EXP = BASE / "hsm_cluster_exp"
CSV_DIR = BASE / "data" / "mast" / "csv"
NPZ = BASE / "data" / "mast" / "processed" / "windows_50ms_tight_g1.npz"
OUT_NPZ = EXP / "enriched_features_tight_g1.npz"

EXTRA_COLS = [
    "p_rad", "v_loop_dynamic", "v_loop_static", "dn_dt",
    "beta_p", "beta_t", "rmagx", "rmagz", "a_minor",
    "t_e_core", "n_e_core", "ip_prog", "dipprog_dt",
]
N_TIME = 12
WINDOW_S = 0.050

def subsample_idx(n: int, k: int = N_TIME) -> np.ndarray:
    if n <= 1:
        return np.zeros(k, dtype=np.int64)
    return np.linspace(0, n - 1, k, dtype=np.int64)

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

def process_batch(args):
    shot_ids, row_idxs_list, t_ends_list = args
    n_c = len(EXTRA_COLS)
    usecols = ["time", "ip"] + EXTRA_COLS
    out_rows = []
    out_vals = []
    n_inv = 0
    for sid, ridxs, tends in zip(shot_ids, row_idxs_list, t_ends_list):
        fp = CSV_DIR / f"{sid}.csv"
        df = pd.read_csv(fp, usecols=usecols)
        t = df["time"].to_numpy(dtype=np.float64)
        ip = df["ip"].to_numpy(dtype=np.float64)
        fin_ip = ip[np.isfinite(ip)]
        inv = bool(fin_ip.size and float(np.nanmedian(fin_ip)) < -1e3)
        if inv:
            n_inv += 1
        raw = df[EXTRA_COLS].to_numpy(dtype=np.float64)
        if inv:
            # Flip sign-dependent current/voltage channels consistently with |Ip|
            for name in ("dipprog_dt", "v_loop_dynamic", "v_loop_static"):
                ci = EXTRA_COLS.index(name)
                raw[:, ci] = -raw[:, ci]
            ci_ip = EXTRA_COLS.index("ip_prog")
            raw[:, ci_ip] = np.abs(raw[:, ci_ip])
        # Causal forward-fill across the shot (only looks backward at each t!)
        ff = causal_ffill_2d(raw)
        n_w = len(ridxs)
        buf = np.full((n_w, N_TIME, n_c), np.nan, dtype=np.float32)
        for j, te in enumerate(tends):
            i_end = int(np.searchsorted(t, te, side="right") - 1)
            if i_end < 1:
                continue
            i_start = int(np.searchsorted(t, te - WINDOW_S, side="left"))
            i_start = max(0, min(i_start, i_end))
            sl_len = i_end - i_start + 1
            sidx = subsample_idx(sl_len, N_TIME)
            buf[j] = ff[i_start:i_end + 1][sidx].astype(np.float32)
        out_rows.append(ridxs)
        out_vals.append(buf)
    return np.concatenate(out_rows), np.concatenate(out_vals, axis=0), n_inv

def summary_from_traj(X_traj: np.ndarray) -> np.ndarray:
    """X_traj: (N, 12_time, D_chan) -> (N, 4*D) [last, mean, slope, std] per channel."""
    W = np.transpose(X_traj, (0, 2, 1)).astype(np.float64)  # (N, D, 12)
    t = np.arange(N_TIME, dtype=np.float64)
    tc = t - t.mean()
    denom = float((tc ** 2).sum())
    last = W[:, :, -1]
    mean = W.mean(axis=2)
    slope = ((W - mean[:, :, None]) * tc[None, None, :]).sum(axis=2) / denom
    std = W.std(axis=2)
    return np.concatenate([last, mean, slope, std], axis=1)

if __name__ == "__main__":
    t0 = time.perf_counter()
    d = np.load(NPZ, allow_pickle=True)
    X_base_flat = d["X"].astype(np.float32)  # (169301, 144) param-major (12 chan x 12 time)
    shot_ids = d["shot_ids"].astype(np.int64)
    t_end = d["t_end"].astype(np.float64)
    tr, va, te = d["train_idx"], d["val_idx"], d["test_idx"]
    N = len(shot_ids)

    # Group by shot
    order = np.argsort(shot_ids, kind="mergesort")
    s_sorted = shot_ids[order]
    t_sorted = t_end[order]
    bounds = np.flatnonzero(np.r_[True, s_sorted[1:] != s_sorted[:-1], True])
    shots_list = [int(s_sorted[a]) for a in bounds[:-1]]
    ridxs_list = [order[a:b] for a, b in zip(bounds[:-1], bounds[1:])]
    tends_list = [t_sorted[a:b] for a, b in zip(bounds[:-1], bounds[1:])]

    n_workers = 16
    chunks = []
    cs = (len(shots_list) + n_workers - 1) // n_workers
    for i in range(0, len(shots_list), cs):
        chunks.append((shots_list[i:i+cs], ridxs_list[i:i+cs], tends_list[i:i+cs]))

    X_extra_raw = np.empty((N, N_TIME, len(EXTRA_COLS)), dtype=np.float32)
    tot_inv = 0
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for ridxs, buf, n_inv in ex.map(process_batch, chunks):
            X_extra_raw[ridxs] = buf
            tot_inv += n_inv

    print(f"Extracted extra trajectories {X_extra_raw.shape} in {time.perf_counter()-t0:.1f}s (inverted-Ip shots: {tot_inv})", flush=True)

    # Fit train-only imputation median, [0.1%, 99.9%] clip bounds, and z-score mean/std
    stats = {}
    X_extra_norm = np.empty_like(X_extra_raw, dtype=np.float32)
    for ci, cname in enumerate(EXTRA_COLS):
        tr_vals = X_extra_raw[tr, :, ci].astype(np.float64)
        fin = tr_vals[np.isfinite(tr_vals)]
        med = float(np.median(fin))
        lo, hi = [float(x) for x in np.percentile(fin, [0.1, 99.9])]
        col = X_extra_raw[:, :, ci].astype(np.float64)
        nan_frac = float((~np.isfinite(col)).mean())
        col = np.where(np.isfinite(col), col, med)
        col = np.clip(col, lo, hi)
        tr_c = col[tr]
        mu = float(tr_c.mean())
        sd = float(tr_c.std())
        if not np.isfinite(sd) or sd < 1e-12:
            sd = 1.0
        X_extra_norm[:, :, ci] = ((col - mu) / sd).astype(np.float32)
        stats[cname] = {"train_median": med, "clip_p001": lo, "clip_p999": hi, "train_mean": mu, "train_std": sd, "nan_imputed_frac": nan_frac}

    # Base 12 trajectories: X_base_flat is (N, 12_chan, 12_time) -> transpose to (N, 12_time, 12_chan)
    X_traj_12 = np.transpose(X_base_flat.reshape(N, 12, N_TIME), (0, 2, 1)).astype(np.float32)
    X_traj_enriched = np.concatenate([X_traj_12, X_extra_norm], axis=2).astype(np.float32)

    # Summary features standardized strictly on train_idx
    S12_raw = summary_from_traj(X_traj_12)
    mu12 = S12_raw[tr].mean(axis=0); sd12 = S12_raw[tr].std(axis=0); sd12[sd12 < 1e-12] = 1.0
    summary_12 = ((S12_raw - mu12) / sd12).astype(np.float32)

    S_ext_raw = summary_from_traj(X_extra_norm)
    mu_e = S_ext_raw[tr].mean(axis=0); sd_e = S_ext_raw[tr].std(axis=0); sd_e[sd_e < 1e-12] = 1.0
    summary_extra = ((S_ext_raw - mu_e) / sd_e).astype(np.float32)
    summary_enriched = np.concatenate([summary_12, summary_extra], axis=1).astype(np.float32)

    base_channels = d["param_names"].astype(str)
    all_channels = np.array(list(base_channels) + EXTRA_COLS, dtype=object)

    # Sanity checks: zero NaNs/Infs
    assert np.isfinite(X_traj_enriched).all(), "Non-finite in X_traj_enriched!"
    assert np.isfinite(summary_enriched).all(), "Non-finite in summary_enriched!"

    np.savez(
        OUT_NPZ,
        X_traj_12=X_traj_12,
        X_traj_enriched=X_traj_enriched,
        summary_12=summary_12,
        summary_enriched=summary_enriched,
        train_idx=tr, val_idx=va, test_idx=te,
        y=d["y"].astype(np.int64),
        shot_ids=shot_ids,
        shot_y=d["shot_y"].astype(np.int64),
        t_end=t_end,
        t_disrupt=d["t_disrupt"].astype(np.float64),
        base_channels=base_channels,
        extra_channels=np.array(EXTRA_COLS, dtype=object),
        all_channels=all_channels,
    )
    meta = {
        "generated_ist": datetime.now().strftime("%Y-%m-%d %H:%M:%S IST"),
        "n_windows": int(N),
        "n_base_channels": 12,
        "n_extra_channels": len(EXTRA_COLS),
        "extra_channels": EXTRA_COLS,
        "summary_12_shape": list(summary_12.shape),
        "summary_enriched_shape": list(summary_enriched.shape),
        "X_traj_enriched_shape": list(X_traj_enriched.shape),
        "inverted_ip_shots": int(tot_inv),
        "train_only_stats": stats,
        "build_seconds": round(time.perf_counter() - t0, 2),
    }
    (EXP / "enriched_build_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Saved {OUT_NPZ} ({OUT_NPZ.stat().st_size / 1e6:.1f} MB) in {meta['build_seconds']}s")
    print("Shapes:", summary_12.shape, summary_enriched.shape, X_traj_enriched.shape)
