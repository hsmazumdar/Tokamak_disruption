#!/usr/bin/env python
"""Gap 2: HistGradientBoosting + Ensemble Metric-Adapted HSM-Cluster + 20-MLP
on BOTH Original Random Shot Split AND Chronological Shot-Number Split (M5-M7 -> M8 -> M8/M9).

Includes:
- Uncensored H=50ms binary AND Final-15ms Censored Graded (Regime B: [15, 150] ms)
- Exact validation-locked matched FPR <= 5.0% and <= 10.0% for K=1 and K=3
- Shot-level cluster bootstrap 95% CIs (1,000 resamples) for ROC-AUC, PR-AUC, MDR@20ms, median WT
- Per-window inference latency (us/win) on i9Win10
- Saves Random-split trained models to gap2_random_models.pkl for Gap 3 (1 ms streaming eval)
"""
from __future__ import annotations
import json, sys, time, warnings
from datetime import datetime
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_hsm_risk_map as R
if not Path(R.HSM_SRC).exists():
    for drv in "GDEFHIK":
        c = Path(drv + ":\\_June2026\\Clustering23072026\\HSM_MegaCluster_push\\run_experiments.py")
        if c.exists():
            R.HSM_SRC = c
            break

from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.preprocessing import StandardScaler

C_HSM = 100
SEEDS_5 = [42, 101, 202, 303, 404]
WIDTHS_5 = {42: (32, 16), 101: (48, 16), 202: (24, 16), 303: (64, 16), 404: (40, 16)}
MLP20_SEEDS = list(range(100, 120))
EPS = 1e-9
N_BOOT = 1000

LOGF = open(HERE / "hgb_and_chrono_log.txt", "w", encoding="utf-8")
def log(*a):
    s = datetime.now().strftime("%H:%M:%S") + " " + " ".join(str(x) for x in a)
    print(s, flush=True)
    LOGF.write(s + "\n")
    LOGF.flush()

T0 = time.perf_counter()
d = np.load(HERE / "enriched_features_tight_g1.npz", allow_pickle=True)
S100_raw = d["summary_enriched"].astype(np.float64)
y = d["y"].astype(int)
tr_rand, va_rand, te_rand = d["train_idx"].astype(int), d["val_idx"].astype(int), d["test_idx"].astype(int)
sid_all = d["shot_ids"].astype(int)
sy = d["shot_y"].astype(int)
t_end = d["t_end"].astype(float)
t_dis = d["t_disrupt"].astype(float)
dt = t_dis - t_end

cat = pd.read_csv(R.CATALOG)
plasma_end = dict(zip(cat["shot_id"].astype(int), cat["plasma_end_time"].astype(float)))
hsm = R.load_hsm()
log("Loaded S100:", S100_raw.shape, "HSM:", R.HSM_SRC)

# Targets
isd = sy == 1
yEarly20_100 = (isd & (dt >= 0.020 - EPS) & (dt <= 0.100 + EPS)).astype(int)
yB = (isd & (dt >= 0.015 - EPS) & (dt <= 0.150 + EPS)).astype(int)
ysB = np.where(isd & (dt >= 0.015 - EPS), np.exp(-(dt - 0.015) / 0.12), 0.0)
ysB = np.clip(ysB, 0.0, 1.0)

# Build Chronological split (oldest 70% train, next 15% val, newest 15% test)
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
log(f"Chrono split shots: {len(tr_shots_c)}/{len(va_shots_c)}/{len(te_shots_c)}, windows: {len(tr_chrono)}/{len(va_chrono)}/{len(te_chrono)}")

# ---------------- Shot Evaluation + Bootstrap CIs ----------------
def shot_structs(idx, score):
    sid = sid_all[idx]; tend = t_end[idx]; s_y = sy[idx]; td = t_dis[idx]
    order = np.lexsort((tend, sid)); sid_s = sid[order]
    bounds = np.flatnonzero(np.r_[True, sid_s[1:] != sid_s[:-1], True])
    out = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        sel = order[a:b]; s = int(sid_s[a])
        t = tend[sel]; p = np.asarray(score[sel], float)
        if int(s_y[sel[0]]) == 1:
            tdv = float(td[sel[0]])
            if not np.isfinite(tdv):
                continue
            m = t < tdv
            if not m.any():
                continue
            out.append(("d", s, t[m], p[m], tdv))
        else:
            pe = plasma_end.get(s, float("nan"))
            m = t <= pe if np.isfinite(pe) else np.ones(len(t), bool)
            if not m.any():
                continue
            out.append(("n", s, t[m], p[m], np.nan))
    return out

def records(kind, t, p, tdv, k):
    n = len(p)
    if k == 1:
        e = p; ends = np.arange(n)
    else:
        if n < k:
            return np.zeros(0), np.zeros(0)
        e = np.min(np.stack([p[i:n - k + 1 + i] for i in range(k)]), axis=0)
        ends = np.arange(k - 1, n)
    vals, wts = [], []; run = -np.inf
    for j in range(len(e)):
        if e[j] > run:
            run = e[j]; vals.append(e[j])
            wts.append((tdv - t[ends[j]]) * 1000.0 if kind == "d" else 0.0)
    return np.asarray(vals), np.asarray(wts)

def precompute(idx, score, ks=(1, 3)):
    st = shot_structs(idx, score)
    res = {}
    for k in ks:
        D, N = [], []
        for kind, s, t, p, tdv in st:
            v, w = records(kind, t, p, tdv, k)
            (D if kind == "d" else N).append((v, w))
        res[k] = (D, N)
    return res

def eval_k(pre, taus, k):
    D, N = pre[k]
    T = len(taus); n_d, n_nd = len(D), len(N)
    tp = np.zeros(T); fa = np.zeros(T)
    tp20 = np.zeros(T); tp30 = np.zeros(T)
    WT = np.full((n_d, T), np.nan)
    A20 = np.zeros((n_d, T), dtype=bool)
    for i, (v, w) in enumerate(D):
        if len(v) == 0:
            continue
        pos = np.searchsorted(v, taus, side="left")
        al = pos < len(v)
        tp += al
        WT[i, al] = w[pos[al]]
        for j in np.flatnonzero(al):
            ww = w[pos[j]:]
            if (ww >= 20.0 - 1e-6).any():
                tp20[j] += 1; A20[i, j] = True
            if (ww >= 30.0 - 1e-6).any():
                tp30[j] += 1
    for v, w in N:
        if len(v) == 0:
            continue
        fa += taus <= v[-1]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        med = np.nanmedian(WT, axis=0) if n_d else np.full(T, np.nan)
    return {"mdr": (n_d - tp) / n_d, "fpr": fa / n_nd, "med": med, "tp": tp, "fa": fa,
            "tpr20": tp20 / n_d, "tpr30": tp30 / n_d, "n_d": n_d, "n_nd": n_nd, "WT": WT, "A20": A20}

def pick_tau(ev, taus, max_fpr=0.10):
    ok = np.flatnonzero(ev["fpr"] <= max_fpr + 1e-12)
    rule = f"fpr_le_{max_fpr:.2f}"
    if ok.size == 0:
        ok = np.arange(len(taus)); rule = f"fallback_no_tau_le_{max_fpr:.2f}"
    best = min(ok, key=lambda i: (ev["mdr"][i], -(ev["med"][i] if np.isfinite(ev["med"][i]) else 0.0), taus[i]))
    return int(best), rule

def boot_shot_ci_window(te_idx, y_true_te, sc_te, n_boot=N_BOOT, seed=2026):
    """Shot-level cluster bootstrap 95% CI for window ROC-AUC and PR-AUC."""
    rng = np.random.default_rng(seed)
    sids = sid_all[te_idx]
    uniq, inv = np.unique(sids, return_inverse=True)
    # group row indices per shot
    order = np.argsort(inv, kind="mergesort")
    inv_s = inv[order]
    bounds = np.flatnonzero(np.r_[True, inv_s[1:] != inv_s[:-1], True])
    groups = [order[a:b] for a, b in zip(bounds[:-1], bounds[1:])]
    n_g = len(groups)
    aucs = np.empty(n_boot); prs = np.empty(n_boot)
    for b in range(n_boot):
        draw = rng.integers(0, n_g, size=n_g)
        idx = np.concatenate([groups[g] for g in draw])
        yb = y_true_te[idx]; sb = sc_te[idx]
        if yb.sum() == 0 or yb.sum() == len(yb):
            aucs[b] = np.nan; prs[b] = np.nan
        else:
            aucs[b] = roc_auc_score(yb, sb)
            prs[b] = average_precision_score(yb, sb)
    a_lo, a_hi = np.nanpercentile(aucs, [2.5, 97.5])
    p_lo, p_hi = np.nanpercentile(prs, [2.5, 97.5])
    return {"roc_auc_ci95": [round(float(a_lo), 4), round(float(a_hi), 4)],
            "pr_auc_ci95": [round(float(p_lo), 4), round(float(p_hi), 4)]}

def boot_shot_ci_k(wt_vec, a20_vec, n_boot=N_BOOT, seed=2026):
    """Shot-level bootstrap 95% CI for MDR@20ms and median WT over detected shots."""
    rng = np.random.default_rng(seed)
    n_d = len(wt_vec)
    idx = rng.integers(0, n_d, size=(n_boot, n_d))
    mdr20_b = 1.0 - a20_vec[idx].mean(axis=1)
    wt_b = wt_vec[idx]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        med_b = np.nanmedian(wt_b, axis=1)
    m_lo, m_hi = np.percentile(mdr20_b, [2.5, 97.5])
    fin = med_b[np.isfinite(med_b)]
    w_ci = [round(float(x), 2) for x in np.percentile(fin, [2.5, 97.5])] if fin.size else [None, None]
    return {"mdr20_ci95": [round(float(m_lo), 4), round(float(m_hi), 4)],
            "wt_median_ms_ci95": w_ci}

def eval_model(name, sv, st, va_idx, te_idx, latency_us=None):
    sv = np.asarray(sv, float); st = np.asarray(st, float)
    auc50 = float(roc_auc_score(y[te_idx], st))
    pr50 = float(average_precision_score(y[te_idx], st))
    auce = float(roc_auc_score(yEarly20_100[te_idx], st))
    pre_ = float(average_precision_score(yEarly20_100[te_idx], st))
    ci_win = boot_shot_ci_window(te_idx, y[te_idx], st)
    ci_early = boot_shot_ci_window(te_idx, yEarly20_100[te_idx], st)

    taus = R.candidate_taus(sv)
    pv, pt = precompute(va_idx, sv, (1, 3)), precompute(te_idx, st, (1, 3))
    shot_out = {}
    for k in (1, 3):
        evv = eval_k(pv, taus, k)
        evt = eval_k(pt, taus, k)
        k_out = {}
        for target_fpr, tag in ((0.05, "fpr05"), (0.10, "fpr10")):
            j, rule = pick_tau(evv, taus, max_fpr=target_fpr)
            wt = evt["WT"][:, j]
            det = wt[np.isfinite(wt)]
            rec = {
                "lock_rule": rule, "tau": float(taus[j]),
                "val_fpr": round(float(evv["fpr"][j]), 4),
                "test_fpr": round(float(evt["fpr"][j]), 4),
                "mdr_any": round(float(evt["mdr"][j]), 4),
                "mdr20": round(float(1.0 - evt["tpr20"][j]), 4),
                "mdr30": round(float(1.0 - evt["tpr30"][j]), 4),
                "wt_median_ms": round(float(np.median(det)), 2) if det.size else None,
                "wt_iqr_ms": [round(float(np.percentile(det, 25)), 2), round(float(np.percentile(det, 75)), 2)] if det.size else [None, None],
                "n_detected": int(det.size), "n_d": int(evt["n_d"]), "n_nd": int(evt["n_nd"]),
            }
            if tag == "fpr10":
                rec.update(boot_shot_ci_k(wt, evt["A20"][:, j]))
            k_out[tag] = rec
        shot_out[f"K{k}"] = k_out

    res = {
        "name": name,
        "latency_us_per_win": round(float(latency_us), 3) if latency_us is not None else None,
        "window_H50": {"roc_auc": round(auc50, 4), "pr_auc": round(pr50, 4), **ci_win},
        "window_early20_100": {"roc_auc": round(auce, 4), "pr_auc": round(pre_, 4), **ci_early},
        "shot": shot_out,
    }
    k1 = shot_out["K1"]["fpr10"]; k3 = shot_out["K3"]["fpr10"]
    k3_5 = shot_out["K3"]["fpr05"]
    log(f"  {name:<30} AUC={auc50:.4f} PR={pr50:.4f} | eAUC={auce:.4f} ePR={pre_:.4f} | "
        f"K1@10: FPR={100*k1['test_fpr']:.1f} MDR={100*k1['mdr_any']:.1f} M20={100*k1['mdr20']:.1f} WT={k1['wt_median_ms']} | "
        f"K3@10: FPR={100*k3['test_fpr']:.1f} MDR={100*k3['mdr_any']:.1f} M20={100*k3['mdr20']:.1f} WT={k3['wt_median_ms']} | "
        f"K3@05: FPR={100*k3_5['test_fpr']:.1f} M20={100*k3_5['mdr20']:.1f} | lat={res['latency_us_per_win']}us")
    return res

# ---------------- Model helpers ----------------
def penult(m, Z):
    h = np.maximum(Z @ m.coefs_[0] + m.intercepts_[0], 0.0)
    return np.maximum(h @ m.coefs_[1] + m.intercepts_[1], 0.0)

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

def hsm_local(P, Zq):
    D = R.sqdist_to_centroids(Zq, P["cents"])
    cell = np.argmin(D, axis=1)
    sc = np.empty(len(Zq), dtype=np.float64)
    for c in range(C_HSM):
        mm = cell == c
        if not mm.any():
            continue
        sc[mm] = P["risk"][c] if P["models"][c] is None else P["models"][c].predict_proba(Zq[mm])[:, 1]
    return sc

def bench_us(fn, Xq, reps=3):
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        _ = fn(Xq)
        times.append((time.perf_counter() - t0) * 1e6 / len(Xq))
    return float(np.median(times))

def run_split(split_name, tr, va, te, save_models=False):
    log(f"================ SPLIT: {split_name} (tr={len(tr)}, va={len(va)}, te={len(te)}) ================")
    # Strictly train-only standardization for this split
    x_scaler = StandardScaler().fit(S100_raw[tr])
    X = x_scaler.transform(S100_raw)
    X_te = X[te]; X_va = X[va]
    keepB = tr[~(isd[tr] & (dt[tr] < 0.015 - EPS))]

    split_results = []
    saved_bundle = {"x_scaler": x_scaler} if save_models else None

    # 1. 20-MLP (uncensored binary, 25-ch)
    t0 = time.perf_counter()
    mlps = []
    for s in MLP20_SEEDS:
        m = MLPClassifier(hidden_layer_sizes=(64, 32), early_stopping=True, validation_fraction=0.1,
                          random_state=s, max_iter=200).fit(X[tr], y[tr])
        mlps.append(m)
    log(f"  Trained 20-MLP (25-ch) in {time.perf_counter()-t0:.1f}s")
    pred_mlp20 = lambda Xq: np.mean([m.predict_proba(Xq)[:, 1] for m in mlps], axis=0)
    lat_mlp20 = bench_us(pred_mlp20, X_te, reps=2)
    split_results.append(eval_model("20MLP_25ch_uncensored", pred_mlp20(X_va), pred_mlp20(X_te), va, te, lat_mlp20))
    if save_models:
        saved_bundle["mlp20"] = mlps

    # 2. HistGradientBoosting (uncensored binary)
    t0 = time.perf_counter()
    hgb_bin = HistGradientBoostingClassifier(max_iter=300, max_depth=8, learning_rate=0.05,
                                             min_samples_leaf=50, random_state=42).fit(X[tr], y[tr])
    log(f"  Trained HGB_bin in {time.perf_counter()-t0:.1f}s")
    pred_hgb_bin = lambda Xq: hgb_bin.predict_proba(Xq)[:, 1]
    lat_hgb_bin = bench_us(pred_hgb_bin, X_te)
    split_results.append(eval_model("HGB_binary_uncensored", pred_hgb_bin(X_va), pred_hgb_bin(X_te), va, te, lat_hgb_bin))

    # 3. HistGradientBoosting (censored Regime B regressor + classifier)
    t0 = time.perf_counter()
    hgb_regB_reg = HistGradientBoostingRegressor(max_iter=300, max_depth=8, learning_rate=0.05,
                                                 min_samples_leaf=50, random_state=42).fit(X[keepB], ysB[keepB])
    hgb_regB_clf = HistGradientBoostingClassifier(max_iter=300, max_depth=8, learning_rate=0.05,
                                                  min_samples_leaf=50, random_state=42).fit(X[keepB], yB[keepB])
    log(f"  Trained HGB_regB (reg+clf) in {time.perf_counter()-t0:.1f}s")
    lat_hgb_reg = bench_us(hgb_regB_reg.predict, X_te)
    lat_hgb_clf = bench_us(lambda Xq: hgb_regB_clf.predict_proba(Xq)[:, 1], X_te)
    split_results.append(eval_model("HGB_regB_censored_reg", hgb_regB_reg.predict(X_va), hgb_regB_reg.predict(X_te), va, te, lat_hgb_reg))
    split_results.append(eval_model("HGB_regB_censored_clf", hgb_regB_clf.predict_proba(X_va)[:, 1], hgb_regB_clf.predict_proba(X_te)[:, 1], va, te, lat_hgb_clf))
    if save_models:
        saved_bundle["hgb_bin"] = hgb_bin
        saved_bundle["hgb_regB_reg"] = hgb_regB_reg
        saved_bundle["hgb_regB_clf"] = hgb_regB_clf

    # 4. 5-map Binary Uncensored Metric-Adapted HSM-Cluster
    bin_maps = []
    for s in SEEDS_5:
        hid = WIDTHS_5[s]
        t0 = time.perf_counter()
        enc = MLPClassifier(hidden_layer_sizes=hid, early_stopping=True, validation_fraction=0.1,
                            random_state=s, max_iter=300).fit(X[tr], y[tr])
        z_sc = StandardScaler().fit(penult(enc, X[tr]))
        Z_all = z_sc.transform(penult(enc, X))
        P = hsm_fit(Z_all, tr, y)
        bin_maps.append({"seed": s, "enc": enc, "z_sc": z_sc, "P": P})
        log(f"  Bin5 s{s} {hid}: total {time.perf_counter()-t0:.1f}s (HSM {P['fit_s']:.1f}s)")

    pred_bin5_head = lambda Xq: np.mean([m["enc"].predict_proba(Xq)[:, 1] for m in bin_maps], axis=0)
    pred_bin5_local = lambda Xq: np.mean([hsm_local(m["P"], m["z_sc"].transform(penult(m["enc"], Xq))) for m in bin_maps], axis=0)
    lat_b5h = bench_us(pred_bin5_head, X_te)
    lat_b5l = bench_us(pred_bin5_local, X_te)
    sv_b5h, st_b5h = pred_bin5_head(X_va), pred_bin5_head(X_te)
    sv_b5l, st_b5l = pred_bin5_local(X_va), pred_bin5_local(X_te)
    split_results.append(eval_model("HSM_bin5_uncensored_head", sv_b5h, st_b5h, va, te, lat_b5h))
    split_results.append(eval_model("HSM_bin5_uncensored_local", sv_b5l, st_b5l, va, te, lat_b5l))

    # 5. 5-map Censored Graded (Regime B) Metric-Adapted HSM-Cluster
    regB_maps = []
    for s in SEEDS_5:
        hid = WIDTHS_5[s]
        t0 = time.perf_counter()
        enc = MLPRegressor(hidden_layer_sizes=hid, early_stopping=True, validation_fraction=0.1,
                           random_state=s, max_iter=300).fit(X[keepB], ysB[keepB])
        z_sc = StandardScaler().fit(penult(enc, X[keepB]))
        Z_all = z_sc.transform(penult(enc, X))
        P = hsm_fit(Z_all, keepB, yB)
        regB_maps.append({"seed": s, "enc": enc, "z_sc": z_sc, "P": P})
        log(f"  RegB5 s{s} {hid}: total {time.perf_counter()-t0:.1f}s (HSM {P['fit_s']:.1f}s)")

    pred_r5_head = lambda Xq: np.mean([m["enc"].predict(Xq) for m in regB_maps], axis=0)
    pred_r5_local = lambda Xq: np.mean([hsm_local(m["P"], m["z_sc"].transform(penult(m["enc"], Xq))) for m in regB_maps], axis=0)
    lat_r5h = bench_us(pred_r5_head, X_te)
    lat_r5l = bench_us(pred_r5_local, X_te)
    sv_r5h, st_r5h = pred_r5_head(X_va), pred_r5_head(X_te)
    sv_r5l, st_r5l = pred_r5_local(X_va), pred_r5_local(X_te)
    split_results.append(eval_model("HSM_regB5_censored_head", sv_r5h, st_r5h, va, te, lat_r5h))
    split_results.append(eval_model("HSM_regB5_censored_local", sv_r5l, st_r5l, va, te, lat_r5l))

    # 6. Hybrid 10-map (Uncensored Bin5 + Censored RegB5, val z-score averaged)
    for tag, (sv1, st1, sv2, st2, lat) in (
        ("HSM_hybrid10_uncens+regB_head", (sv_b5h, st_b5h, sv_r5h, st_r5h, lat_b5h + lat_r5h)),
        ("HSM_hybrid10_uncens+regB_local", (sv_b5l, st_b5l, sv_r5l, st_r5l, lat_b5l + lat_r5l)),
    ):
        m1, s1_ = float(sv1.mean()), float(sv1.std()) or 1.0
        m2, s2_ = float(sv2.mean()), float(sv2.std()) or 1.0
        hv = 0.5 * ((sv1 - m1) / s1_ + (sv2 - m2) / s2_)
        ht = 0.5 * ((st1 - m1) / s1_ + (st2 - m2) / s2_)
        split_results.append(eval_model(tag, hv, ht, va, te, lat))

    if save_models:
        saved_bundle["bin_maps"] = bin_maps
        saved_bundle["regB_maps"] = regB_maps
        joblib.dump(saved_bundle, HERE / "gap2_random_models.pkl", compress=3)
        log("Saved Random-split models to gap2_random_models.pkl")

    return split_results

res_random = run_split("random", tr_rand, va_rand, te_rand, save_models=True)
res_chrono = run_split("chronological", tr_chrono, va_chrono, te_chrono, save_models=False)

out = {
    "meta": {
        "generated_ist": datetime.now().strftime("%Y-%m-%d %H:%M:%S IST"),
        "features": "enriched_features_tight_g1.npz summary_enriched (100-D, 25 channels)",
        "leak_control": "Every StandardScaler, MLP, HGB, HSM partition, local LR, and tau threshold fit strictly on train/val of each split; test untouched.",
        "n_bootstrap": N_BOOT,
        "chronological_split_info": {
            "train_shots": len(tr_shots_c), "val_shots": len(va_shots_c), "test_shots": len(te_shots_c),
            "train_windows": int(len(tr_chrono)), "val_windows": int(len(va_chrono)), "test_windows": int(len(te_chrono)),
            "train_shot_range": [int(min(tr_shots_c)), int(max(tr_shots_c))],
            "val_shot_range": [int(min(va_shots_c)), int(max(va_shots_c))],
            "test_shot_range": [int(min(te_shots_c)), int(max(te_shots_c))],
        },
        "total_runtime_s": round(time.perf_counter() - T0, 2),
    },
    "random_split": res_random,
    "chronological_split": res_chrono,
}
(HERE / "hgb_and_chrono_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
log("ALL DONE in", out["meta"]["total_runtime_s"], "s")
LOGF.close()
