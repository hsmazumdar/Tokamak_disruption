#!/usr/bin/env python
"""Experiment 2: Bank of Coupled Dynamical Equations (dx/dt = f_m(x) + HSM-Cluster)
on both 12-signal and enriched 25-signal MAST causal trajectories, plus fusion with
Enriched Metric-Adapted HSM-Cluster.

Leak control:
- Derivative scaling, HSM partitions, dynamical equations (A_m, b_m), equation risk labels (p_m, g_m),
  high/low-risk equation sets, and residual LR readout fit on train_idx ONLY.
- Softmax temperature T, fusion weight alpha, z-score stats, and alarm thresholds tau fit on val_idx ONLY.
- test_idx scored once per configuration.
"""
from __future__ import annotations
import json, sys, time, warnings
from datetime import datetime
from pathlib import Path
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

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

LOGF = open(HERE / "dynamical_bank_log.txt", "w", encoding="utf-8")
def log(*a):
    s = datetime.now().strftime("%H:%M:%S") + " " + " ".join(str(x) for x in a)
    print(s, flush=True); LOGF.write(s + "\n"); LOGF.flush()

T0 = time.perf_counter()
d = np.load(HERE / "enriched_features_tight_g1.npz", allow_pickle=True)
ens = np.load(HERE / "enriched_ensemble_scores.npz", allow_pickle=True)

tr, va, te = d["train_idx"], d["val_idx"], d["test_idx"]
y = d["y"].astype(int)
t_end = d["t_end"].astype(float); t_dis = d["t_disrupt"].astype(float); shot_y = d["shot_y"].astype(int)
dt_dis = t_dis - t_end
ys = np.clip(np.where((shot_y == 1) & np.isfinite(dt_dis), np.exp(-np.clip(dt_dis, 0.0, None) / 0.10), 0.0), 0.0, 1.0)

cat = pd.read_csv(R.CATALOG)
plasma_end = dict(zip(cat["shot_id"].astype(int), cat["plasma_end_time"].astype(float)))
hsm = R.load_hsm()

# ---- Fast vectorized shot evaluation (K=1, 2, 3) ----
def shot_structs(idx, score):
    sid = d["shot_ids"][idx]; tend = d["t_end"][idx]; sy = d["shot_y"][idx]; td = d["t_disrupt"][idx]
    order = np.lexsort((tend, sid)); sid_s = sid[order]
    bounds = np.flatnonzero(np.r_[True, sid_s[1:] != sid_s[:-1], True])
    out = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        sel = order[a:b]; s = int(sid_s[a])
        t = tend[sel].astype(float); p = np.asarray(score[sel], float)
        if int(sy[sel[0]]) == 1:
            tdv = float(td[sel[0]])
            if not np.isfinite(tdv): continue
            m = t < tdv
            if not m.any(): continue
            kind = "d"
        else:
            pe = plasma_end.get(s, float("nan"))
            m = t <= pe if np.isfinite(pe) else np.ones(len(t), bool)
            if not m.any(): continue
            tdv = np.nan; kind = "n"
        out.append((kind, t[m], p[m], tdv))
    return out

def records(kind, t, p, tdv, k):
    n = len(p)
    if k == 1:
        e = p; ends = np.arange(n)
    else:
        if n < k: return np.zeros(0), np.zeros(0)
        e = np.min(np.stack([p[i:n - k + 1 + i] for i in range(k)]), axis=0)
        ends = np.arange(k - 1, n)
    vals, wts = [], []; run = -np.inf
    for j in range(len(e)):
        if e[j] > run:
            run = e[j]; vals.append(e[j])
            wts.append((tdv - t[ends[j]]) * 1000.0 if kind == "d" else 0.0)
    return np.asarray(vals), np.asarray(wts)

def precompute(idx, score, ks=(1, 2, 3)):
    st = shot_structs(idx, score)
    res = {}
    for k in ks:
        D, N = [], []
        for kind, t, p, tdv in st:
            v, w = records(kind, t, p, tdv, k)
            (D if kind == "d" else N).append((v, w))
        res[k] = (D, N)
    return res

def eval_k(pre, taus, k):
    D, N = pre[k]; T = len(taus); n_d, n_nd = len(D), len(N)
    tp = np.zeros(T); fa = np.zeros(T); WT = np.full((n_d, T), np.nan)
    for i, (v, w) in enumerate(D):
        if len(v) == 0: continue
        pos = np.searchsorted(v, taus, side="left")
        al = pos < len(v); tp += al; WT[i, al] = w[pos[al]]
    for v, w in N:
        if len(v) == 0: continue
        fa += taus <= v[-1]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        med = np.nanmedian(WT, axis=0) if n_d else np.full(T, np.nan)
        mean = np.nanmean(WT, axis=0) if n_d else np.full(T, np.nan)
    return {"mdr": (n_d - tp) / n_d, "fpr": fa / n_nd, "med": med, "mean": mean,
            "tp": tp, "fa": fa, "n_d": n_d, "n_nd": n_nd}

def pick_tau(ev, taus):
    ok = np.flatnonzero(ev["fpr"] <= 0.10)
    rule = "fpr_le_0p10"
    if ok.size == 0:
        ok = np.arange(len(taus)); rule = "fallback_no_tau_fpr_le_0p10"
    best = min(ok, key=lambda i: (ev["mdr"][i], -(ev["med"][i] if np.isfinite(ev["med"][i]) else 0.0), taus[i]))
    return int(best), rule

def at(ev, i, tau):
    f = lambda x: float(x) if np.isfinite(x) else None
    return {"tau": float(tau), "mdr": float(ev["mdr"][i]), "fpr_shot": float(ev["fpr"][i]),
            "wt_median_ms": f(ev["med"][i]), "wt_mean_ms": f(ev["mean"][i]),
            "n_tp": int(ev["tp"][i]), "n_fa": int(ev["fa"][i])}

def shot_eval_fast(sv, st, ks=(1, 2, 3)):
    taus = R.candidate_taus(sv)
    pv, pt = precompute(va, sv, ks), precompute(te, st, ks)
    out = {}
    for k in ks:
        evv = eval_k(pv, taus, k); i, rule = pick_tau(evv, taus); tau = taus[i]
        evt = eval_k(pt, np.array([tau]), k)
        v, t = at(evv, i, tau), at(evt, 0, tau)
        out[f"K{k}"] = {"lock_rule": rule, "val": v, "test": t, "fpr_drift_abs": abs(t["fpr_shot"] - v["fpr_shot"])}
    return out

results = []
def record(name, group, sv, st, extra=None):
    e = {"name": name, "group": group,
         "window_val": {"roc_auc": float(roc_auc_score(y[va], sv)), "pr_auc": float(average_precision_score(y[va], sv))},
         "window_test": {"roc_auc": float(roc_auc_score(y[te], st)), "pr_auc": float(average_precision_score(y[te], st))},
         "shot": shot_eval_fast(sv, st, (1, 2, 3))}
    if extra: e.update(extra)
    results.append(e)
    k1, k2, k3 = e["shot"]["K1"]["test"], e["shot"]["K2"]["test"], e["shot"]["K3"]["test"]
    log(f"EVAL {name:<42} AUC={e['window_test']['roc_auc']:.4f} PR={e['window_test']['pr_auc']:.4f} "
        f"K1={100*k1['fpr_shot']:.1f}/{100*k1['mdr']:.1f}/{k1['wt_median_ms']}ms "
        f"K2={100*k2['fpr_shot']:.1f}/{100*k2['mdr']:.1f}/{k2['wt_median_ms']}ms "
        f"K3={100*k3['fpr_shot']:.1f}/{100*k3['mdr']:.1f}/{k3['wt_median_ms']}ms")
    return e

# ---- Dynamical Bank helpers ----
DT = 0.050 / 11.0

def make_transitions(X_traj, quadratic=False):
    """X_traj: (N, 12, D). Returns X0 (N, 11, P) and normalized dX (N, 11, D) scaled on tr only."""
    X0 = X_traj[:, :-1, :].astype(np.float32)
    dX = ((X_traj[:, 1:, :] - X_traj[:, :-1, :]) / DT).astype(np.float32)
    # Standardize dX per channel on train_idx ONLY so all channels have equal weight in residual MSE
    sd_dx = dX[tr].reshape(-1, dX.shape[2]).std(axis=0).astype(np.float32)
    sd_dx[sd_dx < 1e-8] = 1.0
    dX = dX / sd_dx[None, None, :]
    if quadratic:
        X0_q = np.clip(X0 ** 2, 0.0, 25.0).astype(np.float32)
        Phi = np.concatenate([X0, X0_q], axis=2)
    else:
        Phi = X0
    return Phi, dX

def fit_dynamical_bank(Phi_tr, dX_tr, labels_tr, M, lam=50.0):
    """Fit M coupled dynamical equations dX = Phi @ A_m.T + b_m via ridge regression on train_idx."""
    P = Phi_tr.shape[2]; D = dX_tr.shape[2]
    W_all = np.zeros((M, P + 1, D), dtype=np.float32)  # [A_m^T; b_m]
    reg = np.eye(P + 1, dtype=np.float64) * lam
    reg[-1, -1] = 1e-3  # do not heavily penalize intercept
    # Global fallback equation
    for m in range(M):
        idx_m = np.flatnonzero(labels_tr == m)
        if len(idx_m) < 5:
            continue
        Xm = Phi_tr[idx_m].reshape(-1, P).astype(np.float64)
        Ym = dX_tr[idx_m].reshape(-1, D).astype(np.float64)
        ones = np.ones((Xm.shape[0], 1), dtype=np.float64)
        Bm = np.hstack([Xm, ones])  # (n*11, P+1)
        W_all[m] = np.linalg.solve(Bm.T @ Bm + reg, Bm.T @ Ym).astype(np.float32)
    # Equation risk labels strictly from train_idx
    p_m, _, _ = R.laplace_risk(labels_tr, y[tr], M)
    g_m = np.zeros(M, dtype=np.float64)
    for m in range(M):
        idx_m = labels_tr == m
        g_m[m] = float(ys[tr][idx_m].mean()) if idx_m.any() else 0.0
    return W_all, p_m, g_m

def eval_residuals(Phi, dX, W_all, batch_size=4096):
    """Compute (N, M) mean squared dynamics residual for all M equations in parallel."""
    N, T, P = Phi.shape
    M, _, D = W_all.shape
    A = W_all[:, :P, :]   # (M, P, D)
    b = W_all[:, P, :]    # (M, D)
    E = np.empty((N, M), dtype=np.float32)
    for s in range(0, N, batch_size):
        e = min(N, s + batch_size)
        Xb = Phi[s:e]  # (B, T, P)
        Yb = dX[s:e]   # (B, T, D)
        for m in range(M):
            pred = Xb @ A[m] + b[m]
            diff = Yb - pred
            E[s:e, m] = (diff * diff).mean(axis=(1, 2))
    return E

def topk_vote(E, risk, k=6, T=0.1):
    ii = np.argpartition(E, k - 1, axis=1)[:, :k]
    ee = np.take_along_axis(E, ii, axis=1)
    # Shift by min per row for numerical stability
    z = -(ee - ee.min(axis=1, keepdims=True)) / T
    w = np.exp(np.clip(z, -50.0, 0.0))
    w /= w.sum(axis=1, keepdims=True)
    return (w * risk[ii]).sum(axis=1)

def imm_glr_score(E, p_m):
    # Top 20% highest-risk equations vs bottom 50% lowest-risk equations (from train_idx p_m)
    order = np.argsort(p_m)
    n_lo = max(1, int(0.50 * len(p_m)))
    n_hi = max(1, int(0.20 * len(p_m)))
    lo_idx = order[:n_lo]
    hi_idx = order[-n_hi:]
    e_lo = E[:, lo_idx].min(axis=1)
    e_hi = E[:, hi_idx].min(axis=1)
    return np.log(e_lo + 1e-6) - np.log(e_hi + 1e-6)

def run_bank_config(tag, X_traj, Z_cluster, M, quadratic=False):
    t0 = time.perf_counter()
    Phi, dX = make_transitions(X_traj, quadratic=quadratic)
    Ztr = np.ascontiguousarray(Z_cluster[tr].astype(np.float64))
    labels_tr, _, _, _, _ = hsm.hsm_python(Ztr, M, K=R.HSM_KNN, w=R.HSM_W, rho=R.HSM_RHO, seed=42)
    labels_tr = np.asarray(labels_tr, int)
    t_hsm = time.perf_counter() - t0

    t1 = time.perf_counter()
    W_all, p_m, g_m = fit_dynamical_bank(Phi[tr], dX[tr], labels_tr, M, lam=50.0)
    t_fit = time.perf_counter() - t1

    E_va = eval_residuals(Phi[va], dX[va], W_all)
    t2 = time.perf_counter()
    E_te = eval_residuals(Phi[te], dX[te], W_all)
    lat_us = (time.perf_counter() - t2) * 1e6 / len(te)

    log(f"[{tag}] M={M} quad={quadratic}: HSM {t_hsm:.1f}s, bank fit {t_fit:.2f}s, "
        f"test residual eval {lat_us:.2f} us/win, p_m range [{p_m.min():.3f}, {p_m.max():.3f}]")

    # Mode A1: Top-6 voting with binary p_m (tune T on val_idx ONLY)
    temps = [0.005, 0.01, 0.02, 0.05, 0.1, 0.25, 0.5, 1.0]
    best_T_p = max(temps, key=lambda T: average_precision_score(y[va], topk_vote(E_va, p_m, 6, T)))
    sv_p = topk_vote(E_va, p_m, 6, best_T_p); st_p = topk_vote(E_te, p_m, 6, best_T_p)
    record(f"{tag}_top6_p", tag, sv_p, st_p, {"best_T": best_T_p, "latency_us": lat_us})

    # Mode A2: Top-6 voting with graded g_m (tune T on val_idx ONLY)
    best_T_g = max(temps, key=lambda T: average_precision_score(y[va], topk_vote(E_va, g_m, 6, T)))
    sv_g = topk_vote(E_va, g_m, 6, best_T_g); st_g = topk_vote(E_te, g_m, 6, best_T_g)
    record(f"{tag}_top6_g", tag, sv_g, st_g, {"best_T": best_T_g, "latency_us": lat_us})

    # Mode B: IMM / GLR disruptive-vs-healthy min residual log-ratio
    sv_imm = imm_glr_score(E_va, p_m); st_imm = imm_glr_score(E_te, p_m)
    record(f"{tag}_IMM_GLR", tag, sv_imm, st_imm, {"latency_us": lat_us})

    # Mode C: Full M-residual log-vector LogisticRegression (fit on train_idx ONLY!)
    E_tr = eval_residuals(Phi[tr], dX[tr], W_all)
    sc_lr = StandardScaler().fit(np.log(E_tr + 1e-6))
    lr = LogisticRegression(C=0.1, max_iter=1000).fit(sc_lr.transform(np.log(E_tr + 1e-6)), y[tr])
    sv_lr = lr.predict_proba(sc_lr.transform(np.log(E_va + 1e-6)))[:, 1]
    st_lr = lr.predict_proba(sc_lr.transform(np.log(E_te + 1e-6)))[:, 1]
    record(f"{tag}_resid_LR", tag, sv_lr, st_lr, {"latency_us": lat_us})

    return {"sv_p": sv_p, "st_p": st_p, "sv_g": sv_g, "st_g": st_g,
            "sv_imm": sv_imm, "st_imm": st_imm, "sv_lr": sv_lr, "st_lr": st_lr, "lat_us": lat_us}

X12 = d["X_traj_12"]
X25 = d["X_traj_enriched"]
S12 = d["summary_12"]
S25 = d["summary_enriched"]
Z_grd = ens["Z_graded_s42"]

# 1. 12-signal raw state space HSM (M=50, M=100)
b12_50  = run_bank_config("dyn12_raw_M50", X12, S12, 50, quadratic=False)
b12_100 = run_bank_config("dyn12_raw_M100", X12, S12, 100, quadratic=False)

# 2. Enriched 25-signal raw state space HSM (M=50, M=100)
b25_50  = run_bank_config("dyn25_raw_M50", X25, S25, 50, quadratic=False)
b25_100 = run_bank_config("dyn25_raw_M100", X25, S25, 100, quadratic=False)

# 3. Enriched 25-signal Metric-Adapted (supervised graded embedding) HSM (M=50, M=100) + Quadratic M=50
b25_emb50  = run_bank_config("dyn25_grdEmb_M50", X25, Z_grd, 50, quadratic=False)
b25_emb100 = run_bank_config("dyn25_grdEmb_M100", X25, Z_grd, 100, quadratic=False)
b25_quad50 = run_bank_config("dyn25_grdEmb_M50_quad", X25, Z_grd, 50, quadratic=True)

# 4. Fusion test: Best dynamical bank scores + Enriched Metric-Adapted HSM-Cluster
# Pick best dynamical bank score on val_idx PR-AUC ONLY
cands = {
    "dyn25_grdEmb_M100_resid_LR": (b25_emb100["sv_lr"], b25_emb100["st_lr"]),
    "dyn25_grdEmb_M50_quad_resid_LR": (b25_quad50["sv_lr"], b25_quad50["st_lr"]),
    "dyn25_grdEmb_M100_top6_g": (b25_emb100["sv_g"], b25_emb100["st_g"]),
    "dyn25_grdEmb_M100_IMM_GLR": (b25_emb100["sv_imm"], b25_emb100["st_imm"]),
}
best_dyn_name = max(cands, key=lambda k: average_precision_score(y[va], cands[k][0]))
dv, dt_sc = cands[best_dyn_name]
log("Best dynamical bank score on val PR-AUC for fusion:", best_dyn_name)

for base_name, bv, bt in [
    ("enriched_hybrid10_local", ens["hybrid_local_val"], ens["hybrid_local_test"]),
    ("enriched_graded5_local",  ens["graded_local_val"], ens["graded_local_test"]),
]:
    b_mu, b_sd = float(bv.mean()), float(bv.std()) or 1.0
    d_mu, d_sd = float(dv.mean()), float(dv.std()) or 1.0
    bvz, btz = (bv - b_mu) / b_sd, (bt - b_mu) / b_sd
    dvz, dtz = (dv - d_mu) / d_sd, (dt_sc - d_mu) / d_sd
    alphas = [0.02, 0.05, 0.10, 0.15, 0.20, 0.30]
    best_a = max(alphas, key=lambda a: average_precision_score(y[va], (1 - a) * bvz + a * dvz))
    fv = (1 - best_a) * bvz + best_a * dvz
    ft = (1 - best_a) * btz + best_a * dtz
    record(f"fusion_{base_name}+dyn", "fusion", fv, ft, {"dyn_component": best_dyn_name, "alpha_val": best_a})

    # Also test fusing with pure top6_g (no resid_LR) so we see pure top-6 residual fusion too
    dv2, dt2 = cands["dyn25_grdEmb_M100_top6_g"]
    d2_mu, d2_sd = float(dv2.mean()), float(dv2.std()) or 1.0
    dv2z, dt2z = (dv2 - d2_mu) / d2_sd, (dt2 - d2_mu) / d2_sd
    best_a2 = max(alphas, key=lambda a: average_precision_score(y[va], (1 - a) * bvz + a * dv2z))
    fv2 = (1 - best_a2) * bvz + best_a2 * dv2z
    ft2 = (1 - best_a2) * btz + best_a2 * dt2z
    record(f"fusion_{base_name}+top6g", "fusion", fv2, ft2, {"dyn_component": "dyn25_grdEmb_M100_top6_g", "alpha_val": best_a2})

out = {
    "meta": {
        "generated_ist": datetime.now().strftime("%Y-%m-%d %H:%M:%S IST"),
        "dt_seconds": DT,
        "ridge_lambda": 50.0,
        "leak_control": "dX scaling, HSM partitions, dynamical equations, risk labels, resid_LR on train_idx only; T, alpha, tau on val_idx only",
    },
    "results": results,
    "total_runtime_s": round(time.perf_counter() - T0, 2),
}
(HERE / "dynamical_bank_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
log("DONE Experiment 2 in", out["total_runtime_s"], "s")
LOGF.close()
