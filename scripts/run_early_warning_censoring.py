#!/usr/bin/env python
"""Early-Warning Horizon & Final-Crash Censoring experiment on enriched 25-channel MAST windows.

Regimes (all fitting strictly on train_idx, with the final-crash windows removed from TRAIN only):
  A: censored binary  [20 ms, 100 ms]  (drop disruptive train windows with dt < 20 ms)
  B: censored graded  [15 ms, 150 ms]  (drop disruptive train windows with dt < 15 ms),
     local LR / cluster risk fitted against y_bin_early_B (0.015 <= dt <= 0.150)
  C: hybrid 10-map (5 A + 5 B), val z-score averaged
Evaluation: full uncensored val/test shots; tau locked on val_idx only (shot FPR <= 10%, min MDR(any),
then larger median WT, same rule as previous runs). Actionable metrics: MDR@20ms, MDR@30ms.
Baselines: uncensored enriched ensembles (enriched_ensemble_scores.npz) and 12-sig 20-MLP (scores_val_test.npz).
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
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score, roc_auc_score

C_HSM = 100
TOPM = 5
SEEDS = [42, 101, 202, 303, 404]
WIDTHS = {42: (32, 16), 101: (48, 16), 202: (24, 16), 303: (64, 16), 404: (40, 16)}
EPS = 1e-9
LOGF = open(HERE / "early_warning_censoring_log.txt", "w", encoding="utf-8")

def log(*a):
    s = datetime.now().strftime("%H:%M:%S") + " " + " ".join(str(x) for x in a)
    print(s, flush=True); LOGF.write(s + "\n"); LOGF.flush()

T0 = time.perf_counter()
d = np.load(HERE / "enriched_features_tight_g1.npz", allow_pickle=True)
S100 = d["summary_enriched"].astype(np.float64)
y = d["y"].astype(int)
tr, va, te = d["train_idx"], d["val_idx"], d["test_idx"]
sid_all = d["shot_ids"].astype(int); sy = d["shot_y"].astype(int)
t_end = d["t_end"].astype(float); t_dis = d["t_disrupt"].astype(float)
dt = t_dis - t_end
cat = pd.read_csv(R.CATALOG)
plasma_end = dict(zip(cat["shot_id"].astype(int), cat["plasma_end_time"].astype(float)))
hsm = R.load_hsm()
log("Enriched data:", S100.shape, "train/val/test:", len(tr), len(va), len(te), "HSM:", R.HSM_SRC)

# ---------------- labels ----------------
isd = sy == 1
yA = (isd & (dt >= 0.020 - EPS) & (dt <= 0.100 + EPS)).astype(int)          # [20,100] ms
yB = (isd & (dt >= 0.015 - EPS) & (dt <= 0.150 + EPS)).astype(int)          # [15,150] ms
ysB = np.where(isd & (dt >= 0.015 - EPS), np.exp(-(dt - 0.015) / 0.12), 0.0)
ysB = np.clip(ysB, 0.0, 1.0)
keepA = tr[~(isd[tr] & (dt[tr] < 0.020 - EPS))]
keepB = tr[~(isd[tr] & (dt[tr] < 0.015 - EPS))]

# ---------------- dt distribution ----------------
def dt_dist(idx):
    dm = isd[idx]; x = dt[idx][dm] * 1000.0
    edges = [("<0", -1e9, 0), ("[0,15)", 0, 15), ("[15,20)", 15, 20), ("[20,50]", 20, 50.0001),
             ("(50,100]", 50.0001, 100.0001), ("(100,150]", 100.0001, 150.0001),
             ("(150,300]", 150.0001, 300.0001), (">300", 300.0001, 1e9)]
    bins = {n: int(((x >= a) & (x < b)).sum()) for n, a, b in edges}
    sids = sid_all[idx][dm]; mx = np.array([x[sids == s].max() for s in np.unique(sids)])
    return {"n_windows": int(len(idx)), "n_shots": int(len(np.unique(sid_all[idx]))),
            "n_disruptive_shots": int(len(np.unique(sids))),
            "n_nondisruptive_shots": int(len(np.unique(sid_all[idx][sy[idx] == 0]))),
            "n_disruptive_shot_windows": int(len(x)), "dt_bins_ms": bins,
            "dt_percentiles_ms": {str(p): float(np.percentile(x, p)) for p in (0, 5, 25, 50, 75, 95, 100)},
            "per_disruptive_shot_max_dt_percentiles_ms": {str(p): float(np.percentile(mx, p)) for p in (0, 5, 25, 50, 75, 95, 100)},
            "disruptive_shots_with_window_ge_20ms": int((mx >= 20 - 1e-6).sum()),
            "disruptive_shots_with_window_ge_30ms": int((mx >= 30 - 1e-6).sum()),
            "n_y50_pos": int(y[idx].sum())}
dt_summary = {nm: dt_dist(ix) for nm, ix in (("all", np.arange(len(y))), ("train", tr), ("val", va), ("test", te))}
diffs = np.diff(t_end); same = sid_all[1:] == sid_all[:-1]
dt_summary["window_stride_ms_percentiles"] = {str(p): float(np.percentile(diffs[same] * 1000, p)) for p in (5, 25, 50, 75, 95)}
dt_summary["source_note"] = ("windows_50ms_tight_g1.npz: 50 ms causal windows, stride 10 ms, max_windows_per_shot=30; "
                             "disruptive-shot windows extend up to ~750 ms before t_disrupt, so earlier windows are present.")
dt_summary["train_after_censoring"] = {
    "A_keep": int(len(keepA)), "A_dropped_final20ms": int(len(tr) - len(keepA)), "A_pos_yA": int(yA[keepA].sum()),
    "B_keep": int(len(keepB)), "B_dropped_final15ms": int(len(tr) - len(keepB)), "B_pos_yB": int(yB[keepB].sum())}
for k, v in dt_summary.items():
    log("DT", k, json.dumps(v))

# ---------------- shot evaluation (same logic as run_enriched_ensemble_hsm.py) ----------------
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
            out.append(("d", t[m], p[m], tdv))
        else:
            pe = plasma_end.get(s, float("nan"))
            m = t <= pe if np.isfinite(pe) else np.ones(len(t), bool)
            if not m.any():
                continue
            out.append(("n", t[m], p[m], np.nan))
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
    D, N = pre[k]
    T = len(taus); n_d, n_nd = len(D), len(N)
    tp = np.zeros(T); fa = np.zeros(T)
    tp20 = np.zeros(T); tp30 = np.zeros(T)
    WT = np.full((n_d, T), np.nan)
    for i, (v, w) in enumerate(D):
        if len(v) == 0:
            continue
        pos = np.searchsorted(v, taus, side="left")
        al = pos < len(v)
        tp += al
        WT[i, al] = w[pos[al]]
        # earliest actionable alarm: any record whose WT >= X (records are time-ordered, so check max WT among alarmed records)
        # record WT decreases with record index -> max WT among alarmed records = w[pos] only if ... use explicit
        for j in np.flatnonzero(al):
            ww = w[pos[j]:]
            if (ww >= 20 - 1e-6).any():
                tp20[j] += 1
            if (ww >= 30 - 1e-6).any():
                tp30[j] += 1
    for v, w in N:
        if len(v) == 0:
            continue
        fa += taus <= v[-1]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        med = np.nanmedian(WT, axis=0) if n_d else np.full(T, np.nan)
    # median WT over shots with actionable WT>=20: compute per tau lazily below only for chosen tau
    return {"mdr": (n_d - tp) / n_d, "fpr": fa / n_nd, "med": med, "tp": tp, "fa": fa,
            "tpr20": tp20 / n_d, "tpr30": tp30 / n_d, "n_d": n_d, "n_nd": n_nd, "WT": WT, "D": D}

def actionable_median(ev, j, tau, x):
    """median WT of the FIRST alarm occurring at or before t_disrupt - x, over shots that have such an alarm."""
    vals = []
    for v, w in ev["D"]:
        if len(v) == 0:
            continue
        ok = np.flatnonzero((v >= tau) & (w >= x - 1e-6))
        if ok.size:
            vals.append(w[ok[0]])
    return float(np.median(vals)) if vals else None

def pick_tau(ev, taus, key="mdr"):
    ok = np.flatnonzero(ev["fpr"] <= 0.10)
    rule = "fpr_le_0p10"
    if ok.size == 0:
        ok = np.arange(len(taus)); rule = "fallback_no_tau_fpr_le_0p10"
    if key == "mdr":
        best = min(ok, key=lambda i: (ev["mdr"][i], -(ev["med"][i] if np.isfinite(ev["med"][i]) else 0.0), taus[i]))
    else:  # actionable lock: minimize MDR@20ms on val
        best = min(ok, key=lambda i: (-ev["tpr20"][i], ev["mdr"][i], taus[i]))
    return int(best), rule

def f(x):
    return float(x) if x is not None and np.isfinite(x) else None

def summarize(evt, j, tau, evv=None, jv=None):
    wt = evt["WT"][:, j]
    det = wt[np.isfinite(wt)]
    out = {"tau": float(tau), "fpr": float(evt["fpr"][j]), "mdr_any": float(evt["mdr"][j]),
           "mdr20": float(1 - evt["tpr20"][j]), "tpr20": float(evt["tpr20"][j]),
           "mdr30": float(1 - evt["tpr30"][j]), "tpr30": float(evt["tpr30"][j]),
           "wt_median_ms_detected": f(np.median(det)) if det.size else None,
           "wt_median_ms_actionable20_detected": actionable_median(evt, j, tau, 20),
           "n_detected": int(det.size), "n_d": int(evt["n_d"]), "n_nd": int(evt["n_nd"])}
    if evv is not None:
        out["val_fpr"] = float(evv["fpr"][jv]); out["val_mdr_any"] = float(evv["mdr"][jv])
        out["val_mdr20"] = float(1 - evv["tpr20"][jv])
    return out

def shot_eval(sv, st, ks=(1, 2, 3)):
    taus = R.candidate_taus(np.asarray(sv, float))
    pv, pt = precompute(va, sv, ks), precompute(te, st, ks)
    out = {}
    for k in ks:
        evv = eval_k(pv, taus, k)
        evt_all = eval_k(pt, taus, k)
        i, rule = pick_tau(evv, taus, "mdr")
        tau = taus[i]
        std = summarize(evt_all, i, tau, evv, i)
        ia, _ = pick_tau(evv, taus, "mdr20")
        act = summarize(evt_all, ia, taus[ia], evv, ia)
        out[f"K{k}"] = {"lock_rule": rule, "standard_lock": std, "actionable20_lock": act}
    return out

# ---------------- model pieces ----------------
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
    sizes = np.bincount(labels, minlength=C_HSM)
    info = {"fit_seconds": time.perf_counter() - t0, "size_cv": float(sizes.std() / sizes.mean()),
            "local_fallback_cells": int(sum(mm is None for mm in models))}
    return {"labels": labels, "cents": cents, "risk": risk, "models": models, "info": info}

def hsm_local(P, Zq):
    D = R.sqdist_to_centroids(Zq, P["cents"])
    cell = np.argmin(D, axis=1)
    sc = np.empty(len(Zq))
    for c in range(C_HSM):
        mm = cell == c
        if not mm.any():
            continue
        sc[mm] = P["risk"][c] if P["models"][c] is None else P["models"][c].predict_proba(Zq[mm])[:, 1]
    return sc

results = []
saved = {}
def record(name, group, sv, st, extra=None):
    sv = np.asarray(sv, float); st = np.asarray(st, float)
    e = {"name": name, "group": group,
         "window_test_H50": {"roc_auc": float(roc_auc_score(y[te], st)), "pr_auc": float(average_precision_score(y[te], st))},
         "window_test_early20_100": {"roc_auc": float(roc_auc_score(yA[te], st)), "pr_auc": float(average_precision_score(yA[te], st))},
         "shot": shot_eval(sv, st)}
    if extra:
        e.update(extra)
    results.append(e)
    saved[name + "|val"] = sv.astype(np.float32); saved[name + "|test"] = st.astype(np.float32)
    s1 = e["shot"]["K1"]["standard_lock"]; s3 = e["shot"]["K3"]["standard_lock"]
    log(f"EVAL {name:<34} AUC50={e['window_test_H50']['roc_auc']:.4f} PR50={e['window_test_H50']['pr_auc']:.4f} "
        f"AUCe={e['window_test_early20_100']['roc_auc']:.4f} PRe={e['window_test_early20_100']['pr_auc']:.4f} | "
        f"K1 FPR={100*s1['fpr']:.1f} MDR={100*s1['mdr_any']:.1f} MDR20={100*s1['mdr20']:.1f} MDR30={100*s1['mdr30']:.1f} WT={s1['wt_median_ms_detected']} | "
        f"K3 FPR={100*s3['fpr']:.1f} MDR={100*s3['mdr_any']:.1f} MDR20={100*s3['mdr20']:.1f} MDR30={100*s3['mdr30']:.1f} WT={s3['wt_median_ms_detected']}")
    return e

# ---------------- baselines ----------------
b = np.load(HERE / "enriched_ensemble_scores.npz")
for mode in ("local", "head"):
    for fam in ("binary", "graded", "hybrid"):
        record(f"uncensored_enriched_{fam}{'5' if fam != 'hybrid' else '10'}_{mode}", "baseline_uncensored",
               b[f"{fam}_{mode}_val"], b[f"{fam}_{mode}_test"])
s0 = np.load(HERE / "scores_val_test.npz", allow_pickle=True)
k20 = [k for k in s0.files if k.startswith("MLP20_ensemble")]
log("20-MLP keys:", k20)
record("uncensored_12sig_20MLP", "baseline_uncensored",
       s0[[k for k in k20 if k.endswith("|val")][0]], s0[[k for k in k20 if k.endswith("|test")][0]])

# ---------------- censored regimes ----------------
maps = {"A": [], "B": []}
for reg in ("A", "B"):
    fit_idx = keepA if reg == "A" else keepB
    for seed in SEEDS:
        hid = WIDTHS[seed]
        t0 = time.perf_counter()
        if reg == "A":
            enc = MLPClassifier(hidden_layer_sizes=hid, early_stopping=True, validation_fraction=0.1,
                                random_state=seed, max_iter=300).fit(S100[fit_idx], yA[fit_idx])
            head = lambda Zq, enc=enc: enc.predict_proba(Zq)[:, 1]
            ylab = yA
        else:
            enc = MLPRegressor(hidden_layer_sizes=hid, early_stopping=True, validation_fraction=0.1,
                               random_state=seed, max_iter=300).fit(S100[fit_idx], ysB[fit_idx])
            head = lambda Zq, enc=enc: enc.predict(Zq)
            ylab = yB
        enc_s = time.perf_counter() - t0
        scaler = StandardScaler().fit(penult(enc, S100[fit_idx]))
        Z = scaler.transform(penult(enc, S100))
        P = hsm_fit(Z, fit_idx, ylab)
        sc = {"head": {s: head(S100[i]) for s, i in (("val", va), ("test", te))},
              "local": {s: hsm_local(P, Z[i]) for s, i in (("val", va), ("test", te))}}
        maps[reg].append({"seed": seed, "scores": sc})
        log(f"Regime {reg} s{seed} {hid}: enc {enc_s:.1f}s (it {enc.n_iter_}), HSM {P['info']['fit_seconds']:.1f}s, "
            f"CV {P['info']['size_cv']:.3f}, fb {P['info']['local_fallback_cells']}")

ens = {}
for reg, nm in (("A", "censoredA_binary20_100_5map"), ("B", "censoredB_graded15_150_5map")):
    for mode in ("local", "head"):
        ens[(reg, mode, "val")] = np.mean([m["scores"][mode]["val"] for m in maps[reg]], axis=0)
        ens[(reg, mode, "test")] = np.mean([m["scores"][mode]["test"] for m in maps[reg]], axis=0)
        record(f"{nm}_{mode}", f"regime_{reg}", ens[(reg, mode, "val")], ens[(reg, mode, "test")])

for mode in ("local", "head"):
    av, at_ = ens[("A", mode, "val")], ens[("A", mode, "test")]
    bv, bt = ens[("B", mode, "val")], ens[("B", mode, "test")]
    a_mu, a_sd = float(av.mean()), float(av.std()) or 1.0
    b_mu, b_sd = float(bv.mean()), float(bv.std()) or 1.0
    hv = 0.5 * ((av - a_mu) / a_sd + (bv - b_mu) / b_sd)
    ht = 0.5 * ((at_ - a_mu) / a_sd + (bt - b_mu) / b_sd)
    record(f"censoredC_hybrid10_{mode}", "regime_C", hv, ht)

# Mixed hybrid: uncensored enriched hybrid10 + censored C hybrid10 (val z-score), exploratory
for mode in ("local", "head"):
    uv, ut = b[f"hybrid_{mode}_val"].astype(float), b[f"hybrid_{mode}_test"].astype(float)
    cv_, ct = saved[f"censoredC_hybrid10_{mode}|val"].astype(float), saved[f"censoredC_hybrid10_{mode}|test"].astype(float)
    u_mu, u_sd = uv.mean(), uv.std() or 1.0; c_mu, c_sd = cv_.mean(), cv_.std() or 1.0
    mv = 0.5 * ((uv - u_mu) / u_sd + (cv_ - c_mu) / c_sd)
    mt = 0.5 * ((ut - u_mu) / u_sd + (ct - c_mu) / c_sd)
    record(f"mixed_uncensoredHybrid10+censoredC_{mode}", "exploratory_mixed", mv, mt)

np.savez(HERE / "early_warning_censoring_scores.npz", **saved)
out = {
    "meta": {
        "generated_ist": datetime.now().strftime("%Y-%m-%d %H:%M:%S IST"),
        "C": C_HSM, "seeds": SEEDS, "widths": {str(k): list(v) for k, v in WIDTHS.items()},
        "leak_control": "encoders/scalers/HSM/local LR fit on censored train_idx only; tau and hybrid z-score stats on val_idx only; test scored once, uncensored",
        "tau_lock_standard": "val shot FPR<=10%, min MDR(any), then larger median WT (same as previous runs)",
        "tau_lock_actionable20": "val shot FPR<=10%, min MDR@20ms, then min MDR(any)",
        "definitions": {"MDR_any": "disruptive test shots with no alarm at WT>=0",
                        "MDR@X": "disruptive test shots with no alarm at WT>=X ms",
                        "median_WT": "median over detected shots (first alarm, WT>=0)"},
    },
    "dt_distribution": dt_summary,
    "results": results,
    "total_runtime_s": round(time.perf_counter() - T0, 2),
}
(HERE / "early_warning_censoring_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
log("DONE in", out["total_runtime_s"], "s")
LOGF.close()

