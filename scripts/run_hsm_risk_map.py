#!/usr/bin/env python
"""
Fine-grained HSM-Cluster soft risk map benchmark for MAST disruption prediction (open MAST, H=50 ms).

Data : data/mast/processed/windows_50ms_tight_g1.npz (causal 50 ms windows, 12 signals x 12 samples, train-normalised)
Split: predefined shot-level train_idx / val_idx / test_idx. All transforms, clustering and risk
       estimators are fit on train_idx only; alarm thresholds are locked on val_idx only; test reported once.
HSM  : Himanshu's Python HSM-Cluster port (candidate-neighbour graph + farthest-point seeds +
       capacity assignment + capacity-constrained local refinement), imported unchanged from
       E:\\_June2026\\Clustering23072026\\HSM_MegaCluster_push\\run_experiments.py
Writes only inside hsm_cluster_exp/.
"""
from __future__ import annotations

import importlib.util
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
NPZ = ROOT / "data" / "mast" / "processed" / "windows_50ms_tight_g1.npz"
CATALOG = ROOT / "data" / "mast" / "processed" / "catalog_meta_6124_g1.csv"
PRED_JSON = ROOT / "results" / "mast_train_timelocal_50ms_g1" / "predictions.json"
MODELS_DIR = ROOT / "results" / "mast_train_timelocal_50ms_g1" / "models"
HSM_SRC = Path(__file__).resolve().parent / "hsm_cluster_core.py"

SEED = 42
HSM_KNN = 40      # candidate neighbours per point (E2/E4 setting of the port)
HSM_W = 400       # half-width of ordered candidate window (E2/E4 setting)
HSM_RHO = 0.05    # capacity tolerance: sizes in [(1-rho)N/C, (1+rho)N/C]
CLUSTERS = [100, 300, 500]
TOPM = 5
PERSIST_K = [1, 3, 5]
MIN_POS_LOCAL = 5
MIN_NEG_LOCAL = 5


def log(*a):
    print(datetime.now().strftime("%H:%M:%S"), *a, flush=True)


def load_hsm():
    spec = importlib.util.spec_from_file_location("hsm_run_experiments", str(HSM_SRC))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["hsm_run_experiments"] = mod
    spec.loader.exec_module(mod)
    return mod


# ----------------------------------------------------------------------------- features
def summary_features(X: np.ndarray) -> np.ndarray:
    """X: (n, 144) signal-major (12 signals x 12 time samples, t0 earliest .. t11 = window end).
    Per signal: last value, mean, least-squares slope per sample, std  -> 48-D."""
    n = X.shape[0]
    W = X.reshape(n, 12, 12).astype(np.float64)
    t = np.arange(12, dtype=np.float64)
    tc = t - t.mean()
    last = W[:, :, -1]
    mean = W.mean(axis=2)
    slope = ((W - mean[:, :, None]) * tc[None, None, :]).sum(axis=2) / (tc ** 2).sum()
    std = W.std(axis=2)
    return np.concatenate([last, mean, slope, std], axis=1)  # blocks of 12 signals each


# ----------------------------------------------------------------------------- risk maps
def centroids_of(Z, labels, C):
    cents = np.zeros((C, Z.shape[1]))
    for c in range(C):
        m = labels == c
        if m.any():
            cents[c] = Z[m].mean(axis=0)
    return cents


def sqdist_to_centroids(Z, cents, chunk=20000):
    out = np.empty((Z.shape[0], cents.shape[0]), dtype=np.float64)
    cn = (cents ** 2).sum(axis=1)
    for i in range(0, Z.shape[0], chunk):
        z = Z[i:i + chunk]
        out[i:i + chunk] = (z ** 2).sum(axis=1)[:, None] + cn[None, :] - 2.0 * z @ cents.T
    return np.maximum(out, 0.0)


def laplace_risk(labels, y, C, a=1.0):
    n = np.bincount(labels, minlength=C).astype(np.float64)
    p = np.bincount(labels, weights=y, minlength=C).astype(np.float64)
    return (p + a) / (n + 2 * a), n, p


class CellRiskMap:
    """Partition-based risk map. mode: 'hard' nearest-centroid lookup, 'soft' distance-weighted top-m,
    'local' nearest-centroid routing + local logistic regression."""

    def __init__(self, cents, risk, mode, topm=TOPM, local_models=None):
        self.cents = cents
        self.risk = risk
        self.mode = mode
        self.topm = topm
        self.local_models = local_models

    def score(self, Z, F=None):
        if F is None:
            F = Z
        D = sqdist_to_centroids(Z, self.cents)
        if self.mode == "hard":
            return self.risk[np.argmin(D, axis=1)]
        if self.mode == "soft":
            m = min(self.topm, D.shape[1])
            idx = np.argpartition(D, m - 1, axis=1)[:, :m]
            dd = np.sqrt(np.take_along_axis(D, idx, axis=1))
            w = 1.0 / (dd + 1e-9)
            w /= w.sum(axis=1, keepdims=True)
            return (w * self.risk[idx]).sum(axis=1)
        if self.mode == "local":
            cell = np.argmin(D, axis=1)
            out = np.empty(Z.shape[0])
            for c in range(len(self.cents)):
                m = cell == c
                if not m.any():
                    continue
                mdl = self.local_models[c]
                if mdl is None:
                    out[m] = self.risk[c]
                elif mdl == "prior":
                    out[m] = self.risk[c]
                else:
                    out[m] = mdl.predict_proba(F[m])[:, 1]
            return out
        raise ValueError(self.mode)


def fit_local_models(labels, F, y, C, risk):
    models = []
    n_fallback = 0
    for c in range(C):
        m = labels == c
        yc = y[m]
        if yc.sum() < MIN_POS_LOCAL or (len(yc) - yc.sum()) < MIN_NEG_LOCAL:
            models.append("prior")
            n_fallback += 1
            continue
        lr = LogisticRegression(C=1.0, max_iter=2000)
        lr.fit(F[m], yc)
        models.append(lr)
    return models, n_fallback


# ----------------------------------------------------------------------------- shot-level WT
def build_shot_rows(idx, score, d, plasma_end):
    sid = d["shot_ids"][idx]
    te = d["t_end"][idx]
    sy = d["shot_y"][idx]
    td = d["t_disrupt"][idx]
    rows = []
    order = np.lexsort((te, sid))
    sid_s = sid[order]
    bounds = np.flatnonzero(np.r_[True, sid_s[1:] != sid_s[:-1], True])
    for a, b in zip(bounds[:-1], bounds[1:]):
        sel = order[a:b]
        s = int(sid_s[a])
        rows.append({
            "shot_id": s,
            "y_true": int(sy[sel[0]]),
            "t_end": te[sel],
            "p": score[sel],
            "t_disrupt": float(td[sel[0]]),
            "plasma_end_time": plasma_end.get(s, float("nan")),
        })
    return rows


def first_persist_alarm(times, ps, tau, k):
    if times.size == 0 or k < 1:
        return None
    if k == 1:
        hit = ps >= tau
        return float(times[int(np.argmax(hit))]) if hit.any() else None
    run = 0
    for i in range(int(ps.size)):
        if ps[i] >= tau:
            run += 1
            if run >= k:
                return float(times[i])
        else:
            run = 0
    return None


def shot_metrics(rows, tau, k):
    """Same definitions as evaluate_warning_time.py / evaluate_warning_time_persist.py (clock t_disrupt)."""
    n_d = n_nd = n_tp = n_fa = 0
    wts = []
    for r in rows:
        times = np.asarray(r["t_end"], float)
        ps = np.asarray(r["p"], float)
        if r["y_true"] == 1:
            if not np.isfinite(r["t_disrupt"]):
                continue
            m = times < r["t_disrupt"]
            if not m.any():
                continue
            n_d += 1
            ta = first_persist_alarm(times[m], ps[m], tau, k)
            if ta is not None:
                n_tp += 1
                wts.append((r["t_disrupt"] - ta) * 1000.0)
        else:
            pe = r["plasma_end_time"]
            if np.isfinite(pe):
                mc = times <= pe
                times, ps = times[mc], ps[mc]
            if times.size == 0:
                continue
            n_nd += 1
            if first_persist_alarm(times, ps, tau, k) is not None:
                n_fa += 1
    wts = np.asarray(wts)
    return {
        "tau": float(tau), "K_persist": int(k),
        "n_disrupt_evaluable": n_d, "n_nondisrupt_evaluable": n_nd,
        "n_tp": n_tp, "n_fa": n_fa,
        "mdr": (n_d - n_tp) / n_d if n_d else None,
        "fpr_shot": n_fa / n_nd if n_nd else None,
        "wt_median_ms": float(np.median(wts)) if wts.size else None,
        "wt_mean_ms": float(np.mean(wts)) if wts.size else None,
        "pct_disrupt_wt_ge_10ms": 100.0 * float(np.sum(wts >= 10 - 1e-6)) / n_d if n_d else None,
        "pct_disrupt_wt_ge_20ms": 100.0 * float(np.sum(wts >= 20 - 1e-6)) / n_d if n_d else None,
        "pct_disrupt_wt_ge_50ms": 100.0 * float(np.sum(wts >= 50 - 1e-6)) / n_d if n_d else None,
    }


def candidate_taus(scores_val):
    u = np.unique(scores_val)
    taus = np.r_[u, np.nextafter(u[-1], np.inf)]  # last = "never alarm"
    if taus.size > 4000:  # thin but keep extremes
        q = np.quantile(taus, np.linspace(0, 1, 4000))
        taus = np.unique(np.r_[q, taus[-1]])
    return taus


def lock_tau(rows_val, taus, k):
    """Lock on val: among tau with shot-FPR <= 10%, lowest MDR, then larger median WT, then lower tau
    (choose_tau in train_mast_ensemble_timelocal.py)."""
    sweep = [shot_metrics(rows_val, t, k) for t in taus]
    ok = [s for s in sweep if s["fpr_shot"] is not None and s["fpr_shot"] <= 0.10]
    rule = "fpr_le_0p10"
    if not ok:
        ok = sweep
        rule = "fallback_no_tau_fpr_le_0p10"
    best = min(ok, key=lambda s: (s["mdr"], -(s["wt_median_ms"] or 0.0), s["tau"]))
    return best, rule


# ----------------------------------------------------------------------------- main
def main():
    t_all = time.perf_counter()
    out = {"generated_ist": datetime.now().strftime("%Y-%m-%d %H:%M:%S IST"), "dataset": str(NPZ)}
    d = np.load(NPZ, allow_pickle=True)
    X = d["X"].astype(np.float64)
    y = d["y"].astype(int)
    tr, va, te = d["train_idx"], d["val_idx"], d["test_idx"]
    fn = [str(f) for f in d["feature_names"]]
    params = [fn[12 * i].split("@")[0] for i in range(12)]  # block order of X columns
    assert all(fn[12 * i + j].split("@")[0] == params[i] for i in range(12) for j in range(12))
    cat = pd.read_csv(CATALOG)
    plasma_end = dict(zip(cat["shot_id"].astype(int), cat["plasma_end_time"].astype(float)))
    out["splits"] = {s: {"windows": int(len(i)), "pos_frac": float(y[i].mean()),
                         "shots": int(len(np.unique(d["shot_ids"][i])))}
                     for s, i in (("train", tr), ("val", va), ("test", te))}
    out["param_names_block_order"] = params
    log("loaded", X.shape, out["splits"])

    # ---- feature sets (fit on train only)
    feats = {}
    S_all = summary_features(X)
    sc = StandardScaler().fit(S_all[tr])
    feats["summary48"] = sc.transform(S_all)
    pca = PCA(n_components=16, random_state=SEED).fit(X[tr])
    feats["pca16"] = pca.transform(X)
    out["pca16_explained_variance_ratio_sum"] = float(pca.explained_variance_ratio_.sum())
    feats["raw144"] = X
    log("features ready; PCA16 EVR sum", out["pca16_explained_variance_ratio_sum"])

    hsm = load_hsm()
    results = []   # one entry per (method, feature, scoring)
    partitions = {}  # for cluster signature analysis
    scores_store = {}

    def evaluate(name, family, feat_name, score_fn, extra=None, latency=None):
        sv = score_fn("val")
        st = score_fn("test")
        entry = {"name": name, "family": family, "features": feat_name,
                 "window_val": {"roc_auc": float(roc_auc_score(y[va], sv)),
                                "pr_auc": float(average_precision_score(y[va], sv))},
                 "window_test": {"roc_auc": float(roc_auc_score(y[te], st)),
                                 "pr_auc": float(average_precision_score(y[te], st))}}
        if extra:
            entry.update(extra)
        rows_val = build_shot_rows(va, sv, d, plasma_end)
        rows_test = build_shot_rows(te, st, d, plasma_end)
        taus = candidate_taus(sv)
        entry["shot_level"] = {}
        for k in PERSIST_K:
            best, rule = lock_tau(rows_val, taus, k)
            tst = shot_metrics(rows_test, best["tau"], k)
            entry["shot_level"][f"K{k}"] = {"lock_rule": rule, "val": best, "test": tst}
        if latency is not None:
            entry["latency_us_per_window"] = latency
        results.append(entry)
        scores_store[name] = (sv, st)
        k1 = entry["shot_level"]["K1"]
        log(f"{name}: val AUC {entry['window_val']['roc_auc']:.4f} PR {entry['window_val']['pr_auc']:.4f} | "
            f"test AUC {entry['window_test']['roc_auc']:.4f} PR {entry['window_test']['pr_auc']:.4f} | "
            f"K1 test FPR {k1['test']['fpr_shot']:.3f} MDR {k1['test']['mdr']:.3f} WTmed {k1['test']['wt_median_ms']}")
        return entry

    def bench_latency(fn, n_rep=5):
        fn()  # warm-up
        ts = []
        for _ in range(n_rep):
            t0 = time.perf_counter()
            fn()
            ts.append(time.perf_counter() - t0)
        return float(np.median(ts)) * 1e6 / len(te)

    Xte_raw = X[te]

    # ---- reference: existing 20x MLP ensemble (scores from its saved predictions.json, aligned to split idx)
    pj = json.load(open(PRED_JSON))
    mlp_scores = {}
    for s, idx in (("train", tr), ("val", va), ("test", te)):
        assert np.array_equal(np.asarray(pj[s]["shot_ids"]), d["shot_ids"][idx])
        assert np.array_equal(np.asarray(pj[s]["y_true"]), y[idx])
        mlp_scores[s] = np.asarray(pj[s]["y_score_mean_prob"], float)
    mlp_lat = None
    try:
        import joblib
        members = [joblib.load(p) for p in sorted(MODELS_DIR.glob("member_*.joblib"))]
        Xte32 = X[te].astype(np.float32)
        mlp_lat = bench_latency(lambda: np.mean([m.predict_proba(Xte32)[:, 1] for m in members], axis=0), n_rep=3)
        mlp_lat_info = {"n_members_loaded": len(members), "includes": "20x predict_proba + mean on already-normalised 144-D windows"}
    except Exception as e:  # pragma: no cover
        mlp_lat_info = {"error": repr(e)}
    evaluate("MLP20_ensemble (existing baseline)", "mlp", "raw144",
             lambda s: mlp_scores[s], extra={"latency_note": mlp_lat_info}, latency=mlp_lat)

    # ---- sanity baselines: global logistic regression
    for fn_name in ("summary48", "pca16", "raw144"):
        Z = feats[fn_name]
        lr = LogisticRegression(C=1.0, max_iter=3000).fit(Z[tr], y[tr])
        lat = bench_latency(lambda: lr.predict_proba(Z[te])[:, 1])
        evaluate(f"GlobalLogReg [{fn_name}]", "global_lr", fn_name,
                 lambda s, lr=lr, Z=Z: lr.predict_proba(Z[{"val": va, "test": te}[s]])[:, 1], latency=lat)

    # ---- partitions: HSM-Cluster and KMeans
    def run_partition(kind, feat_name, C):
        Z = feats[feat_name]
        Ztr = np.ascontiguousarray(Z[tr])
        t0 = time.perf_counter()
        info = {}
        if kind == "hsm":
            labels, rt, nmin, nmax, _graph = hsm.hsm_python(Ztr, C, K=HSM_KNN, w=HSM_W, rho=HSM_RHO, seed=SEED)
            info = {"k_nn": HSM_KNN, "w": HSM_W, "rho": HSM_RHO, "nmin": int(nmin), "nmax": int(nmax),
                    "hsm_internal_runtime_s": float(rt)}
        else:
            km = KMeans(n_clusters=C, n_init=10, random_state=SEED).fit(Ztr)
            labels = km.labels_
        fit_s = time.perf_counter() - t0
        labels = np.asarray(labels, int)
        sizes = np.bincount(labels, minlength=C)
        cents = centroids_of(Ztr, labels, C) if kind == "hsm" else km.cluster_centers_
        risk, n_c, p_c = laplace_risk(labels, y[tr], C)
        info.update({"fit_seconds": float(fit_s), "size_min": int(sizes.min()), "size_max": int(sizes.max()),
                     "size_mean": float(sizes.mean()), "size_cv": float(sizes.std() / sizes.mean()),
                     "n_empty": int((sizes == 0).sum())})
        if kind == "hsm":
            info["capacity_violations"] = int(((sizes < info["nmin"]) | (sizes > info["nmax"])).sum())
        partitions[(kind, feat_name, C)] = {"labels": labels, "cents": cents, "risk": risk, "sizes": sizes, "p": p_c}
        log(f"partition {kind} {feat_name} C={C}: fit {fit_s:.1f}s sizes {sizes.min()}-{sizes.max()} {info}")
        return labels, cents, risk, info

    def eval_partition(kind, feat_name, C, labels, cents, risk, info, with_local=True):
        Z = feats[feat_name]
        tag = "HSM" if kind == "hsm" else "KMeans"
        hard = CellRiskMap(cents, risk, "hard")
        soft = CellRiskMap(cents, risk, "soft", TOPM)
        lat_h = bench_latency(lambda: hard.score(Z[te]))
        lat_s = bench_latency(lambda: soft.score(Z[te]))
        evaluate(f"{tag}-C{C} hard lookup [{feat_name}]", f"{kind}_hard", feat_name,
                 lambda s: hard.score(Z[{"val": va, "test": te}[s]]), extra={"partition": info, "C": C}, latency=lat_h)
        evaluate(f"{tag}-C{C} soft top-{TOPM} [{feat_name}]", f"{kind}_soft", feat_name,
                 lambda s: soft.score(Z[{"val": va, "test": te}[s]]), extra={"partition": info, "C": C}, latency=lat_s)
        if with_local:
            # local LR uses the same representation the partition was built in
            models, n_fb = fit_local_models(labels, Z[tr], y[tr], C, risk)
            loc = CellRiskMap(cents, risk, "local", local_models=models)
            lat_l = bench_latency(lambda: loc.score(Z[te]))
            evaluate(f"{tag}-C{C} coarse-to-fine local LR [{feat_name}]", f"{kind}_local", feat_name,
                     lambda s: loc.score(Z[{"val": va, "test": te}[s]]),
                     extra={"partition": info, "C": C, "local_lr_fallback_cells": n_fb}, latency=lat_l)

    for feat_name in ("summary48", "pca16"):
        for C in CLUSTERS:
            labels, cents, risk, info = run_partition("hsm", feat_name, C)
            eval_partition("hsm", feat_name, C, labels, cents, risk, info)
    for feat_name in ("summary48", "pca16"):
        labels, cents, risk, info = run_partition("kmeans", feat_name, 300)
        eval_partition("kmeans", feat_name, 300, labels, cents, risk, info)
    # supplementary: HSM directly on the raw 144-D windows (diagnostic for high-d behaviour)
    for C in (300,):
        labels, cents, risk, info = run_partition("hsm", "raw144", C)
        eval_partition("hsm", "raw144", C, labels, cents, risk, info)

    out["results"] = results

    # ---- top-5 highest-risk clusters for each HSM partition
    sig = {}
    Xraw_tr = X[tr]
    shot_tr = d["shot_ids"][tr]
    for (kind, feat_name, C), P in partitions.items():
        if kind != "hsm":
            continue
        lab = P["labels"]
        cents_assign_test = np.argmin(sqdist_to_centroids(feats[feat_name][te], P["cents"]), axis=1)
        top = np.argsort(-P["risk"])[:5]
        rows = []
        for c in top:
            m = lab == c
            mt = cents_assign_test == c
            W = Xraw_tr[m].reshape(-1, 12, 12).mean(axis=2).mean(axis=0)  # mean z per signal
            order = np.argsort(-np.abs(W))[:4]
            rows.append({
                "cluster": int(c), "train_size": int(m.sum()),
                "train_pos_rate": float(y[tr][m].mean()), "train_pos_rate_laplace": float(P["risk"][c]),
                "train_distinct_shots": int(len(np.unique(shot_tr[m]))),
                "train_disrupt_shot_frac": float(d["shot_y"][tr][m].mean()),
                "test_windows_routed": int(mt.sum()),
                "test_pos_rate": float(y[te][mt].mean()) if mt.any() else None,
                "mean_z_per_signal": {params[i]: round(float(W[i]), 3) for i in range(12)},
                "dominant_signals": [f"{params[i]} ({W[i]:+.2f})" for i in order],
            })
        # lowest risk for contrast
        sig[f"HSM {feat_name} C={C}"] = rows
    out["top5_high_risk_clusters"] = sig

    out["total_runtime_s"] = time.perf_counter() - t_all
    out["protocol"] = {
        "window_stride_in_npz": "nominal 10 ms (some 2 ms steps near the end of disruptive shots), max 30 windows/shot",
        "shot_level_eval": "windows in the npz only (NOT the 1 ms-stride full-shot sliding eval used by the MLP reports)",
        "clock": "t_disrupt (G1-A: t_ip_80, fallback plasma_end_time); disruptive shots use windows with t_end < t_disrupt",
        "nondisrupt_clip": "non-disrupt windows with t_end <= plasma_end_time (catalog_meta_6124_g1.csv)",
        "tau_lock": "val only, FPR_shot <= 10%, min MDR, tie larger median WT then lower tau; test reported at locked tau",
        "persistence": "K consecutive npz windows with score >= tau; alarm time = end of the K-run",
    }
    (HERE / "results_summary.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    np.savez_compressed(HERE / "scores_val_test.npz",
                        **{f"{k}|{s}": v[i] for k, v in scores_store.items() for i, s in enumerate(("val", "test"))})
    log("done in", round(out["total_runtime_s"], 1), "s")


if __name__ == "__main__":
    main()
