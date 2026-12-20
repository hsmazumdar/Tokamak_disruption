#!/usr/bin/env python
"""Publication-grade per-regime physics interpretation of the 100 balanced cells of
HSM_regB5_censored_local (5 seeds) on open FAIR-MAST.

Leak control: clusters, scalers, encoders and local LR weights are loaded from
gap2_random_models.pkl (fit on random-split TRAIN only). Regime physics / risk
profiles reported for the paper are evaluated on held-out TEST windows/shots.
"""
from __future__ import annotations
import json, sys, time
from datetime import datetime
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

BASE = Path(r"G:\PaperSubmissions2026\IPR_Fusion\IPR_Fusion_Paper\NewWorkMay2026")
EXP = BASE / "hsm_cluster_exp"
CSV_DIR = BASE / "data" / "mast" / "csv"
PROC = BASE / "data" / "mast" / "processed"
sys.path.insert(0, str(EXP))
import run_streaming_1ms_eval as S   # reuse the exact causal 1 ms feature extractor
import run_hsm_risk_map as R

from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score

EPS = 1e-9
C = 100
LOGF = open(EXP / "hsm_regime_physics_log.txt", "w", encoding="utf-8")
def log(*a):
    s = datetime.now().strftime("%H:%M:%S") + " " + " ".join(str(x) for x in a)
    print(s, flush=True); LOGF.write(s + "\n"); LOGF.flush()

T0 = time.perf_counter()
bundle = joblib.load(EXP / "gap2_random_models.pkl")
maps = bundle["regB_maps"]
seeds = [m["seed"] for m in maps]
log("Loaded models; regB seeds:", seeds)

d = np.load(EXP / "enriched_features_tight_g1.npz", allow_pickle=True)
w = np.load(PROC / "windows_50ms_tight_g1.npz", allow_pickle=True)
S100 = d["summary_enriched"].astype(np.float64)
tr, va, te = d["train_idx"].astype(int), d["val_idx"].astype(int), d["test_idx"].astype(int)
sid = d["shot_ids"].astype(int); sy = d["shot_y"].astype(int)
t_end = d["t_end"].astype(float); t_dis = d["t_disrupt"].astype(float)
dt = t_dis - t_end
isd = sy == 1
yB = (isd & (dt >= 0.015 - EPS) & (dt <= 0.150 + EPS)).astype(int)
y150 = (isd & (dt <= 0.150 + EPS)).astype(int)            # disruptive shot, dt <= 150 ms
yE = (isd & (dt >= 0.020 - EPS) & (dt <= 0.100 + EPS)).astype(int)
keepB = tr[~(isd[tr] & (dt[tr] < 0.015 - EPS))]

base_norm = json.loads((PROC / "norm_stats_mast_windows_50ms_tight_g1.json").read_text())
emeta = json.loads((EXP / "enriched_build_meta.json").read_text())["train_only_stats"]
BASE_COLS = S.BASE_COLS; EXTRA_COLS = S.EXTRA_COLS; ALL = BASE_COLS + EXTRA_COLS
NCH = len(ALL)

# ---------------- physical-unit reconstruction of window 'last' and 50 ms slope ----------------
traj = d["X_traj_enriched"].astype(np.float64)            # (N, 12, 25) channel-normalised
tt = np.arange(12, dtype=np.float64); tc = tt - tt.mean(); den = float((tc ** 2).sum())
mu_c = np.array([base_norm[c]["mean"] if c in base_norm else emeta[c]["train_mean"] for c in ALL])
sd_c = np.array([base_norm[c]["std"] if c in base_norm else emeta[c]["train_std"] for c in ALL])
z_last = traj[:, -1, :]                                   # channel z-score at window end
phys_last = z_last * sd_c + mu_c
Wm = traj.mean(axis=1)                                    # (N, 25)
z_slope_idx = ((traj - Wm[:, None, :]) * tc[None, :, None]).sum(axis=1) / den   # z per index step
phys_slope50 = z_slope_idx * 11.0 * sd_c                  # physical change across the 50 ms window
# slope z-score: standardise physical slope on TRAIN windows only
sl_mu = phys_slope50[tr].mean(0); sl_sd = phys_slope50[tr].std(0); sl_sd[sl_sd < 1e-12] = 1.0
z_slope = (phys_slope50 - sl_mu) / sl_sd
# window-mean z (channel units) for completeness
z_mean = Wm
log("Physical reconstruction done", phys_last.shape)

X = bundle["x_scaler"].transform(S100)

def penult(m, Z):
    h = np.maximum(Z @ m.coefs_[0] + m.intercepts_[0], 0.0)
    return np.maximum(h @ m.coefs_[1] + m.intercepts_[1], 0.0)

def assign_and_score(m, Xq):
    Z = m["z_sc"].transform(penult(m["enc"], Xq))
    D = R.sqdist_to_centroids(Z, m["P"]["cents"])
    cell = np.argmin(D, axis=1)
    sc = np.empty(len(Z)); loc = np.empty(len(Z))
    P = m["P"]
    for c in range(C):
        mm = cell == c
        if not mm.any(): continue
        loc[mm] = P["risk"][c] if P["models"][c] is None else P["models"][c].predict_proba(Z[mm])[:, 1]
    return cell, loc, Z

cells = {}; locs = {}; Zs = {}
for m in maps:
    cell, loc, Z = assign_and_score(m, X)
    cells[m["seed"]] = cell; locs[m["seed"]] = loc; Zs[m["seed"]] = Z
ens_local = np.mean([locs[s] for s in seeds], axis=0)
log("Assigned all windows for 5 seeds")

def cv(x):
    x = np.asarray(x, float); return float(x.std() / x.mean()) if x.mean() > 0 else float("nan")

# ---------------- 1. occupancy & calibration ----------------
occ = {}
for s in seeds:
    cell = cells[s]; P = [m for m in maps if m["seed"] == s][0]["P"]
    rec = {}
    for nm, idx in (("train_fit_keepB", keepB), ("train_all", tr), ("test", te)):
        cnt = np.bincount(cell[idx], minlength=C)
        rec[nm] = {"min": int(cnt.min()), "median": float(np.median(cnt)), "max": int(cnt.max()),
                   "mean": round(float(cnt.mean()), 1), "cv": round(cv(cnt), 3),
                   "empty_cells": int((cnt == 0).sum()), "n_windows": int(len(idx))}
    # train risk per cell: Laplace risk stored in model + empirical yB rate on keepB
    tr_risk = P["risk"].astype(float)
    cnt_tr = np.bincount(cell[keepB], minlength=C)
    emp_tr = np.bincount(cell[keepB], weights=yB[keepB], minlength=C) / np.maximum(cnt_tr, 1)
    cnt_te = np.bincount(cell[te], minlength=C)
    rateB_te = np.bincount(cell[te], weights=yB[te], minlength=C) / np.maximum(cnt_te, 1)
    rate150_te = np.bincount(cell[te], weights=y150[te], minlength=C) / np.maximum(cnt_te, 1)
    rateE_te = np.bincount(cell[te], weights=yE[te], minlength=C) / np.maximum(cnt_te, 1)
    ok = cnt_te > 0
    rec["calibration_train_risk_vs_test"] = {
        "pearson_vs_test_yB_rate": round(float(pearsonr(tr_risk[ok], rateB_te[ok])[0]), 4),
        "spearman_vs_test_yB_rate": round(float(spearmanr(tr_risk[ok], rateB_te[ok])[0]), 4),
        "pearson_vs_test_disrupt150_rate": round(float(pearsonr(tr_risk[ok], rate150_te[ok])[0]), 4),
        "spearman_vs_test_disrupt150_rate": round(float(spearmanr(tr_risk[ok], rate150_te[ok])[0]), 4),
        "pearson_vs_test_early20_100_rate": round(float(pearsonr(tr_risk[ok], rateE_te[ok])[0]), 4),
        "spearman_vs_test_early20_100_rate": round(float(spearmanr(tr_risk[ok], rateE_te[ok])[0]), 4),
        "n_cells_used": int(ok.sum()),
    }
    # risk spread
    rec["train_risk_range"] = [round(float(tr_risk.min()), 4), round(float(tr_risk.max()), 4)]
    rec["n_local_lr_fallback_cells"] = int(sum(1 for mm in P["models"] if mm is None))
    occ[str(s)] = rec
    log(f"seed {s}: test CV={rec['test']['cv']} empty={rec['test']['empty_cells']} calib={rec['calibration_train_risk_vs_test']}")

# cross-seed stability
def top_mask_by_cellrisk(s, idx, frac=0.20, use="train"):
    cell = cells[s]
    P = [m for m in maps if m["seed"] == s][0]["P"]
    r = P["risk"]
    k = int(round(frac * C))
    top_cells = np.argsort(-r)[:k]
    return np.isin(cell[idx], top_cells)

stab = {"partition_AMI_test": {}, "partition_ARI_test": {}, "top20pct_risk_window_jaccard_test": {},
        "top20pct_risk_window_jaccard_train": {}, "seed_local_score_spearman_test": {}}
for i, a in enumerate(seeds):
    for b in seeds[i + 1:]:
        key = f"{a}_vs_{b}"
        stab["partition_AMI_test"][key] = round(float(adjusted_mutual_info_score(cells[a][te], cells[b][te])), 4)
        stab["partition_ARI_test"][key] = round(float(adjusted_rand_score(cells[a][te], cells[b][te])), 4)
        for nm, idx in (("test", te), ("train", tr)):
            ma, mb = top_mask_by_cellrisk(a, idx), top_mask_by_cellrisk(b, idx)
            j = float((ma & mb).sum() / max((ma | mb).sum(), 1))
            stab[f"top20pct_risk_window_jaccard_{nm}"][key] = round(j, 4)
        stab["seed_local_score_spearman_test"][key] = round(float(spearmanr(locs[a][te], locs[b][te])[0]), 4)
# agreement with ensemble
ens_agree = {}
for s in seeds:
    ens_agree[str(s)] = round(float(spearmanr(locs[s][te], ens_local[te])[0]), 4)
stab["seed_vs_ensemble5_local_spearman_test"] = ens_agree
# fraction of test windows flagged top-20% by >=k seeds
M = np.stack([top_mask_by_cellrisk(s, te) for s in seeds]).sum(0)
stab["test_windows_top20_by_n_seeds"] = {str(k): int((M == k).sum()) for k in range(6)}
u_any = int((M >= 1).sum()); u_all = int((M == 5).sum()); u_maj = int((M >= 3).sum())
stab["top20_consensus"] = {"any_seed": u_any, "majority_ge3": u_maj, "all5": u_all,
                           "all5_over_any": round(u_all / max(u_any, 1), 4),
                           "all5_over_majority": round(u_all / max(u_maj, 1), 4)}
for k in ("partition_AMI_test", "top20pct_risk_window_jaccard_test", "seed_local_score_spearman_test"):
    v = list(stab[k].values()); stab[k + "_mean"] = round(float(np.mean(v)), 4)
log("stability:", {k: stab[k] for k in stab if k.endswith("_mean")}, stab["top20_consensus"])

# ---------------- 3b. local LR weight diversity (seed 42 + all seeds) ----------------
def lr_diversity(s):
    P = [m for m in maps if m["seed"] == s][0]["P"]
    Ws, ids = [], []
    for c, mm in enumerate(P["models"]):
        if mm is None: continue
        Ws.append(mm.coef_[0]); ids.append(c)
    Ws = np.array(Ws)
    Wn = Ws / np.maximum(np.linalg.norm(Ws, axis=1, keepdims=True), 1e-12)
    G = Wn @ Wn.T
    iu = np.triu_indices(len(Ws), 1)
    cos = G[iu]
    # global LR on the same 16-D embedding (train keepB, yB) for reference
    from sklearn.linear_model import LogisticRegression
    Z = Zs[s]
    g = LogisticRegression(C=1.0, max_iter=2000).fit(Z[keepB], yB[keepB])
    gw = g.coef_[0] / np.linalg.norm(g.coef_[0])
    cg = Wn @ gw
    # weight diversity among top-risk cells only
    risk = P["risk"]; top = np.argsort(-risk)[:20]
    sel = [i for i, c in enumerate(ids) if c in top]
    Gt = G[np.ix_(sel, sel)]; iut = np.triu_indices(len(sel), 1)
    # null: random unit vectors in 16-D
    rng = np.random.default_rng(0); Rv = rng.normal(size=(len(Ws), 16)); Rv /= np.linalg.norm(Rv, axis=1, keepdims=True)
    Gr = Rv @ Rv.T; rc = Gr[iu]
    return {
        "n_local_models": int(len(Ws)),
        "pairwise_cosine_mean": round(float(cos.mean()), 4),
        "pairwise_cosine_median": round(float(np.median(cos)), 4),
        "pairwise_cosine_p05_p95": [round(float(np.percentile(cos, 5)), 4), round(float(np.percentile(cos, 95)), 4)],
        "pairwise_abs_cosine_mean": round(float(np.abs(cos).mean()), 4),
        "frac_pairs_cosine_below_0.5": round(float((cos < 0.5).mean()), 4),
        "frac_pairs_negative_cosine": round(float((cos < 0).mean()), 4),
        "cosine_to_global_LR_mean": round(float(cg.mean()), 4),
        "cosine_to_global_LR_median": round(float(np.median(cg)), 4),
        "cosine_to_global_LR_min": round(float(cg.min()), 4),
        "top20_risk_cells_pairwise_cosine_mean": round(float(Gt[iut].mean()), 4) if len(sel) > 1 else None,
        "random_unit_vector_null_abs_cosine_mean": round(float(np.abs(rc).mean()), 4),
        "weight_norm_median": round(float(np.median(np.linalg.norm(Ws, axis=1))), 4),
    }, cos, cg, ids
div = {}
for s in seeds:
    div[str(s)], cos_s, cg_s, ids_s = lr_diversity(s)
    if s == 42:
        cos42, cg42, ids42 = cos_s, cg_s, ids_s
    log(f"LR diversity seed {s}: {div[str(s)]}")

# ---------------- 2. per-regime physical profiling (seed 42, test windows) ----------------
KEY = ["ip", "dip_dt", "q95", "li", "beta_n", "wmhd", "greenwald_fraction", "p_rad", "v_loop_dynamic",
       "rmagz", "kappa", "t_e_core", "n_e_core", "p_nbi", "sxr", "d_alpha", "dn_dt", "beta_p", "a_minor", "n_e"]
ci = {c: ALL.index(c) for c in ALL}
s42 = 42
cell42 = cells[s42]
P42 = [m for m in maps if m["seed"] == 42][0]["P"]
rows = []
prof_z = np.zeros((C, NCH)); prof_zs = np.zeros((C, NCH))
for c in range(C):
    m_tr = keepB[cell42[keepB] == c]
    m_te = te[cell42[te] == c]
    r = {"cell": c, "train_risk_laplace_yB": float(P42["risk"][c]),
         "n_train_keepB": int(len(m_tr)),
         "train_yB_rate": float(yB[m_tr].mean()) if len(m_tr) else np.nan,
         "n_test": int(len(m_te)),
         "n_test_shots": int(len(np.unique(sid[m_te]))) if len(m_te) else 0}
    if len(m_te):
        dis = m_te[isd[m_te]]
        r.update({
            "test_yB_rate": float(yB[m_te].mean()),
            "test_disrupt_rate": float(y150[m_te].mean()),
            "test_disrupt_shot_window_frac": float(isd[m_te].mean()),
            "test_early20_100_rate": float(yE[m_te].mean()),
            "median_dt_ms_disruptive": float(np.median(dt[dis]) * 1000) if len(dis) else np.nan,
            "median_t_end_s": float(np.median(t_end[m_te])),
            "local_lr_mean_score": float(locs[42][m_te].mean()),
            "ensemble5_local_mean_score": float(ens_local[m_te].mean()),
        })
        for ch in ALL:
            k = ci[ch]
            r[f"med_{ch}"] = float(np.median(phys_last[m_te, k]))
            r[f"z_{ch}"] = float(z_last[m_te, k].mean())
            r[f"med_slope50_{ch}"] = float(np.median(phys_slope50[m_te, k]))
            r[f"zs_{ch}"] = float(z_slope[m_te, k].mean())
            prof_z[c, k] = r[f"z_{ch}"]; prof_zs[c, k] = r[f"zs_{ch}"]
        r["med_abs_rmagz"] = float(np.median(np.abs(phys_last[m_te, ci["rmagz"]])))
        r["z_abs_rmagz"] = float(np.mean(((np.abs(phys_last[m_te, ci["rmagz"]]) - np.abs(phys_last[tr, ci["rmagz"]]).mean()) / np.abs(phys_last[tr, ci["rmagz"]]).std())))
    rows.append(r)
tab = pd.DataFrame(rows)
tab.to_csv(EXP / "hsm_100_regimes_table.csv", index=False, float_format="%.6g")
log("Saved hsm_100_regimes_table.csv", tab.shape)

# ---------------- 3. pathway analysis ----------------
glob_te = {ch: float(z_last[te, ci[ch]].mean()) for ch in ALL}
def zc(c, ch): return prof_z[c, ci[ch]]
def zs(c, ch): return prof_zs[c, ci[ch]]

# pathway signature scores (in z units; higher = stronger signature)
def signatures(c):
    rad = np.mean([zc(c, "p_rad"), zc(c, "v_loop_dynamic"), -zs(c, "t_e_core"), -zs(c, "wmhd")])
    vert = np.mean([tab.loc[c, "z_abs_rmagz"], abs(zs(c, "rmagz")), -zs(c, "kappa"), -zc(c, "kappa")])
    dens = np.mean([zc(c, "greenwald_fraction"), zc(c, "n_e_core"), zc(c, "li"), zc(c, "beta_n")])
    curr = np.mean([-zc(c, "dip_dt"), -zc(c, "ip"), zc(c, "q95"), zc(c, "li")])
    lowbeta = np.mean([-zc(c, "wmhd"), -zc(c, "beta_n"), -zc(c, "p_nbi")])
    return {"radiative_loopV": float(rad), "vertical_shape": float(vert), "density_Greenwald_MHD": float(dens),
            "current_decay_ramp": float(curr), "low_stored_energy": float(lowbeta)}
sig = pd.DataFrame([{"cell": c, **signatures(c)} for c in range(C)])

valid = tab["n_test"] >= 30
top_train = tab.sort_values("train_risk_laplace_yB", ascending=False)["cell"].head(15).tolist()
top_test = tab[valid].sort_values("test_early20_100_rate", ascending=False)["cell"].head(15).tolist()
bot_train = tab.sort_values("train_risk_laplace_yB", ascending=True)["cell"].head(15).tolist()
bot_testE = tab[valid].sort_values(["test_early20_100_rate", "test_disrupt_rate"], ascending=True)["cell"].head(15).tolist()
log("top15 by train risk:", top_train)
log("top15 by test early20_100:", top_test, "overlap", len(set(top_train) & set(top_test)))
log("bottom15 by train risk:", bot_train)

# clustering of the top-risk cells in physics z-space (level + slope z of key channels)
FEAT = KEY
FZ = np.concatenate([prof_z[:, [ci[c] for c in FEAT]], prof_zs[:, [ci[c] for c in FEAT]]], axis=1)
def cluster_cells(cells_list):
    Xc = FZ[cells_list]
    out = {}
    for k in (2, 3, 4, 5):
        if len(cells_list) <= k: continue
        lab = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(Xc)
        out[k] = {"silhouette": round(float(silhouette_score(Xc, lab)), 4),
                  "labels": {int(c): int(l) for c, l in zip(cells_list, lab)},
                  "sizes": np.bincount(lab).tolist()}
    # mean pairwise correlation of cell profiles
    Xn = Xc - Xc.mean(1, keepdims=True)
    Xn /= np.maximum(np.linalg.norm(Xn, axis=1, keepdims=True), 1e-12)
    Gm = Xn @ Xn.T; iu = np.triu_indices(len(cells_list), 1)
    out["mean_pairwise_profile_corr"] = round(float(Gm[iu].mean()), 4)
    out["median_pairwise_profile_corr"] = round(float(np.median(Gm[iu])), 4)
    # PCA variance explained by PC1
    Xcs = (Xc - Xc.mean(0)) / np.maximum(Xc.std(0), 1e-9)
    sv = np.linalg.svd(Xcs, compute_uv=False); ve = sv ** 2 / (sv ** 2).sum()
    out["pca_var_explained_top3"] = [round(float(v), 4) for v in ve[:3]]
    return out
union_top = sorted(set(top_train) | set(top_test))
cl_train = cluster_cells(top_train)
cl_union = cluster_cells(union_top)
log("cluster top_train:", {k: v for k, v in cl_train.items()})
log("cluster union:", {k: v for k, v in cl_union.items()})

def cell_brief(c):
    r = tab.loc[c]
    o = {"cell": int(c), "train_risk": round(float(r["train_risk_laplace_yB"]), 4), "n_test": int(r["n_test"]),
         "test_yB_rate": round(float(r["test_yB_rate"]), 4), "test_disrupt150_rate": round(float(r["test_disrupt_rate"]), 4),
         "test_early20_100_rate": round(float(r["test_early20_100_rate"]), 4),
         "median_dt_ms": None if not np.isfinite(r["median_dt_ms_disruptive"]) else round(float(r["median_dt_ms_disruptive"]), 1),
         "median_t_end_s": round(float(r["median_t_end_s"]), 3),
         "local_lr_mean_score": round(float(r["local_lr_mean_score"]), 4)}
    for ch in KEY:
        o[ch] = {"median": float(f"{r[f'med_{ch}']:.5g}"), "z": round(float(r[f"z_{ch}"]), 2),
                 "slope50_median": float(f"{r[f'med_slope50_{ch}']:.4g}"), "slope_z": round(float(r[f"zs_{ch}"]), 2)}
    o["abs_rmagz"] = {"median": float(f"{r['med_abs_rmagz']:.4g}"), "z": round(float(r["z_abs_rmagz"]), 2)}
    o["signatures"] = {k: round(v, 3) for k, v in sig.loc[c].items() if k != "cell"}
    ss = o["signatures"]; best = max(ss, key=ss.get); srt = sorted(ss.values(), reverse=True)
    o["dominant_signature"] = best; o["signature_margin"] = round(srt[0] - srt[1], 3)
    # strongest signed deviations
    devs = []
    for ch in KEY:
        devs.append((ch, round(float(r[f"z_{ch}"]), 2))); devs.append(("slope_" + ch, round(float(r[f"zs_{ch}"]), 2)))
    devs.sort(key=lambda x: -abs(x[1]))
    o["top_abs_z_deviations"] = devs[:6]
    return o
top_briefs = [cell_brief(c) for c in top_train]
top_test_briefs = [cell_brief(c) for c in top_test if c not in top_train]
bot_briefs = [cell_brief(c) for c in bot_train]

# group means for top vs bottom
def group_summary(lst):
    o = {"cells": [int(c) for c in lst], "n_test_windows": int(tab.loc[lst, "n_test"].sum())}
    m_te = te[np.isin(cell42[te], lst)]
    o["pooled_test_early20_100_rate"] = round(float(yE[m_te].mean()), 4)
    o["pooled_test_yB_rate"] = round(float(yB[m_te].mean()), 4)
    o["pooled_test_disrupt150_rate"] = round(float(y150[m_te].mean()), 4)
    dd = dt[m_te[isd[m_te]]]
    o["pooled_median_dt_ms_disruptive"] = round(float(np.median(dd) * 1000), 1) if len(dd) else None
    for ch in KEY:
        k = ci[ch]
        o[ch] = {"median_phys": float(f"{np.median(phys_last[m_te, k]):.5g}"), "mean_z": round(float(z_last[m_te, k].mean()), 3),
                 "median_slope50_phys": float(f"{np.median(phys_slope50[m_te, k]):.4g}"), "mean_slope_z": round(float(z_slope[m_te, k].mean()), 3)}
    return o
grp_top = group_summary(top_train); grp_bot = group_summary(bot_train); grp_top_test = group_summary(top_test)
all_te = {"n_test_windows": int(len(te)), "test_early20_100_rate": round(float(yE[te].mean()), 4), "test_yB_rate": round(float(yB[te].mean()), 4)}

# global test medians for reference
glob_phys = {ch: {"median_phys_test": float(f"{np.median(phys_last[te, ci[ch]]):.5g}"),
                  "median_slope50_test": float(f"{np.median(phys_slope50[te, ci[ch]]):.4g}")} for ch in KEY}

np.savez(EXP / "hsm_regime_physics_intermediate.npz", cell42=cell42, ens_local=ens_local,
         **{f"cell_{s}": cells[s] for s in seeds}, **{f"loc_{s}": locs[s] for s in seeds})

out = {
    "generated_ist": datetime.now().strftime("%Y-%m-%d %H:%M:%S IST"),
    "model": "HSM_regB5_censored_local from gap2_random_models.pkl (train-only fit); exemplar seed 42 for per-cell physics",
    "leak_control": "Cells/scalers/local LR from random-split train (keepB censoring). Profiles, rates and calibration evaluated on held-out random-split test windows (25,389 windows, 866 shots).",
    "definitions": {
        "test_disrupt_rate": "fraction of test windows in cell with shot_y==1 and dt<=150 ms",
        "test_yB_rate": "fraction with shot_y==1 and dt in [15,150] ms (training target of Regime B)",
        "test_early20_100_rate": "fraction with shot_y==1 and dt in [20,100] ms",
        "z_channel": "channel-level train z-score at window end (last of 12 subsampled points)",
        "slope50": "physical change across the 50 ms trailing window (linear fit over 12 subsampled points)",
        "slope_z": "slope50 standardised with train-window mean/std",
        "physical_units_note": "extra channels are recovered after train-median imputation and [0.1,99.9]% clipping, i.e. values as seen by the model",
    },
    "occupancy_and_calibration": occ,
    "cross_seed_stability": stab,
    "local_lr_weight_diversity": div,
    "test_overall": all_te,
    "global_test_reference": glob_phys,
    "top15_by_train_risk": top_briefs,
    "top15_by_test_early20_100_extra_cells": top_test_briefs,
    "top15_by_test_early20_100": [int(c) for c in top_test],
    "bottom15_safest_by_train_risk": bot_briefs,
    "group_top15_train_risk": grp_top,
    "group_top15_test_early": grp_top_test,
    "group_bottom15_train_risk": grp_bot,
    "clustering_top15_train_risk_cells": cl_train,
    "clustering_union_top_cells": cl_union,
}
(EXP / "hsm_regime_physics_results.json").write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")
sig.to_csv(EXP / "hsm_regime_signatures.csv", index=False, float_format="%.4f")
log(f"Saved hsm_regime_physics_results.json in {time.perf_counter()-T0:.1f}s")






# =====================================================================================
# 4. 1 ms test-shot regime trajectories
# =====================================================================================
from numpy.lib.stride_tricks import sliding_window_view
TAU_K3_10 = float(json.loads((EXP / "streaming_1ms_results.json").read_text())["models"]["HSM_regB5_censored_local"]["K3"]["FPR10"]["tau"])
log("tau K3@10% (val-locked, from streaming_1ms_results.json):", TAU_K3_10)
mu12, sd12, mu_e, sd_e, val_shots, test_shots = S.load_train_summary_stats()
pend = S.load_plasma_end_map()
rmaps = bundle["regB_maps"]
m42 = [m for m in rmaps if m["seed"] == 42][0]

def stream_shot(sh):
    t_ticks, S100s = S.extract_shot_1ms_features(sh["shot_id"], sh["shot_y"], sh["t_disrupt"], pend.get(sh["shot_id"], float("nan")),
                                                 base_norm, emeta, mu12, sd12, mu_e, sd_e)
    if len(t_ticks) == 0:
        return None
    Xq = bundle["x_scaler"].transform(S100s)
    per = []; cells_ = []
    for m in rmaps:
        Z = m["z_sc"].transform(penult(m["enc"], Xq))
        cl = np.argmin(R.sqdist_to_centroids(Z, m["P"]["cents"]), axis=1)
        cells_.append(cl)
        per.append(S.hsm_local(m["P"], Z))
    ens = np.mean(per, axis=0)
    return {"t": t_ticks, "S": S100s, "ens": ens, "cell42": cells_[seeds.index(42)], "loc42": per[seeds.index(42)], "cells_all": cells_}

def k3_alarm(t, s, td):
    if len(s) < 3: return None, None
    mk = sliding_window_view(s, 3).min(axis=1); tk = t[2:]
    h = np.flatnonzero(mk >= TAU_K3_10)
    if not len(h): return None, None
    return float(tk[h[0]]), float((td - tk[h[0]]) * 1000)

traces = {}; summ = []
t1 = time.perf_counter()
for i, sh in enumerate(test_shots):
    r = stream_shot(sh)
    if r is None: continue
    ta, wt = k3_alarm(r["t"], r["ens"], sh["t_disrupt"]) if sh["shot_y"] == 1 else (None, None)
    fa = None
    if sh["shot_y"] == 0:
        mk = sliding_window_view(r["ens"], 3).min(axis=1) if len(r["ens"]) >= 3 else np.array([-np.inf])
        fa = bool(mk.max() >= TAU_K3_10)
    # cell at alarm (seed 42) and dominant cell in [alarm, td-20ms]
    c_alarm = None; dom_pre = None
    if ta is not None:
        ia = int(np.argmin(np.abs(r["t"] - ta))); c_alarm = int(r["cell42"][ia])
        msk = (r["t"] >= ta) & (r["t"] <= sh["t_disrupt"] - 0.020)
        if msk.any():
            dom_pre = int(np.bincount(r["cell42"][msk], minlength=C).argmax())
    summ.append({"shot_id": sh["shot_id"], "shot_y": sh["shot_y"], "t_disrupt": sh["t_disrupt"], "n_ticks": int(len(r["t"])),
                 "alarm_t": ta, "wt_ms": wt, "false_alarm": fa, "cell42_at_alarm": c_alarm, "dominant_cell42_alarm_to_td_minus20": dom_pre,
                 "max_ens": float(r["ens"].max())})
    traces[sh["shot_id"]] = r
    if (i + 1) % 200 == 0: log(f"  streamed {i+1}/{len(test_shots)} test shots ({time.perf_counter()-t1:.0f}s)")
sdf = pd.DataFrame(summ)
sdf.to_csv(EXP / "hsm_regime_1ms_test_shot_summary.csv", index=False)
dis = sdf[sdf.shot_y == 1]; nd = sdf[sdf.shot_y == 0]
det30 = dis[dis.wt_ms >= 30]
log(f"test disruptive={len(dis)} detected={int(dis.wt_ms.notna().sum())} WT>=30ms: {len(det30)}; non-disruptive={len(nd)} false alarms={int(nd.false_alarm.sum())} ({100*nd.false_alarm.mean():.2f}%)")
log("dominant pre-disruption cell42 among WT>=30 shots:", det30.dominant_cell42_alarm_to_td_minus20.value_counts().head(12).to_dict())
log("cell42 at alarm among WT>=30 shots:", det30.cell42_at_alarm.value_counts().head(12).to_dict())

# choose 3 disruptive shots caught early, spanning different high-risk cells; prefer WT near/above median and
# dominant cell among the top-risk set; one clean non-disruptive shot
top_set = set(union_top)
cand = det30[det30.dominant_cell42_alarm_to_td_minus20.isin(top_set)].copy()
# physics grouping of top cells from clustering (k=3 on union)
grp_lab = cl_union[3]["labels"] if 3 in cl_union else cl_union["3"]["labels"]
cand["grp"] = cand.dominant_cell42_alarm_to_td_minus20.map(lambda c: grp_lab.get(int(c), -1))
chosen = []
for g, sub in cand.groupby("grp"):
    sub = sub[(sub.wt_ms >= 45) & (sub.wt_ms <= 200)].sort_values("wt_ms", ascending=False)
    # pick the shot whose dominant cell is most frequent within group, longest reasonable WT
    if len(sub):
        chosen.append(int(sub.iloc[len(sub)//3].shot_id))
if len(chosen) < 3:
    for s_ in cand.sort_values("wt_ms", ascending=False).shot_id:
        if int(s_) not in chosen: chosen.append(int(s_))
        if len(chosen) == 3: break
chosen = chosen[:3]
clean = nd[(nd.false_alarm == False)].copy()
# clean shot: long, typical flattop, max score well below tau
clean = clean[clean.n_ticks >= clean.n_ticks.median()].sort_values("max_ens")
clean_shot = int(clean.iloc[len(clean)//4].shot_id)
log("chosen disruptive shots:", chosen, "clean:", clean_shot)

# physical signals at 1 ms from raw CSV (causal ffill, polarity convention as in streaming eval)
SIG = ["ip", "p_rad", "v_loop_dynamic", "rmagz", "wmhd", "q95"]
def raw_signals(shot_id):
    df = pd.read_csv(CSV_DIR / f"{shot_id}.csv", usecols=["time"] + SIG)
    t = df["time"].to_numpy(float)
    arr = df[SIG].to_numpy(float)
    ip = arr[:, 0]; fin = ip[np.isfinite(ip)]
    inv = bool(fin.size and float(np.nanmedian(fin)) < -1e3)
    arr[:, 0] = np.abs(ip)
    if inv: arr[:, SIG.index("v_loop_dynamic")] *= -1
    arr = S.causal_ffill_2d(arr)
    return t, arr

traj_rows = []
def raw_missing_flags(shot_id):
    df = pd.read_csv(CSV_DIR / f"{shot_id}.csv", usecols=["time"] + SIG)
    return {nm: ~np.isfinite(df[nm].to_numpy(float)) for nm in SIG}
shot_info = []
for s_ in chosen + [clean_shot]:
    r = traces[s_]; row = sdf[sdf.shot_id == s_].iloc[0]
    tt_, arr = raw_signals(s_)
    idx = np.searchsorted(tt_, r["t"], side="right") - 1
    risk42 = P42["risk"][r["cell42"]]
    df = pd.DataFrame({"shot_id": s_, "t_s": r["t"], "cell42": r["cell42"], "cell42_train_risk": risk42,
                       "local42_score": r["loc42"], "ensemble5_local_score": r["ens"]})
    for k, nm in enumerate(SIG):
        df[nm] = arr[idx, k]
    flags = raw_missing_flags(s_)
    for nm in SIG:
        df[nm + "_missing_or_ffilled"] = flags[nm][idx]
    mk = np.full(len(r["t"]), np.nan)
    if len(r["t"]) >= 3: mk[2:] = sliding_window_view(r["ens"], 3).min(axis=1)
    df["ensemble5_trailing_min3"] = mk
    traj_rows.append(df)
    # regime transitions: run-length encode cell42
    cl = r["cell42"]; runs = []
    start = 0
    for i in range(1, len(cl) + 1):
        if i == len(cl) or cl[i] != cl[start]:
            if (i - start) >= 3:   # ignore <3 ms flickers
                runs.append({"cell": int(cl[start]), "t_start": round(float(r["t"][start]), 3), "t_end": round(float(r["t"][i-1]), 3),
                             "dur_ms": int(i - start), "train_risk": round(float(P42["risk"][cl[start]]), 3)})
            start = i
    # merge consecutive same-cell runs separated by flickers
    merged = []
    for rr in runs:
        if merged and merged[-1]["cell"] == rr["cell"]:
            merged[-1]["t_end"] = rr["t_end"]; merged[-1]["dur_ms"] += rr["dur_ms"]
        else:
            merged.append(dict(rr))
    td = float(row.t_disrupt) if row.shot_y == 1 else None
    info = {"shot_id": int(s_), "shot_y": int(row.shot_y), "t_disrupt": td, "alarm_t": row.alarm_t if pd.notna(row.alarm_t) else None,
            "wt_ms": float(row.wt_ms) if pd.notna(row.wt_ms) else None, "false_alarm": None if pd.isna(row.false_alarm) else bool(row.false_alarm),
            "cell42_at_alarm": None if pd.isna(row.cell42_at_alarm) else int(row.cell42_at_alarm),
            "dominant_cell42_alarm_to_td_minus20": None if pd.isna(row.dominant_cell42_alarm_to_td_minus20) else int(row.dominant_cell42_alarm_to_td_minus20),
            "max_ens": round(float(row.max_ens), 4), "n_ticks": int(row.n_ticks),
            "regime_runs_ge3ms": merged}
    if td is not None:
        # physics at alarm and at td-20ms
        for tag, tq in (("alarm", row.alarm_t), ("td_minus_20ms", td - 0.020), ("td_minus_100ms", td - 0.100)):
            if tq is None or not np.isfinite(tq): continue
            ii = int(np.argmin(np.abs(r["t"] - tq)))
            info[f"state_{tag}"] = {"t": round(float(r["t"][ii]), 3), "cell42": int(r["cell42"][ii]), "ens": round(float(r["ens"][ii]), 4),
                                    **{nm: float(f"{arr[idx[ii], k]:.5g}") for k, nm in enumerate(SIG)}}
        # time spent in top-risk cells in last 150 ms
        last = r["t"] >= td - 0.150
        info["frac_ticks_last150ms_in_top_risk_cells"] = round(float(np.isin(r["cell42"][last], list(top_set)).mean()), 3)
        info["cells_last150ms_counts"] = {int(k): int(v) for k, v in zip(*np.unique(r["cell42"][last], return_counts=True))}
    else:
        last = np.ones(len(r["t"]), bool)
        info["cells_counts"] = {int(k): int(v) for k, v in zip(*np.unique(r["cell42"], return_counts=True))}
        info["frac_ticks_in_top_risk_cells"] = round(float(np.isin(r["cell42"], list(top_set)).mean()), 4)
    shot_info.append(info)
    log("shot", s_, json.dumps({k: v for k, v in info.items() if k != "regime_runs_ge3ms"})[:1500])
    log("  runs:", [(x["cell"], x["t_start"], x["dur_ms"], x["train_risk"]) for x in merged])
pd.concat(traj_rows).to_csv(EXP / "hsm_regime_1ms_shot_traces.csv", index=False)

# =====================================================================================
# 5. Figures
# =====================================================================================
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# safest flattop cells: low train risk AND flattop-like (median Ip > 300 kA, median t_end > 0.08 s)
tf = tab[(tab.med_ip > 4.0e5) & (tab.median_t_end_s >= 0.08) & (tab.median_t_end_s <= 0.32) & (tab.zs_ip > -0.5) & (tab.n_test >= 30)].sort_values("train_risk_laplace_yB")
safe_flat = tf.cell.head(15).astype(int).tolist()
bot_train_i = [int(c) for c in bot_train]

# Fig 1: heatmap
cols_lvl = KEY
cols_sl = ["ip", "dip_dt", "wmhd", "kappa", "t_e_core", "p_rad", "rmagz", "q95", "p_nbi"]
def block(cells_list):
    A = np.concatenate([prof_z[cells_list][:, [ci[c] for c in cols_lvl]], prof_zs[cells_list][:, [ci[c] for c in cols_sl]]], axis=1)
    return A
groups = [("Top-15 high-risk regimes (by train risk)", [int(c) for c in top_train]),
          ("Bottom-15 lowest train-risk regimes", bot_train_i),
          ("15 safest flattop regimes (low risk; median Ip>400 kA, 0.08<=t_end<=0.32 s, not ramping down)", safe_flat)]
fig, axes = plt.subplots(3, 1, figsize=(15, 15), gridspec_kw={"hspace": 0.45})
labels_x = [c for c in cols_lvl] + [f"slope {c}" for c in cols_sl]
for ax, (title, lst) in zip(axes, groups):
    A = block(lst)
    im = ax.imshow(A, cmap="RdBu_r", vmin=-2.5, vmax=2.5, aspect="auto")
    ax.set_xticks(range(len(labels_x))); ax.set_xticklabels(labels_x, rotation=60, ha="right", fontsize=8)
    yl = []
    for c in lst:
        rr = tab.loc[c]
        dtm = rr.median_dt_ms_disruptive
        yl.append(f"cell {c} | risk {rr.train_risk_laplace_yB:.2f} | early[20,100] {100*rr.test_early20_100_rate:.1f}% | med dt {dtm:.0f} ms" if np.isfinite(dtm) else f"cell {c} | risk {rr.train_risk_laplace_yB:.2f} | early {100*rr.test_early20_100_rate:.1f}%")
    ax.set_yticks(range(len(lst))); ax.set_yticklabels(yl, fontsize=8)
    ax.set_title(title + "  — mean test-window z-score (held-out test)", fontsize=11)
    for i in range(A.shape[0]):
        for jj in range(A.shape[1]):
            if abs(A[i, jj]) >= 1.0:
                ax.text(jj, i, f"{A[i, jj]:.1f}", ha="center", va="center", fontsize=6, color="white" if abs(A[i, jj]) > 1.6 else "black")
cb = fig.colorbar(im, ax=axes, fraction=0.02, pad=0.01); cb.set_label("z-score (train statistics)")
fig.suptitle("Metric-Adapted HSM-Cluster (Regime B, censored, seed 42): physical profiles of plasma regimes", fontsize=13, y=0.995)
fig.savefig(EXP / "fig_hsm_regime_physics.png", dpi=160, bbox_inches="tight")
plt.close(fig)

# Fig 2: trajectories
all_tr = pd.concat(traj_rows)
shots_plot = chosen + [clean_shot]
fig, axes = plt.subplots(len(shots_plot), 3, figsize=(17, 3.6 * len(shots_plot)), gridspec_kw={"width_ratios": [1.2, 1.2, 1.0], "hspace": 0.45, "wspace": 0.25})
for r_i, s_ in enumerate(shots_plot):
    df = all_tr[all_tr.shot_id == s_]
    info = [x for x in shot_info if x["shot_id"] == s_][0]
    td = info["t_disrupt"]
    tref = td if td is not None else float(df.t_s.max())
    x = (df.t_s - tref) * 1000
    ax = axes[r_i, 0]
    ax.plot(x, df.ip / 1e3, label="Ip (kA)", color="k")
    ax.plot(x, df.wmhd / 1e3, label="Wmhd (kJ)", color="tab:blue")
    ax.plot(x, df.q95 * 50, label="q95 x50", color="tab:green")
    ax.set_ylabel("Ip [kA], Wmhd [kJ]"); ax.legend(fontsize=7, loc="upper left")
    ax2 = axes[r_i, 1]
    ax2.plot(x, df.p_rad / 1e3, label="P_rad (kW)", color="tab:red")
    ax2.plot(x, df.v_loop_dynamic * 100, label="V_loop x100 (V)", color="tab:orange")
    ax2.plot(x, df.rmagz * 1000, label="Z_mag x1000 (m)", color="tab:purple")
    ax2.legend(fontsize=7, loc="upper left")
    vv = np.concatenate([df.p_rad.to_numpy() / 1e3, df.v_loop_dynamic.to_numpy() * 100, df.rmagz.to_numpy() * 1000])
    vv = vv[np.isfinite(vv)]
    if vv.size:
        lo_, hi_ = np.percentile(vv, 0.5), np.percentile(vv, 99.0)
        pad = 0.1 * max(hi_ - lo_, 1e-6)
        ax2.set_ylim(lo_ - pad, hi_ + 3 * pad)
        ax2.text(0.99, 0.02, "y-axis clipped to 0.5-99 pct (spikes off-scale)", transform=ax2.transAxes, ha="right", fontsize=6, color="gray")
    if df.p_rad.isna().all():
        ax2.text(0.5, 0.9, "P_rad missing for this shot", transform=ax2.transAxes, ha="center", fontsize=8, color="tab:red")
    ax3 = axes[r_i, 2]
    ax3.plot(x, df.ensemble5_local_score, color="tab:red", lw=1.2, label="5-map ensemble local score")
    ax3.axhline(TAU_K3_10, color="k", ls="--", lw=0.9, label=f"K=3 @10% FPR tau={TAU_K3_10:.3f}")
    ax3.set_ylim(0, 1.02); ax3.set_ylabel("risk score")
    axc = ax3.twinx()
    axc.step(x, df.cell42_train_risk, where="post", color="tab:gray", alpha=0.7, lw=0.9, label="seed-42 cell train risk")
    axc.set_ylim(0, 1.02); axc.set_ylabel("cell train risk", color="tab:gray")
    # annotate regime transitions
    prev = None
    for run in info["regime_runs_ge3ms"]:
        x0_ = (run["t_start"] - tref) * 1000; x1_ = (run["t_end"] - tref) * 1000
        xmin_ = max(float(x.min()), -400.0)
        if run["dur_ms"] >= 15 and x1_ >= xmin_:
            xm = (max(x0_, xmin_) + min(x1_, 5.0)) / 2
            axc.text(xm, min(run["train_risk"] + 0.04, 0.97), f"{run['cell']}", fontsize=6.5, color="dimgray", ha="center", va="bottom")
    if info["alarm_t"] is not None:
        for a in (ax, ax2, ax3):
            a.axvline((info["alarm_t"] - tref) * 1000, color="tab:red", ls=":", lw=1.2)
    for a in (ax, ax2, ax3):
        if td is not None:
            a.axvline(0, color="k", lw=1.0); a.axvline(-20, color="gray", ls="-.", lw=0.7)
        a.set_xlim(max(x.min(), -400), 5 if td is not None else 5)
        a.set_xlabel("time to disruption (ms)" if td is not None else "time to end of trace (ms)")
    ttl = f"Shot {s_} (disruptive), alarm WT = {info['wt_ms']:.0f} ms, cell@alarm {info['cell42_at_alarm']}" if td is not None else f"Shot {s_} (non-disruptive, no alarm; max score {info['max_ens']:.3f})"
    ax.set_title(ttl, fontsize=10)
    if r_i == 0:
        ax3.legend(fontsize=7, loc="upper left")
fig.suptitle("1 ms streaming regime trajectories on held-out test shots (seed-42 HSM cell IDs annotated; dotted red = alarm, dash-dot = -20 ms)", fontsize=12)
fig.savefig(EXP / "fig_hsm_shot_trajectories.png", dpi=160, bbox_inches="tight")
plt.close(fig)
log("figures saved")

# =====================================================================================
# update results json
# =====================================================================================
res = json.loads((EXP / "hsm_regime_physics_results.json").read_text())
def grp_summary_cells(lst):
    m_te = te[np.isin(cell42[te], lst)]
    o = {"cells": [int(c) for c in lst], "n_test_windows": int(len(m_te)),
         "pooled_test_early20_100_rate": round(float(yE[m_te].mean()), 4),
         "pooled_test_yB_rate": round(float(yB[m_te].mean()), 4),
         "pooled_test_disrupt150_rate": round(float(y150[m_te].mean()), 4)}
    dd = dt[m_te[isd[m_te]]]
    o["pooled_median_dt_ms_disruptive"] = round(float(np.median(dd) * 1000), 1) if len(dd) else None
    for ch in KEY:
        k = ci[ch]
        o[ch] = {"median_phys": float(f"{np.median(phys_last[m_te, k]):.5g}"), "mean_z": round(float(z_last[m_te, k].mean()), 3),
                 "median_slope50_phys": float(f"{np.median(phys_slope50[m_te, k]):.4g}"), "mean_slope_z": round(float(z_slope[m_te, k].mean()), 3)}
    return o
res["bottom15_lowest_train_risk_note"] = "The 15 lowest train-risk cells are NOT all safe flattop: they mix start-of-shot/ramp-up windows (low Ip), late ramp-down windows and final-crash windows (dt<15 ms), which Regime-B censoring labels as non-target. Safest flattop cells are reported separately."
res["bottom15_lowest_train_risk_cells_brief"] = [
    {"cell": int(c), "train_risk": round(float(tab.loc[c, "train_risk_laplace_yB"]), 4), "median_t_end_s": round(float(tab.loc[c, "median_t_end_s"]), 3),
     "median_ip_A": float(f"{tab.loc[c, 'med_ip']:.5g}"), "test_yB_rate": round(float(tab.loc[c, "test_yB_rate"]), 4),
     "test_disrupt150_rate": round(float(tab.loc[c, "test_disrupt_rate"]), 4),
     "test_disruptive_shot_window_frac": round(float(tab.loc[c, "test_disrupt_shot_window_frac"]), 4),
     "median_dt_ms": None if not np.isfinite(tab.loc[c, "median_dt_ms_disruptive"]) else round(float(tab.loc[c, "median_dt_ms_disruptive"]), 1)}
    for c in bot_train_i]
res["safest15_flattop_cells_rule"] = "lowest train risk among cells with median test Ip > 400 kA, median t_end in [0.08, 0.32] s, mean Ip-slope z > -0.5 (not ramping down), n_test >= 30"
res["safest15_flattop_cells"] = [cell_brief(c) for c in safe_flat]
res["group_safest15_flattop"] = grp_summary_cells(safe_flat)
res["streaming_1ms_test"] = {
    "tau_K3_10pct": TAU_K3_10,
    "n_test_disruptive": int(len(dis)), "n_detected": int(dis.wt_ms.notna().sum()), "n_detected_wt_ge30ms": int(len(det30)),
    "n_test_nondisruptive": int(len(nd)), "false_alarm_shots": int(nd.false_alarm.sum()), "test_fpr_pct": round(100 * float(nd.false_alarm.mean()), 2),
    "dominant_cell42_alarm_to_td_minus20_counts_wt_ge30": {int(k): int(v) for k, v in det30.dominant_cell42_alarm_to_td_minus20.value_counts().items()},
    "cell42_at_alarm_counts_wt_ge30": {int(k): int(v) for k, v in det30.cell42_at_alarm.value_counts().items()},
    "chosen_disruptive_shots": chosen, "clean_nondisruptive_shot": clean_shot,
    "traced_shots": shot_info,
}
(EXP / "hsm_regime_physics_results.json").write_text(json.dumps(res, indent=2, default=float), encoding="utf-8")
log(f"DONE total {time.perf_counter()-T0:.1f}s")

