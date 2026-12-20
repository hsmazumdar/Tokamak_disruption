#!/usr/bin/env python
"""Gap 1: Comprehensive FAIR-MAST Disruption Label & Proxy Audit.
Saves structured summary to mast_label_audit.json.
"""
from __future__ import annotations
import json, os, re
from pathlib import Path
import numpy as np
import pandas as pd

BASE = Path(r"G:\PaperSubmissions2026\IPR_Fusion\IPR_Fusion_Paper\NewWorkMay2026")
MAST = BASE / "data" / "mast"
PROC = MAST / "processed"
EXP = BASE / "hsm_cluster_exp"
OUT_JSON = EXP / "mast_label_audit.json"

def main():
    out = {}

    # 1. Inspect raw/ and manifest.json and existing reports
    raw_dir = MAST / "raw"
    raw_files = sorted(os.listdir(raw_dir)) if raw_dir.exists() else []
    out["raw_dir_count"] = len(raw_files)
    out["raw_dir_sample"] = raw_files[:10]
    out["raw_dir_extensions"] = dict(pd.Series([Path(f).suffix for f in raw_files]).value_counts().to_dict()) if raw_files else {}

    for fn in ["disrupt_times_tight_build_report.json", "label_channel_audit_summary.json", "windows_50ms_tight_g1_build_report.json"]:
        p = PROC / fn
        if p.exists():
            out[fn] = json.loads(p.read_text(encoding="utf-8"))

    # 2. Check raw CSV columns for any disruption label columns
    csv_dir = MAST / "csv"
    csv_files = sorted(csv_dir.glob("*.csv"))
    out["csv_count"] = len(csv_files)
    sample_cols = list(pd.read_csv(csv_files[0], nrows=1).columns) if csv_files else []
    disrupt_like = [c for c in sample_cols if any(k in c.lower() for k in ("disrupt", "label", "commit", "quench", "y_"))]
    out["csv_columns"] = sample_cols
    out["csv_disruption_label_columns"] = disrupt_like

    # 3. Load windows_50ms_tight_g1.npz and catalogs
    w = np.load(PROC / "windows_50ms_tight_g1.npz", allow_pickle=True)
    w_sids = w["shot_ids"].astype(int)
    w_sy = w["shot_y"].astype(int)
    w_td = w["t_disrupt"].astype(float)
    w_te = w["t_end"].astype(float)
    w_y = w["y"].astype(int)
    tr, va, te = w["train_idx"], w["val_idx"], w["test_idx"]

    # Build shot-level table from npz
    df_w = pd.DataFrame({"shot_id": w_sids, "shot_y": w_sy, "t_disrupt_npz": w_td, "t_end": w_te, "y_win": w_y})
    split_arr = np.full(len(w_sids), "", dtype=object)
    split_arr[tr] = "train"; split_arr[va] = "val"; split_arr[te] = "test"
    df_w["split"] = split_arr

    shot_npz = df_w.groupby("shot_id", as_index=False).agg(
        shot_y=("shot_y", "first"),
        t_disrupt_npz=("t_disrupt_npz", "first"),
        n_windows=("y_win", "size"),
        n_pos_win=("y_win", "sum"),
        split=("split", "first"),
        min_t_end=("t_end", "min"),
        max_t_end=("t_end", "max"),
    )
    out["npz_shots_total"] = int(len(shot_npz))
    out["npz_shots_by_split"] = shot_npz.groupby(["split", "shot_y"]).size().unstack(fill_value=0).to_dict()

    cat_g1 = pd.read_csv(PROC / "catalog_meta_6124_g1.csv")
    dt_csv = pd.read_csv(PROC / "disrupt_times_tight.csv")
    lbl_tight = pd.read_csv(PROC / "labels_6124_tight.csv")

    out["catalog_g1_rows"] = int(len(cat_g1))
    out["catalog_g1_columns"] = list(cat_g1.columns)
    out["disrupt_times_tight_rows"] = int(len(dt_csv))

    # Merge tight shots with catalog_g1 and disrupt_times_tight
    m = shot_npz.merge(cat_g1, on="shot_id", how="left", suffixes=("", "_cat"))
    m = m.merge(dt_csv[["shot_id", "t_disrupt", "t_disrupt_source", "t_ip_80", "t_ip_peak", "ip_peak_abs", "has_ip"]],
                on="shot_id", how="left", suffixes=("", "_dtcsv"))

    # 4. Cross-tabulate y_true vs y_proxy vs shot_y vs (equi_max_li3_time < 0.15)
    proxy_recomputed = (m["equi_max_li3_time"] < 0.15).astype(int)
    def conf_mat(a, b):
        a = np.asarray(a, int); b = np.asarray(b, int)
        tp = int(((a == 1) & (b == 1)).sum())
        tn = int(((a == 0) & (b == 0)).sum())
        fp = int(((a == 0) & (b == 1)).sum())
        fn = int(((a == 1) & (b == 0)).sum())
        return {"TP": tp, "TN": tn, "FP": fp, "FN": fn, "agreement_pct": round(100.0 * (tp + tn) / len(a), 4)}

    out["cross_tabs_tight_5770"] = {
        "npz_shot_y_vs_cat_y_true": conf_mat(m["shot_y"], m["y_true"]),
        "npz_shot_y_vs_cat_y_proxy": conf_mat(m["shot_y"], m["y_proxy"]),
        "npz_shot_y_vs_recomputed_li3_lt_0p15": conf_mat(m["shot_y"], proxy_recomputed),
        "npz_shot_y_vs_t_disrupt_finite": conf_mat(m["shot_y"], np.isfinite(m["t_disrupt_npz"]).astype(int)),
        "cat_g1_all_6124_y_true_vs_y_proxy": conf_mat(cat_g1["y_true"], cat_g1["y_proxy"]),
    }

    # Check uncertain band [0.12, 0.18) exclusion
    li3 = m["equi_max_li3_time"]
    out["li3_band_check_tight_5770"] = {
        "min_li3_y1": float(li3[m["shot_y"] == 1].min()),
        "max_li3_y1": float(li3[m["shot_y"] == 1].max()),
        "min_li3_y0": float(li3[m["shot_y"] == 0].min()),
        "max_li3_y0": float(li3[m["shot_y"] == 0].max()),
        "n_in_0p12_0p18": int(((li3 >= 0.12) & (li3 < 0.18)).sum()),
    }

    # 5. Exact check of t_disrupt_npz vs disrupt_times_tight.csv
    dmask = m["shot_y"] == 1
    td_diff = np.abs(m.loc[dmask, "t_disrupt_npz"] - m.loc[dmask, "t_disrupt_dtcsv"])
    out["t_disrupt_match_check"] = {
        "n_disruptive_shots": int(dmask.sum()),
        "max_abs_diff_s": float(td_diff.max()),
        "n_diff_gt_1e-9": int((td_diff > 1e-9).sum()),
        "t_disrupt_source_counts_disruptive": m.loc[dmask, "t_disrupt_source_dtcsv"].value_counts(dropna=False).to_dict(),
        "t_disrupt_source_counts_nondisruptive": m.loc[~dmask, "t_disrupt_source_dtcsv"].value_counts(dropna=False).to_dict(),
    }

    # 6. Check shot_summary text mentions of disruption / VDE / quench / locked mode vs shot_y
    summ = m["shot_summary"].fillna("").astype(str)
    pat_dis = re.compile(r"\b(disrupt\w*|vde|quench\w*|locked\s*mode|mhd\s*disrupt)", re.I)
    has_dis_kw = summ.str.contains(pat_dis)
    out["shot_summary_keyword_check"] = {
        "n_with_summary": int((summ.str.len() > 0).sum()),
        "y1_with_disrupt_kw": int((has_dis_kw & (m["shot_y"] == 1)).sum()),
        "y0_with_disrupt_kw": int((has_dis_kw & (m["shot_y"] == 0)).sum()),
        "y1_total": int((m["shot_y"] == 1).sum()),
        "y0_total": int((m["shot_y"] == 0).sum()),
        "note": "shot_summary in FAIR-MAST metadata is often a session/run-level comment shared across many shots, not a per-shot disruption flag."
    }

    # 7. Physical validation on tight 5770: plasma_end_time - t_ip_80 and plasma_end_time - equi_max_li3_time
    gap_li3 = m["plasma_end_time"] - m["equi_max_li3_time"]
    gap_ip80 = m["plasma_end_time"] - m["t_ip_80"]
    out["physical_separation_check"] = {
        "plasma_end_minus_li3_y1_median_s": float(np.nanmedian(gap_li3[m["shot_y"] == 1])),
        "plasma_end_minus_li3_y0_median_s": float(np.nanmedian(gap_li3[m["shot_y"] == 0])),
        "plasma_end_minus_tip80_y1_median_ms": float(np.nanmedian(gap_ip80[m["shot_y"] == 1]) * 1000.0),
        "plasma_end_minus_tip80_y0_median_ms": float(np.nanmedian(gap_ip80[m["shot_y"] == 0]) * 1000.0),
        "plasma_end_minus_tip80_y1_p90_ms": float(np.nanpercentile(gap_ip80[m["shot_y"] == 1].dropna(), 90) * 1000.0),
        "plasma_end_minus_tip80_y0_p10_ms": float(np.nanpercentile(gap_ip80[m["shot_y"] == 0].dropna(), 10) * 1000.0),
    }

    # 8. DisruptionPy 6 reference shots check
    ref_shots = {30113: 1, 30014: 1, 30421: 1, 29659: 0, 28864: 0, 29666: 0}
    ref_rows = []
    for s, exp_y in ref_shots.items():
        r = cat_g1[cat_g1["shot_id"] == s]
        in_tight = int((m["shot_id"] == s).any())
        if len(r):
            r0 = r.iloc[0]
            ref_rows.append({
                "shot_id": s, "disruptionpy_expected": exp_y,
                "cat_y_true": int(r0["y_true"]), "equi_max_li3_time": float(r0["equi_max_li3_time"]),
                "in_tight_5770": bool(in_tight),
                "match": bool(int(r0["y_true"]) == exp_y)
            })
        else:
            ref_rows.append({"shot_id": s, "disruptionpy_expected": exp_y, "in_catalog": False})
    out["disruptionpy_reference_shots"] = ref_rows

    # 9. Campaign & chronological distribution of the 5,770 tight shots
    m_sorted = m.sort_values("shot_id").reset_index(drop=True)
    n_tot = len(m_sorted)
    n_tr = int(round(0.70 * n_tot))
    n_va = int(round(0.15 * n_tot))
    c_tr = m_sorted.iloc[:n_tr]
    c_va = m_sorted.iloc[n_tr:n_tr + n_va]
    c_te = m_sorted.iloc[n_tr + n_va:]
    out["campaign_distribution"] = m.groupby(["campaign", "shot_y"]).size().unstack(fill_value=0).to_dict()
    out["chronological_split_preview"] = {
        "train": {"n_shots": len(c_tr), "shot_min": int(c_tr["shot_id"].min()), "shot_max": int(c_tr["shot_id"].max()),
                  "disrupt_rate": round(float(c_tr["shot_y"].mean()), 4), "campaigns": sorted(c_tr["campaign"].dropna().unique().tolist())},
        "val":   {"n_shots": len(c_va), "shot_min": int(c_va["shot_id"].min()), "shot_max": int(c_va["shot_id"].max()),
                  "disrupt_rate": round(float(c_va["shot_y"].mean()), 4), "campaigns": sorted(c_va["campaign"].dropna().unique().tolist())},
        "test":  {"n_shots": len(c_te), "shot_min": int(c_te["shot_id"].min()), "shot_max": int(c_te["shot_id"].max()),
                  "disrupt_rate": round(float(c_te["shot_y"].mean()), 4), "campaigns": sorted(c_te["campaign"].dropna().unique().tolist())},
    }

    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("Saved:", OUT_JSON)
    print(json.dumps({
        "csv_disruption_label_columns": out["csv_disruption_label_columns"],
        "raw_dir_extensions": out["raw_dir_extensions"],
        "cross_tabs_tight_5770": out["cross_tabs_tight_5770"],
        "li3_band_check_tight_5770": out["li3_band_check_tight_5770"],
        "t_disrupt_match_check": out["t_disrupt_match_check"],
        "physical_separation_check": out["physical_separation_check"],
        "disruptionpy_reference_shots": out["disruptionpy_reference_shots"],
        "chronological_split_preview": out["chronological_split_preview"],
    }, indent=2))

if __name__ == "__main__":
    main()
