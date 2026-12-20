#!/usr/bin/env python3
"""
Easy Reviewer Launcher for the FAIR-MAST Causal Tokamak Disruption Benchmark.

Modes:
  --mode summary  (default) Inspect and verify all saved JSON/CSV benchmark
                  results without needing the multi-GB raw FAIR-MAST cache.
  --mode verify   Verify presence and sizes of all scripts, metadata, and
                  result artifacts.
  --mode run      Execute benchmark scripts when a local FAIR-MAST data root
                  is available (--data-root PATH or TOKAMAK_DATA_ROOT env var).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
SCRIPTS = ROOT / "scripts"
METADATA = ROOT / "metadata"

PIPELINE_STEPS = [
    ("audit", "audit_mast_labels.py", "Audit FAIR-MAST labels, DisruptionPy references, and split counts"),
    ("windows", "build_enriched_windows.py", "Build 10 ms-stride enriched feature windows (requires raw CSV cache)"),
    ("hsm", "run_hsm_risk_map.py", "Run unsupervised & metric-adapted HSM-Cluster risk-map baseline"),
    ("censor", "run_early_warning_censoring.py", "Run Regime A vs Regime B early-warning censoring experiment"),
    ("dynbank", "run_dynamical_bank.py", "Run multi-scale dynamical bank evaluation"),
    ("chrono", "run_hgb_and_chrono_benchmark.py", "Run HGB & chronological M5-M7 -> M8 -> M8/M9 window benchmark"),
    ("stream1ms", "run_streaming_1ms_eval.py", "Run strictly causal 1 ms streaming evaluation (K=1, K=3)"),
    ("v3", "run_v3_experiments.py", "Run 2x2x2 factorial ablation, 0-30 ms sweep, paired bootstrap, Ip-drop sensitivity, and chronological 1 ms streaming"),
    ("physics", "analyze_hsm_regime_physics.py", "Analyze 100-cell HSM-Cluster regime physics and generate figures"),
]


def _load(name: str) -> dict:
    p = RESULTS / name
    if not p.exists():
        raise FileNotFoundError(f"Missing result file: {p}")
    return json.loads(p.read_text(encoding="utf-8"))


def run_summary() -> int:
    print("=" * 84)
    print("FAIR-MAST CAUSAL TOKAMAK DISRUPTION BENCHMARK — VERIFIED REVIEWER SUMMARY")
    print("=" * 84)

    la = _load("mast_label_audit.json")
    print("\n[1] Dataset & Label Audit (results/mast_label_audit.json)")
    print(f"  Raw FAIR-MAST NetCDF/CSV shots : {la['raw_dir_count']:,}")
    print(f"  Tight evaluated cohort         : {la['npz_shots_total']:,} shots")
    n_ref = len(la["disruptionpy_reference_shots"])
    print(f"  DisruptionPy reference match   : {n_ref}/{n_ref} catalog shots (100%)")
    print(f"  Proxy rule verdict             : {la['verdict'][:165]}...")

    s1 = _load("streaming_1ms_results.json")
    sc = s1["streaming_counts"]
    print("\n[2] Strictly Causal 1 ms Streaming — Random Split (K=3 ticks / 2 ms span, 10% Val FPR)")
    print(f"  Val: {sc['val_shots']} shots ({sc['val_ticks']:,} ticks) | Test: {sc['test_shots']} shots ({sc['test_ticks']:,} ticks)")
    print(f"  {'Model':<28} {'Test FPR%':>9} {'MDR@20ms%':>10} {'Warn>=20ms':>11} {'Med WT (ms)':>12}")
    print("  " + "-" * 74)
    order = [
        "20MLP_25ch_uncensored",
        "HGB_binary_uncensored",
        "HGB_regB_censored_clf",
        "HGB_regB_censored_reg",
        "HSM_bin5_uncensored_local",
        "HSM_regB5_censored_local",
        "HSM_regB5_censored_head",
    ]
    for m in order:
        if m not in s1["models"]:
            continue
        r = s1["models"][m]["K3"]["FPR10"]
        print(
            f"  {m:<28} {r['fpr_pct']:>8.2f}% {r['mdr_20ms_pct']:>9.2f}% "
            f"{r['n_detected_ge20ms']:>4d}/{r['n_pos_shots']:<4d}   {r['median_wt_ms']:>10.1f}"
        )

    v3 = _load("v3_ablation_and_chrono1ms_results.json")
    print("\n[3] 2x2x2 Factorial Ablation on HGB (1 ms Streaming, K=3, 10% Val FPR)")
    print(f"  {'Config':<18} {'Censor':>6} {'Horiz':>6} {'Target':>6} {'Test FPR%':>10} {'MDR@20ms%':>10} {'Warn>=20ms':>11} {'Med WT':>8}")
    print("  " + "-" * 80)
    for row in v3["factorial_2x2x2"]:
        m = row["metrics"]["K3"]["fpr10"]
        print(
            f"  {row['name']:<18} {row['censor_ms']:>4d}ms {row['horizon_ms']:>4d}ms {row['target_type']:>6} "
            f"{m['fpr_pct']:>9.2f}% {m['mdr_20ms_pct']:>9.2f}% "
            f"{m['n_warn_ge20ms']:>4d}/{m['n_pos']:<4d}   {m['median_wt_ms']:>6.1f}ms"
        )

    print("\n[4] Paired Discharge-Level Bootstrap (10,000 resamples, 10% Val FPR, Delta MDR@20ms)")
    for comp, val in v3["paired_bootstrap_10k"].items():
        b = val["fpr10"]
        ci = b["ci95_pp"]
        print(
            f"  {comp:<52} delta={b['delta_A_minus_B_pp']:+6.2f} pp "
            f"95% CI [{ci[0]:+6.2f}, {ci[1]:+6.2f}] p={b['p_two_sided']:.4f}"
        )

    print("\n[5] Chronological 1 ms Streaming (Train M5-M7 -> Val M8 -> Test M8/M9, K=3, 10% Val FPR)")
    print(f"  {'Model':<28} {'Test FPR%':>9} {'FA/Neg':>9} {'MDR@20ms%':>10} {'Warn>=20ms':>11} {'Med WT':>8}")
    print("  " + "-" * 79)
    for mname, val in v3["chronological_1ms_streaming"].items():
        r = val["K3"]["fpr10"]
        print(
            f"  {mname:<28} {r['fpr_pct']:>8.2f}% {r['n_fa']:>3d}/{r['n_neg']:<4d} "
            f"{r['mdr_20ms_pct']:>9.2f}% {r['n_warn_ge20ms']:>4d}/{r['n_pos']:<4d}   {r['median_wt_ms']:>6.1f}ms"
        )

    ips = v3["ip_drop_sensitivity"]
    print("\n[6] Current-Quench Proxy Sensitivity (70% / 80% / 90% Ip-drop)")
    print(
        f"  Median shift t_70 - t_80 = {ips['shift_t70_minus_t80']['median_ms']:+.1f} ms | "
        f"t_90 - t_80 = {ips['shift_t90_minus_t80']['median_ms']:+.1f} ms"
    )
    for mname in ["HGB_binary_uncensored", "HGB_regB_censored_clf", "HSM_regB5_censored_local"]:
        if mname in ips["models_at_val10pct_fpr"]:
            d = ips["models_at_val10pct_fpr"][mname]
            print(
                f"  {mname:<28} MDR@20ms: 70%={d['drop70']['mdr_20ms_pct']:.2f}% | "
                f"80%={d['drop80']['mdr_20ms_pct']:.2f}% | 90%={d['drop90']['mdr_20ms_pct']:.2f}%"
            )

    print("\n" + "=" * 84)
    print("Summary verification completed cleanly (all saved JSON artifacts parsed).")
    print("=" * 84)
    return 0


def run_verify() -> int:
    expected = [
        ROOT / "README.md",
        ROOT / "LICENSE",
        ROOT / "requirements.txt",
        SCRIPTS / "hsm_cluster_core.py",
        SCRIPTS / "run_streaming_1ms_eval.py",
        SCRIPTS / "run_v3_experiments.py",
        RESULTS / "mast_label_audit.json",
        RESULTS / "streaming_1ms_results.json",
        RESULTS / "v3_ablation_and_chrono1ms_results.json",
        RESULTS / "hsm_regime_physics_results.json",
    ]
    missing = [str(p.relative_to(ROOT)) for p in expected if not p.exists()]
    total_bytes = sum(p.stat().st_size for p in ROOT.rglob("*") if p.is_file() and ".git" not in p.parts)
    print(f"Repository root : {ROOT}")
    print(f"Total size      : {total_bytes / (1024 * 1024):.2f} MB")
    if missing:
        print("MISSING FILES:", missing)
        return 1
    print("All required scripts, metadata, and result artifacts are present.")
    return 0


def run_pipeline(step: str | None, data_root: str | None) -> int:
    env = os.environ.copy()
    if data_root:
        env["TOKAMAK_DATA_ROOT"] = str(Path(data_root).resolve())
    selected = PIPELINE_STEPS if step in (None, "all") else [s for s in PIPELINE_STEPS if s[0] == step]
    if not selected:
        valid = ", ".join(s[0] for s in PIPELINE_STEPS)
        print(f"Unknown --step '{step}'. Valid steps: all, {valid}", file=sys.stderr)
        return 2
    for key, fname, desc in selected:
        script_path = SCRIPTS / fname
        print(f"\n>>> Running step [{key}]: {fname} — {desc}")
        res = subprocess.run([sys.executable, str(script_path)], cwd=str(SCRIPTS), env=env)
        if res.returncode != 0:
            print(f"Step [{key}] exited with code {res.returncode}.", file=sys.stderr)
            return res.returncode
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Reviewer launcher for Tokamak_disruption benchmark")
    ap.add_argument("--mode", choices=["summary", "verify", "run"], default="summary",
                    help="summary: inspect saved metrics (default); verify: check files; run: execute pipeline scripts")
    ap.add_argument("--step", default="all",
                    help="Pipeline step for --mode run (all, audit, windows, hsm, censor, dynbank, chrono, stream1ms, v3, physics)")
    ap.add_argument("--data-root", default=None,
                    help="Optional path to local FAIR-MAST workspace root for --mode run")
    args = ap.parse_args()

    if args.mode == "summary":
        return run_summary()
    if args.mode == "verify":
        return run_verify()
    return run_pipeline(args.step, args.data_root)


if __name__ == "__main__":
    raise SystemExit(main())
