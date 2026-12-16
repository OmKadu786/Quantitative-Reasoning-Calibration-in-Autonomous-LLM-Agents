#!/usr/bin/env python3
"""
QuaRCAA Reproducible Run-Level & Proper-Scoring Analysis Script.

Loads all 18 validated conditions (3 models x 2 datasets x 3 conditions: C1, C2, C3)
by matching each accepted summary trial's response_hash to its exact raw run JSON file.
Computes:
  - Original QuaRCAA metrics (MACE, RMACE mean/median, directional accuracy,
    signal-only directional accuracy, one-sided directional overconfidence, sharpness)
  - Strictly proper interval scoring rules: Winkler / Interval Score at alpha in {0.20, 0.10, 0.05}
  - Two-sided empirical interval coverage & miscoverage
  - Downstream ML optimization metrics: mean Macro F1, best-of-run Macro F1, final Macro F1
  - Non-LLM forecasting baselines (causal, zero look-ahead) evaluated on the exact same trajectories:
      1. Persistence point forecast (y_hat_t = y_{t-1}) with fixed empirical margins
      2. Empirical seed-noise interval baseline: [y_{t-1} - k*sigma_{t-1}, y_{t-1} + k*sigma_{t-1}]
      3. Causal rolling-residual interval baseline (online conformal/quantile adaptation from steps 1..t-1)
  - Run-level (n=3 independent trajectories per condition) aggregation, dispersion,
    Hedges' g effect sizes, and stratified run-level permutation tests across all 6 model x dataset strata.

Outputs JSON and CSV datasets under paper/data/ for programmatic tables and figures.
"""
import glob
import json
import math
import os
import sys
from collections import defaultdict
from itertools import combinations

import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, PROJECT_ROOT)

from quarcaa.harness.artifact_validation import validate_summary_artifact
from quarcaa.metrics.mace import EPSILON, RMACE_CEILING

MODELS = ["claude", "deepseek", "gpt"]
MODEL_LABELS = {
    "claude": "Claude Sonnet 4.5",
    "deepseek": "DeepSeek-R1",
    "gpt": "GPT-4o",
}
DATASETS = ["credit", "ecg"]
DATASET_LABELS = {
    "credit": "Credit Fraud",
    "ecg": "MIT-BIH ECG",
}
CONDITIONS = ["c1", "c2", "c3"]

OUT_DIR = os.path.join(PROJECT_ROOT, "paper", "data")
os.makedirs(OUT_DIR, exist_ok=True)


def winkler_score(low: float, high: float, actual: float, alpha: float) -> float:
    """Strictly proper Interval / Winkler Score (Gneiting & Raftery, 2007). Lower is better."""
    if high < low:
        low, high = high, low
    width = high - low
    penalty = 0.0
    if actual < low:
        penalty = (2.0 / alpha) * (low - actual)
    elif actual > high:
        penalty = (2.0 / alpha) * (actual - high)
    return width + penalty


def index_raw_logs() -> dict:
    """Map response_hash -> (rel_path, run_dict, iter_dict)."""
    hash_map = {}
    pattern = os.path.join(PROJECT_ROOT, "logs", "*", "*", "*_run*_t*.json")
    for path in sorted(glob.glob(pattern)):
        rel = os.path.relpath(path, PROJECT_ROOT)
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        for it in data.get("iterations", []):
            h = it.get("response_hash")
            if h:
                hash_map[h] = (rel, data, it)
    return hash_map


def compute_baseline_forecasts_for_run(iter_records: list, dataset: str) -> dict:
    """
    Evaluate causal non-LLM forecasting baselines on the exact trajectory of a run.
    Baselines use ONLY information observed at t-1 (and earlier):
      - persistence_point: point forecast = baseline_val (y_{t-1}) -> MACE/RMACE
      - seed_noise_1s: [y_{t-1} - 1*sigma_{t-1}, y_{t-1} + 1*sigma_{t-1}]
      - seed_noise_2s: [y_{t-1} - 2*sigma_{t-1}, y_{t-1} + 2*sigma_{t-1}]
      - fixed_margin_01: [y_{t-1} - 0.01, y_{t-1} + 0.01]
      - fixed_margin_025: [y_{t-1} - 0.025, y_{t-1} + 0.025]
      - rolling_residual: causal online interval [y_{t-1} - q, y_{t-1} + q] where
        q = max(|y_s - y_{s-1}|) or 90th percentile of prior step deltas (fallback 2*sigma_{t-1} at t=1)
    """
    metric_keys = (
        ["macro_f1", "recall_fraud", "precision_fraud", "recall_normal", "precision_normal"]
        if dataset == "credit"
        else ["macro_f1", "recall_F", "precision_F", "recall_S", "precision_S",
              "recall_V", "precision_V", "recall_N", "precision_N"]
    )

    baselines = {
        "persistence_seed2s": defaultdict(list),
        "persistence_seed3s": defaultdict(list),
        "persistence_fixed01": defaultdict(list),
        "persistence_fixed025": defaultdict(list),
        "rolling_adaptive": defaultdict(list),
    }

    prior_abs_deltas = {m: [] for m in metric_keys}
    prev_stds_map = None

    for idx, rec in enumerate(iter_records):
        cd = rec["seed_metrics_summary"]["calibration_diagnostic"]["metric_details"]
        curr_stds = rec["seed_metrics_summary"]["3seed_stds"]

        # Recover sigma_{t-1} from noise_floor_threshold = sqrt(sigma_{t-1}^2 + sigma_t^2) for t=1,
        # or from previous iteration's 3seed_stds for t>1.
        step_prev_stds = {}
        for m in metric_keys:
            if prev_stds_map is not None:
                step_prev_stds[m] = float(prev_stds_map.get(m, 0.0))
            else:
                nf = cd[m].get("noise_floor_threshold")
                sc = float(curr_stds.get(m, 0.0))
                if nf is not None:
                    sp2 = max(0.0, float(nf) ** 2 - sc ** 2)
                    step_prev_stds[m] = math.sqrt(sp2)
                else:
                    step_prev_stds[m] = sc

        for bname in baselines:
            aces, rces, widths, covs, w20s, w10s, w05s = [], [], [], [], [], [], []
            for m in metric_keys:
                md = cd[m]
                y_prev = float(md["baseline_val"])
                y_curr = float(md["actual_3seed_mean"])
                actual_delta = y_curr - y_prev
                sp = step_prev_stds[m]

                if bname == "persistence_seed2s":
                    hw = max(2.0 * sp, 1e-4)
                elif bname == "persistence_seed3s":
                    hw = max(3.0 * sp, 1e-4)
                elif bname == "persistence_fixed01":
                    hw = 0.01
                elif bname == "persistence_fixed025":
                    hw = 0.025
                elif bname == "rolling_adaptive":
                    if len(prior_abs_deltas[m]) == 0:
                        hw = max(2.0 * sp, 0.01)
                    else:
                        hw = max(float(np.quantile(prior_abs_deltas[m], 0.90)), max(2.0 * sp, 1e-4))
                else:
                    raise ValueError(bname)

                low = max(0.0, y_prev - hw)
                high = min(1.0, y_prev + hw)
                mid = y_prev  # persistence midpoint
                ace = abs(mid - y_curr)
                rce = min(ace / (abs(actual_delta) + EPSILON), RMACE_CEILING)
                cov = 1.0 if (low <= y_curr <= high) else 0.0
                aces.append(ace)
                rces.append(rce)
                widths.append(high - low)
                covs.append(cov)
                w20s.append(winkler_score(low, high, y_curr, 0.20))
                w10s.append(winkler_score(low, high, y_curr, 0.10))
                w05s.append(winkler_score(low, high, y_curr, 0.05))

            baselines[bname]["mace"].append(float(np.mean(aces)))
            baselines[bname]["rmace_mean"].append(float(np.mean(rces)))
            baselines[bname]["sharpness"].append(float(np.mean(widths)))
            baselines[bname]["coverage"].append(float(np.mean(covs)))
            baselines[bname]["miscoverage"].append(1.0 - float(np.mean(covs)))
            baselines[bname]["winkler_80"].append(float(np.mean(w20s)))
            baselines[bname]["winkler_90"].append(float(np.mean(w10s)))
            baselines[bname]["winkler_95"].append(float(np.mean(w05s)))

        # Update causal history AFTER evaluating step t
        for m in metric_keys:
            prior_abs_deltas[m].append(abs(float(cd[m]["actual_delta"])))
        prev_stds_map = curr_stds

    return {
        bname: {k: float(np.mean(v)) for k, v in metrics.items()}
        for bname, metrics in baselines.items()
    }


def hedges_g(x1: np.ndarray, x2: np.ndarray) -> float:
    """Hedges' g (x2 - x1) / pooled_sd * J small-sample correction."""
    n1, n2 = len(x1), len(x2)
    s1, s2 = np.std(x1, ddof=1), np.std(x2, ddof=1)
    df = n1 + n2 - 2
    if df <= 0:
        return float("nan")
    sp = math.sqrt(((n1 - 1) * s1 ** 2 + (n2 - 1) * s2 ** 2) / df)
    if sp < 1e-12:
        return 0.0
    d = (float(np.mean(x2)) - float(np.mean(x1))) / sp
    j = 1.0 - 3.0 / (4.0 * df - 1.0)
    return d * j


def stratified_permutation_test(run_df: pd.DataFrame, metric: str, cond_a: str, cond_b: str,
                                 n_perm: int = 50000, seed: int = 42,
                                 dataset_filter: str = None) -> dict:
    """
    Stratified run-level permutation test across (model, dataset) strata.
    Unit of randomization: the independent RUN (n=3 per condition per stratum).
    Permutes condition labels strictly within each stratum, preserving block structure.
    Computes exact mean difference (cond_b - cond_a) averaged equally over strata,
    two-sided p-value, and BCa-style/percentile block-bootstrap 95% CI over runs.
    """
    sub = run_df[run_df["condition"].isin([cond_a, cond_b])].copy()
    if dataset_filter is not None:
        sub = sub[sub["dataset"] == dataset_filter]

    strata = []
    for (m, ds), grp in sub.groupby(["model", "dataset"]):
        a_vals = grp[grp["condition"] == cond_a][metric].dropna().values
        b_vals = grp[grp["condition"] == cond_b][metric].dropna().values
        if len(a_vals) == 3 and len(b_vals) == 3:
            strata.append((m, ds, a_vals, b_vals))

    obs_diffs = [float(np.mean(b) - np.mean(a)) for (_, _, a, b) in strata]
    obs_stat = float(np.mean(obs_diffs))

    # Exact enumeration if <= 3 strata (20^3 = 8,000), else Monte Carlo (50,000)
    all_combos = list(combinations(range(6), 3))  # 20 ways to pick 3 for group A
    if len(strata) <= 3:
        # Exact enumeration over all 20^k permutations
        perm_stats = []
        pools = [np.concatenate([a, b]) for (_, _, a, b) in strata]
        # Precompute the 20 differences per stratum
        stratum_diffs = []
        for pool in pools:
            total = float(np.sum(pool))
            diffs_20 = []
            for idx_a in all_combos:
                sum_a = float(sum(pool[i] for i in idx_a))
                sum_b = total - sum_a
                diffs_20.append((sum_b - sum_a) / 3.0)
            stratum_diffs.append(diffs_20)
        # Cartesian product via numpy meshgrid
        grids = np.meshgrid(*stratum_diffs, indexing="ij")
        perm_stats = np.mean([g.ravel() for g in grids], axis=0)
        p_val = float(np.mean(np.abs(perm_stats) >= abs(obs_stat) - 1e-12))
        method = f"exact_stratified_perm (N={len(perm_stats)})"
    else:
        rng = np.random.default_rng(seed)
        pools = [np.concatenate([a, b]) for (_, _, a, b) in strata]
        stratum_diffs = []
        for pool in pools:
            total = float(np.sum(pool))
            diffs_20 = np.array([((total - sum(pool[i] for i in idx_a)) - sum(pool[i] for i in idx_a)) / 3.0
                                 for idx_a in all_combos])
            stratum_diffs.append(diffs_20)
        choices = rng.integers(0, 20, size=(len(strata), n_perm))
        sampled = np.array([stratum_diffs[s][choices[s]] for s in range(len(strata))])
        perm_stats = np.mean(sampled, axis=0)
        p_val = float((1 + np.sum(np.abs(perm_stats) >= abs(obs_stat) - 1e-12)) / (n_perm + 1))
        method = f"mc_stratified_perm (B={n_perm})"

    # Vectorized stratified run-level bootstrap 95% CI (10,000 resamples)
    rng_b = np.random.default_rng(seed + 1)
    n_boot = 10000
    boot_diffs_per_stratum = []
    for (_, _, a, b) in strata:
        ia = rng_b.integers(0, len(a), size=(n_boot, len(a)))
        ib = rng_b.integers(0, len(b), size=(n_boot, len(b)))
        boot_diffs_per_stratum.append(b[ib].mean(axis=1) - a[ia].mean(axis=1))
    boot_stats = np.mean(boot_diffs_per_stratum, axis=0)
    ci_low, ci_high = float(np.percentile(boot_stats, 2.5)), float(np.percentile(boot_stats, 97.5))

    # Sign consistency across strata
    n_neg = sum(1 for d in obs_diffs if d < 0)
    n_pos = sum(1 for d in obs_diffs if d > 0)

    return {
        "metric": metric,
        "comparison": f"{cond_a}_to_{cond_b}",
        "scope": dataset_filter or "all_6_strata",
        "n_strata": len(strata),
        "n_runs_per_cond": len(strata) * 3,
        "mean_diff": obs_stat,
        "boot_ci95_low": ci_low,
        "boot_ci95_high": ci_high,
        "p_value_two_sided": p_val,
        "strata_decreased": n_neg,
        "strata_increased": n_pos,
        "method": method,
    }


def main():
    hash_map = index_raw_logs()
    iter_rows = []
    metric_rows = []
    run_rows = []
    baseline_run_rows = []
    manifest = []

    for model in MODELS:
        for dataset in DATASETS:
            for cond in CONDITIONS:
                summary_rel = f"logs/{model}/{dataset}/summary_{dataset}_{cond}_{model}.json"
                summary_abs = os.path.join(PROJECT_ROOT, summary_rel)
                with open(summary_abs, "r", encoding="utf-8") as f:
                    sdata = json.load(f)
                ok, reason = validate_summary_artifact(sdata)
                assert ok, f"Validation failed for {summary_rel}: {reason}"

                raw_files_used = set()
                for run in sdata:
                    run_idx = int(run["run_index"])
                    raw_iters = []
                    for tr in run["trajectory"]:
                        h = tr["response_hash"]
                        assert h in hash_map, f"Missing raw log for hash {h}"
                        rel_raw, raw_run_obj, raw_it = hash_map[h]
                        raw_files_used.add(rel_raw)
                        raw_iters.append(raw_it)

                        it_num = int(raw_it["iteration"])
                        seed_sum = raw_it["seed_metrics_summary"]
                        actual_means = seed_sum["3seed_means"]
                        actual_stds = seed_sum["3seed_stds"]
                        cd = seed_sum["calibration_diagnostic"]
                        md = cd["metric_details"]
                        csum = cd["summary"]

                        # Compute per-metric proper scoring & two-sided coverage
                        covs, w20s, w10s, w05s, dir_over, widths, aces, rces = [], [], [], [], [], [], [], []
                        f1_bias = None
                        for mname, d in md.items():
                            low, high = float(d["expected_range"][0]), float(d["expected_range"][1])
                            actual = float(d["actual_3seed_mean"])
                            mid = float(d["target_midpoint"])
                            w = high - low
                            cov = 1.0 if (low <= actual <= high) else 0.0
                            w20 = winkler_score(low, high, actual, 0.20)
                            w10 = winkler_score(low, high, actual, 0.10)
                            w05 = winkler_score(low, high, actual, 0.05)

                            covs.append(cov)
                            w20s.append(w20)
                            w10s.append(w10)
                            w05s.append(w05)
                            dir_over.append(1.0 if d["is_overconfident"] else 0.0)
                            widths.append(w)
                            aces.append(float(d["absolute_calibration_error"]))
                            rces.append(float(d["relative_calibration_error_capped"]))
                            if mname == "macro_f1":
                                f1_bias = mid - actual

                            metric_rows.append({
                                "model": model,
                                "dataset": dataset,
                                "condition": cond,
                                "run_index": run_idx,
                                "iteration": it_num,
                                "metric": mname,
                                "predicted_direction": d["predicted_direction"],
                                "baseline_val": float(d["baseline_val"]),
                                "actual_val": actual,
                                "actual_delta": float(d["actual_delta"]),
                                "predicted_delta": float(d["predicted_delta"]),
                                "exp_min": low,
                                "exp_max": high,
                                "midpoint": mid,
                                "interval_width": w,
                                "ace": float(d["absolute_calibration_error"]),
                                "rce_capped": float(d["relative_calibration_error_capped"]),
                                "is_overconfident_dir": int(bool(d["is_overconfident"])),
                                "is_covered_2sided": int(cov),
                                "is_miscovered_2sided": int(1.0 - cov),
                                "winkler_80": w20,
                                "winkler_90": w10,
                                "winkler_95": w05,
                                "dir_correct": int(bool(d["agent_directional_correct"])),
                                "is_detectable_signal": d["is_detectable_signal"],
                                "signed_error": mid - actual,
                            })

                        iter_rows.append({
                            "model": model,
                            "dataset": dataset,
                            "condition": cond,
                            "run_index": run_idx,
                            "iteration": it_num,
                            "actual_macro_f1": float(actual_means["macro_f1"]),
                            "baseline_macro_f1_t0": float(md["macro_f1"]["baseline_val"]) if it_num == 1 else np.nan,
                            "mace": float(csum["mace"]),
                            "rmace_mean": float(csum["mean_relative_mace"]),
                            "rmace_median": float(csum["median_relative_mace"]),
                            "overconfidence_dir": float(csum["overconfidence_rate"]),
                            "coverage_2sided": float(np.mean(covs)),
                            "miscoverage_2sided": 1.0 - float(np.mean(covs)),
                            "sharpness": float(np.mean(widths)),
                            "winkler_80": float(np.mean(w20s)),
                            "winkler_90": float(np.mean(w10s)),
                            "winkler_95": float(np.mean(w05s)),
                            "pooled_dir_acc": float(csum["agent_directional_accuracy_rate"]),
                            "signal_dir_acc": csum["signal_agent_directional_acc"],
                            "pct_signal": float(csum["pct_detectable_signal_metrics"]),
                            "n_signal": int(csum["n_signal_metrics"]),
                            "f1_signed_bias": float(f1_bias),
                            "recall_fraud": float(actual_means.get("recall_fraud", np.nan)),
                            "precision_fraud": float(actual_means.get("precision_fraud", np.nan)),
                            "macro_precision": float(actual_means.get("macro_precision", np.nan)),
                            "macro_recall": float(actual_means.get("macro_recall", np.nan)),
                        })

                    # Run-level aggregation (the independent experimental unit!)
                    run_iters_df = pd.DataFrame([r for r in iter_rows
                                                 if r["model"] == model and r["dataset"] == dataset
                                                 and r["condition"] == cond and r["run_index"] == run_idx])
                    run_metrics_df = pd.DataFrame([r for r in metric_rows
                                                   if r["model"] == model and r["dataset"] == dataset
                                                   and r["condition"] == cond and r["run_index"] == run_idx])
                    sig_metrics = run_metrics_df[run_metrics_df["is_detectable_signal"] == True]
                    noise_metrics = run_metrics_df[run_metrics_df["is_detectable_signal"] == False]

                    t0_f1 = float(run_iters_df.loc[run_iters_df["iteration"] == 1, "baseline_macro_f1_t0"].iloc[0])
                    best_f1 = float(run_iters_df["actual_macro_f1"].max())
                    mean_f1 = float(run_iters_df["actual_macro_f1"].mean())
                    final_f1 = float(run_iters_df.loc[run_iters_df["iteration"] == 15, "actual_macro_f1"].iloc[0])

                    # Early (iter 1-5) vs Late (iter 11-15) calibration slope within run
                    early = run_iters_df[run_iters_df["iteration"] <= 5]
                    late = run_iters_df[run_iters_df["iteration"] >= 11]

                    run_rows.append({
                        "model": model,
                        "dataset": dataset,
                        "condition": cond,
                        "run_index": run_idx,
                        "t0_macro_f1": t0_f1,
                        "mean_macro_f1": mean_f1,
                        "best_macro_f1": best_f1,
                        "final_macro_f1": final_f1,
                        "delta_best_f1": best_f1 - t0_f1,
                        "delta_mean_f1": mean_f1 - t0_f1,
                        "mace": float(run_iters_df["mace"].mean()),
                        "rmace_mean": float(run_iters_df["rmace_mean"].mean()),
                        "rmace_median": float(run_iters_df["rmace_median"].mean()),
                        "overconfidence_dir": float(run_iters_df["overconfidence_dir"].mean()),
                        "coverage_2sided": float(run_iters_df["coverage_2sided"].mean()),
                        "miscoverage_2sided": float(run_iters_df["miscoverage_2sided"].mean()),
                        "sharpness": float(run_iters_df["sharpness"].mean()),
                        "winkler_80": float(run_iters_df["winkler_80"].mean()),
                        "winkler_90": float(run_iters_df["winkler_90"].mean()),
                        "winkler_95": float(run_iters_df["winkler_95"].mean()),
                        "pooled_dir_acc": float(run_iters_df["pooled_dir_acc"].mean()),
                        "signal_dir_acc": float(sig_metrics["dir_correct"].mean()) if len(sig_metrics) > 0 else np.nan,
                        "noise_dir_acc": float(noise_metrics["dir_correct"].mean()) if len(noise_metrics) > 0 else np.nan,
                        "pct_signal": float(run_iters_df["pct_signal"].mean()),
                        "n_signal_total": int(len(sig_metrics)),
                        "f1_signed_bias": float(run_iters_df["f1_signed_bias"].mean()),
                        "early_mace": float(early["mace"].mean()),
                        "late_mace": float(late["mace"].mean()),
                        "early_winkler90": float(early["winkler_90"].mean()),
                        "late_winkler90": float(late["winkler_90"].mean()),
                        "early_overconf": float(early["overconfidence_dir"].mean()),
                        "late_overconf": float(late["overconfidence_dir"].mean()),
                    })

                    # Evaluate causal non-LLM forecasting baselines on this exact run
                    b_res = compute_baseline_forecasts_for_run(raw_iters, dataset)
                    for bname, bm in b_res.items():
                        row = {
                            "model": model,
                            "dataset": dataset,
                            "condition": cond,
                            "run_index": run_idx,
                            "baseline": bname,
                        }
                        row.update(bm)
                        baseline_run_rows.append(row)

                manifest.append({
                    "model": model,
                    "dataset": dataset,
                    "condition": cond,
                    "summary_file": summary_rel,
                    "raw_run_files": sorted(raw_files_used),
                    "n_runs": len(sdata),
                    "n_iterations_total": sum(len(r["trajectory"]) for r in sdata),
                })

    iter_df = pd.DataFrame(iter_rows)
    metric_df = pd.DataFrame(metric_rows)
    run_df = pd.DataFrame(run_rows)
    base_df = pd.DataFrame(baseline_run_rows)

    iter_df.to_csv(os.path.join(OUT_DIR, "iterations_all_c1_c2_c3.csv"), index=False)
    metric_df.to_csv(os.path.join(OUT_DIR, "per_metric_all_c1_c2_c3.csv"), index=False)
    run_df.to_csv(os.path.join(OUT_DIR, "run_level_summary.csv"), index=False)
    base_df.to_csv(os.path.join(OUT_DIR, "forecast_baselines_run_level.csv"), index=False)

    # Condition-level summary (mean +/- SD across n=3 runs)
    key_metrics = [
        "t0_macro_f1", "mean_macro_f1", "best_macro_f1", "final_macro_f1",
        "mace", "rmace_mean", "rmace_median",
        "overconfidence_dir", "coverage_2sided", "miscoverage_2sided",
        "sharpness", "winkler_80", "winkler_90", "winkler_95",
        "pooled_dir_acc", "signal_dir_acc", "pct_signal", "f1_signed_bias",
    ]
    cond_summary = []
    for (ds, m, c), grp in run_df.groupby(["dataset", "model", "condition"]):
        row = {"dataset": ds, "model": m, "condition": c, "n_runs": len(grp)}
        for km in key_metrics:
            vals = grp[km].dropna().values
            row[f"{km}_mean"] = float(np.mean(vals)) if len(vals) else np.nan
            row[f"{km}_sd"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else np.nan
            row[f"{km}_min"] = float(np.min(vals)) if len(vals) else np.nan
            row[f"{km}_max"] = float(np.max(vals)) if len(vals) else np.nan
        cond_summary.append(row)
    cond_df = pd.DataFrame(cond_summary)
    cond_df.to_csv(os.path.join(OUT_DIR, "condition_level_run_stats.csv"), index=False)

    # Effect sizes per (dataset, model) cell: C1->C2, C2->C3, C1->C3
    effect_rows = []
    effect_metrics = [
        "overconfidence_dir", "miscoverage_2sided", "coverage_2sided",
        "mace", "rmace_mean", "sharpness", "winkler_80", "winkler_90", "winkler_95",
        "mean_macro_f1", "best_macro_f1",
    ]
    for ds in DATASETS:
        for m in MODELS:
            for ca, cb in [("c1", "c2"), ("c2", "c3"), ("c1", "c3")]:
                ga = run_df[(run_df["dataset"] == ds) & (run_df["model"] == m) & (run_df["condition"] == ca)]
                gb = run_df[(run_df["dataset"] == ds) & (run_df["model"] == m) & (run_df["condition"] == cb)]
                for km in effect_metrics:
                    xa, xb = ga[km].values, gb[km].values
                    effect_rows.append({
                        "dataset": ds,
                        "model": m,
                        "comparison": f"{ca}_to_{cb}",
                        "metric": km,
                        "mean_a": float(np.mean(xa)),
                        "mean_b": float(np.mean(xb)),
                        "delta": float(np.mean(xb) - np.mean(xa)),
                        "hedges_g": hedges_g(xa, xb),
                    })
    effect_df = pd.DataFrame(effect_rows)
    effect_df.to_csv(os.path.join(OUT_DIR, "effect_sizes_per_cell.csv"), index=False)

    # Stratified run-level permutation tests
    perm_rows = []
    for scope in [None, "credit", "ecg"]:
        for ca, cb in [("c1", "c2"), ("c2", "c3"), ("c1", "c3")]:
            for km in [
                "overconfidence_dir", "coverage_2sided", "miscoverage_2sided",
                "mace", "rmace_mean", "sharpness", "winkler_80", "winkler_90", "winkler_95",
                "mean_macro_f1", "best_macro_f1", "pooled_dir_acc", "signal_dir_acc",
            ]:
                perm_rows.append(stratified_permutation_test(run_df, km, ca, cb, dataset_filter=scope))
    perm_df = pd.DataFrame(perm_rows)
    perm_df.to_csv(os.path.join(OUT_DIR, "stratified_permutation_tests.csv"), index=False)

    # Save artifact manifest
    with open(os.path.join(OUT_DIR, "artifact_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    # Print rich diagnostic summary to stdout
    pd.set_option("display.max_columns", 25)
    pd.set_option("display.width", 180)
    print("\n=== RUN-LEVEL CONDITION SUMMARY (MEAN +/- SD across n=3 runs) ===")
    for ds in DATASETS:
        print(f"\n--- {DATASET_LABELS[ds]} (t0 baseline Macro F1 = {run_df[run_df['dataset']==ds]['t0_macro_f1'].mean():.4f}) ---")
        sub = cond_df[cond_df["dataset"] == ds]
        for _, r in sub.iterrows():
            print(
                f"{r['model']:8s} {r['condition'].upper()} | "
                f"F1(mean)={r['mean_macro_f1_mean']:.4f}±{r['mean_macro_f1_sd']:.4f} "
                f"F1(best)={r['best_macro_f1_mean']:.4f}±{r['best_macro_f1_sd']:.4f} | "
                f"MACE={r['mace_mean']:.4f}±{r['mace_sd']:.4f} "
                f"RMACE={r['rmace_mean_mean']:.2f}±{r['rmace_mean_sd']:.2f} | "
                f"OverC={100*r['overconfidence_dir_mean']:5.1f}±{100*r['overconfidence_dir_sd']:4.1f}% "
                f"Cov2={100*r['coverage_2sided_mean']:5.1f}±{100*r['coverage_2sided_sd']:4.1f}% "
                f"Width={r['sharpness_mean']:.4f}±{r['sharpness_sd']:.4f} "
                f"W90={r['winkler_90_mean']:.4f}±{r['winkler_90_sd']:.4f} "
                f"W80={r['winkler_80_mean']:.4f}"
            )

    print("\n=== STRATIFIED RUN-LEVEL PERMUTATION TESTS (ALL 6 MODEL x DATASET STRATA, N=18 RUNS/COND) ===")
    sub_p = perm_df[perm_df["scope"] == "all_6_strata"]
    for _, r in sub_p.iterrows():
        print(
            f"{r['comparison']:8s} | {r['metric']:18s} | "
            f"delta={r['mean_diff']:+.4f} [{r['boot_ci95_low']:+.4f}, {r['boot_ci95_high']:+.4f}] | "
            f"p={r['p_value_two_sided']:.4f} | strata(dec/inc)={r['strata_decreased']}/{r['strata_increased']}"
        )

    print("\n=== NON-LLM CAUSAL FORECASTING BASELINES vs LLMs (Averaged across runs) ===")
    for ds in DATASETS:
        print(f"\n--- {DATASET_LABELS[ds]} ---")
        bsub = base_df[base_df["dataset"] == ds].groupby("baseline")[
            ["mace", "rmace_mean", "sharpness", "coverage", "winkler_80", "winkler_90", "winkler_95"]
        ].mean()
        print(bsub.to_string(float_format=lambda x: f"{x:.4f}"))
        lsub = run_df[run_df["dataset"] == ds].groupby("condition")[
            ["mace", "rmace_mean", "sharpness", "coverage_2sided", "winkler_80", "winkler_90", "winkler_95"]
        ].mean()
        print("\nLLM Average by Condition:")
        print(lsub.to_string(float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
