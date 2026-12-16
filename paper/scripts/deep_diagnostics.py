#!/usr/bin/env python3
"""
QuaRCAA Deep Mechanistic Diagnostics:
  1. Exploration suppression & configuration recycling (step norms, baseline distance, unique configs)
     with run-level stratified permutation tests.
  2. Novel-configuration-only vs. repeated-configuration calibration breakdown (isolates true
     forecasting gains from config-recycling).
  3. Paired LLM vs. causal non-LLM forecasting baselines on identical trajectories.
  4. Directional accuracy decomposition: original binary (UP/DOWN) vs. conditional UP/DOWN
     vs. 3-class noise-aware accuracy (crediting STABLE/FLAT/SAME when |delta| <= noise_floor).
  5. Iteration-by-iteration learning curves (iters 1..15) for figures.
"""
import json
import os
import sys
from itertools import combinations

import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DATA_DIR = os.path.join(PROJECT_ROOT, "paper", "data")
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, os.path.join(PROJECT_ROOT, "paper", "scripts"))

from analyze_quarcaa import winkler_score, stratified_permutation_test, MODELS, DATASETS, CONDITIONS


def get_baseline_params(dataset: str) -> dict:
    if dataset == "credit":
        return {
            "scale_pos_weight": 1.0,
            "decision_threshold": 0.50,
            "min_child_weight": 1.0,
            "max_depth": 6.0,
            "learning_rate": 0.10,
        }
    return {
        "shield_threshold": 0.50,
        "v_weight": 1.0,
        "s_weight": 1.0,
        "f_weight": 1.0,
        "v_prob_multiplier": 1.0,
        "s_prob_multiplier": 1.0,
        "f_prob_multiplier": 1.0,
    }


def main():
    with open(os.path.join(DATA_DIR, "artifact_manifest.json"), "r", encoding="utf-8") as f:
        manifest = json.load(f)

    iter_mech_rows = []
    run_mech_rows = []
    dir_decomp_rows = []

    for entry in manifest:
        ds, m, cond = entry["dataset"], entry["model"], entry["condition"]
        p0 = get_baseline_params(ds)
        scales = p0.copy()
        p0_key = tuple((k, round(p0[k], 4)) for k in sorted(p0))

        for rf in entry["raw_run_files"]:
            with open(os.path.join(PROJECT_ROOT, rf), "r", encoding="utf-8") as f:
                d = json.load(f)
            run_idx = int(d["run_index"])
            seen_configs = {p0_key}
            prev_p = p0

            step_norms, base_dists, is_novel_flags = [], [], []
            novel_w90, repeat_w90 = [], []
            novel_mace, repeat_mace = [], []
            novel_overc, repeat_overc = [], []
            novel_cov, repeat_cov = [], []

            # Directional decomposition accumulators
            orig_correct, cond_ud_correct, cond_ud_total = 0, 0, 0
            three_class_correct, three_class_total = 0, 0
            flat_pred_count = 0

            for it in d["iterations"]:
                it_num = int(it["iteration"])
                p = {k: float(v) for k, v in it["executed_hyperparameters"].items()}
                p_key = tuple((k, round(p[k], 4)) for k in sorted(p0))
                is_novel = p_key not in seen_configs
                seen_configs.add(p_key)

                sn = float(np.sqrt(np.mean([((p[k] - prev_p[k]) / scales[k]) ** 2 for k in p0])))
                bn = float(np.sqrt(np.mean([((p[k] - p0[k]) / scales[k]) ** 2 for k in p0])))
                prev_p = p

                cd = it["seed_metrics_summary"]["calibration_diagnostic"]
                md = cd["metric_details"]
                csum = cd["summary"]

                w90_vals, cov_vals = [], []
                for mname, v in md.items():
                    low, high = float(v["expected_range"][0]), float(v["expected_range"][1])
                    act = float(v["actual_3seed_mean"])
                    w90_vals.append(winkler_score(low, high, act, 0.10))
                    cov_vals.append(1.0 if (low <= act <= high) else 0.0)

                    pdir = str(v["predicted_direction"]).upper()
                    orig_correct += int(bool(v["agent_directional_correct"]))
                    is_sig = v["is_detectable_signal"]
                    act_delta = float(v["actual_delta"])

                    if pdir in ("UP", "DOWN"):
                        cond_ud_total += 1
                        cond_ud_correct += int(bool(v["agent_directional_correct"]))
                    else:
                        flat_pred_count += 1

                    # 3-class noise-aware accuracy:
                    # True state is STABLE if not is_detectable_signal; else UP if act_delta > 0 else DOWN.
                    if is_sig is not None:
                        three_class_total += 1
                        if not is_sig:
                            if pdir not in ("UP", "DOWN"):
                                three_class_correct += 1
                        else:
                            if (pdir == "UP" and act_delta > 0) or (pdir == "DOWN" and act_delta < 0):
                                three_class_correct += 1

                it_w90 = float(np.mean(w90_vals))
                it_cov = float(np.mean(cov_vals))
                it_mace = float(csum["mace"])
                it_overc = float(csum["overconfidence_rate"])

                step_norms.append(sn)
                base_dists.append(bn)
                is_novel_flags.append(int(is_novel))

                if is_novel:
                    novel_w90.append(it_w90)
                    novel_mace.append(it_mace)
                    novel_overc.append(it_overc)
                    novel_cov.append(it_cov)
                else:
                    repeat_w90.append(it_w90)
                    repeat_mace.append(it_mace)
                    repeat_overc.append(it_overc)
                    repeat_cov.append(it_cov)

                iter_mech_rows.append({
                    "dataset": ds, "model": m, "condition": cond,
                    "run_index": run_idx, "iteration": it_num,
                    "step_norm": sn, "base_dist": bn, "is_novel": int(is_novel),
                    "mace": it_mace, "winkler_90": it_w90,
                    "overconfidence_dir": it_overc, "coverage_2sided": it_cov,
                    "actual_macro_f1": float(it["seed_metrics_summary"]["3seed_means"]["macro_f1"]),
                })

            n_unique_proposed = len(seen_configs) - 1  # exclude baseline if not re-proposed? Wait: count unique among 15
            proposed_set = {
                tuple((k, round(float(v), 4)) for k, v in sorted(it["executed_hyperparameters"].items()))
                for it in d["iterations"]
            }
            n_unique = len(proposed_set)
            repeat_rate = 1.0 - (sum(is_novel_flags) / len(is_novel_flags))

            run_mech_rows.append({
                "dataset": ds, "model": m, "condition": cond, "run_index": run_idx,
                "mean_step_norm": float(np.mean(step_norms)),
                "mean_base_dist": float(np.mean(base_dists)),
                "max_base_dist": float(np.max(base_dists)),
                "n_unique_configs": n_unique,
                "repeat_rate": float(repeat_rate),
                "novel_winkler_90": float(np.mean(novel_w90)) if novel_w90 else np.nan,
                "repeat_winkler_90": float(np.mean(repeat_w90)) if repeat_w90 else np.nan,
                "novel_mace": float(np.mean(novel_mace)) if novel_mace else np.nan,
                "repeat_mace": float(np.mean(repeat_mace)) if repeat_mace else np.nan,
                "novel_overconf": float(np.mean(novel_overc)) if novel_overc else np.nan,
                "repeat_overconf": float(np.mean(repeat_overc)) if repeat_overc else np.nan,
                "novel_coverage": float(np.mean(novel_cov)) if novel_cov else np.nan,
                "repeat_coverage": float(np.mean(repeat_cov)) if repeat_cov else np.nan,
                "orig_dir_acc": orig_correct / three_class_total if three_class_total else np.nan,
                "cond_ud_dir_acc": cond_ud_correct / cond_ud_total if cond_ud_total else np.nan,
                "three_class_noise_acc": three_class_correct / three_class_total if three_class_total else np.nan,
                "flat_pred_rate": flat_pred_count / three_class_total if three_class_total else np.nan,
            })

    iter_mech_df = pd.DataFrame(iter_mech_rows)
    run_mech_df = pd.DataFrame(run_mech_rows)
    iter_mech_df.to_csv(os.path.join(DATA_DIR, "iter_mechanistic_diagnostics.csv"), index=False)
    run_mech_df.to_csv(os.path.join(DATA_DIR, "run_mechanistic_diagnostics.csv"), index=False)

    # Stratified permutation tests for mechanistic & novel-only metrics
    mech_perm_rows = []
    for scope in [None, "credit", "ecg"]:
        for ca, cb in [("c1", "c2"), ("c2", "c3"), ("c1", "c3")]:
            for km in [
                "mean_step_norm", "mean_base_dist", "n_unique_configs", "repeat_rate",
                "novel_overconf", "novel_coverage", "novel_mace", "novel_winkler_90",
                "orig_dir_acc", "cond_ud_dir_acc", "three_class_noise_acc", "flat_pred_rate",
            ]:
                mech_perm_rows.append(stratified_permutation_test(run_mech_df, km, ca, cb, dataset_filter=scope))
    mech_perm_df = pd.DataFrame(mech_perm_rows)
    mech_perm_df.to_csv(os.path.join(DATA_DIR, "mechanistic_permutation_tests.csv"), index=False)

    # Paired LLM vs. Causal Baselines on the EXACT same runs
    run_df = pd.read_csv(os.path.join(DATA_DIR, "run_level_summary.csv"))
    base_df = pd.read_csv(os.path.join(DATA_DIR, "forecast_baselines_run_level.csv"))

    paired_rows = []
    for bname in ["persistence_fixed01", "persistence_fixed025", "persistence_seed2s", "rolling_adaptive"]:
        bsub = base_df[base_df["baseline"] == bname].merge(
            run_df, on=["model", "dataset", "condition", "run_index"], suffixes=("_base", "_llm")
        )
        for (ds, cond), grp in bsub.groupby(["dataset", "condition"]):
            paired_rows.append({
                "dataset": ds, "condition": cond, "baseline": bname,
                "llm_mace": grp["mace_llm"].mean(),
                "base_mace": grp["mace_base"].mean(),
                "diff_mace": (grp["mace_llm"] - grp["mace_base"]).mean(),
                "llm_w90": grp["winkler_90_llm"].mean(),
                "base_w90": grp["winkler_90_base"].mean(),
                "diff_w90": (grp["winkler_90_llm"] - grp["winkler_90_base"]).mean(),
                "llm_beats_base_w90_runs": int((grp["winkler_90_llm"] < grp["winkler_90_base"]).sum()),
                "total_runs": len(grp),
            })
    paired_df = pd.DataFrame(paired_rows)
    paired_df.to_csv(os.path.join(DATA_DIR, "paired_llm_vs_baselines.csv"), index=False)

    print("=== MECHANISTIC & NOVEL-ONLY STRATIFIED PERMUTATION TESTS (ALL 6 STRATA) ===")
    for _, r in mech_perm_df[mech_perm_df["scope"] == "all_6_strata"].iterrows():
        print(
            f"{r['comparison']:8s} | {r['metric']:21s} | "
            f"delta={r['mean_diff']:+.4f} [{r['boot_ci95_low']:+.4f}, {r['boot_ci95_high']:+.4f}] | "
            f"p={r['p_value_two_sided']:.4f} | strata(dec/inc)={r['strata_decreased']}/{r['strata_increased']}"
        )

    print("\n=== PAIRED LLM vs CAUSAL BASELINES ON IDENTICAL TRAJECTORIES (Winkler-90, lower is better) ===")
    print(paired_df[["dataset", "condition", "baseline", "llm_w90", "base_w90", "diff_w90", "llm_beats_base_w90_runs", "total_runs"]].to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print("\n=== NOVEL-ONLY vs REPEATED CONFIG CALIBRATION SUMMARY ===")
    print(run_mech_df.groupby(["dataset", "condition"])[
        ["n_unique_configs", "repeat_rate", "novel_overconf", "novel_coverage", "novel_mace", "novel_winkler_90",
         "orig_dir_acc", "cond_ud_dir_acc", "three_class_noise_acc", "flat_pred_rate"]
    ].mean().to_string(float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
