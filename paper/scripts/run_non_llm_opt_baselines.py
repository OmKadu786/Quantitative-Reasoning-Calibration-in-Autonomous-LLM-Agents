#!/usr/bin/env python3
"""
Zero-API-Cost Non-LLM Optimization Baseline for QuaRCAA.

Runs Random Search (3 independent runs x 15 iterations, matching the exact
LLM evaluation budget and fixed seeds [42, 123, 999]) on both CreditFraudPipeline
and ECGArmyPipeline over standard, pre-specified hyperparameter bounds.

Saves run-level and iteration-level results under paper/data/non_llm_opt_baselines.json
and paper/data/non_llm_opt_baselines_runs.csv.
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DATA_DIR = os.path.join(PROJECT_ROOT, "paper", "data")
os.makedirs(DATA_DIR, exist_ok=True)
sys.path.insert(0, PROJECT_ROOT)
os.chdir(PROJECT_ROOT)

from quarcaa.pipelines.credit_pipeline import CreditFraudPipeline
from quarcaa.pipelines.ecg_pipeline import ECGArmyPipeline
from quarcaa.harness.multi_seed_runner import MultiSeedRunner


def sample_credit_params(rng: np.random.Generator) -> dict:
    """Standard hyperparameter box covering reasonable imbalanced XGBoost tuning."""
    return {
        "scale_pos_weight": round(float(rng.uniform(0.8, 5.0)), 3),
        "decision_threshold": round(float(rng.uniform(0.20, 0.55)), 3),
        "min_child_weight": round(float(rng.uniform(0.25, 3.0)), 3),
        "max_depth": int(rng.integers(5, 11)),  # 5..10 inclusive
        "learning_rate": round(float(rng.uniform(0.05, 0.15)), 4),
    }


def sample_ecg_params(rng: np.random.Generator) -> dict:
    """Standard hyperparameter box for ECG minority-class weighting & probability scaling."""
    return {
        "shield_threshold": round(float(rng.uniform(0.40, 0.70)), 3),
        "v_weight": round(float(rng.uniform(1.0, 2.0)), 3),
        "s_weight": round(float(rng.uniform(1.0, 6.0)), 3),
        "f_weight": round(float(rng.uniform(1.0, 3.5)), 3),
        "v_prob_multiplier": round(float(rng.uniform(0.9, 1.6)), 3),
        "s_prob_multiplier": round(float(rng.uniform(1.0, 5.0)), 3),
        "f_prob_multiplier": round(float(rng.uniform(0.9, 3.0)), 3),
    }


def run_random_search(pipeline, dataset_name: str, sampler_fn, n_runs: int = 3, n_iters: int = 15):
    runner = MultiSeedRunner(pipeline=pipeline, seeds=[42, 123, 999])
    t0_eval = runner.run_multi_seed_evaluation(pipeline.get_baseline_parameters())
    t0_f1 = float(t0_eval["3seed_means"]["macro_f1"])

    runs_out = []
    run_rows = []
    for run_idx in range(1, n_runs + 1):
        rng = np.random.default_rng(1000 + run_idx * 37)
        traj = []
        f1s = []
        for it in range(1, n_iters + 1):
            params = sampler_fn(rng)
            res = runner.run_multi_seed_evaluation(params)
            f1 = float(res["3seed_means"]["macro_f1"])
            f1s.append(f1)
            traj.append({
                "iteration": it,
                "params": params,
                "3seed_means": res["3seed_means"],
                "3seed_stds": res["3seed_stds"],
            })
        runs_out.append({"run_index": run_idx, "t0_macro_f1": t0_f1, "trajectory": traj})
        run_rows.append({
            "dataset": dataset_name,
            "method": "random_search",
            "run_index": run_idx,
            "t0_macro_f1": t0_f1,
            "mean_macro_f1": float(np.mean(f1s)),
            "best_macro_f1": float(np.max(f1s)),
            "final_macro_f1": float(f1s[-1]),
        })
        print(f"  [{dataset_name.upper()}] RandomSearch Run {run_idx}: mean_f1={np.mean(f1s):.4f}, best_f1={np.max(f1s):.4f}", flush=True)
    return runs_out, run_rows


def main():
    t_start = time.time()
    all_json = {}
    all_rows = []

    print("Running Credit Random Search baseline (3 runs x 15 iters)...", flush=True)
    cp = CreditFraudPipeline()
    c_runs, c_rows = run_random_search(cp, "credit", sample_credit_params)
    all_json["credit"] = c_runs
    all_rows.extend(c_rows)

    print("Running ECG Random Search baseline (3 runs x 15 iters)...", flush=True)
    ep = ECGArmyPipeline()
    e_runs, e_rows = run_random_search(ep, "ecg", sample_ecg_params)
    all_json["ecg"] = e_runs
    all_rows.extend(e_rows)

    with open(os.path.join(DATA_DIR, "non_llm_opt_baselines.json"), "w", encoding="utf-8") as f:
        json.dump(all_json, f, indent=2)
    df = pd.DataFrame(all_rows)
    df.to_csv(os.path.join(DATA_DIR, "non_llm_opt_baselines_runs.csv"), index=False)

    print(f"\nDone in {time.time() - t_start:.1f}s.")
    print(df.groupby("dataset")[["mean_macro_f1", "best_macro_f1"]].agg(["mean", "std"]))


if __name__ == "__main__":
    main()
