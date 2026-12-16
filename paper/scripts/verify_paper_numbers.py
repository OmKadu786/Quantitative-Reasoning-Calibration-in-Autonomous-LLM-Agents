#!/usr/bin/env python3
"""
Sanity-checks consistency between paper/data/*.csv, generated tables, figures,
and artifact_manifest.json (810/810 trials accounted for).
"""
import json
import os
import pandas as pd

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
PAPER_DIR = os.path.join(PROJECT_ROOT, "paper")
DATA_DIR = os.path.join(PAPER_DIR, "data")

with open(os.path.join(DATA_DIR, "artifact_manifest.json")) as f:
    manifest = json.load(f)

assert len(manifest) == 18, f"Expected 18 conditions, found {len(manifest)}"
assert sum(m["n_iterations_total"] for m in manifest) == 810

run_df = pd.read_csv(os.path.join(DATA_DIR, "run_level_summary.csv"))
assert len(run_df) == 54, f"Expected 54 independent runs, found {len(run_df)}"

opt_path = os.path.join(DATA_DIR, "non_llm_opt_baselines_runs.csv")
assert os.path.exists(opt_path), "Missing Random Search baseline CSV"
opt_df = pd.read_csv(opt_path)
assert len(opt_df) == 6, f"Expected 6 Random Search runs (3 Credit + 3 ECG), found {len(opt_df)}"

for fname in [
    "figures/fig1_calibration_vs_optimization.pdf",
    "figures/fig2_mechanistic_recycling.pdf",
    "figures/fig3_trajectories_and_intervals.pdf",
    "figures/fig4_sharpness_coverage_baselines.pdf",
    "figures/figA1_directional_decomposition.pdf",
    "figures/figA2_credit_trajectories.pdf",
    "tables/table1_main_results.tex",
    "tables/table2_stratified_tests.tex",
    "tables/tableA1_sensitivity.tex",
    "main.tex",
    "references.bib",
]:
    full = os.path.join(PAPER_DIR, fname)
    assert os.path.exists(full) and os.path.getsize(full) > 500, f"Missing or tiny file: {fname}"

with open(os.path.join(PAPER_DIR, "main.tex")) as f:
    tex = f.read()
assert "%%OPT_BASELINE_PROSE%%" not in tex, "Unfilled placeholder in main.tex!"

print("ALL PAPER INTEGRITY CHECKS PASSED (18 conditions, 54 LLM runs, 6 Random Search runs, 6 figures, 3 tables).")
