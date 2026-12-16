# QuaRCAA Workshop Paper Package

**Title:** *The Calibration--Exploration Trade-Off: Evaluating Quantitative Outcome Forecasting in Autonomous LLM Optimization Agents*

This directory contains the complete, reproducible research paper package generated strictly from provenance-verified artifacts in `../logs/`.

## Directory Structure

- `main.tex` — Compile-ready LaTeX manuscript (NeurIPS/ICML workshop single-column format, ~5.5–6 pages main text + References + Appendices A–D).
- `references.bib` — Verified BibTeX bibliography (23 references checked against primary sources).
- `figures/` — Publication-grade vector PDFs and 300-DPI PNGs generated programmatically from `data/`.
- `tables/` — LaTeX table fragments (`table1_main_results.tex`, `table2_stratified_tests.tex`, `tableA1_sensitivity.tex`) generated programmatically from `data/`.
- `data/` — Run-level, iteration-level, per-metric, baseline, permutation-test, and provenance manifest files:
  - `artifact_manifest.json` — Exact mapping of all 18 accepted summaries (810/810 trials) to their raw JSON run files.
  - `run_level_summary.csv` — Independent run-level ($n=3$ per cell) calibration, proper-scoring, and optimization metrics.
  - `condition_level_run_stats.csv` — Condition-level run means, SDs, mins, and maxes.
  - `stratified_permutation_tests.csv` — Run-level stratified permutation tests ($N=18$ runs/condition across 6 strata) and 95% run-bootstrap CIs.
  - `run_mechanistic_diagnostics.csv` & `mechanistic_permutation_tests.csv` — Exploration step norms, baseline distances, configuration recycling rates, novel-only calibration metrics, and directional accuracy decomposition.
  - `forecast_baselines_run_level.csv` & `paired_llm_vs_baselines.csv` — Causal non-LLM forecasting baselines evaluated on identical trajectories.
  - `non_llm_opt_baselines_runs.csv` & `non_llm_opt_baselines.json` — Zero-API-cost local Random Search optimization baseline (3 runs × 15 iterations × 3 seeds).
- `scripts/` — End-to-end reproducible pipeline scripts.

## Full Reproduction Commands

From the repository root (`Quantitative Reasoning Calibration in Autonomous LLM Agents/`):

```bash
# 1. Run-level calibration, strictly proper Winkler scores, causal forecasting baselines, permutation tests
python paper/scripts/analyze_quarcaa.py

# 2. Mechanistic exploration/recycling diagnostics, novel-only decomposition, directional audit
python paper/scripts/deep_diagnostics.py

# 3. Local non-LLM Random Search optimization baseline ($0 API cost, ~6-8 min)
python paper/scripts/run_non_llm_opt_baselines.py

# 4. Generate all publication figures and LaTeX tables
python paper/scripts/generate_figures.py
python paper/scripts/generate_tables.py

# 5. Compile LaTeX manuscript (with pdflatex+bibtex, latexmk, or tectonic)
cd paper && tectonic main.tex
# or: pdflatex main && bibtex main && pdflatex main && pdflatex main
```
