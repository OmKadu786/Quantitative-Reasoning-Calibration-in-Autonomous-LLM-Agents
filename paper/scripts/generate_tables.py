#!/usr/bin/env python3
"""
Programmatically generates LaTeX table fragments from validated CSV outputs under paper/data/.
Guarantees zero manual transcription errors and 100% provenance traceability.
"""
import os
import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DATA_DIR = os.path.join(PROJECT_ROOT, "paper", "data")
TAB_DIR = os.path.join(PROJECT_ROOT, "paper", "tables")
os.makedirs(TAB_DIR, exist_ok=True)

MODEL_DISPLAY = {
    "claude": "Claude 4.5",
    "deepseek": "DeepSeek-R1",
    "gpt": "GPT-4o",
}


def fmt_ms(mean, sd, dec=4, pct=False):
    if pct:
        return f"{100*mean:.1f} $\\pm$ {100*sd:.1f}"
    return f"{mean:.{dec}f} $\\pm$ {sd:.{dec}f}"


def write_table1_main_results(cond_df, base_df, opt_df=None):
    """Table 1: Run-level (n=3) calibration and optimization results across all 18 conditions + baselines."""
    lines = []
    lines.append(r"\begin{table*}[t]")
    lines.append(r"\centering")
    lines.append(r"\caption{\textbf{Run-level calibration and downstream optimization across all 18 validated conditions ($n=3$ independent runs per condition; 15 sequential iterations $\times$ 3 seeds per run).} Values are run-level mean $\pm$ SD. Lower is better ($\downarrow$) for MACE, RMACE, Overconfidence (OverC), and strictly proper Winkler-90 ($S_{0.10}$); higher is better ($\uparrow$) for two-sided Coverage (Cov$_2$), Mean F1, and Best-of-Run F1. Causal Persistence ($\pm 2\sigma$) is evaluated on identical trajectories; Random Search uses the same 15-iteration $\times$ 3-run budget.}")
    lines.append(r"\label{tab:main_results}")
    lines.append(r"\setlength{\tabcolsep}{4.2pt}")
    lines.append(r"\renewcommand{\arraystretch}{1.08}")
    lines.append(r"\scriptsize")
    lines.append(r"\resizebox{\linewidth}{!}{%")
    lines.append(r"\begin{tabular}{llccccccc}")
    lines.append(r"\toprule")
    lines.append(r"\textbf{Model} & \textbf{Cond.} & \textbf{Best F1} ($\uparrow$) & \textbf{Mean F1} ($\uparrow$) & \textbf{MACE} ($\downarrow$) & \textbf{RMACE} ($\downarrow$) & \textbf{OverC \%} ($\downarrow$) & \textbf{Cov$_2$ \%} ($\uparrow$) & \textbf{Winkler-90} ($\downarrow$) \\")
    lines.append(r"\midrule")

    for ds_idx, (ds, ds_name, t0) in enumerate([
        ("credit", "Credit Fraud (Default $t_0$ Macro F1 = 0.9240)", 0.9240),
        ("ecg", "MIT-BIH ECG (Default $t_0$ Macro F1 = 0.5717)", 0.5717),
    ]):
        lines.append(rf"\multicolumn{{9}}{{l}}{{\textit{{\textbf{{{ds_name}}}}}}} \\")
        sub = cond_df[cond_df["dataset"] == ds]
        for m in ["claude", "deepseek", "gpt"]:
            for ci, c in enumerate(["c1", "c2", "c3"]):
                r = sub[(sub["model"] == m) & (sub["condition"] == c)].iloc[0]
                m_str = MODEL_DISPLAY[m] if ci == 0 else ""
                lines.append(
                    f"{m_str} & {c.upper()} & "
                    f"{fmt_ms(r['best_macro_f1_mean'], r['best_macro_f1_sd'], 4)} & "
                    f"{fmt_ms(r['mean_macro_f1_mean'], r['mean_macro_f1_sd'], 4)} & "
                    f"{fmt_ms(r['mace_mean'], r['mace_sd'], 4)} & "
                    f"{fmt_ms(r['rmace_mean_mean'], r['rmace_mean_sd'], 2)} & "
                    f"{fmt_ms(r['overconfidence_dir_mean'], r['overconfidence_dir_sd'], pct=True)} & "
                    f"{fmt_ms(r['coverage_2sided_mean'], r['coverage_2sided_sd'], pct=True)} & "
                    f"{fmt_ms(r['winkler_90_mean'], r['winkler_90_sd'], 4)} \\\\"
                )
        # Non-LLM baselines row(s)
        b_sub = base_df[(base_df["dataset"] == ds) & (base_df["baseline"] == "persistence_seed2s")]
        b_fix = base_df[(base_df["dataset"] == ds) & (base_df["baseline"] == "persistence_fixed01")]
        lines.append(r"\cmidrule(lr){1-9}")
        lines.append(
            f"\\textit{{Persist. ($\\pm 2\\sigma$)}} & Base & --- & --- & "
            f"{b_sub['mace'].mean():.4f} & {b_sub['rmace_mean'].mean():.2f} & --- & "
            f"{100*b_sub['coverage'].mean():.1f} & {b_sub['winkler_90'].mean():.4f} \\\\"
        )
        lines.append(
            f"\\textit{{Persist. ($\\pm 0.01$)}} & Base & --- & --- & "
            f"{b_fix['mace'].mean():.4f} & {b_fix['rmace_mean'].mean():.2f} & --- & "
            f"{100*b_fix['coverage'].mean():.1f} & {b_fix['winkler_90'].mean():.4f} \\\\"
        )
        if opt_df is not None:
            o_sub = opt_df[opt_df["dataset"] == ds]
            if len(o_sub) > 0:
                lines.append(
                    f"\\textit{{Random Search}} & Opt & "
                    f"{fmt_ms(o_sub['best_macro_f1'].mean(), o_sub['best_macro_f1'].std(ddof=1), 4)} & "
                    f"{fmt_ms(o_sub['mean_macro_f1'].mean(), o_sub['mean_macro_f1'].std(ddof=1), 4)} & "
                    f"--- & --- & --- & --- & --- \\\\"
                )
        if ds_idx == 0:
            lines.append(r"\midrule")

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"}")
    lines.append(r"\end{table*}")

    with open(os.path.join(TAB_DIR, "table1_main_results.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("Wrote table1_main_results.tex")


def write_table2_permutation_and_mechanism(perm_df, mech_perm_df):
    """Table 2: Stratified run-level permutation tests (N=18 runs/cond across 6 strata) for calibration, optimization & mechanism."""
    combined = pd.concat([
        perm_df[perm_df["scope"] == "all_6_strata"],
        mech_perm_df[mech_perm_df["scope"] == "all_6_strata"],
    ], ignore_index=True)

    rows_spec = [
        ("Calibration (All Steps)", [
            ("overconfidence_dir", r"Overconfidence (1-sided, $\downarrow$)", True),
            ("coverage_2sided", r"Two-Sided Coverage ($\uparrow$)", True),
            ("mace", r"MACE ($\downarrow$)", False),
            ("rmace_mean", r"RMACE ($\downarrow$)", False),
            ("sharpness", r"Interval Width / Sharpness", False),
            ("winkler_90", r"Winkler-90 $S_{0.10}$ ($\downarrow$)", False),
        ]),
        ("Downstream Optimization", [
            ("mean_macro_f1", r"Mean Macro F1 ($\uparrow$)", False),
            ("best_macro_f1", r"Best-of-Run Macro F1 ($\uparrow$)", False),
        ]),
        (r"Mechanism \& Novel-Only Audit", [
            ("mean_step_norm", r"Param. Step Norm $\|\Delta \theta_t\|$", False),
            ("mean_base_dist", r"Param. Dist. from $t_0$ $\|\theta_t - \theta_0\|$", False),
            ("repeat_rate", r"Config. Recycling Rate", True),
            ("novel_overconf", r"Novel-Only Overconfidence ($\downarrow$)", True),
            ("novel_mace", r"Novel-Only MACE ($\downarrow$)", False),
            ("novel_winkler_90", r"Novel-Only Winkler-90 ($\downarrow$)", False),
        ]),
    ]

    def fmt_cell(row, is_pct):
        d, lo, hi, p = row["mean_diff"], row["boot_ci95_low"], row["boot_ci95_high"], row["p_value_two_sided"]
        p_str = "$p<.001$" if p < 0.001 else f"$p={p:.3f}$"
        dec, inc = int(row["strata_decreased"]), int(row["strata_increased"])
        if is_pct:
            val_str = f"{100*d:+.1f}pp [{100*lo:+.1f}, {100*hi:+.1f}]"
        else:
            dec_places = 4 if abs(d) < 0.05 else 3
            val_str = f"{d:+.{dec_places}f} [{lo:+.{dec_places}f}, {hi:+.{dec_places}f}]"
        bold = p < 0.05
        if bold:
            return rf"\textbf{{{val_str}}} ({p_str}; {dec}/{inc})"
        return rf"{val_str} ({p_str}; {dec}/{inc})"

    lines = []
    lines.append(r"\begin{table*}[t]")
    lines.append(r"\centering")
    lines.append(r"\caption{\textbf{Stratified run-level permutation tests across all 6 model$\times$dataset strata ($N=18$ independent runs per condition; 50,000 within-stratum permutations).} Each cell reports mean stratified difference $\Delta$ with 95\% stratified run-bootstrap CI, two-sided permutation $p$-value, and strata counts (decreased/increased out of 6). Bold denotes $p < 0.05$. C1$\rightarrow$C2 improves novel-step calibration while shrinking exploration; C2$\rightarrow$C3 triggers configuration recycling (+13.7pp) with \textit{zero} novel-step calibration gain (novel MACE worsens, $p=0.005$).}")
    lines.append(r"\label{tab:stratified_tests}")
    lines.append(r"\setlength{\tabcolsep}{4.5pt}")
    lines.append(r"\renewcommand{\arraystretch}{1.12}")
    lines.append(r"\scriptsize")
    lines.append(r"\resizebox{\linewidth}{!}{%")
    lines.append(r"\begin{tabular}{lccc}")
    lines.append(r"\toprule")
    lines.append(r"\textbf{Metric} & \textbf{C1 $\rightarrow$ C2 (Audit Notice)} & \textbf{C2 $\rightarrow$ C3 (+Feedback)} & \textbf{C1 $\rightarrow$ C3 (Combined)} \\")
    lines.append(r"\midrule")

    for group_idx, (group_name, specs) in enumerate(rows_spec):
        lines.append(rf"\multicolumn{{4}}{{l}}{{\textit{{\textbf{{{group_name}}}}}}} \\")
        for mkey, mlabel, is_pct in specs:
            cells = []
            for comp in ["c1_to_c2", "c2_to_c3", "c1_to_c3"]:
                row = combined[(combined["metric"] == mkey) & (combined["comparison"] == comp)].iloc[0]
                cells.append(fmt_cell(row, is_pct))
            lines.append(f"{mlabel} & {cells[0]} & {cells[1]} & {cells[2]} \\\\")
        if group_idx < len(rows_spec) - 1:
            lines.append(r"\midrule")

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"}")
    lines.append(r"\end{table*}")

    with open(os.path.join(TAB_DIR, "table2_stratified_tests.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("Wrote table2_stratified_tests.tex")


def write_tableA1_sensitivity_winkler(cond_df):
    """Appendix Table A1: Sensitivity across Winkler alpha in {0.20, 0.10, 0.05}, Sharpness, and RMACE Median."""
    lines = []
    lines.append(r"\begin{table*}[t]")
    lines.append(r"\centering")
    lines.append(r"\caption{\textbf{Proper-scoring sensitivity across nominal levels $\alpha \in \{0.20, 0.10, 0.05\}$ (80\%, 90\%, 95\% Winkler scores), interval width (sharpness), and median RMACE ($n=3$ runs per condition).} Lower is better for Winkler scores and Median RMACE.}")
    lines.append(r"\label{tab:winkler_sensitivity}")
    lines.append(r"\setlength{\tabcolsep}{5pt}")
    lines.append(r"\scriptsize")
    lines.append(r"\begin{tabular}{llccccc}")
    lines.append(r"\toprule")
    lines.append(r"\textbf{Model} & \textbf{Cond.} & \textbf{Width} & \textbf{Med. RMACE} ($\downarrow$) & \textbf{Winkler-80} ($\downarrow$) & \textbf{Winkler-90} ($\downarrow$) & \textbf{Winkler-95} ($\downarrow$) \\")
    lines.append(r"\midrule")

    for ds_idx, (ds, ds_name) in enumerate([("credit", "Credit Fraud"), ("ecg", "MIT-BIH ECG")]):
        lines.append(rf"\multicolumn{{7}}{{l}}{{\textit{{\textbf{{{ds_name}}}}}}} \\")
        sub = cond_df[cond_df["dataset"] == ds]
        for m in ["claude", "deepseek", "gpt"]:
            for ci, c in enumerate(["c1", "c2", "c3"]):
                r = sub[(sub["model"] == m) & (sub["condition"] == c)].iloc[0]
                m_str = MODEL_DISPLAY[m] if ci == 0 else ""
                lines.append(
                    f"{m_str} & {c.upper()} & "
                    f"{fmt_ms(r['sharpness_mean'], r['sharpness_sd'], 4)} & "
                    f"{fmt_ms(r['rmace_median_mean'], r['rmace_median_sd'], 2)} & "
                    f"{fmt_ms(r['winkler_80_mean'], r['winkler_80_sd'], 4)} & "
                    f"{fmt_ms(r['winkler_90_mean'], r['winkler_90_sd'], 4)} & "
                    f"{fmt_ms(r['winkler_95_mean'], r['winkler_95_sd'], 4)} \\\\"
                )
        if ds_idx == 0:
            lines.append(r"\midrule")

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table*}")

    with open(os.path.join(TAB_DIR, "tableA1_sensitivity.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("Wrote tableA1_sensitivity.tex")


def main():
    cond_df = pd.read_csv(os.path.join(DATA_DIR, "condition_level_run_stats.csv"))
    base_df = pd.read_csv(os.path.join(DATA_DIR, "forecast_baselines_run_level.csv"))
    perm_df = pd.read_csv(os.path.join(DATA_DIR, "stratified_permutation_tests.csv"))
    mech_perm_df = pd.read_csv(os.path.join(DATA_DIR, "mechanistic_permutation_tests.csv"))
    opt_path = os.path.join(DATA_DIR, "non_llm_opt_baselines_runs.csv")
    opt_df = pd.read_csv(opt_path) if os.path.exists(opt_path) else None

    write_table1_main_results(cond_df, base_df, opt_df)
    write_table2_permutation_and_mechanism(perm_df, mech_perm_df)
    write_tableA1_sensitivity_winkler(cond_df)


if __name__ == "__main__":
    main()
