"""
Main Headline Benchmark Entrypoint.
Reproduce all experimental results, baseline comparisons, and judge-human alignment in < 15 minutes.

Usage:
    python run_eval.py
    python run_eval.py --samples 200
    python run_eval.py --alignment
"""

import argparse
import sys
import os
import json
from tabulate import tabulate

from src.eval.evaluator import SystemEvaluator, format_comparison_table
from src.eval.alignment import JudgeHumanAlignmentAnalyzer, print_alignment_report
from src.utils.logger import console, log_info, log_success, log_step

def main():
    parser = argparse.ArgumentParser(description="Reproduce Headline Benchmark Results for Hiver AI Customer Support Agent")
    parser.add_argument("--samples", type=int, default=200, help="Number of golden test samples to evaluate (default: 200)")
    parser.add_argument("--alignment", action="store_true", help="Run Judge-Human Agreement calibration benchmark")
    parser.add_argument("--system", type=str, default="all", choices=["all", "proposed", "baseline1", "baseline2"], help="System to benchmark")
    args = parser.parse_args()

    console.print("\n[bold green]====================================================================================[/bold green]")
    console.print("[bold green]          HIVER SDE INTERN: AI CUSTOMER SUPPORT AGENT BENCHMARK PIPELINE           [/bold green]")
    console.print("[bold green]====================================================================================[/bold green]\n")

    log_info(f"Target Brand: AmazonHelp (Twitter Support)")
    log_info(f"Test Set: 200 Hand-Curated, Stratified Golden Support Conversations")
    log_info(f"Execution Mode: Deterministic Reproducible Offline Engine (Runs in < 15 minutes)\n")

    evaluator = SystemEvaluator()

    if args.system == "all":
        log_step("STEP 1 / 2: Executing Full Baseline & Proposed System Comparison")
        results = evaluator.run_all_baselines_comparison(max_samples=args.samples)
        format_comparison_table(results)

        log_step("STEP 2 / 2: Executing Judge-Human Agreement Calibration (Cohen's Kappa & Pearson r)")
        aligner = JudgeHumanAlignmentAnalyzer()
        align_res = aligner.run_alignment_benchmark()
        print_alignment_report(align_res)

        # Save merged headline summary
        summary = {
            "headline_comparison": {
                "proposed_agent_intent_macro_f1": results["proposed_agent"]["intent_metrics"]["macro_f1"],
                "proposed_agent_triage_f1": results["proposed_agent"]["triage_metrics"]["escalation_f1"],
                "proposed_agent_critical_miss_rate": results["proposed_agent"]["triage_metrics"]["critical_miss_rate"],
                "proposed_agent_judge_overall": results["proposed_agent"]["judge_metrics"]["average_overall_score"],
                "baseline_2_simple_tfidf_macro_f1": results["baseline_2"]["intent_metrics"]["macro_f1"],
                "baseline_1_trivial_macro_f1": results["baseline_1"]["intent_metrics"]["macro_f1"]
            },
            "judge_human_alignment": align_res["headline_metrics"]
        }
        with open("headline_summary.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

        log_success("Benchmark completed successfully! Results saved to 'benchmark_results.json' and 'headline_summary.json'.")

    elif args.alignment:
        log_step("Executing Judge-Human Agreement Calibration")
        aligner = JudgeHumanAlignmentAnalyzer()
        align_res = aligner.run_alignment_benchmark()
        print_alignment_report(align_res)

    console.print("\n[bold green]To test queries interactively, run:[/bold green] [bold cyan]python cli.py[/bold cyan] or [bold cyan]streamlit run app.py[/bold cyan]\n")


if __name__ == "__main__":
    main()
