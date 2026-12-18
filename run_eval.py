"""
Main Headline Benchmark Entrypoint.
Reproduce all experimental results, baseline comparisons, and judge-human alignment in < 15 minutes.

Usage:
    python run_eval.py
    python run_eval.py --samples 200
    python run_eval.py --system proposed --samples 25
    python run_eval.py --alignment
"""

import argparse
import sys
import os
import json
from typing import Any, Dict
from tabulate import tabulate

from src.eval.evaluator import SystemEvaluator, format_comparison_table
from src.agent.support_agent import (
    TrivialBaselineAgent,
    SimpleBaselineAgent,
    ProductionAmazonSupportAgent
)
from src.eval.alignment import JudgeHumanAlignmentAnalyzer, print_alignment_report
from src.utils.logger import console, log_info, log_success, log_step


SYSTEMS = {
    "proposed": ("Proposed System (RAG + Calibrated Agent)", ProductionAmazonSupportAgent),
    "baseline1": ("Baseline 1 (Trivial Keyword/Template)", TrivialBaselineAgent),
    "baseline2": ("Baseline 2 (Simple TF-IDF + LogReg)", SimpleBaselineAgent),
}


def evaluate_selected_system(evaluator, system: str, max_samples: int) -> Dict[str, Any]:
    system_name, agent_class = SYSTEMS[system]
    return evaluator.evaluate_system(agent_class(), system_name, max_samples)


def format_single_system_result(result: Dict[str, Any]) -> str:
    intent = result["intent_metrics"]
    triage = result["triage_metrics"]
    judge = result["judge_metrics"]
    rows = [
        ["Intent macro-F1", intent["macro_f1"]],
        ["Intent accuracy", intent["accuracy"]],
        ["Triage escalation F1", triage["escalation_f1"]],
        ["Critical miss rate", triage["critical_miss_rate"]],
        ["Judge overall score", judge["average_overall_score"]],
        ["Throughput (queries/sec)", result["throughput_queries_per_sec"]],
    ]
    return tabulate(rows, headers=["Metric", result["system_name"]], tablefmt="grid")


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

        summary = {
            "headline_comparison": {
                "proposed_agent_intent_macro_f1": results["proposed_agent"]["intent_metrics"]["macro_f1"],
                "proposed_agent_triage_f1": results["proposed_agent"]["triage_metrics"]["escalation_f1"],
                "proposed_agent_critical_miss_rate": results["proposed_agent"]["triage_metrics"]["critical_miss_rate"],
                "proposed_agent_judge_overall": results["proposed_agent"]["judge_metrics"]["average_overall_score"],
                "baseline_2_simple_tfidf_macro_f1": results["baseline_2"]["intent_metrics"]["macro_f1"],
                "baseline_1_trivial_macro_f1": results["baseline_1"]["intent_metrics"]["macro_f1"]
            }
        }

    else:
        result = evaluate_selected_system(evaluator, args.system, args.samples)
        console.print(format_single_system_result(result))
        log_success(f"{args.system} evaluation completed.")

    if args.system == "all" or args.alignment:
        log_step("STEP 2 / 2: Executing Judge-Human Agreement Calibration (Cohen's Kappa & Pearson r)")
        aligner = JudgeHumanAlignmentAnalyzer()
        align_res = aligner.run_alignment_benchmark()
        print_alignment_report(align_res)

        if args.system == "all":
            summary["judge_human_alignment"] = align_res["headline_metrics"]

    if args.system == "all":
        with open("headline_summary.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        log_success("Benchmark completed successfully! Results saved to 'benchmark_results.json' and 'headline_summary.json'.")

    console.print("\n[bold green]To test queries interactively, run:[/bold green] [bold cyan]python cli.py[/bold cyan] or [bold cyan]streamlit run app.py[/bold cyan]\n")


if __name__ == "__main__":
    main()
