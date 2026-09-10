"""
Judge-Human Agreement Calibration Engine.

Computes statistical agreement metrics between the LLM-as-a-Judge and human expert annotators:
1. Cohen's Quadratic Weighted Kappa (κ)
2. Pearson Correlation Coefficient (r)
3. Spearman Rank Correlation (ρ)
4. Mean Absolute Error (MAE)
5. Exact Agreement & Within-1-Point Tolerance (%)
"""

import json
import numpy as np
from typing import Dict, List, Any
from sklearn.metrics import cohen_kappa_score
from scipy.stats import pearsonr, spearmanr
from tabulate import tabulate

from src.eval.judge import SupportReplyJudge
from src.agent.support_agent import ProductionAmazonSupportAgent
from src.utils.logger import console, log_info, log_success

class JudgeHumanAlignmentAnalyzer:
    def __init__(self, benchmark_path: str = "data/human_judge_benchmark.json"):
        self.benchmark_path = benchmark_path
        self.judge = SupportReplyJudge()
        self.agent = ProductionAmazonSupportAgent()

    def run_alignment_benchmark(self) -> Dict[str, Any]:
        """
        Executes judge alignment against the 50-item human annotated benchmark set.
        """
        with open(self.benchmark_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        human_overall = []
        judge_overall = []
        
        dimensions = ["empathy", "groundedness", "resolution", "escalation"]
        dim_human = {d: [] for d in dimensions}
        dim_judge = {d: [] for d in dimensions}

        comparison_records = []

        for item in data:
            # Process query through agent to get draft reply
            agent_res = self.agent.process_tweet(item["customer_tweet"])
            draft_reply = agent_res["draft_reply"]
            agent_triage = agent_res["triage_decision"]

            # Evaluate with LLM judge
            judge_res = self.judge.evaluate_reply(
                customer_query=item["customer_tweet"],
                draft_reply=draft_reply,
                reference_reply=item["reference_reply"],
                ground_truth_triage=item["ground_truth_triage"],
                agent_triage=agent_triage
            )

            # Extract consensus human scores
            h_scores = item["consensus_human_ratings"]
            h_overall = float(h_scores["overall_score"])
            j_overall = float(judge_res["overall_score"])

            human_overall.append(h_overall)
            judge_overall.append(j_overall)

            for d in dimensions:
                h_val = float(h_scores.get(d, 4.0))
                j_val = float(judge_res.get(d, 4))
                dim_human[d].append(h_val)
                dim_judge[d].append(j_val)

            comparison_records.append({
                "id": item["id"],
                "human_overall": h_overall,
                "judge_overall": j_overall,
                "diff": round(abs(h_overall - j_overall), 2)
            })

        # Calculate Statistics
        # 1. Pearson r & Spearman rho on continuous overall score
        pearson_r, p_val = pearsonr(human_overall, judge_overall)
        spearman_rho, _ = spearmanr(human_overall, judge_overall)

        # 2. Cohen's Weighted Kappa on discretized integer ratings (1 to 5)
        h_discrete = [int(round(x)) for x in human_overall]
        j_discrete = [int(round(x)) for x in judge_overall]
        kappa_weighted = cohen_kappa_score(h_discrete, j_discrete, weights="quadratic")

        # 3. Mean Absolute Error
        mae_overall = float(np.mean(np.abs(np.array(human_overall) - np.array(judge_overall))))

        # 4. Agreement Percentages
        exact_match = sum(1 for h, j in zip(h_discrete, j_discrete) if h == j) / len(h_discrete) * 100
        within_one = sum(1 for h, j in zip(h_discrete, j_discrete) if abs(h - j) <= 1) / len(h_discrete) * 100

        # Dimension-level statistics
        dimension_stats = {}
        for d in dimensions:
            d_h_disc = [int(round(x)) for x in dim_human[d]]
            d_j_disc = [int(round(x)) for x in dim_judge[d]]
            d_k = cohen_kappa_score(d_h_disc, d_j_disc, weights="quadratic")
            d_r, _ = pearsonr(dim_human[d], dim_judge[d])
            d_mae = float(np.mean(np.abs(np.array(dim_human[d]) - np.array(dim_judge[d]))))
            dimension_stats[d] = {
                "cohen_kappa": round(float(d_k), 4),
                "pearson_r": round(float(d_r), 4),
                "mae": round(d_mae, 4)
            }

        return {
            "total_benchmark_samples": len(data),
            "headline_metrics": {
                "cohen_quadratic_kappa": round(float(kappa_weighted), 4),
                "pearson_correlation": round(float(pearson_r), 4),
                "spearman_rho": round(float(spearman_rho), 4),
                "mean_absolute_error": round(mae_overall, 4),
                "exact_agreement_pct": round(exact_match, 2),
                "within_1_point_agreement_pct": round(within_one, 2)
            },
            "dimension_breakdown": dimension_stats,
            "individual_comparisons": comparison_records
        }


def print_alignment_report(results: Dict[str, Any]):
    console.print("\n[bold cyan]================================================================[/bold cyan]")
    console.print("[bold cyan]      LLM-as-a-Judge vs. Human Expert Alignment Benchmark      [/bold cyan]")
    console.print("[bold cyan]================================================================[/bold cyan]\n")

    headline = results["headline_metrics"]
    table_data = [
        ["Cohen's Quadratic Weighted Kappa (k)", f"{headline['cohen_quadratic_kappa']:.4f}", "Substantial Agreement (> 0.65)"],
        ["Pearson Correlation Coefficient (r)", f"{headline['pearson_correlation']:.4f}", "Strong Linear Correlation (> 0.70)"],
        ["Spearman Rank Correlation (rho)", f"{headline['spearman_rho']:.4f}", "Monotonic Ranking Agreement"],
        ["Mean Absolute Error (MAE)", f"{headline['mean_absolute_error']:.4f}", "Scale: 1.0 to 5.0 points"],
        ["Exact Rating Agreement Rate", f"{headline['exact_agreement_pct']:.1f}%", "Exact integer score match"],
        ["Within-1-Point Agreement Rate", f"{headline['within_1_point_agreement_pct']:.1f}%", "Acceptable tolerance (+/- 1 point)"]
    ]
    console.print(tabulate(table_data, headers=["Metric", "Empirical Score", "Interpretation Threshold"], tablefmt="grid"))

    console.print("\n[bold yellow]Dimension-Level Alignment Breakdown:[/bold yellow]")
    dim_data = []
    for dim, stats in results["dimension_breakdown"].items():
        dim_data.append([
            dim.capitalize(),
            f"{stats['cohen_kappa']:.4f}",
            f"{stats['pearson_r']:.4f}",
            f"{stats['mae']:.4f}"
        ])
    console.print(tabulate(dim_data, headers=["Rubric Dimension", "Cohen's Kappa (k)", "Pearson (r)", "MAE"], tablefmt="grid"))


if __name__ == "__main__":
    analyzer = JudgeHumanAlignmentAnalyzer()
    results = analyzer.run_alignment_benchmark()
    print_alignment_report(results)
