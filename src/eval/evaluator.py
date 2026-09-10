"""
Comprehensive Evaluation Runner.
Compares Baseline 1 (Trivial), Baseline 2 (Simple TF-IDF), and Proposed Production Agent
across 200 Golden Test Examples.
"""

import json
import time
from typing import Dict, List, Any
from tabulate import tabulate

from src.agent.support_agent import (
    TrivialBaselineAgent,
    SimpleBaselineAgent,
    ProductionAmazonSupportAgent
)
from src.eval.metrics import (
    compute_intent_metrics,
    compute_triage_metrics,
    compute_lexical_similarity
)
from src.eval.judge import SupportReplyJudge
from src.utils.logger import console, log_info, log_step, log_success

class SystemEvaluator:
    def __init__(self, golden_set_path: str = "data/golden_eval_set.json"):
        self.golden_set_path = golden_set_path
        with open(golden_set_path, "r", encoding="utf-8") as f:
            self.golden_data = json.load(f)
            
        self.judge = SupportReplyJudge()

    def evaluate_system(self, agent_instance, system_name: str, max_samples: int = None) -> Dict[str, Any]:
        """
        Runs full end-to-end evaluation on an agent instance against the golden dataset.
        """
        samples = self.golden_data[:max_samples] if max_samples else self.golden_data
        log_info(f"Evaluating {system_name} on {len(samples)} golden examples...")

        y_true_intent = []
        y_pred_intent = []
        y_true_triage = []
        y_pred_triage = []
        
        evaluation_items = []
        lexical_scores = []

        start_time = time.time()
        for item in samples:
            raw_tweet = item["customer_tweet"]
            history = item.get("conversation_history", [])
            true_intent = item["true_intent"]
            true_triage = item["ground_truth_triage"]
            ref_reply = item["historical_reference_reply"]

            # Process through agent
            res = agent_instance.process_tweet(raw_tweet, history)

            pred_intent = res["predicted_intent"]
            pred_triage = res["triage_decision"]
            draft_reply = res["draft_reply"]

            y_true_intent.append(true_intent)
            y_pred_intent.append(pred_intent)
            y_true_triage.append(true_triage)
            y_pred_triage.append(pred_triage)

            lex_sim = compute_lexical_similarity(ref_reply, draft_reply)
            lexical_scores.append(lex_sim)

            eval_item = {
                "id": item["id"],
                "customer_tweet": raw_tweet,
                "historical_reference_reply": ref_reply,
                "draft_reply": draft_reply,
                "ground_truth_triage": true_triage,
                "triage_decision": pred_triage,
                "triage_reason": res.get("triage_reason", ""),
                "true_intent": true_intent,
                "predicted_intent": pred_intent,
                "intent_confidence": res.get("intent_confidence", 0.0),
                "risk_score": res.get("risk_score", 0.0)
            }
            evaluation_items.append(eval_item)

        elapsed_time = time.time() - start_time

        # Compute Metrics
        intent_metrics = compute_intent_metrics(y_true_intent, y_pred_intent)
        triage_metrics = compute_triage_metrics(y_true_triage, y_pred_triage)
        judge_metrics = self.judge.evaluate_batch(evaluation_items)

        avg_lexical = round(sum(lexical_scores) / max(1, len(lexical_scores)), 4)
        throughput = round(len(samples) / max(0.01, elapsed_time), 2)

        return {
            "system_name": system_name,
            "total_samples": len(samples),
            "elapsed_seconds": round(elapsed_time, 2),
            "throughput_queries_per_sec": throughput,
            "intent_metrics": intent_metrics,
            "triage_metrics": triage_metrics,
            "judge_metrics": {
                "average_empathy": judge_metrics["average_empathy"],
                "average_groundedness": judge_metrics["average_groundedness"],
                "average_resolution": judge_metrics["average_resolution"],
                "average_escalation": judge_metrics["average_escalation"],
                "average_overall_score": judge_metrics["average_overall_score"]
            },
            "lexical_similarity_to_ref": avg_lexical,
            "sample_outputs": evaluation_items[:5]
        }

    def run_all_baselines_comparison(self, max_samples: int = None) -> Dict[str, Any]:
        """
        Runs evaluation across Baseline 1, Baseline 2, and Proposed System.
        """
        b1 = TrivialBaselineAgent()
        b2 = SimpleBaselineAgent()
        proposed = ProductionAmazonSupportAgent()

        results_b1 = self.evaluate_system(b1, "Baseline 1 (Trivial Keyword/Template)", max_samples)
        results_b2 = self.evaluate_system(b2, "Baseline 2 (Simple TF-IDF + LogReg)", max_samples)
        results_prop = self.evaluate_system(proposed, "Proposed System (RAG + Calibrated Agent)", max_samples)

        combined = {
            "baseline_1": results_b1,
            "baseline_2": results_b2,
            "proposed_agent": results_prop
        }

        # Save to benchmark_results.json
        with open("benchmark_results.json", "w", encoding="utf-8") as f:
            json.dump(combined, f, indent=2)

        return combined


def format_comparison_table(results: Dict[str, Any]):
    b1 = results["baseline_1"]
    b2 = results["baseline_2"]
    prop = results["proposed_agent"]

    headers = ["Metric / Dimension", "Baseline 1 (Trivial)", "Baseline 2 (Simple TF-IDF)", "Proposed System (RAG Agent)"]
    rows = [
        ["Intent Macro-F1", f"{b1['intent_metrics']['macro_f1']:.4f}", f"{b2['intent_metrics']['macro_f1']:.4f}", f"{prop['intent_metrics']['macro_f1']:.4f}"],
        ["Intent Accuracy", f"{b1['intent_metrics']['accuracy']:.4f}", f"{b2['intent_metrics']['accuracy']:.4f}", f"{prop['intent_metrics']['accuracy']:.4f}"],
        ["Triage Escalation F1", f"{b1['triage_metrics']['escalation_f1']:.4f}", f"{b2['triage_metrics']['escalation_f1']:.4f}", f"{prop['triage_metrics']['escalation_f1']:.4f}"],
        ["Critical Miss Rate (FN Dangerous)", f"{b1['triage_metrics']['critical_miss_rate']:.4f}", f"{b2['triage_metrics']['critical_miss_rate']:.4f}", f"{prop['triage_metrics']['critical_miss_rate']:.4f}"],
        ["Cost-Weighted Triage Penalty", f"{b1['triage_metrics']['avg_cost_per_ticket']:.4f}", f"{b2['triage_metrics']['avg_cost_per_ticket']:.4f}", f"{prop['triage_metrics']['avg_cost_per_ticket']:.4f}"],
        ["Judge: Empathy & Tone (1-5)", f"{b1['judge_metrics']['average_empathy']:.2f}", f"{b2['judge_metrics']['average_empathy']:.2f}", f"{prop['judge_metrics']['average_empathy']:.2f}"],
        ["Judge: Groundedness (1-5)", f"{b1['judge_metrics']['average_groundedness']:.2f}", f"{b2['judge_metrics']['average_groundedness']:.2f}", f"{prop['judge_metrics']['average_groundedness']:.2f}"],
        ["Judge: Resolution Correctness (1-5)", f"{b1['judge_metrics']['average_resolution']:.2f}", f"{b2['judge_metrics']['average_resolution']:.2f}", f"{prop['judge_metrics']['average_resolution']:.2f}"],
        ["Judge: Escalation Score (1-5)", f"{b1['judge_metrics']['average_escalation']:.2f}", f"{b2['judge_metrics']['average_escalation']:.2f}", f"{prop['judge_metrics']['average_escalation']:.2f}"],
        ["Judge: Overall Quality (1-5)", f"{b1['judge_metrics']['average_overall_score']:.2f}", f"{b2['judge_metrics']['average_overall_score']:.2f}", f"{prop['judge_metrics']['average_overall_score']:.2f}"],
        ["Throughput (queries/sec)", f"{b1['throughput_queries_per_sec']}", f"{b2['throughput_queries_per_sec']}", f"{prop['throughput_queries_per_sec']}"]
    ]

    console.print("\n[bold cyan]====================================================================================[/bold cyan]")
    console.print("[bold cyan]             HEADLINE BENCHMARK RESULTS: SYSTEM VS BASELINES                        [/bold cyan]")
    console.print("[bold cyan]====================================================================================[/bold cyan]\n")
    console.print(tabulate(rows, headers=headers, tablefmt="grid"))
