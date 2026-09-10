"""
LLM-as-a-Judge Engine for AI Customer Support.

Evaluates generated responses against reference brand resolutions and customer queries
across 5 standardized rubric dimensions.
"""

from typing import Dict, Any, List
from src.utils.llm_client import BaseLLMClient, get_llm_client

class SupportReplyJudge:
    def __init__(self, llm_client: BaseLLMClient = None):
        self.llm = llm_client or get_llm_client()

    def evaluate_reply(
        self,
        customer_query: str,
        draft_reply: str,
        reference_reply: str,
        ground_truth_triage: str,
        agent_triage: str
    ) -> Dict[str, Any]:
        """
        Executes rubric scoring for a single candidate response.
        """
        return self.llm.score_judge_rubric(
            customer_query=customer_query,
            draft_reply=draft_reply,
            reference_reply=reference_reply,
            ground_truth_triage=ground_truth_triage,
            agent_triage=agent_triage
        )

    def evaluate_batch(self, evaluation_items: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Evaluates a batch of test examples and aggregates average rubric scores.
        """
        scores = []
        empathy_list = []
        groundedness_list = []
        resolution_list = []
        escalation_list = []
        overall_list = []

        for item in evaluation_items:
            res = self.evaluate_reply(
                customer_query=item.get("customer_tweet", ""),
                draft_reply=item.get("draft_reply", ""),
                reference_reply=item.get("historical_reference_reply", ""),
                ground_truth_triage=item.get("ground_truth_triage", "auto_handle"),
                agent_triage=item.get("triage_decision", "auto_handle")
            )
            scores.append(res)
            empathy_list.append(res["empathy"])
            groundedness_list.append(res["groundedness"])
            resolution_list.append(res["resolution"])
            escalation_list.append(res["escalation"])
            overall_list.append(res["overall_score"])

        return {
            "individual_evaluations": scores,
            "average_empathy": round(sum(empathy_list) / max(1, len(empathy_list)), 2),
            "average_groundedness": round(sum(groundedness_list) / max(1, len(groundedness_list)), 2),
            "average_resolution": round(sum(resolution_list) / max(1, len(resolution_list)), 2),
            "average_escalation": round(sum(escalation_list) / max(1, len(escalation_list)), 2),
            "average_overall_score": round(sum(overall_list) / max(1, len(overall_list)), 2)
        }
