"""
Unit & Integration Test Suite for Customer Support AI Agent.
Tests preprocessor, intent classification, RAG retrieval, triage rules, metrics, and evaluator.
"""

import unittest
import os
import json
from src.agent.preprocessor import TweetPreprocessor
from src.agent.intent_classifier import (
    TrivialBaselineClassifier,
    SimpleBaselineClassifier,
    FewShotLLMIntentClassifier
)
from src.agent.retriever import HistoricalResolutionRetriever
from src.agent.triage import TriageEngine
from src.agent.generator import GroundedReplyGenerator
from src.agent.support_agent import ProductionAmazonSupportAgent
from src.eval.metrics import compute_intent_metrics, compute_triage_metrics
from src.utils.llm_client import MockLLMClient
from run_eval import SYSTEMS, evaluate_selected_system

class TestSupportAgentPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.preprocessor = TweetPreprocessor()
        cls.mock_llm = MockLLMClient()
        cls.agent = ProductionAmazonSupportAgent(cls.mock_llm)
        cls.retriever = HistoricalResolutionRetriever("data/historical_resolutions.json")
        cls.triage = TriageEngine()

    def test_pii_masking(self):
        sample = "My order #112-8492019-3829102 was lost. Contact me at john.doe@email.com or 555-123-4567."
        masked, entities = self.preprocessor.mask_pii(sample)
        self.assertIn("[ORDER_ID_MASKED]", masked)
        self.assertIn("[EMAIL_MASKED]", masked)
        self.assertIn("[PHONE_MASKED]", masked)
        self.assertEqual(len(entities), 3)

    def test_intent_classification(self):
        classifier = FewShotLLMIntentClassifier("data/historical_resolutions.json")
        res1 = classifier.predict("Where is my package? Tracking TBA123456789 has not moved.")
        self.assertEqual(res1["predicted_intent"], "order_tracking_delay")
        self.assertGreater(res1["confidence"], 0.5)

        res2 = classifier.predict("My blender started smoking and sparking when plugged in.")
        self.assertEqual(res2["predicted_intent"], "damaged_defective_item")

    def test_triage_safety_escalation(self):
        # Product safety hazard must escalate
        res = self.triage.evaluate_triage(
            cleaned_text="The blender started smoking and sparking. Fire hazard!",
            predicted_intent="damaged_defective_item",
            intent_confidence=0.92,
            detected_pii=[]
        )
        self.assertEqual(res["decision"], "escalate_to_human")
        self.assertIn("product_safety_hazard", res["risk_factors"])

        # Routine tracking inquiry should auto_handle
        res_routine = self.triage.evaluate_triage(
            cleaned_text="Where is my package? Tracking hasn't updated.",
            predicted_intent="order_tracking_delay",
            intent_confidence=0.95,
            detected_pii=[]
        )
        self.assertEqual(res_routine["decision"], "auto_handle")

    def test_rag_retrieval(self):
        results = self.retriever.retrieve("ceramic dinner set smashed to pieces", top_k=2)
        self.assertTrue(len(results) > 0)
        self.assertTrue("brand_resolution_reply" in results[0])

    def test_end_to_end_agent(self):
        tweet = "@AmazonHelp My order #114-8492019-3829102 arrived damaged with broken glass everywhere!"
        res = self.agent.process_tweet(tweet)
        self.assertIn("draft_reply", res)
        self.assertIn("triage_decision", res)
        self.assertIn("predicted_intent", res)
        self.assertTrue(len(res["retrieved_context"]) > 0)

    def test_metrics_computation(self):
        y_true = ["order_tracking_delay", "damaged_defective_item", "refund_return_status"]
        y_pred = ["order_tracking_delay", "damaged_defective_item", "payment_billing_issue"]
        metrics = compute_intent_metrics(y_true, y_pred)
        self.assertGreaterEqual(metrics["accuracy"], 0.6)

        t_true = ["auto_handle", "escalate_to_human", "auto_handle"]
        t_pred = ["auto_handle", "escalate_to_human", "auto_handle"]
        t_metrics = compute_triage_metrics(t_true, t_pred)
        self.assertEqual(t_metrics["accuracy"], 1.0)
        self.assertEqual(t_metrics["critical_miss_rate"], 0.0)

    def test_selected_system_evaluation(self):
        class FakeEvaluator:
            def evaluate_system(self, agent, system_name, max_samples):
                return {
                    "agent": agent,
                    "system_name": system_name,
                    "max_samples": max_samples,
                }

        for system, (system_name, agent_class) in SYSTEMS.items():
            with self.subTest(system=system):
                result = evaluate_selected_system(FakeEvaluator(), system, 7)
                self.assertIsInstance(result["agent"], agent_class)
                self.assertEqual(result["system_name"], system_name)
                self.assertEqual(result["max_samples"], 7)

if __name__ == "__main__":
    unittest.main()
