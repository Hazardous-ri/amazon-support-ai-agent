"""
Unified Customer Support Agent Orchestrator.

Provides three system implementations for scientific comparison:
1. TrivialBaselineAgent (Baseline 1: Majority Class + Keyword Heuristics + Static Templates)
2. SimpleBaselineAgent (Baseline 2: TF-IDF LogReg + Basic Rule Triage + Non-Grounded Draft)
3. ProductionAmazonSupportAgent (Proposed: Preprocessing + Calibrated Classifier + Hybrid RAG + Risk Triage + Grounded Generator)
"""

from typing import Dict, List, Any, Optional
from src.agent.preprocessor import TweetPreprocessor
from src.agent.intent_classifier import (
    TrivialBaselineClassifier,
    SimpleBaselineClassifier,
    FewShotLLMIntentClassifier
)
from src.agent.retriever import HistoricalResolutionRetriever
from src.agent.triage import TriageEngine
from src.agent.generator import GroundedReplyGenerator
from src.utils.llm_client import BaseLLMClient, get_llm_client


class TrivialBaselineAgent:
    """
    Baseline 1: Trivial Baseline.
    - Intent: Majority class / basic keyword matching.
    - Triage: Auto-handle everything except explicit 'lawsuit' / 'hacked'.
    - Reply: Generic static template.
    """
    def __init__(self):
        self.classifier = TrivialBaselineClassifier()

    def process_tweet(self, tweet_text: str, history: List[Dict[str, str]] = None) -> Dict[str, Any]:
        intent_res = self.classifier.predict(tweet_text)
        pred_intent = intent_res["predicted_intent"]
        
        # Trivial triage rule
        text_lower = tweet_text.lower()
        if "hacked" in text_lower or "lawyer" in text_lower:
            triage_decision = "escalate_to_human"
            triage_reason = "Trivial keyword match on security/legal."
        else:
            triage_decision = "auto_handle"
            triage_reason = "Default trivial auto-handle policy."

        # Static boilerplate reply
        draft_reply = (
            "Thank you for contacting Amazon Help on Twitter. "
            "Please visit amazon.com/help or check Your Orders for assistance."
        )

        return {
            "input_tweet": tweet_text,
            "cleaned_text": tweet_text,
            "detected_pii": [],
            "predicted_intent": pred_intent,
            "intent_confidence": intent_res["confidence"],
            "triage_decision": triage_decision,
            "triage_reason": triage_reason,
            "retrieved_context": [],
            "draft_reply": draft_reply,
            "system_type": "baseline_1_trivial"
        }


class SimpleBaselineAgent:
    """
    Baseline 2: Simple Machine Learning Baseline.
    - Intent: TF-IDF + Logistic Regression.
    - Triage: Rule-based without confidence calibration.
    - Reply: Zero-shot ungrounded LLM / naive template.
    """
    def __init__(self, llm_client: Optional[BaseLLMClient] = None):
        self.classifier = SimpleBaselineClassifier()
        self.triage_engine = TriageEngine()
        self.llm = llm_client or get_llm_client()

    def process_tweet(self, tweet_text: str, history: List[Dict[str, str]] = None) -> Dict[str, Any]:
        intent_res = self.classifier.predict(tweet_text)
        pred_intent = intent_res["predicted_intent"]
        conf = intent_res["confidence"]

        triage_res = self.triage_engine.evaluate_triage(
            cleaned_text=tweet_text,
            predicted_intent=pred_intent,
            intent_confidence=conf,
            detected_pii=[]
        )

        # Naive ungrounded response
        draft_reply = (
            f"Hello! Regarding your inquiry on {pred_intent.replace('_', ' ')}, "
            "we are sorry for any inconvenience caused. Please reach out to customer service "
            "or review your account settings online."
        )

        return {
            "input_tweet": tweet_text,
            "cleaned_text": tweet_text,
            "detected_pii": [],
            "predicted_intent": pred_intent,
            "intent_confidence": conf,
            "triage_decision": triage_res["decision"],
            "triage_reason": triage_res["reason"],
            "retrieved_context": [],
            "draft_reply": draft_reply,
            "system_type": "baseline_2_simple_tfidf"
        }


class ProductionAmazonSupportAgent:
    """
    Proposed System: Production-Grade Customer Support AI Agent.
    - Preprocessing: Thread stitching + PII anonymization.
    - Intent: Calibrated few-shot intent classification.
    - Knowledge Retrieval: Hybrid RAG over historical brand resolutions.
    - Safety Triage: Multi-factor risk engine with calibrated escalation reasoning.
    - Reply: Grounded dynamic synthesis with Amazon brand voice constraints.
    """
    def __init__(self, llm_client: Optional[BaseLLMClient] = None):
        self.preprocessor = TweetPreprocessor()
        self.classifier = FewShotLLMIntentClassifier()
        self.retriever = HistoricalResolutionRetriever()
        self.triage_engine = TriageEngine()
        self.llm = llm_client or get_llm_client()
        self.generator = GroundedReplyGenerator(self.llm)

    def process_tweet(self, raw_tweet: str, history: List[Dict[str, str]] = None) -> Dict[str, Any]:
        # Step 1: Preprocessing & PII Masking
        prep_res = self.preprocessor.process(raw_tweet, history)
        cleaned_text = prep_res["cleaned_tweet"]
        stitched_context = prep_res["stitched_context"]
        detected_pii = prep_res["detected_pii"]

        # Step 2: Intent Classification & Calibration
        intent_res = self.classifier.predict(cleaned_text, context=stitched_context)
        pred_intent = intent_res["predicted_intent"]
        confidence = intent_res["confidence"]

        # Step 3: Triage & Escalation Evaluation
        triage_res = self.triage_engine.evaluate_triage(
            cleaned_text=cleaned_text,
            predicted_intent=pred_intent,
            intent_confidence=confidence,
            detected_pii=detected_pii,
            history=history
        )

        # Step 4: Hybrid Knowledge Retrieval (RAG)
        retrieved_docs = self.retriever.retrieve(
            query=cleaned_text,
            intent_filter=pred_intent,
            top_k=2
        )

        # Step 5: Grounded Reply Generation
        draft_reply = self.generator.generate_reply(
            cleaned_text=cleaned_text,
            predicted_intent=pred_intent,
            triage_info=triage_res,
            retrieved_context=retrieved_docs,
            history=history
        )

        return {
            "input_tweet": raw_tweet,
            "cleaned_text": cleaned_text,
            "detected_pii": detected_pii,
            "has_pii": len(detected_pii) > 0,
            "predicted_intent": pred_intent,
            "intent_confidence": confidence,
            "is_ambiguous": intent_res.get("is_ambiguous", False),
            "triage_decision": triage_res["decision"],
            "triage_reason": triage_res["reason"],
            "risk_score": triage_res.get("risk_score", 0.0),
            "risk_factors": triage_res.get("risk_factors", []),
            "retrieved_context": retrieved_docs,
            "draft_reply": draft_reply,
            "system_type": "proposed_production_agent"
        }
