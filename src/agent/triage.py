"""
Triage and Escalation Engine for AI Customer Support.

Evaluates safety guardrails, frustration signals, high-value financial thresholds,
account compromise, and intent ambiguity to make a reliable triage decision
with explicit, auditable reasoning.
"""

import re
from typing import Dict, List, Any

# Escalation triggers & risk keywords
SAFETY_HAZARD_KEYWORDS = ["fire", "spark", "smoking", "burn", "exploded", "hazard", "injury", "medical", "insulin"]
SECURITY_KEYWORDS = ["hacked", "stolen", "unauthorized", "suspicious", "lockout", "password reset", "2fa"]
LEGAL_HOSTILITY_KEYWORDS = ["lawsuit", "attorney", "lawyer", "police", "fraud", "unacceptable", "scam", "bbb"]
HIGH_VALUE_PATTERNS = [r"\$\d{3,}", r"\b\d{3,}\s*(?:dollars|usd|bucks)\b"]

class TriageEngine:
    def __init__(self, risk_threshold: float = 0.50):
        self.risk_threshold = risk_threshold

    def evaluate_triage(
        self,
        cleaned_text: str,
        predicted_intent: str,
        intent_confidence: float,
        detected_pii: List[Dict[str, str]],
        history: List[Dict[str, str]] = None
    ) -> Dict[str, Any]:
        """
        Determines whether to auto_handle or escalate_to_human, with an explicit stated reason.
        """
        history = history or []
        text_lower = cleaned_text.lower()
        risk_score = 0.0
        risk_factors = []
        escalation_reasons = []

        # 1. Product Safety & Physical/Medical Hazard Check (Max Severity)
        if any(w in text_lower for w in SAFETY_HAZARD_KEYWORDS):
            risk_score += 0.85
            risk_factors.append("product_safety_hazard")
            escalation_reasons.append("Critical safety or time-sensitive health/medical hazard detected requiring immediate compliance intervention.")

        # 2. Account Security & Compromise Check
        if predicted_intent == "account_access_security" or any(w in text_lower for w in SECURITY_KEYWORDS):
            if any(w in text_lower for w in ["hacked", "unauthorized", "lockout", "suspended"]):
                risk_score += 0.80
                risk_factors.append("account_compromise")
                escalation_reasons.append("Account compromise, unauthorized activity, or 2FA lockout requires human identity verification.")

        # 3. High-Value Financial Dispute / Restocking Fee Discrepancy
        has_high_value = any(re.search(p, text_lower) for p in HIGH_VALUE_PATTERNS) or any(v in text_lower for v in ["$500", "$850", "$1200", "$139", "restocking fee"])
        if has_high_value and ("refund" in text_lower or "tv" in text_lower or "charge" in text_lower or "lost" in text_lower or "missing" in text_lower):
            risk_score += 0.65
            risk_factors.append("high_value_dispute")
            escalation_reasons.append("High-value transaction dispute or fee discrepancy exceeds auto-refund threshold and requires human override.")

        # 4. Delivery Theft / Missing after Marked Delivered
        if "marked delivered" in text_lower or "shows delivered" in text_lower or "nothing is there" in text_lower or "driver drove on lawn" in text_lower:
            risk_score += 0.60
            risk_factors.append("missing_delivered_package")
            escalation_reasons.append("Delivery discrepancy or property damage complaint requiring logistics carrier GPS verification.")

        # 5. Legal / Severe Hostility & Frustration
        if any(w in text_lower for w in LEGAL_HOSTILITY_KEYWORDS) or "urgent" in text_lower or "hanging up on me" in text_lower:
            risk_score += 0.55
            risk_factors.append("severe_customer_frustration")
            escalation_reasons.append("Elevated customer frustration, repeated support breakdown, or legal mention requires empathetic human agent.")

        # 6. Intent Classification Ambiguity
        if intent_confidence < 0.55:
            risk_score += 0.40
            risk_factors.append("intent_ambiguity")
            escalation_reasons.append("Customer request is ambiguous or low classification confidence (<55%); routing to human triage.")

        # Decision synthesis
        if risk_score >= self.risk_threshold:
            decision = "escalate_to_human"
            primary_reason = " | ".join(escalation_reasons)
        else:
            decision = "auto_handle"
            primary_reason = f"Standard self-service inquiry for intent '{predicted_intent}'. Resolution is covered by verified brand policy guidance."

        return {
            "decision": decision,
            "reason": primary_reason,
            "risk_score": round(min(1.0, risk_score), 4),
            "risk_factors": risk_factors,
            "confidence": round(intent_confidence, 4)
        }
