"""
Evaluation Metrics Harness for Intent Classification, Safety Triage, and Reply Quality.
"""

import numpy as np
from typing import List, Dict, Any, Tuple
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    classification_report
)

def compute_intent_metrics(y_true: List[str], y_pred: List[str]) -> Dict[str, Any]:
    """
    Computes comprehensive intent classification metrics.
    """
    acc = accuracy_score(y_true, y_pred)
    prec_macro, rec_macro, f1_macro, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    prec_weighted, rec_weighted, f1_weighted, _ = precision_recall_fscore_support(y_true, y_pred, average="weighted", zero_division=0)

    # Class-wise report
    labels = sorted(list(set(y_true + y_pred)))
    prec_c, rec_c, f1_c, sup_c = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    
    class_metrics = {}
    for i, label in enumerate(labels):
        class_metrics[label] = {
            "precision": round(float(prec_c[i]), 4),
            "recall": round(float(rec_c[i]), 4),
            "f1": round(float(f1_c[i]), 4),
            "support": int(sup_c[i])
        }

    return {
        "accuracy": round(float(acc), 4),
        "macro_precision": round(float(prec_macro), 4),
        "macro_recall": round(float(rec_macro), 4),
        "macro_f1": round(float(f1_macro), 4),
        "weighted_f1": round(float(f1_weighted), 4),
        "class_breakdown": class_metrics
    }


def compute_triage_metrics(y_true: List[str], y_pred: List[str]) -> Dict[str, Any]:
    """
    Computes triage metrics including the crucial Cost-Weighted Risk Penalty Matrix.
    
    Cost Matrix:
    - TN (Correct Auto-Handle): 0 cost
    - TP (Correct Escalation): 1 cost (routine agent review)
    - FP (Unnecessary Escalation): 2 cost (minor queue burden)
    - FN (Missed Escalation / Dangerous Auto-Handle): 10 cost (high severity risk!)
    """
    acc = accuracy_score(y_true, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, pos_label="escalate_to_human", average="binary", zero_division=0
    )

    # Count confusion components
    total_samples = len(y_true)
    tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == "escalate_to_human" and yp == "escalate_to_human")
    tn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == "auto_handle" and yp == "auto_handle")
    fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == "auto_handle" and yp == "escalate_to_human")
    fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == "escalate_to_human" and yp == "auto_handle")

    # Cost-weighted penalty calculation
    total_risk_penalty = (tp * 1.0) + (fp * 2.0) + (fn * 10.0)
    avg_cost_per_ticket = total_risk_penalty / max(1, total_samples)

    # Critical failure rate (False Negatives where dangerous case was auto-handled)
    escalation_miss_rate = fn / max(1, (tp + fn))

    return {
        "accuracy": round(float(acc), 4),
        "escalation_precision": round(float(prec), 4),
        "escalation_recall": round(float(rec), 4),
        "escalation_f1": round(float(f1), 4),
        "true_positives": tp,
        "true_negatives": tn,
        "false_positives_unnecessary_escalations": fp,
        "false_negatives_critical_misses": fn,
        "critical_miss_rate": round(float(escalation_miss_rate), 4),
        "total_risk_penalty": round(float(total_risk_penalty), 2),
        "avg_cost_per_ticket": round(float(avg_cost_per_ticket), 4)
    }


def compute_lexical_similarity(reference: str, candidate: str) -> float:
    """
    Computes token-level Jaccard similarity and character n-gram overlap between candidate and reference.
    """
    ref_tokens = set(reference.lower().split())
    cand_tokens = set(candidate.lower().split())

    if not ref_tokens or not cand_tokens:
        return 0.0

    intersection = ref_tokens.intersection(cand_tokens)
    union = ref_tokens.union(cand_tokens)
    return round(len(intersection) / len(union), 4)
