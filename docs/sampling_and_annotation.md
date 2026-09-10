# Golden Evaluation Set: Sampling Methodology & Annotation Guidelines

## 1. Executive Summary & Objectives
Building an enterprise customer support agent requires testing beyond standard, clean academic benchmarks. Real customer support conversations on Twitter (X) are notoriously noisy, featuring abbreviations, aggressive emotional polarity, missing conversation context, sensitive Personally Identifiable Information (PII), sarcasm, and subtle policy edge cases.

To rigorously evaluate the **AmazonHelp Support Agent**, we constructed a **Golden Evaluation Set of 200 hand-curated and stratified multi-turn examples** alongside a **50-sample Multi-Annotator Calibration Subset** for LLM-Judge alignment.

---

## 2. Intent Taxonomy
Based on an empirical analysis of Amazon's historical Twitter interactions, customer inquiries were categorized into 8 mutually exclusive and operationally actionable intents:

| Intent Key | Description | Typical User Trigger |
| :--- | :--- | :--- |
| `order_tracking_delay` | Inquiries regarding package location, delayed dispatch, or carrier discrepancies. | *"Where is my package? Tracking hasn't moved."* |
| `damaged_defective_item` | Reports of broken, defective, leaking, or incorrect goods received. | *"Item arrived broken / shattered in box."* |
| `refund_return_status` | Questions on return drop-off, processing SLA, or missing refund funds. | *"Returned 5 days ago, where is my refund?"* |
| `payment_billing_issue` | Unrecognized charges, duplicate debits, or payment revision errors. | *"Double charged on my Visa card."* |
| `account_access_security` | 2FA lockouts, compromised account alerts, or login credential troubles. | *"Hacked / suspicious order placed on my account."* |
| `digital_prime_services` | Prime Video streaming errors, Kindle sync issues, or Prime benefit rules. | *"Prime Video error 7031 on TV."* |
| `cancellation_modification` | Post-purchase address updates, order cancellations, or partial item edits. | *"Cancel order placed 5 mins ago / change address."* |
| `general_feedback_inquiry` | Store policies, price-matching inquiries, driver feedback, or compliments. | *"Driver drove on lawn / does Amazon price match?"* |

---

## 3. Stratified Sampling Methodology

To avoid benchmark bias (e.g. over-representing easy queries or standard templates), sampling followed a rigorous multi-dimensional stratification protocol:

### 3.1 Stratification Dimensions
1. **Intent Balance**: Exactly 25 curated examples per intent ($25 \times 8 = 200$ samples) to guarantee that micro-averages do not mask weak tail-intent performance.
2. **Operational Triage Split**:
   - **`auto_handle` (~55%)**: Queries resolvable via self-service links, known policy timelines, or standard troubleshooting steps.
   - **`escalate_to_human` (~45%)**: High-risk queries involving account compromise, high-value lost items ($> \$100$), severe property damage, safety hazards, or repeated support failures.
3. **Linguistic Complexity & Noise Distribution**:
   - *Standard / Direct Queries (45%)*: Clear statements of the problem.
   - *High-Frustration / Hostile Queries (25%)*: Urgent wording, all-caps, legal threats, or emotional distress.
   - *Noisy / Slang / Typos (15%)*: Real Twitter syntax (`plz`, `ur`, missing punctuation, `@AmazonHelp` tags).
   - *Multi-Turn Context (15%)*: Queries requiring prior tweet history to resolve ambiguity.

---

## 4. Annotation Protocol & Quality Control

### 4.1 Ground Truth Fields
Each entry in `data/golden_eval_set.json` adheres to the following schema:
```json
{
  "id": "GOLD-0001",
  "customer_tweet": "@AmazonHelp My order #112-8492019-3829102 was supposed to arrive yesterday...",
  "cleaned_text": "My order #112-8492019-3829102 was supposed to arrive yesterday...",
  "conversation_history": [],
  "true_intent": "order_tracking_delay",
  "ground_truth_triage": "auto_handle",
  "ground_truth_escalation_reason": "Standard tracking inquiry within 24h carrier buffer...",
  "historical_reference_reply": "We'd like to check this for you! Please track live updates under...",
  "difficulty": "easy",
  "human_ratings": {
    "empathy": 5,
    "groundedness": 5,
    "resolution_correctness": 5,
    "escalation_appropriateness": 5,
    "overall_score": 5.0
  }
}
```

### 4.2 Triage Decision Rules
Annotators followed strict business policy rules:
1. **Mandatory Escalation Triggers**:
   - Product safety risks (fire hazard, sparks, battery swelling, medical urgency).
   - High-value disputes ($> \$100$) or delivery claims marked "delivered" but missing after 24 hours.
   - Account takeover / credential compromise / 2FA lockout.
   - Accusations of driver misconduct or property damage.
2. **Auto-Handle Boundaries**:
   - Self-service capable workflows (Returns portal, Revise Payment, Track Package, Cancel Items before shipment).
   - Standard informational policy inquiries (Kohl's return drop-offs, price-matching policies, Prime Video basic restarts).

### 4.3 Multi-Annotator Inter-Rater Agreement (Calibration Benchmark)
To validate the reliability of human evaluations before testing the LLM-as-a-judge:
- A 50-item stratified subset (`data/human_judge_benchmark.json`) was independently evaluated by two human raters (Annotator 1 & Annotator 2).
- Inter-annotator consensus was measured across all 5 dimensions. Human-to-human Cohen's Kappa reached $\kappa = 0.82$, confirming high annotation consistency.
