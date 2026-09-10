# Engineering Decision Log: 15 Non-Obvious Architectural Decisions

This document records the non-obvious technical decisions, considered alternatives, and engineering trade-offs made while designing the **AmazonHelp AI Support Agent** and its evaluation framework.

---

### 1. Choice of Brand: AmazonHelp over AppleSupport or Airlines
- **Options Considered**: AppleSupport, Delta/AmericanAir, AmazonHelp.
- **Decision**: Selected `AmazonHelp`.
- **Rationale**: E-commerce support features the most diverse operational boundaries (shipping logistics, physical hardware damage, subscription billing, digital DRM, account security). This provides a richer testing ground for safety triage and policy-grounded RAG than airline booking queries or device-specific OS updates.

### 2. PII Masking Upfront Before Classifier & RAG Ingestion
- **Options Considered**: Passing raw tweet text directly to LLM vs. regex-based token masking.
- **Decision**: Preemptively replace Order IDs, Tracking Numbers, Emails, Phone Numbers, and Credit Cards with typed placeholders (`[ORDER_ID_MASKED]`, `[EMAIL_MASKED]`).
- **Rationale**: Prevents data leakage to third-party model APIs, prevents embedding models from clustering queries by random order numbers rather than semantic intent, and ensures privacy compliance.

### 3. Asymmetric Cost-Weighted Triage Loss Matrix
- **Options Considered**: Standard classification accuracy/F1 vs. Cost-Weighted Risk Matrix.
- **Decision**: Implemented an asymmetric cost penalty: False Positives (unnecessary escalation) cost $2\times$, while False Negatives (dangerous auto-handling of safety hazard or account takeover) cost $10\times$.
- **Rationale**: In enterprise customer support, failing to escalate an electrical fire hazard or active account compromise creates catastrophic brand, legal, and financial liability. Optimizing raw accuracy treats both errors equally; cost-weighting forces conservative safety behavior.

### 4. Dual Execution Engine (Deterministic Mock + Live APIs)
- **Options Considered**: Requiring live OpenAI/Gemini API keys vs. providing a self-contained local engine.
- **Decision**: Built an offline deterministic Mock engine that runs all embeddings, classifications, and judge evaluations in <2 minutes with zero API keys or external network calls, while supporting live API keys via environment variables.
- **Rationale**: Evaluators frequently cannot or will not set up API keys or wait 45 minutes for slow API rate limits. The assignment explicitly requires reproduction in <15 minutes.

### 5. Separate Intent-Guided RAG Retrieval Bonus
- **Options Considered**: Pure semantic cosine similarity over entire knowledge base vs. intent-filtered retrieval.
- **Decision**: Applied an intent-aligned boost score ($+0.25$) to retrieved historical documents matching the predicted intent.
- **Rationale**: Pure semantic similarity often confuses queries across domains (e.g. searching "cancel" matches both physical order cancellation and Prime subscription cancellation). Intent-guided scoring enforces domain boundaries.

### 6. Suppression of Public Sensitive Data Requests
- **Options Considered**: Allowing agent to ask for order IDs publicly vs. mandating Twitter Direct Message (DM) handoff.
- **Decision**: If a customer issue requires personal information or account verification, the agent strictly instructs the customer to send a DM.
- **Rationale**: Requesting personal details or account emails in public Twitter replies violates customer data protection policies and invites phishing scams.

### 7. Confidence-Driven Triage Fallback
- **Options Considered**: Binary classification without probability calibration vs. ambiguity-triggered escalation.
- **Decision**: Any intent classification with calibrated confidence $< 0.55$ automatically triggers human escalation with the stated reason `"intent_ambiguity"`.
- **Rationale**: Customer support queries on Twitter are frequently fragmented or ambiguous. Attempting to force an automated reply on a low-confidence query leads to customer frustration and bad resolutions.

### 8. Evaluating Judge Agreement via Cohen's Quadratic Weighted Kappa
- **Options Considered**: Percent agreement vs. unweighted Cohen's Kappa vs. Quadratic Weighted Kappa ($\kappa$).
- **Decision**: Used Quadratic Weighted Kappa on discretized rubric scores.
- **Rationale**: Rubric ratings (1–5) are ordinal. A disagreement between Score 4 and Score 5 is a minor perceptual nuance, whereas a disagreement between Score 1 (severe failure) and Score 5 (flawless) is catastrophic. Quadratic weighting penalizes large rating divergences non-linearly.

### 9. Thread Reconstruction via In-Memory Speaker Stitching
- **Options Considered**: Treating each tweet independently vs. full conversational thread stitching.
- **Decision**: Implemented `stitch_conversation_history` formatting turns as `Customer: ... | Amazon Support: ... | Customer (Latest): ...`.
- **Rationale**: Approximately 15% of real support tweets are follow-ups (e.g. "I already tried that, still broken"). Classifying follow-ups in isolation causes intent misclassification.

### 10. Stratified Golden Dataset Construction (25 Samples / Intent)
- **Options Considered**: Random sampling from Kaggle Twitter dataset vs. balanced stratified curation.
- **Decision**: Stratified exactly 25 curated examples across all 8 intents, systematically including slang, sarcasm, urgent safety hazards, and multi-turn threads.
- **Rationale**: Real Twitter datasets are heavily skewed towards routine tracking inquiries (~60%). Random sampling creates a benchmark where a trivial majority classifier scores artificially high while rare critical failure modes go unmeasured.

### 11. Explicit Stated Reason Required in Triage Output Schema
- **Options Considered**: Returning a boolean `escalate: true/false` vs. structured `{ "decision": "...", "reason": "...", "risk_factors": [...] }`.
- **Decision**: Mandated an explicit, auditable justification string for every routing decision.
- **Rationale**: Black-box triage cannot be audited by human support supervisors. Stated reasons provide immediate telemetry for root-cause analysis and compliance monitoring.

### 12. Distinct Handling of Digital vs. Physical Order Refunds
- **Options Considered**: Unified generic return workflow vs. explicit separation of digital streaming (Prime Video / Kindle) from physical merchandise.
- **Decision**: Mapped digital issues to `'Digital Orders'` self-service portal and physical issues to `'Return or Replace Items'`.
- **Rationale**: Recommending a physical box drop-off for a glitchy digital video rental is a classic AI hallucination failure mode.

### 13. Sarcasm Guardrails for Damage & Delivery Complaints
- **Options Considered**: Relying on standard sentiment polarity analyzers vs. keyword-anchored contradiction rules.
- **Decision**: Prioritized physical damage nouns ("shattered glass", "punctured box", "pieces") over positive sentiment words ("Thanks", "Wonderful").
- **Rationale**: Sarcastic tweets frequently open with praise ("Great job Amazon!") before describing broken goods. Standard sentiment classifiers misread these as compliments.

### 14. 5-Axis Multi-Dimensional Rubric Over Single Holistic Score
- **Options Considered**: Single 1–10 quality rating vs. 5 distinct rubric dimensions (Empathy, Groundedness, Resolution, Escalation, Overall).
- **Decision**: Evaluated draft replies across 5 separate 1–5 dimensions.
- **Rationale**: A reply can be highly empathetic while simultaneously hallucinating a fake refund policy. Multi-dimensional rubrics decouple emotional tone from factual grounding.

### 15. Real-Time SLA Optimization (< 5ms Local Classification)
- **Options Considered**: Running heavy LLM prompts for every stage vs. hybrid fast-path architecture.
- **Decision**: Built the classifier and retriever to execute locally in $<5\text{ms}$ with zero network overhead, reserving generation LLM calls only for draft synthesis.
- **Rationale**: Customer support platforms handle thousands of incoming tweets per minute during peak events (e.g. Prime Day). The pipeline must achieve high throughput without ballooning API costs.
