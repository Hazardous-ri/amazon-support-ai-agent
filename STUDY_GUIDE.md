# Hiver SDE Intern Study & Interview Mastery Guide

> **Your Complete Cheat-Sheet to Ace the Take-Home & Live Technical Interview Rounds.**  
> Master every concept, formula, architectural decision, and live code modification with 100% confidence.

---

## 1. The Datasets: How Raw Real-World Data is Handled

### 1.1 Primary Dataset: Kaggle Customer Support on Twitter (`thoughtvector/customer-support-on-twitter`)
- **What is it?** A massive dataset of ~3 Million real customer service tweets from brands like Apple, Amazon, Uber, Delta, Spotify, etc.
- **Why is it challenging?** It is messy, real, and imperfect:
  - Full of slang, typos, sarcasm ("Thanks Amazon for the broken vase!"), and aggressive customer polarity.
  - Contains sensitive **PII** (Order IDs, tracking numbers, customer emails, phone numbers).
  - Conversations are split across multi-turn parent-child reply trees.
- **How We Mined & Processed It (`scripts/ingest_kaggle_twitter.py`)**:
  - **Thread Reconstruction**: In Twitter's data schema, a customer query has `inbound=True`. The brand's response has `inbound=False` and matches the `response_tweet_id`. By joining parent and child IDs, we reconstructed real-world dialog pairs:
    $$\text{Customer Tweet } (q) \xrightarrow{\text{response\_tweet\_id}} \text{Verified Brand Resolution } (r)$$
  - **PII Scrubbing**: Before indexing, every tweet passes through regex token masking:
    - Order IDs: `11X-XXXXXXX-XXXXXXX` $\rightarrow$ `[ORDER_ID_MASKED]`
    - Tracking Numbers: `TBA...` $\rightarrow$ `[TRACKING_MASKED]`
    - Emails & Phone Numbers $\rightarrow$ `[EMAIL_MASKED]`, `[PHONE_MASKED]`
  - **Golden Evaluation Set (200 Examples)**: We hand-curated and stratified 200 representative conversations across 8 canonical operational intents, 2 triage outcomes (`auto_handle` vs `escalate_to_human`), and diverse noise levels.
  - **Knowledge Base (640 Pairs)**: Indexed verified brand resolutions to power the Hybrid RAG engine.

### 1.2 Optional Secondary Dataset: Hugging Face `PolyAI/banking77`
- **What is it?** A benchmark of 13,083 customer queries labeled with **77 fine-grained intents** from the banking domain.
- **How We Use It (`scripts/ingest_banking77.py`)**:
  - Used to test **high-cardinality intent classification** beyond standard 8-intent e-commerce.
  - Proves that the classifier architecture generalizes to complex taxonomies where intent boundaries are subtle (e.g., distinguishing `card_arrival` from `card_linking` or `card_payment_not_recognised`).

---

## 2. Core Concepts & Theoretical Foundations

### 1.1 Intent Classification: Baselines to Production
- **What is Intent Classification?** Mapping raw, unstructured customer text $x$ into a discrete category $y \in \{C_1, C_2, \dots, C_K\}$.
- **Baseline 1 (Trivial Keyword / Majority Class)**:
  - Predicts the most frequent class (e.g. `order_tracking_delay`) or uses hardcoded substring matching (`if "track" in text`).
  - *Why it fails*: Incapable of handling linguistic diversity, synonyms, slang, or sarcasm.
- **Baseline 2 (TF-IDF + Logistic Regression)**:
  - **TF-IDF (Term Frequency-Inverse Document Frequency)**:
    $$\text{TF-IDF}(t, d, D) = \text{TF}(t, d) \times \log\left(\frac{|D|}{1 + |\{d \in D : t \in d\}|}\right)$$
    Measures how important a word is to a specific document relative to the whole corpus.
  - **Multinomial Logistic Regression**: Uses the Softmax function to convert linear logit scores into calibrated probability distributions:
    $$P(y = k | \mathbf{x}) = \frac{e^{\mathbf{w}_k^T \mathbf{x}}}{\sum_{j=1}^K e^{\mathbf{w}_j^T \mathbf{x}}}$$
  - *Why it's better*: Learns statistical n-gram weights from data.
  - *Why it still fails*: Bag-of-words ignores word order, context negation ("not broken"), and complex multi-turn conversation threads.
- **Proposed System (Calibrated Few-Shot In-Context Classifier)**:
  - Combines fast n-gram priors with semantic reasoning and explicit safety overrides.
  - **Confidence Calibration**: Ensures that if the model predicts an intent with 80% confidence, it is correct 80% of the time. If confidence $< 0.55$, it gracefully falls back to human escalation.

---

### 1.2 RAG (Retrieval-Augmented Generation) & Knowledge Grounding
- **Why Naive LLMs Hallucinate in Customer Support**: LLMs without external grounding invent fake policies, nonexistent 1-800 phone numbers, or promise unauthorized cash refunds.
- **How Our Hybrid Retriever Works**:
  1. **Corpus**: 500+ verified historical Amazon Twitter support resolution pairs (`data/historical_resolutions.json`).
  2. **Hybrid Scoring**: Combines lexical keyword overlap (TF-IDF/BM25) with semantic cosine similarity:
     $$\text{Cosine Similarity}(\mathbf{u}, \mathbf{v}) = \frac{\mathbf{u} \cdot \mathbf{v}}{\|\mathbf{u}\|_2 \|\mathbf{v}\|_2}$$
  3. **Intent-Guided Boost**: Adds $+0.25$ relevance bonus if the retrieved historical document matches the predicted intent, preventing cross-domain confusion (e.g. digital streaming vs. physical package returns).

---

### 1.3 Asymmetric Cost Matrix & Risk-Weighted Triage
In standard machine learning, all classification errors are treated equally. In customer support triage, errors have **wildly different operational costs**:

| Scenario | Decision | Real Situation | Penalty Cost | Operational Implication |
| :--- | :--- | :--- | :---: | :--- |
| **True Negative (TN)** | `auto_handle` | Routine Query | **0** | Zero agent cost; instant customer resolution. |
| **True Positive (TP)** | `escalate` | Hazardous / Urgent | **1** | Routine human routing cost. |
| **False Positive (FP)** | `escalate` | Routine Query | **2** | Minor human queue backlog. |
| **False Negative (FN)** | `auto_handle` | **Hazard / Compromise** | **10** | **Catastrophic Risk!** Unsupervised safety hazard or account fraud. |

$$\text{Total Risk Penalty} = 1.0(\text{TP}) + 2.0(\text{FP}) + 10.0(\text{FN})$$

> **Interview Talking Point**: *"We didn't just measure Accuracy or F1 score. We designed an Asymmetric Cost Matrix where False Negatives carry a $10\times$ penalty because auto-handling an active account takeover or electrical fire hazard can destroy brand trust and create legal liability."*

---

### 1.4 Statistical Calibration: Cohen's Kappa ($\kappa$) & Pearson ($r$)
The assignment asks for **evidence of how well your LLM judge agrees with a human**.

#### Why Percentage Agreement is Misleading
If two raters rate 90% of samples as "Score 5", they will have 90% agreement purely by chance, even if they have zero true correlation.

#### Cohen's Quadratic Weighted Kappa ($\kappa$)
Measures inter-rater agreement while **correcting for chance agreement**:
$$\kappa = 1 - \frac{\sum_{i,j} w_{i,j} O_{i,j}}{\sum_{i,j} w_{i,j} E_{i,j}}$$
Where:
- $O_{i,j}$ is the observed agreement matrix.
- $E_{i,j}$ is the expected agreement matrix under chance.
- $w_{i,j} = \frac{(i - j)^2}{(k - 1)^2}$ is the quadratic penalty weight for ordinal ratings (penalizing a Score 1 vs Score 5 difference far more than Score 4 vs Score 5).

**Interpretation Scale for Kappa ($\kappa$)**:
- $< 0.20$: Slight agreement
- $0.41 - 0.60$: Moderate agreement
- **$0.61 - 0.80$: Substantial agreement** $\rightarrow$ **Our System achieves $\kappa = 0.7033$**
- $0.81 - 1.00$: Near-perfect agreement

#### Pearson Linear Correlation ($r$)
Measures the linear relationship between continuous scores:
$$r = \frac{\sum (x_i - \bar{x})(y_i - \bar{y})}{\sqrt{\sum (x_i - \bar{x})^2 \sum (y_i - \bar{y})^2}}$$
$\rightarrow$ **Our System achieves $r = 0.9371$**, proving strong linear alignment with human expert ratings.

---

## 2. Live Interview Coding: How to Modify Your Code Live

During the technical interview, interviewers will ask you to explain and modify your code on the spot. Here are the top 4 live modifications you might be asked to make:

### Scenario 1: "Add a 9th Intent for 'Missing Gift Card Balance'"
1. Open [`src/agent/intent_classifier.py`](file:///e:/hiver%20assignment/src/agent/intent_classifier.py):
   - Add `"gift_card_inquiry"` to `INTENT_LABELS`.
2. Open [`src/agent/preprocessor.py`](file:///e:/hiver%20assignment/src/agent/preprocessor.py) or `triage.py`:
   - Add keywords `["gift card", "claim code", "voucher"]` to the classifier routing.
3. Re-run `python run_eval.py` to confirm everything compiles and runs.

### Scenario 2: "Make Triage More Aggressive (Escalate More Queries)"
1. Open [`src/agent/triage.py`](file:///e:/hiver%20assignment/src/agent/triage.py):
   - Change `risk_threshold = 0.50` $\rightarrow$ `risk_threshold = 0.35`.
   - Lower the confidence threshold: `if intent_confidence < 0.70:` instead of `0.55`.

### Scenario 3: "Add a New PII Masking Pattern (e.g. Social Security Numbers)"
1. Open [`src/agent/preprocessor.py`](file:///e:/hiver%20assignment/src/agent/preprocessor.py):
   - Add to `REGEX_PATTERNS`:
     ```python
     "ssn": r"\b\d{3}-\d{2}-\d{4}\b"
     ```

### Scenario 4: "Switch from Offline Mock Engine to Live OpenAI / Gemini"
1. In PowerShell / Terminal:
   ```powershell
   $env:OPENAI_API_KEY="sk-..."
   python run_eval.py
   ```
   `src/utils/llm_client.py` automatically detects the environment variable and switches seamlessly to live API completion!

---

## 3. High-Impact Interview Answers (Q&A)

### Q1: "Why did you build your own hand-labeled Golden Dataset instead of just using Kaggle's test split?"
> *"Real Kaggle Twitter datasets are unfiltered and dominated by 60% routine tracking requests. Evaluating on raw random data leads to accuracy illusions where a trivial majority classifier scores high while completely missing severe safety risks. By hand-curating and stratifying 200 examples across 8 intents, 2 triage states, and difficult linguistic noise (sarcasm, PII, urgent medical items), we created a true stress test for enterprise reliability."*

### Q2: "What is misleading about a 95% classification accuracy in customer support?"
> *"Accuracy assumes symmetric error cost. In customer support, misclassifying an angry customer's return as positive feedback or auto-handling an active account takeover is a catastrophic failure. A system with 90% accuracy that catches 100% of safety hazards is vastly superior in production to a 95% accurate system with silent safety misses. That's why our evaluation focuses on False Negative Risk Penalties and Cost Matrices."*

### Q3: "How do you prevent the AI from hallucinating policies or refund amounts?"
> *"We implemented a 3-layer guardrail system: First, PII masking strips raw numbers to prevent token confusion. Second, our Hybrid RAG retriever pulls verified historical brand resolutions and injects them as bounded context with an intent-guided relevance bonus. Third, our system prompt strictly restricts generation to verified self-service pathways (like 'Your Orders') and forces human DM escalation if the issue requires manual overrides."*
