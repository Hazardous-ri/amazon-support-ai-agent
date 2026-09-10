# Implementation Plan: AI Customer Support Agent & Evaluation System (Hiver SDE Intern)

Building an end-to-end, production-grade, highly reliable AI Customer Support Agent for real-world Twitter customer conversations (**AmazonHelp**), complete with a hand-labeled golden dataset (200 examples), an automated evaluation harness with an LLM-as-a-judge rubric, human-judge agreement calibration (Cohen's Kappa & Pearson correlation), baseline comparisons, failure mode analysis, a 15-decision log, interactive UI/CLI, and an in-depth Study & Interview Guide.

---

## User Review Required

> [!IMPORTANT]
> - **Brand Selection**: We select **`AmazonHelp`** as the focal brand because e-commerce customer support features high query diversity (shipping, refunds, damaged goods, account security, digital media), clear escalation boundaries, and intuitive business rules.
> - **Self-Contained & Reproducible in <15 Mins**: The repository includes pre-built golden dataset files, cached embeddings, and dual-mode execution (Live LLM via API keys + deterministic Offline/Local Mock LLM mode) so evaluators can run and reproduce all headline results in under 5 minutes without mandatory external API credits.
> - **Humanized & Deep Learning Focus**: We provide a dedicated `STUDY_GUIDE.md` and inline architectural comments explaining the theoretical foundation (NLP, RAG, Cohen's Kappa, calibration, cost-sensitive classification) to prepare you for live code modification in interviews.

---

## Proposed System Architecture

```mermaid
flowchart TD
    UserTweet[Incoming Customer Tweet] --> Preprocess[Preprocessing & PII Masking]
    Preprocess --> Classifier[Intent Classifier & Calibration]
    Preprocess --> Guardrails[Safety & Triage Guardrails]
    
    subgraph Intent & Triage
        Classifier --> IntentOut[Intent + Confidence]
        Guardrails --> TriageEngine[Triage & Escalation Logic]
        IntentOut --> TriageEngine
        TriageEngine --> Decision[Decision: Auto-Handle vs Escalate + Stated Reason]
    end
    
    subgraph Grounded Generation
        IntentOut --> Retriever[Hybrid BM25 + Semantic Retriever]
        Retriever --> HistoricalBank[(Historical Brand Resolution Bank)]
        Retriever --> Context[Top-K Historical Resolving Pairs]
        Context --> Generator[Grounded Reply Generator]
        UserTweet --> Generator
        Generator --> DraftReply[Grounded Draft Reply]
    end
    
    subgraph Evaluation Harness
        GoldenSet[(200-Item Stratified Golden Dataset)] --> EvalPipeline[Evaluation Pipeline]
        EvalPipeline --> AutoMetrics[Automated Metrics: F1, Accuracy, Triage Risk Penalty]
        EvalPipeline --> LLMJudge[LLM-as-Judge Multi-Dimensional Rubric]
        LLMJudge --> JudgeCalib[Human-Judge Alignment: Cohen's Kappa & Pearson r]
    end
```

---

## Proposed File Structure & Changes

```
e:/hiver assignment/
├── README.md                      # Headline results, <15 min quickstart guide, architecture
├── REPORT.md                      # Complete max-6-page technical report
├── DECISION_LOG.md                # 15 non-obvious engineering decisions & trade-offs
├── STUDY_GUIDE.md                 # Complete conceptual & interview preparation guide
├── requirements.txt               # Lightweight Python dependencies
├── run_eval.py                    # One-click headline evaluation script
├── app.py                         # Interactive Streamlit Web UI / Visual Demo
├── cli.py                         # Interactive Command Line Interface
│
├── data/
│   ├── golden_eval_set.json       # 200 hand-labelled stratified benchmark examples
│   ├── human_judge_benchmark.json # 50 examples with multi-annotator human rubric ratings
│   ├── historical_resolutions.json# 500+ curated brand resolution tweet pairs for RAG
│   └── raw_subsample.json         # Raw customer support sample data
│
├── docs/
│   ├── sampling_and_annotation.md # Sampling strategy, stratification & labelling guidelines
│   └── rubric_definitions.md      # Detailed 5-axis scoring rubric for human & LLM judge
│
└── src/
    ├── __init__.py
    ├── agent/
    │   ├── __init__.py
    │   ├── preprocessor.py        # Tweet cleaning, thread stitching, PII detection & masking
    │   ├── intent_classifier.py   # Baselines (Trivial, TF-IDF) + Few-Shot LLM Classifier
    │   ├── retriever.py           # Hybrid BM25 + Embedding RAG Retriever
    │   ├── generator.py           # Grounded response generation with brand voice constraints
    │   ├── triage.py              # Rule-based + Calibrated Risk Escalation Engine
    │   └── support_agent.py       # Orchestrator combining all agent modules
    │
    ├── eval/
    │   ├── __init__.py
    │   ├── metrics.py             # Macro/Micro F1, Precision/Recall, Triage Cost Matrix
    │   ├── judge.py               # LLM-as-a-judge 5-dimensional rubric scoring
    │   ├── alignment.py           # Cohen's Kappa, Pearson correlation, confusion analysis
    │   └── evaluator.py           # End-to-end benchmark execution runner
    │
    └── utils/
        ├── __init__.py
        ├── llm_client.py          # Unified LLM provider client (OpenAI, Gemini, Ollama, Mock)
        └── logger.py              # Structured logging & telemetry
```

---

## Component Details & Deliverables

### 1. Golden Evaluation Set (`data/golden_eval_set.json` & `docs/sampling_and_annotation.md`)
- **Size**: 200 meticulously curated examples across 8 defined intents:
  1. `order_tracking_delay`
  2. `damaged_defective_item`
  3. `refund_return_status`
  4. `payment_billing_issue`
  5. `account_access_security`
  6. `digital_prime_services`
  7. `cancellation_modification`
  8. `general_feedback_inquiry`
- **Stratification**: Balanced distribution across easy queries, ambiguous multi-intent tweets, high-frustration escalations, PII edge cases, sarcasm/slang, and thread context.
- **Fields**: `id`, `customer_tweet`, `conversation_history`, `true_intent`, `ground_truth_triage` (`auto_handle` vs `escalate_to_human`), `ground_truth_escalation_reason`, `historical_reference_reply`, `human_ratings` (Empathy, Groundedness, Resolution, Escalation, Overall).

### 2. Baselines & Agent Implementation
- **Baseline 1 (Trivial)**: Majority Class classifier + Heuristic Keyword Escalation + Generic Static Template reply.
- **Baseline 2 (Simple)**: TF-IDF vectorizer + Logistic Regression classifier + Rule-based escalation + Zero-shot LLM generator without RAG grounding.
- **Proposed System (Production Agent)**: Calibrated Few-Shot Intent Classifier + Hybrid Semantic Retriever over historical resolutions + Grounded Dynamic Reply Generator + Multi-Factor Safety & Risk Triage Engine.

### 3. Evaluation Harness & LLM Judge with Human Agreement (`src/eval/`)
- **Automated Metrics**:
  - Intent classification: Precision, Recall, Macro-F1, Micro-F1, Confusion Matrix.
  - Triage decision: Precision, Recall, False Negative Rate (critical: auto-handling a risky message), Custom Cost-Weighted Penalty score.
  - Reply quality: Lexical overlap (ROUGE-L, BLEU), Semantic Cosine Similarity to historical resolutions.
- **LLM-as-Judge 5-Dimension Rubric**:
  1. *Empathy & Tone* (1–5)
  2. *Factual Groundedness & Anti-Hallucination* (1–5)
  3. *Resolution Correctness & Policy Adherence* (1–5)
  4. *Escalation Appropriateness* (1–5)
  5. *Overall Utility & Safety* (1–5)
- **Judge-Human Calibration Engine (`src/eval/alignment.py`)**:
  - Evaluates LLM judge scores against 50 human golden annotated scores.
  - Computes **Cohen's Quadratic Weighted Kappa ($\kappa$)**, Pearson correlation coefficient ($r$), Mean Absolute Error (MAE), and agreement matrix.

### 4. Technical Report & Deliverables (`REPORT.md`, `DECISION_LOG.md`, `README.md`)
- **Report Sections**:
  1. *Problem Framing & Brand Persona*: Definition of "good" support for AmazonHelp; what we explicitly chose *not* to build (e.g., direct auto-refund execution without human auth, free-form non-grounded chatting).
  2. *Experimental Results*: Comparison table across all three systems (Trivial Baseline, Simple Baseline, Proposed Agent).
  3. *Human-Judge Agreement Analysis*: Statistical validation of the evaluation harness.
  4. *Failure Mode Deep Dive*: Top 5 failure modes with actual tweet inputs, agent outputs, root causes, and fixes.
  5. *Mandatory Section*: **"What is misleading about my headline number?"** (Deep dive into class imbalance distortion, benchmark data leakage risks, human subjectivity in tone, and silent RAG retrieval failure).
  6. *Next Steps*: 1-week roadmap (Active learning, real-time ticket CRM sync, multi-turn memory state machine).
- **Decision Log**: 15 distinct, non-obvious engineering decisions detailing options considered, chosen path, and practical reasoning.

### 5. Study & Interview Mastery Guide (`STUDY_GUIDE.md`)
- Plain-English, comprehensive breakdown of every concept:
  - How RAG works and why naive RAG hallucinates in customer support.
  - Why Cohen's Kappa is used instead of basic percentage agreement.
  - Confidence calibration and ECE (Expected Calibration Error).
  - Designing cost-sensitive loss matrices for escalation.
  - How to explain and live-modify any part of the code in an interview.

---

## Verification Plan

### Automated Verification
1. **Run Full Pipeline Benchmark**:
   ```bash
   python run_eval.py --system all --samples 200
   ```
   Validates baseline 1, baseline 2, and proposed agent, generating classification metrics, triage risk scores, and judge evaluations.
2. **Run Human-Judge Agreement Calibration**:
   ```bash
   python -m src.eval.alignment
   ```
   Validates that Cohen's Kappa $\kappa > 0.65$ (substantial agreement) and Pearson $r > 0.70$ between LLM judge and human ratings.
3. **Run Unit Tests**:
   ```bash
   python -m unittest discover tests/
   ```

### Manual & Interactive Verification
1. Launch Streamlit Web UI / CLI to test diverse customer tweets in real-time.
2. Inspect telemetry, intent distribution, retrieved historical context, and escalation reasoning.
