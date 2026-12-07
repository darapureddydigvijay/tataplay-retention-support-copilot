# Tata Play Retention & Support Analytics Platform

## Overview

This project implements an end-to-end analytics and AI workflow for Tata Play subscriber data. The solution covers SQL analysis, data quality auditing, feature engineering, machine learning, customer segmentation, support ticket intelligence, retrieval-augmented generation (RAG), and retention recommendation generation.

The project is organized into Parts A–D and produces reproducible outputs stored in the repository.

Key capabilities include:

- Subscriber data auditing and cleaning
- SQL-based customer and churn analysis
- Churn prediction modeling
- Customer segmentation
- Revenue and spend analysis
- Ticket classification
- Ticket information extraction using structured schemas
- Retrieval-Augmented Generation (RAG) using ChromaDB
- Policy-grounded question answering
- Retention recommendation generation for subscribers

---

## Reproduce

### 1. Create Virtual Environment

```bash
python -m venv venv
```

### 2. Activate Environment

```bash
venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run Ticket Extraction

```bash
python ticket_extractor.py
```

### 5. Run Retrieval Evaluation

```bash
python policy_rag_eval.py
```

### 6. Run Grounded Question Answering Evaluation

```bash
python policy_rag_qa.py
```

### 7. Run Chunk Comparison Experiment

```bash
python policy_rag_chunk_compare.py
```

### 8. Run Retention Recommendation Engine

```bash
python retention_copilot.py
```

---

## Part A

### Database Creation and SQL Analysis

Files:

- create_database.py
- query_database.py
- sql_analysis.py
- sql/queries.sql

Example SQL Query:

```sql
SELECT
    churned,
    COUNT(*) AS customers
FROM subscribers
GROUP BY churned;
```

Objectives completed:

- Database creation
- SQL querying
- Customer behavior analysis
- Churn reporting

---

## Part B

### Data Quality Assessment and Cleaning

Files:

- audit_data.py
- clean_data.py
- churn_by_auto_renew.py
- churn_by_plan.py
- churn_by_support_calls.py

Activities completed:

- Data quality auditing
- Duplicate detection
- Missing value analysis
- Data cleaning
- Churn pattern investigation
- Exploratory analysis

---

## Part C

### Machine Learning and Customer Analytics

Files:

- train_churn_model.py
- feature_importance.py
- customer_segmentation.py
- spend_prediction.py
- revenue_at_risk.py

Generated Outputs:

- outputs/churn_model.joblib
- outputs/customer_segments.csv

Activities completed:

- Churn prediction modeling
- Feature importance analysis
- Customer segmentation
- Spend analysis
- Revenue risk estimation

---

## Part D

### Task 1 – LLM Client

Files:

- llm_client.py
- mock_llm.py

Capabilities implemented:

- Retry handling
- Rate-limit recovery
- Error handling
- Output length handling

---

### Task 2 – Ticket Classification

Files:

- ticket_classifier.py
- ticket_classifier_zero_shot.py
- ticket_classifier_few_shot.py

Output:

```text
outputs/ticket_classification.csv
```

Implemented approaches:

- Zero-shot classification
- Few-shot classification
- Prompt engineering evaluation

---

### Task 3 – Ticket Extraction

Files:

- schemas.py
- ticket_extractor.py

Results:

```text
Valid first attempt : 118
Valid after retry   : 28
Manual review       : 4

Wants refund=True   : 31
subscriber_id=None  : 75
```

Output:

```text
outputs/ticket_extractions.jsonl
```

---

### Task 4 – Retrieval-Augmented Generation (RAG)

Files:

- policy_rag.py
- policy_rag_eval.py
- policy_rag_qa.py
- policy_rag_chunk_compare.py

#### Task 4C – Retrieval Evaluation

Results:

```text
Top-1 Hits : 12/12
Top-3 Hits : 12/12
Keyword Baseline : 9/12
```

Similarity Analysis:

```text
Answerable Similarity Range:
0.334 to 0.637

Unanswerable Similarities:
0.069
-0.047
0.295
0.304
```

Output:

```text
outputs/retrieval_eval.csv
```

---

#### Task 4D – Grounded Question Answering

Results:

```text
Fact Hits : 12/12
Fallback Hits : 4/4
```

Output:

```text
outputs/rag_eval.csv
```

---

#### Task 4E – Chunk Size Comparison

Configuration A:

```text
Chunk Size: 400
Overlap: 60

Generated Chunks: 13

Retrieval Hits: 12/12
Fact Hits: 12/12
```

Configuration B:

```text
Chunk Size: 200
Overlap: 30

Generated Chunks: 25

Retrieval Hits: 12/12
Fact Hits: 8/12
```

Observation:

Smaller chunk sizes increased the number of chunks but reduced grounded answer quality due to fragmentation of policy context.

---

### Task 5 – Retention Recommendation Engine

Files:

- retention_copilot.py
- copilot.py

Results:

```text
High Risk Subscribers   : 410
Medium Risk Subscribers : 570
Low Risk Subscribers    : 1435

Total Retention Briefs Generated : 2415
```

Output:

```text
outputs/retention_briefs.jsonl
```

Capabilities:

- Risk band assignment
- Failed recharge analysis
- Policy-grounded retention recommendations
- Structured retention brief generation

---

## Limitations

- Retrieval quality depends on chunking strategy.
- Policy-grounded responses depend on the supplied policy corpus.
- The mock language model is deterministic and intended for evaluation only.
- Retention scoring currently uses rule-based logic.
- Production deployment would require stronger monitoring and evaluation pipelines.

---

## Next Steps

Future improvements include:

- Integration with a production LLM endpoint
- Advanced churn prediction features
- Real-time retrieval evaluation dashboards
- Automated policy management
- Human-in-the-loop review workflows
- Web-based support agent interface
- Personalized retention recommendation optimization