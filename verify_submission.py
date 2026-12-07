# verify_submission.py

from pathlib import Path

required = [
    "README.md",
    "requirements.txt",
    ".gitignore",
    "generate_data.py",
    "mock_llm.py",

    "sql/queries.sql",

    "data/clean/subscribers.csv",
    "data/clean/recharges.csv",
    "data/clean/plans.csv",

    "data/tataplay.db",

    "outputs/churn_model.joblib",
    "outputs/test_scores.csv",
    "outputs/segments.csv",
    "outputs/retention_priority.csv",
    "outputs/ticket_classification.csv",
    "outputs/ticket_extractions.jsonl",
    "outputs/rag_eval.csv",
    "outputs/retention_briefs.jsonl",
]

print("\nFILE CHECK\n")

missing = []

for f in required:
    if Path(f).exists():
        print("✅", f)
    else:
        print("❌", f)
        missing.append(f)

print("\nSummary")
print("Missing:", len(missing))