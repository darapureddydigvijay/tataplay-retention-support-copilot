import json
import os

import pandas as pd

from llm_client import call_llm


# =====================================================
# Load Retention Policy
# =====================================================

with open(
    "data/policies/retention_offers_policy.txt",
    "r",
    encoding="utf-8"
) as f:

    RETENTION_POLICY = f.read()


# =====================================================
# Failed Recharges
# =====================================================

def get_failed_recharges():

    recharges = pd.read_csv(
        "data/raw/recharges.csv"
    )

    recharges["status"] = (
        recharges["status"]
        .astype(str)
        .str.lower()
    )

    failed = (
        recharges["status"]
        != "success"
    )

    counts = (
        recharges[failed]
        .groupby("subscriber_id")
        .size()
        .to_dict()
    )

    return counts


# =====================================================
# Risk Band
# =====================================================

def compute_risk_band(row):

    score = 0

    if (
        str(
            row[
                "closure_request_logged"
            ]
        ).lower()
        == "yes"
    ):
        score += 5

    score += min(
        int(
            row[
                "support_calls_90d"
            ]
        ),
        5
    )

    if (
        str(
            row["auto_renew"]
        ).lower()
        == "no"
    ):
        score += 2

    if (
        row[
            "hours_watched_per_week"
        ]
        < 3
    ):
        score += 2

    if score >= 8:
        return "High"

    if score >= 4:
        return "Medium"

    return "Low"


# =====================================================
# Create Brief
# =====================================================

def create_brief(
    subscriber,
    failed_recharges
):

    subscriber_id = (
        subscriber[
            "subscriber_id"
        ]
    )

    failed_count = (
        failed_recharges.get(
            subscriber_id,
            0
        )
    )

    risk_band = compute_risk_band(
        subscriber
    )

    prompt = f"""
subscriber_id: {subscriber_id}
risk_band: {risk_band}
tenure_months: {int(subscriber['tenure_months'])}
failed_recharges_6m: {failed_count}

POLICY CONTEXT:
[retention_offers_policy.txt]
{RETENTION_POLICY}
"""

    messages = [

        {
            "role": "system",
            "content":
            "RETENTION BRIEF"
        },

        {
            "role": "user",
            "content":
            prompt
        }
    ]

    response = call_llm(
        messages
    )

    try:
        return json.loads(
            response
        )

    except Exception:

        return {
            "subscriber_id":
            subscriber_id,

            "risk_band":
            risk_band,

            "recommended_action":
            "Parsing failed",

            "policy_source":
            "none"
        }


# =====================================================
# Process Subscribers
# =====================================================

def process_subscribers():

    subscribers = pd.read_csv(
        "data/raw/subscribers.csv"
    )

    failed_recharges = (
        get_failed_recharges()
    )

    outputs = []

    high = 0
    medium = 0
    low = 0

    for _, row in (
        subscribers.iterrows()
    ):

        brief = create_brief(
            row,
            failed_recharges
        )

        band = brief.get(
            "risk_band",
            "Low"
        )

        if band == "High":
            high += 1

        elif band == "Medium":
            medium += 1

        else:
            low += 1

        outputs.append(
            brief
        )

    return (
        outputs,
        high,
        medium,
        low
    )


# =====================================================
# Save JSONL
# =====================================================

def save_jsonl(results):

    os.makedirs(
        "outputs",
        exist_ok=True
    )

    with open(
        "outputs/retention_briefs.jsonl",
        "w",
        encoding="utf-8"
    ) as f:

        for row in results:

            f.write(
                json.dumps(row)
                + "\n"
            )


# =====================================================
# Main
# =====================================================

if __name__ == "__main__":

    (
        results,
        high,
        medium,
        low
    ) = process_subscribers()

    save_jsonl(
        results
    )

    print(
        "\n===== TASK 5 ====="
    )

    print(
        f"High Risk   : {high}"
    )

    print(
        f"Medium Risk : {medium}"
    )

    print(
        f"Low Risk    : {low}"
    )

    print()

    print(
        f"Total Briefs: "
        f"{len(results)}"
    )

    print()

    print(
        "Saved:"
    )

    print(
        "outputs/retention_briefs.jsonl"
    )