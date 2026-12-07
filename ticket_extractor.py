import json
import pandas as pd

import mock_llm

from llm_client import call_llm
from schemas import TicketRecord

from langchain_core.output_parsers import PydanticOutputParser


# --------------------------------------------------
# Parser
# --------------------------------------------------

parser = PydanticOutputParser(
    pydantic_object=TicketRecord
)


# --------------------------------------------------
# Extract ticket with retry
# --------------------------------------------------

def extract_ticket(ticket_text):

    messages = [
        {
            "role": "system",
            "content": f"""TICKET EXTRACTOR

{parser.get_format_instructions()}
"""
        },
        {
            "role": "user",
            "content": ticket_text
        }
    ]

    attempts = 0

    while attempts < 3:

        attempts += 1

        response = call_llm(messages)

        try:

            record = parser.parse(response)

            return {
                "status": "validated",
                "attempts": attempts,
                "record": record,
                "error": None
            }

        except Exception as e:

            error_text = str(e)

            if attempts == 3:

                return {
                    "status": "manual_review",
                    "attempts": attempts,
                    "record": None,
                    "error": error_text
                }

            messages.append(
                {
                    "role": "assistant",
                    "content": response
                }
            )

            messages.append(
                {
                    "role": "user",
                    "content": f"VALIDATION ERROR: {error_text}"
                }
            )


# --------------------------------------------------
# Main
# --------------------------------------------------

def main():

    print("Loading tickets...")

    mock_llm.reset()

    tickets = pd.read_csv(
        "data/raw/tickets.csv"
    )

    print(f"Loaded {len(tickets)} tickets")

    first_attempt = 0
    retry_success = 0
    manual_review = 0

    refund_count = 0
    null_sid_count = 0

    invalid_json = 0
    invalid_schema = 0

    results = []

    for _, row in tickets.iterrows():

        result = extract_ticket(
            row["text"]
        )

        status = result["status"]
        attempts = result["attempts"]
        record = result["record"]
        error = result["error"]

        if status == "validated":

            if attempts == 1:
                first_attempt += 1
            else:
                retry_success += 1

            if record.wants_refund:
                refund_count += 1

            if record.subscriber_id is None:
                null_sid_count += 1

        else:

            manual_review += 1

        if error:

            if "json" in error.lower():
                invalid_json += 1
            else:
                invalid_schema += 1

        results.append(
            {
                "ticket_id": row["ticket_id"],
                "status": status,
                "attempts": attempts,
                "record": (
                    None
                    if record is None
                    else record.model_dump()
                )
            }
        )

    # --------------------------------------------
    # Save JSONL
    # --------------------------------------------

    with open(
        "outputs/ticket_extractions.jsonl",
        "w",
        encoding="utf-8"
    ) as f:

        for item in results:

            f.write(
                json.dumps(item)
                + "\n"
            )

    # --------------------------------------------
    # Summary
    # --------------------------------------------

    print("\n===== SUMMARY =====")

    print(
        f"Valid first attempt : {first_attempt}"
    )

    print(
        f"Valid after retry   : {retry_success}"
    )

    print(
        f"Manual review       : {manual_review}"
    )

    print()

    print(
        f"Wants refund=True   : {refund_count}"
    )

    print(
        f"subscriber_id=None  : {null_sid_count}"
    )

    print()

    print(
        f"Invalid JSON        : {invalid_json}"
    )

    print(
        f"Invalid Schema      : {invalid_schema}"
    )

    print(
        "\nSaved: outputs/ticket_extractions.jsonl"
    )


if __name__ == "__main__":
    main()