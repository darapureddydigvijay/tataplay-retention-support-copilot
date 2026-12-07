import pandas as pd

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

import mock_llm
from llm_client import call_llm


def llm_runner(prompt_value):
    messages = []

    for m in prompt_value.to_messages():
        messages.append(
            {
                "role": (
                    "assistant" if m.type == "ai"
                    else "user" if m.type == "human"
                    else "system"
                ),
                "content": m.content,
            }
        )

    return call_llm(messages)


mock_llm.reset()

prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
TICKET CLASSIFIER

Role:
You are an expert support ticket classifier.

Task:
Classify each ticket into exactly one category.

Allowed labels:
billing
signal
plan_change
cancellation

Rules:
Respond with ONLY the label.
Do not explain.
Do not create new labels.
Do not add punctuation.
"""
        ),
        (
            "human",
            "{ticket_text}"
        )
    ]
)

chain = prompt | llm_runner | StrOutputParser()

tickets = pd.read_csv(
    "data/raw/tickets.csv"
)

tickets = tickets[
    tickets["text"] != "..."
]

predictions = []

for _, row in tickets.iterrows():

    pred = chain.invoke(
        {
            "ticket_text": row["text"]
        }
    )

    predictions.append(pred.strip())

tickets["prediction"] = predictions

correct = (
    tickets["prediction"]
    == tickets["true_category"]
).sum()

total = len(tickets)

print("Correct:", correct)
print("Total:", total)
print("Accuracy:", round(correct / total, 4))