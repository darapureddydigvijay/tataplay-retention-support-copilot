import pandas as pd

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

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


prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
TICKET CLASSIFIER

You are a support ticket classifier.

Valid labels:
billing
signal
plan_change
cancellation

Respond with ONLY one label.
Do not create new labels.
""",
        ),
        ("human", "{ticket_text}")
    ]
)

chain = prompt | llm_runner | StrOutputParser()

tickets = pd.read_csv("data/raw/tickets.csv")

tickets = tickets[tickets["text"] != "..."]

predictions = []

for _, row in tickets.iterrows():

    label = chain.invoke(
        {
            "ticket_text": row["text"]
        }
    )

    predictions.append(label)

tickets["prediction"] = predictions

correct = (
    tickets["prediction"]
    == tickets["true_category"]
).sum()

total = len(tickets)

print(f"Correct: {correct}")
print(f"Total: {total}")
print(f"Accuracy: {correct/total:.4f}")