import pandas as pd

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

import mock_llm
from llm_client import call_llm


def llm_runner(prompt_value):

    messages = []

    for m in prompt_value.to_messages():

        role = "system"

        if m.type == "human":
            role = "user"

        elif m.type == "ai":
            role = "assistant"

        messages.append(
            {
                "role": role,
                "content": m.content
            }
        )

    return call_llm(messages)


examples = pd.read_csv(
    "data/raw/few_shot_examples.csv"
)

example_text = ""

for _, row in examples.iterrows():

    example_text += (
        f"Ticket: {row['text']}\n"
        f"Label: {row['label']}\n\n"
    )

system_prompt = (
    "TICKET CLASSIFIER\n\n"
    "You are a support ticket classifier.\n\n"
    "Allowed labels:\n"
    "billing\n"
    "signal\n"
    "plan_change\n"
    "cancellation\n\n"
    "Respond with only the label.\n"
    "Never explain.\n"
    "Never create new labels.\n\n"
    + example_text
)

prompt = ChatPromptTemplate.from_messages(
    [
        ("system", system_prompt),
        ("human", "{ticket_text}")
    ]
)

chain = prompt | llm_runner | StrOutputParser()

mock_llm.reset()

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

tickets["few_shot"] = predictions

correct = (
    tickets["few_shot"]
    == tickets["true_category"]
).sum()

total = len(tickets)

print("Correct:", correct)
print("Total:", total)
print("Accuracy:", round(correct / total, 4))