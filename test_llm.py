import mock_llm
from llm_client import call_llm

mock_llm.reset()

reply = call_llm(
    [
        {
            "role": "user",
            "content": "Hello"
        }
    ]
)

print(reply)