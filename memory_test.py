import mock_llm
from llm_client import call_llm

# Test 1: no memory
mock_llm.reset()

reply1 = call_llm([
    {
        "role": "user",
        "content": "What is my name?"
    }
])

print("Without Context:")
print(reply1)

# Test 2: memory provided in messages
mock_llm.reset()

reply2 = call_llm([
    {
        "role": "user",
        "content": "My name is Asha."
    },
    {
        "role": "assistant",
        "content": "Nice to meet you."
    },
    {
        "role": "user",
        "content": "What is my name?"
    }
])

print("\nWith Context:")
print(reply2)