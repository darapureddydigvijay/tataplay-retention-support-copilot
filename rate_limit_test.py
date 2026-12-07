import mock_llm
from llm_client import call_llm

mock_llm.reset()

success = 0

for i in range(30):
    try:
        reply = call_llm([
            {
                "role": "user",
                "content": f"Hello {i}"
            }
        ])
        success += 1
    except Exception as e:
        print("Error:", e)

print("Successful calls:", success)