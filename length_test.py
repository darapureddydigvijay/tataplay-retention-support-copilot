import mock_llm

headers = {
    "Authorization": "Bearer test",
    "Content-Type": "application/json"
}

payload = {
    "model": "openai/gpt-4o-mini",
    "messages": [
        {
            "role": "user",
            "content": "Tell me about yourself"
        }
    ],
    "temperature": 0,
    "max_tokens": 3
}

mock_llm.reset()

response = mock_llm.post(
    mock_llm.URL,
    headers=headers,
    json=payload
)

data = response.json()

print("Status:", response.status_code)
print("Finish Reason:", data["choices"][0]["finish_reason"])
print("Response:", data["choices"][0]["message"]["content"])