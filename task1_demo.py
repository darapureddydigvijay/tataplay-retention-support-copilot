import mock_llm

mock_llm.reset()

# Missing Authorization Header
response = mock_llm.post(
    mock_llm.URL,
    headers={},
    json={}
)

print("401 Test:", response.status_code)

# Wrong URL
response = mock_llm.post(
    "wrong_url",
    headers={
        "Authorization": "Bearer test"
    },
    json={}
)

print("404 Test:", response.status_code)