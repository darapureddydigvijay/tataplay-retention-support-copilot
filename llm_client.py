"""
LLM Client for Tata Play Support Copilot
"""

import os
import time
import requests
import mock_llm

BASE_DELAY = 0.05


def call_llm(messages, temperature=0.0, max_tokens=300):
    """
    Call mock_llm or a real endpoint.

    Args:
        messages (list): Chat messages.
        temperature (float): Model temperature.
        max_tokens (int): Output token limit.

    Returns:
        str: Model response text.
    """

    payload = {
        "model": "openai/gpt-4o-mini",
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }

    headers = {
        "Authorization": "Bearer dummy-key",
        "Content-Type": "application/json"
    }

    live_mode = os.getenv("LLM_MODE") == "live"

    for retry in range(4):

        if live_mode:
            response = requests.post(
                os.getenv("LLM_URL"),
                headers=headers,
                json=payload,
            )
        else:
            response = mock_llm.post(
                mock_llm.URL,
                headers=headers,
                json=payload,
            )

        if response.status_code == 200:

            data = response.json()

            finish_reason = data["choices"][0]["finish_reason"]

            if finish_reason == "length":
                print("Warning: output truncated (finish_reason=length)")

            return data["choices"][0]["message"]["content"]

        elif response.status_code == 429:

            if retry < 3:
                time.sleep(BASE_DELAY * (2 ** retry))
                continue

            raise RuntimeError("Maximum retries exceeded")

        elif response.status_code == 400:
            raise RuntimeError("Bad Request (400)")

        elif response.status_code == 401:
            raise RuntimeError("Unauthorized (401)")

        elif response.status_code == 404:
            raise RuntimeError("Not Found (404)")

        else:
            raise RuntimeError(f"Unexpected status code {response.status_code}")