from __future__ import annotations

import logging

import pytest


def test_extract_json_from_text_raises_without_warning(caplog):
    from evalview.core.llm_provider import LLMClient, LLMProvider

    client = LLMClient(provider=LLMProvider.OLLAMA, api_key="ollama", model="llama3.2")

    malformed = """{
  "score": 80,
  "rationale": This is not valid JSON because the string is not quoted properly
}"""

    with caplog.at_level(logging.WARNING):
        with pytest.raises(ValueError, match="not valid JSON and contains no score"):
            client._extract_json_from_text(malformed)

    assert "Could not parse JSON" not in caplog.text
