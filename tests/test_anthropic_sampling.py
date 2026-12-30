"""Claude calls must work whether or not the SDK and the model accept temperature (#296)."""

from types import SimpleNamespace
from typing import Any, Dict, List, Type
from unittest.mock import patch

import pytest

from evalview.chat_session import ChatSession
from evalview.core.anthropic_sampling import model_accepts_temperature, temperature_kwargs
from evalview.core.llm_provider import LLMClient, LLMProvider
from evalview.core import model_provider_runner as runner

OLD_MODEL = "claude-sonnet-4-6"
NEW_MODEL = "claude-sonnet-5-6"


def _message() -> SimpleNamespace:
    return SimpleNamespace(
        content=[SimpleNamespace(type="text", text='{"score": 80}')],
        usage=SimpleNamespace(input_tokens=1, output_tokens=1),
        model="claude",
    )


class _Stream:
    async def __aenter__(self) -> "_Stream":
        return self

    async def __aexit__(self, *_: Any) -> None:
        return None

    @property
    async def text_stream(self) -> Any:
        yield "hello"

    async def get_final_message(self) -> SimpleNamespace:
        return _message()


class _Client:
    """Stands in for AsyncAnthropic; every request is recorded in ``sent``."""

    sent: List[Dict[str, Any]] = []

    def __init__(self, **_: Any) -> None:
        self.messages = self._messages()

    async def __aenter__(self) -> "_Client":
        return self

    async def __aexit__(self, *_: Any) -> None:
        return None

    def _messages(self) -> Any:
        raise NotImplementedError


class _SdkBelow1(_Client):
    def _messages(self) -> Any:
        class Messages:
            async def create(
                self,
                *,
                model: str,
                max_tokens: int,
                messages: Any,
                system: Any = None,
                temperature: Any = None,
            ) -> SimpleNamespace:
                _Client.sent.append({"model": model, "temperature": temperature})
                return _message()

            def stream(
                self,
                *,
                model: str,
                max_tokens: int,
                messages: Any,
                system: Any = None,
                temperature: Any = None,
            ) -> _Stream:
                _Client.sent.append({"model": model, "temperature": temperature})
                return _Stream()

        return Messages()


class _Sdk1(_Client):
    """anthropic >= 1.0: passing temperature is a TypeError."""

    def _messages(self) -> Any:
        class Messages:
            async def create(
                self, *, model: str, max_tokens: int, messages: Any, system: Any = None
            ) -> SimpleNamespace:
                _Client.sent.append({"model": model, "temperature": None})
                return _message()

            def stream(
                self, *, model: str, max_tokens: int, messages: Any, system: Any = None
            ) -> _Stream:
                _Client.sent.append({"model": model, "temperature": None})
                return _Stream()

        return Messages()


@pytest.fixture(autouse=True)
def _clean(monkeypatch: pytest.MonkeyPatch) -> None:
    _Client.sent.clear()
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setattr(runner, "_anthropic_client", None)


@pytest.mark.parametrize(
    "model, accepted",
    [
        ("claude-3-5-sonnet-20241022", True),
        ("claude-3-opus-20240229", True),
        ("claude-sonnet-4-20250514", True),
        ("claude-haiku-4-5-20251001", True),
        ("claude-opus-4-6", True),
        ("claude-sonnet-4-6", True),
        ("claude-opus-4-7", False),
        ("claude-opus-5-5", False),
        ("claude-sonnet-5-6", False),
        ("claude-fable-5", False),
        ("claude-mythos-preview", False),
    ],
)
def test_model_accepts_temperature(model: str, accepted: bool) -> None:
    assert model_accepts_temperature(model) is accepted


@pytest.mark.parametrize(
    "sdk, model, expected",
    [
        (_SdkBelow1, OLD_MODEL, 0.3),
        (_SdkBelow1, NEW_MODEL, None),
        (_Sdk1, OLD_MODEL, None),
        (_Sdk1, NEW_MODEL, None),
    ],
)
class TestEveryClaudeCall:
    async def test_judge(self, sdk: Type[_Client], model: str, expected: Any) -> None:
        client = LLMClient(provider=LLMProvider.ANTHROPIC, api_key="k", model=model)
        with patch("anthropic.AsyncAnthropic", sdk):
            reply = await client.chat_completion("system", "user", temperature=0.3)
        assert reply == {"score": 80}
        assert _Client.sent == [{"model": model, "temperature": expected}]

    async def test_judge_stream(self, sdk: Type[_Client], model: str, expected: Any) -> None:
        client = LLMClient(provider=LLMProvider.ANTHROPIC, api_key="k", model=model)
        with patch("anthropic.AsyncAnthropic", sdk):
            chunks = [c async for c in client._anthropic_stream("system", "user", 0.3, 100)]
        assert chunks == ["hello"]
        assert _Client.sent == [{"model": model, "temperature": expected}]

    async def test_chat(self, sdk: Type[_Client], model: str, expected: Any) -> None:
        session = ChatSession(provider=LLMProvider.ANTHROPIC, model=model)
        with patch("anthropic.AsyncAnthropic", sdk):
            chunks = [c async for c in session._stream_anthropic()]
        assert chunks == ["hello"]
        assert _Client.sent == [{"model": model, "temperature": 0.7 if expected else None}]

    async def test_model_check(self, sdk: Type[_Client], model: str, expected: Any) -> None:
        with patch("anthropic.AsyncAnthropic", sdk):
            result = await runner.run_completion("anthropic", model, "hi", temperature=0.0)
        assert result.text == '{"score": 80}'
        assert _Client.sent == [{"model": model, "temperature": 0.0 if expected else None}]

    def test_snapshot_records_the_temperature_that_applied(
        self, sdk: Type[_Client], model: str, expected: Any
    ) -> None:
        messages_class = type(sdk().messages)
        with patch("anthropic.resources.messages.AsyncMessages", messages_class):
            recorded = runner.effective_temperature("anthropic", model, 0.0)
        assert recorded == (0.0 if expected else 1.0)


def test_helper_matches_the_installed_sdk() -> None:
    from anthropic.resources.messages import AsyncMessages
    import inspect

    accepts = "temperature" in inspect.signature(AsyncMessages.create).parameters
    assert bool(temperature_kwargs(AsyncMessages.create, OLD_MODEL, 0.3)) is accepts
